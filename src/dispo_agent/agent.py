"""The dispo agent: an autonomous planning cycle with guard rails, and a tool layer
that a language model (or the offline responder) uses to talk to the dispatcher.

Design
------
The *decisions* are made by deterministic, testable code (forecast -> needs ->
TOPSIS -> constrained allocation). The language model never invents
quantities. It can only call tools that read the plan, explain a decision, or
run a what-if, and then explain the result in plain language. That split keeps
the numbers auditable and makes the agent safe to run without supervision.

One autonomous cycle (every evening):
  observe   - stock, yesterday's sales, forecast accuracy
  plan      - forecast tomorrow, build lines, rank increments with TOPSIS, allocate
  guard     - flag unusual lines for human approval; never auto-ship them
  alert     - unserved high-risk A items, SKUs short at the warehouse, forecast drift
  act       - write the dispatch list, truck manifests and alerts to disk
  report    - a briefing for the dispatcher (template, or LLM-written if a key is set)
"""

from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from dispo_agent.config import resolve
from dispo_agent.engine import DispoEngine, Plan
from dispo_agent.forecast import Forecaster
from dispo_agent.network import Network
from dispo_agent.simulate import setup, simulate
from dispo_agent.topsis import topsis

log = logging.getLogger(__name__)


@dataclass
class CycleResult:
    date: pd.Timestamp
    plan: Plan
    dispatch: pd.DataFrame
    manifests: pd.DataFrame
    alerts: list[dict]
    held_for_approval: pd.DataFrame
    summary: dict
    files: dict = field(default_factory=dict)


class DispoAgent:
    def __init__(self, cfg: dict, net: Network, engine: DispoEngine, fc: Forecaster,
                 on_hand: np.ndarray, observed: np.ndarray, t_today: int, policy: str = "topsis",
                 supply_ratio: float | None = None):
        self.cfg, self.net, self.engine, self.fc = cfg, net, engine, fc
        self.on_hand = on_hand.astype(float)
        self.observed = observed
        self.t = t_today                       # the evening we are planning on
        self.policy = policy
        self.supply_ratio = supply_ratio
        self.last: CycleResult | None = None
        self.forecast = None

    # ------------------------------------------------------------ construction
    @classmethod
    def at_date(cls, cfg: dict, net: Network, delivery_date: str, policy: str = "topsis",
                supply_ratio: float | None = None) -> DispoAgent:
        """Warm the network up with the agent's own policy until the evening before `delivery_date`."""
        engine, fc, _, _, t_hist = setup(cfg, net)
        start = net.day_index(cfg["calendar"]["sim_start"])
        t_plan = net.day_index(delivery_date) - 1
        if t_plan < start:
            raise ValueError(f"Delivery date must be after {cfg['calendar']['sim_start']}")
        days = t_plan - start + 1
        res = simulate(cfg, net, policy, engine, fc, t_hist, supply_ratio=supply_ratio, days=days)
        return cls(cfg, net, engine, fc, res.final_on_hand, res.observed, res.t_last, policy, supply_ratio)

    # ------------------------------------------------------------ the cycle
    def run_cycle(self, write: bool = True) -> CycleResult:
        net, eng = self.net, self.engine
        t = self.t
        delivery = net.dates[t + 1]
        hist = self.observed[..., :t + 1]
        self.forecast = self.fc.predict(hist, net.dates[:t + 1], delivery)
        plan = eng.plan(self.on_hand, self.forecast, self.policy, self.supply_ratio)
        lines = plan.lines

        # ---- guard rails: unusually large lines are held for approval, not shipped
        mult = self.cfg["agent"]["escalation"]["max_line_multiple"]
        big = lines["shipped"] > mult * np.maximum(lines["forecast"], 1.0)
        held = lines[big].copy()
        if len(held):
            lines.loc[big, "held_units"] = lines.loc[big, "shipped"]
            lines.loc[big, "shipped"] = 0
        lines["held_units"] = lines.get("held_units", pd.Series(0, index=lines.index)).fillna(0).astype(int)

        dispatch = self._dispatch_table(lines)
        manifests = self._manifests(lines)
        alerts = self._alerts(plan, lines, hist)
        summary = self._summary(plan, lines, alerts, delivery)
        res = CycleResult(delivery, plan, dispatch, manifests, alerts, self._readable(held), summary)
        if write:
            res.files = self._write(res)
        self.last = res
        return res

    # ------------------------------------------------------------ outputs
    def _readable(self, lines: pd.DataFrame) -> pd.DataFrame:
        st, sk = self.net.stations, self.net.skus
        out = lines.copy()
        out.insert(0, "station_id", st["station_id"].to_numpy()[out["s"]])
        out.insert(1, "station", st["name"].to_numpy()[out["s"]])
        out.insert(2, "product_id", sk["product_id"].to_numpy()[out["k"]])
        out.insert(3, "product", sk["product_detail"].to_numpy()[out["k"]])
        out.insert(4, "category", sk["category"].to_numpy()[out["k"]])
        return out

    def _dispatch_table(self, lines: pd.DataFrame) -> pd.DataFrame:
        d = self._readable(lines[lines["shipped"] > 0])
        cols = ["station_id", "station", "product_id", "product", "category", "abc", "on_hand", "forecast",
                "target", "need", "shipped", "priority", "score", "stockout_risk", "days_of_cover"]
        return d[cols].sort_values(["station_id", "priority"]).reset_index(drop=True)

    def _manifests(self, lines: pd.DataFrame) -> pd.DataFrame:
        vol = self.engine.volume[lines["k"].to_numpy()]
        g = pd.DataFrame({"s": lines["s"], "units": lines["shipped"], "hu": lines["shipped"] * vol,
                          "lines": (lines["shipped"] > 0).astype(int)}).groupby("s").sum()
        g = g.reindex(range(len(self.net.stations)), fill_value=0)
        g["capacity_hu"] = self.engine.truck_capacity
        g["utilisation"] = g["hu"] / g["capacity_hu"]
        g.insert(0, "station_id", self.net.stations["station_id"].to_numpy())
        g.insert(1, "station", self.net.stations["name"].to_numpy())
        return g.reset_index(drop=True)

    def _alerts(self, plan: Plan, lines: pd.DataFrame, hist: np.ndarray) -> list[dict]:
        esc = self.cfg["agent"]["escalation"]
        sk = self.net.skus
        alerts = []
        # 1. A-item lines with high stockout risk that got nothing
        crit = lines[(lines["abc"] == "A") & (lines["stockout_risk"] > esc["unserved_a_risk"])
                     & (lines["shipped"] == 0)]
        if len(crit):
            top = self._readable(crit).nlargest(5, "stockout_risk")
            alerts.append({"type": "unserved_a_items", "severity": "high", "count": int(len(crit)),
                           "message": f"{len(crit)} A-item lines with stockout risk > {esc['unserved_a_risk']:.0%} "
                                      f"received no stock.",
                           "examples": top[["station_id", "product", "stockout_risk"]].round(3).to_dict("records")})
        # 2. SKUs where the warehouse cannot cover the need
        need_k = np.bincount(lines["k"], weights=lines["need"], minlength=len(sk))
        ship_k = np.bincount(lines["k"], weights=lines["shipped"], minlength=len(sk))
        short = np.divide(need_k - ship_k, need_k, out=np.zeros_like(need_k), where=need_k > 0)
        bad = np.where(short > esc["sku_shortage_share"])[0]
        if len(bad):
            alerts.append({"type": "warehouse_shortage", "severity": "medium", "count": int(len(bad)),
                           "message": f"{len(bad)} SKUs have more than {esc['sku_shortage_share']:.0%} of network "
                                      f"need unsupplied. Buyer action needed.",
                           "examples": [{"product_id": int(sk['product_id'][k]), "product": sk['product_detail'][k],
                                         "unsupplied_share": round(float(short[k]), 3)}
                                        for k in bad[np.argsort(-short[bad])][:5]]})
        # 3. forecast drift: 7-day bias of one-step forecasts by category, with a significance test.
        # A tracking signal z = sum(error) / sqrt(sum(sigma^2)) guards against alerting on noise:
        # intermittent categories can show a -40% weekly "bias" that is pure chance.
        t = hist.shape[-1]
        start = self.net.day_index(self.cfg["calendar"]["sim_start"])
        if t - 7 >= start:
            K = len(sk)
            err, act, var = np.zeros(K), np.zeros(K), np.zeros(K)
            for d in range(t - 7, t):
                f = self.fc.predict(hist[..., :d], self.net.dates[:d], self.net.dates[d])
                err += (f.mean - hist[..., d]).sum(axis=0)
                act += hist[..., d].sum(axis=0)
                var += (f.sigma ** 2).sum(axis=0)
            cat = sk["category"].to_numpy()
            for c in np.unique(cat):
                m = cat == c
                b = err[m].sum() / max(act[m].sum(), 1)
                z = err[m].sum() / np.sqrt(max(var[m].sum(), 1e-9))
                if abs(b) > esc["bias_alert"] and abs(z) > esc.get("bias_z", 2.0):
                    alerts.append({"type": "forecast_drift", "severity": "medium", "category": c,
                                   "message": f"{c}: 7-day forecast bias {b:+.0%} (threshold +/-{esc['bias_alert']:.0%}), "
                                              f"tracking signal z = {z:+.1f}.",
                                   "bias": round(float(b), 3), "z": round(float(z), 2)})
        return alerts

    def _summary(self, plan: Plan, lines: pd.DataFrame, alerts, delivery) -> dict:
        vol = self.engine.volume[lines["k"].to_numpy()]
        return {
            "delivery_date": str(delivery.date()),
            "policy": self.policy,
            "candidate_lines": int(len(lines)),
            "lines_shipped": int((lines["shipped"] > 0).sum()),
            "units_needed": int(lines["need"].sum()),
            "units_shipped": int(lines["shipped"].sum()),
            "units_held_for_approval": int(lines["held_units"].sum()),
            "need_coverage": float(lines["shipped"].sum() / max(lines["need"].sum(), 1)),
            "a_line_coverage": float(lines.loc[lines.abc == "A", "shipped"].sum()
                                     / max(lines.loc[lines.abc == "A", "need"].sum(), 1)),
            "warehouse_supply_units": int(plan.supply.sum()),
            "truck_utilisation_mean": float((np.bincount(lines["s"], weights=lines["shipped"] * vol,
                                                          minlength=len(plan.truck_capacity))
                                             / plan.truck_capacity).mean()),
            "stations": int(len(self.net.stations)),
            "alerts": [a["message"] for a in alerts],
            "weights": dict(zip(self.engine.criteria, np.round(plan.weights, 3).tolist(), strict=True))
            if plan.weights is not None else None,
        }

    def briefing(self, res: CycleResult | None = None) -> str:
        """Deterministic dispatcher briefing (used when no LLM is configured)."""
        res = res or self.last
        s = res.summary
        m = res.manifests
        lines = [
            f"# Dispo briefing for delivery {s['delivery_date']}", "",
            f"* **{s['lines_shipped']:,} lines / {s['units_shipped']:,} units** to {s['stations']} stations "
            f"(policy: {s['policy']}).",
            f"* Need coverage **{s['need_coverage']:.1%}** overall, **{s['a_line_coverage']:.1%}** for A items. "
            f"Warehouse supply: {s['warehouse_supply_units']:,} units.",
            f"* Mean truck utilisation **{s['truck_utilisation_mean']:.0%}**; "
            f"{int((m['utilisation'] > 0.98).sum())} stations at full capacity.",
            f"* Held for approval: {s['units_held_for_approval']:,} units "
            f"({len(res.held_for_approval)} lines above {self.cfg['agent']['escalation']['max_line_multiple']}x forecast).",
            "", "## Alerts", "",
        ]
        lines += [f"* [{a['severity'].upper()}] {a['message']}" for a in res.alerts] or ["* None."]
        if s["weights"]:
            lines += ["", "## TOPSIS weights", "", ", ".join(f"{k} {v:.2f}" for k, v in s["weights"].items())]
        return "\n".join(lines)

    def _write(self, res: CycleResult) -> dict:
        out = resolve(self.cfg["paths"]["outputs"]) / res.summary["delivery_date"]
        out.mkdir(parents=True, exist_ok=True)
        files = {
            "dispatch": out / "dispatch_list.csv",
            "manifests": out / "truck_manifests.csv",
            "held": out / "held_for_approval.csv",
            "alerts": out / "alerts.json",
            "summary": out / "summary.json",
            "briefing": out / "briefing.md",
        }
        res.dispatch.to_csv(files["dispatch"], index=False)
        res.manifests.to_csv(files["manifests"], index=False)
        res.held_for_approval.to_csv(files["held"], index=False)
        files["alerts"].write_text(json.dumps(res.alerts, indent=2, default=str))
        files["summary"].write_text(json.dumps(res.summary, indent=2, default=str))
        files["briefing"].write_text(self.briefing(res))
        return {k: str(v) for k, v in files.items()}

    # ------------------------------------------------------------ tools
    def _line_index(self, station_id: str, product_id: int) -> int:
        lines = self.last.plan.lines
        st = self.net.stations.index[self.net.stations["station_id"] == station_id]
        sk = self.net.skus.index[self.net.skus["product_id"] == int(product_id)]
        if len(st) == 0 or len(sk) == 0:
            raise KeyError("unknown station_id or product_id")
        hit = lines.index[(lines["s"] == st[0]) & (lines["k"] == sk[0])]
        if len(hit) == 0:
            raise KeyError("no replenishment need for this station and product tomorrow")
        return int(hit[0])

    def tool_plan_summary(self) -> dict:
        return self.last.summary

    def tool_alerts(self) -> list[dict]:
        return self.last.alerts

    def tool_station(self, station_id: str) -> dict:
        st = self.net.stations
        row = st[st["station_id"] == station_id]
        if row.empty:
            raise KeyError(f"unknown station {station_id}")
        s = int(row.index[0])
        m = self.last.manifests.iloc[s]
        d = self.last.dispatch[self.last.dispatch["station_id"] == station_id]
        lines = self.last.plan.lines
        mine = lines[lines["s"] == s]
        return {"station_id": station_id, "name": row["name"].iloc[0], "brand": row["brand"].iloc[0],
                "archetype": row["archetype"].iloc[0], "distance_to_centre_km": round(float(row["dist_centre_km"].iloc[0]), 1),
                "lines_needed": int(len(mine)), "units_needed": int(mine["need"].sum()),
                "units_shipped": int(m["units"]), "truck_utilisation": round(float(m["utilisation"]), 3),
                "top_lines": d.head(10)[["product_id", "product", "abc", "on_hand", "forecast", "shipped",
                                         "stockout_risk"]].round(3).to_dict("records")}

    def tool_explain(self, station_id: str, product_id: int) -> dict:
        """Why did this line get (or not get) stock? A TOPSIS breakdown of its first unit."""
        i = self._line_index(station_id, product_id)
        lines = self.last.plan.lines
        eng = self.engine
        inc = eng.build_increments(lines)
        X = np.column_stack([inc[c] for c in eng.criteria])
        w = self.last.plan.weights if self.last.plan.weights is not None else eng.expert_weights
        res = topsis(X, w, eng.benefit)
        idx = np.where(inc["line"] == i)[0]
        first = idx[inc["j"][idx] == 0][0]
        pct = float((res.score < res.score[first]).mean())
        row = lines.loc[i]
        contrib = {}
        for c_i, c in enumerate(eng.criteria):
            gap_ideal = abs(res.weighted[first, c_i] - res.ideal[c_i])
            gap_anti = abs(res.weighted[first, c_i] - res.anti_ideal[c_i])
            contrib[c] = {"value": round(float(X[first, c_i]), 4),
                          "direction": "benefit" if eng.benefit[c_i] else "cost",
                          "weight": round(float(res.weights[c_i]), 3),
                          "closer_to": "ideal" if gap_ideal < gap_anti else "anti-ideal"}
        return {"station_id": station_id, "product_id": int(product_id),
                "product": self.net.skus["product_detail"].iloc[int(row["k"])], "abc": row["abc"],
                "on_hand": float(row["on_hand"]), "forecast_tomorrow": round(float(row["forecast"]), 2),
                "order_up_to": float(row["target"]), "need": int(row["need"]), "shipped": int(row["shipped"]),
                "first_unit_score": round(float(res.score[first]), 4),
                "first_unit_percentile": round(pct, 3),
                "units_considered": int(len(idx)), "criteria": contrib}

    def tool_find_lines(self, category: str | None = None, abc: str | None = None, min_risk: float = 0.0,
                        unserved_only: bool = False, limit: int = 10) -> list[dict]:
        d = self._readable(self.last.plan.lines)
        if category:
            d = d[d["category"].str.lower() == category.lower()]
        if abc:
            d = d[d["abc"] == abc.upper()]
        d = d[d["stockout_risk"] >= min_risk]
        if unserved_only:
            d = d[d["shipped"] < d["need"]]
        cols = ["station_id", "product_id", "product", "abc", "on_hand", "forecast", "need", "shipped",
                "stockout_risk"]
        return d.nlargest(int(limit), "stockout_risk")[cols].round(3).to_dict("records")

    def tool_what_if(self, supply_ratio: float | None = None, weights: dict | None = None) -> dict:
        """Re-plan tomorrow with a different supply ratio and/or TOPSIS weights; compare to the base plan."""
        eng = self.engine
        saved = eng.expert_weights.copy()
        try:
            if weights:
                w = eng.expert_weights.copy()
                for k, v in weights.items():
                    if k not in eng.criteria:
                        raise KeyError(f"unknown criterion {k}; valid: {eng.criteria}")
                    w[eng.criteria.index(k)] = float(v)
                eng.expert_weights = w / w.sum()
            ratio = self.supply_ratio if supply_ratio is None else float(supply_ratio)
            alt = eng.plan(self.on_hand, self.forecast, self.policy, ratio)
        finally:
            eng.expert_weights = saved
        base = self.last.plan.lines
        a = alt.lines

        def risk_left(lines):
            # expected stockout probability after delivery, averaged over A lines
            from dispo_agent.inventory import prob_exceed
            m = lines["abc"] == "A"
            return float(prob_exceed(lines.loc[m, "forecast"], lines.loc[m, "sigma"],
                                     lines.loc[m, "on_hand"] + lines.loc[m, "shipped"]).mean())
        moved = int(np.abs(a["shipped"].to_numpy() - base["shipped"].to_numpy()).sum() / 2)
        used = alt.weights if alt.weights is not None else saved
        return {"supply_ratio": ratio, "weights": dict(zip(eng.criteria, np.round(used, 3).tolist(), strict=True)),
                "units_shipped_base": int(base["shipped"].sum()), "units_shipped_alt": int(a["shipped"].sum()),
                "a_item_mean_stockout_risk_base": round(risk_left(base), 4),
                "a_item_mean_stockout_risk_alt": round(risk_left(a), 4),
                "units_reallocated": moved}

    def tools(self) -> dict:
        return {
            "get_plan_summary": self.tool_plan_summary,
            "get_alerts": self.tool_alerts,
            "get_station": self.tool_station,
            "explain_line": self.tool_explain,
            "find_lines": self.tool_find_lines,
            "what_if": self.tool_what_if,
        }


# ======================================================================== LLM layer
TOOL_SPECS = [
    {"name": "get_plan_summary", "description": "Totals of tomorrow's dispatch plan: lines, units, coverage, "
     "truck utilisation, TOPSIS weights and alert headlines.", "input_schema": {"type": "object", "properties": {}}},
    {"name": "get_alerts", "description": "All alerts raised by the planning cycle, with examples.",
     "input_schema": {"type": "object", "properties": {}}},
    {"name": "get_station", "description": "Plan details for one station: need, shipped units, truck "
     "utilisation, top lines.", "input_schema": {"type": "object", "properties": {
         "station_id": {"type": "string", "description": "e.g. ST017"}}, "required": ["station_id"]}},
    {"name": "explain_line", "description": "Explain why a station x product line received its quantity: "
     "stock, forecast, order-up-to level, and the TOPSIS criteria of its first unit.", "input_schema": {
         "type": "object", "properties": {"station_id": {"type": "string"}, "product_id": {"type": "integer"}},
         "required": ["station_id", "product_id"]}},
    {"name": "find_lines", "description": "Search candidate lines, sorted by stockout risk.", "input_schema": {
        "type": "object", "properties": {
            "category": {"type": "string"}, "abc": {"type": "string", "enum": ["A", "B", "C"]},
            "min_risk": {"type": "number"}, "unserved_only": {"type": "boolean"},
            "limit": {"type": "integer", "maximum": 50}}}},
    {"name": "what_if", "description": "Re-plan tomorrow with another warehouse supply ratio and/or TOPSIS "
     "weights and compare with the current plan. Does not change the real plan.", "input_schema": {
         "type": "object", "properties": {
             "supply_ratio": {"type": "number", "description": "share of expected demand the warehouse can supply"},
             "weights": {"type": "object", "description": "criterion -> new raw weight. Criteria: stockout_risk, "
                         "days_of_cover, margin_at_risk, spoilage_risk, abc_importance"}}}},
]

SYSTEM_PROMPT = """You are the dispo (replenishment) assistant for a network of fuel-station shops in Berlin.
A deterministic planning engine has already produced tomorrow's dispatch plan. Quantities come from a
negative-binomial demand forecast, ABC service levels, and TOPSIS ranking of unit increments under warehouse
and truck constraints. You must never invent numbers. Use the tools to read the plan, explain decisions and run
what-if analyses, then answer the dispatcher concisely in the language they write in. When you cite a number,
it must come from a tool result. If a request would change the real plan, explain that plans are changed by
re-running the cycle with new settings, which a human approves."""


class LLMAgent:
    """Claude tool-use loop over the DispoAgent tools. The client is injectable for testing."""

    def __init__(self, agent: DispoAgent, client=None, model: str | None = None):
        self.agent = agent
        llm = agent.cfg["agent"]["llm"]
        self.model = model or os.environ.get("DISPO_MODEL", llm["model"])
        self.max_tokens = llm["max_tokens"]
        self.max_rounds = llm["max_tool_rounds"]
        if client is None:
            import anthropic  # optional dependency
            client = anthropic.Anthropic()
        self.client = client
        self.history: list[dict] = []

    def _call_tool(self, name: str, args: dict) -> str:
        fn = self.agent.tools().get(name)
        if fn is None:
            return json.dumps({"error": f"unknown tool {name}"})
        try:
            return json.dumps(fn(**(args or {})), default=_json_default)
        except Exception as exc:                       # errors go back to the model, not the user
            return json.dumps({"error": str(exc)})

    def ask(self, question: str) -> str:
        self.history.append({"role": "user", "content": question})
        for _ in range(self.max_rounds):
            resp = self.client.messages.create(model=self.model, max_tokens=self.max_tokens, system=SYSTEM_PROMPT,
                                               tools=TOOL_SPECS, messages=self.history)
            content = [_block_to_dict(b) for b in resp.content]
            self.history.append({"role": "assistant", "content": content})
            if resp.stop_reason != "tool_use":
                return "".join(b.get("text", "") for b in content if b["type"] == "text").strip()
            results = [{"type": "tool_result", "tool_use_id": b["id"], "content": self._call_tool(b["name"], b["input"])}
                       for b in content if b["type"] == "tool_use"]
            self.history.append({"role": "user", "content": results})
        return "Stopped: too many tool calls without a final answer."


def _block_to_dict(b) -> dict:
    if isinstance(b, dict):
        return b
    if b.type == "text":
        return {"type": "text", "text": b.text}
    if b.type == "tool_use":
        return {"type": "tool_use", "id": b.id, "name": b.name, "input": b.input}
    return {"type": b.type}


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


class OfflineResponder:
    """Rule-based fallback when no API key is configured: routes a few intents to the same tools."""

    def __init__(self, agent: DispoAgent):
        self.agent = agent

    def ask(self, q: str) -> str:
        t = self.agent.tools()
        ql = q.lower()
        st = re.search(r"st\d{3}", ql)
        pid = re.search(r"\b(?:product|sku|termék)\s*(\d+)\b", ql)
        ratio = re.search(r"(\d{2,3})\s*%", ql)
        try:
            if st and pid:
                return _fmt(t["explain_line"](st.group(0).upper(), int(pid.group(1))))
            if st:
                return _fmt(t["get_station"](st.group(0).upper()))
            if "what if" in ql or "mi lenne" in ql or "what-if" in ql:
                return _fmt(t["what_if"](supply_ratio=int(ratio.group(1)) / 100 if ratio else None))
            if "alert" in ql or "riaszt" in ql or "figyelm" in ql:
                return _fmt(t["get_alerts"]())
            if "risk" in ql or "kockázat" in ql:
                return _fmt(t["find_lines"](abc="A", unserved_only=True))
            return self.agent.briefing()
        except KeyError as exc:
            return f"Not found: {exc}"


def _fmt(obj) -> str:
    return json.dumps(obj, indent=2, ensure_ascii=False, default=_json_default)


def make_chat(agent: DispoAgent, offline: bool = False):
    if not offline and os.environ.get("ANTHROPIC_API_KEY"):
        try:
            return LLMAgent(agent)
        except ImportError:
            log.warning("anthropic package not installed, using offline responder")
    return OfflineResponder(agent)


def write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=2, default=_json_default))
