"""The dispo engine: from inventory state to an allocated shipment plan.

One planning run (every evening):

1. Forecast tomorrow's demand (mean and spread) for every station x SKU.
2. Order-up-to level S from the NB quantile at the ABC service level.
   Net need = max(0, S - on hand).
3. Supply check. In the shortage scenario, the central warehouse can only
   supply a share of tomorrow's *expected network demand* per SKU (for example
   95%), so some stockouts are unavoidable and the question is *where* they
   happen. Each station's truck slot also has a capacity in handling units.
   Defining supply relative to expected demand, rather than to net need,
   matters: otherwise a depleted network would automatically "earn" more supply.
4. Prioritise and allocate under both constraints.

Unit-increment allocation (the main design decision)
----------------------------------------------------
The first version ranked whole *lines* with TOPSIS: a top line received its
full need before the next line got anything. In simulation this lost to a
plain pro-rata split. The reason is diminishing marginal value. The first unit
sent to a station that has none protects against a likely stockout; the fifth
unit only protects against an unlikely demand peak. Line-level ranking spends
scarce stock on low-value units.

The agent therefore ranks *unit increments*: candidate "unit j for line i",
j = 1..need_i. Each increment has marginal criteria:

* marginal stockout probability P(D > on_hand + j - 1) (benefit);
* marginal margin = that probability x unit margin (benefit);
* days of cover after the unit (cost);
* marginal spoilage = P(this unit is still unsold at expiry) x unit cost (cost);
* ABC importance (benefit).

Increments are then filled greedily in score order, within warehouse supply
per SKU and truck capacity per station. When the objective is a sum of
concave per-line values, this greedy marginal allocation is optimal for a
single resource (Gross, 1956). TOPSIS generalises "value" to several criteria.

Policies
--------
* topsis: TOPSIS on unit increments, expert weights (the agent's default).
* topsis_entropy: TOPSIS on unit increments, entropy weights.
* marginal_value: single economic criterion per increment, the expected net
  value P(sell tomorrow) x margin - P(expire) x cost. This is the pure-profit benchmark.
* topsis_line: TOPSIS on whole lines, two passes (cycle stock, then safety
  stock). Kept to document the design lesson.
* pro_rata: every line gets the same share of its need ("fair share"), with
  largest-remainder rounding.
* fifo: lines in fixed station order, the naive baseline.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from dispo_agent.forecast import ForecastResult
from dispo_agent.inventory import decision_criteria, nb_survival_matrix, order_up_to
from dispo_agent.topsis import entropy_weights, topsis

POLICIES = ["topsis", "topsis_entropy", "marginal_value", "topsis_line", "pro_rata", "fifo"]
INCREMENT_POLICIES = {"topsis", "topsis_entropy", "marginal_value"}


@dataclass
class Plan:
    lines: pd.DataFrame        # one row per candidate line with criteria, score and shipped qty
    shipment: np.ndarray       # (S, K) units to deliver tomorrow morning
    weights: np.ndarray | None
    supply: np.ndarray         # (K,) warehouse supply available
    truck_capacity: np.ndarray  # (S,)


class DispoEngine:
    def __init__(self, cfg: dict, skus: pd.DataFrame, abc: np.ndarray, truck_capacity: np.ndarray):
        self.cfg = cfg
        self.skus = skus
        self.abc = abc                                       # (S, K) 'A'/'B'/'C'
        sl = cfg["inventory"]["service_level"]
        self.service = np.vectorize(sl.get)(abc).astype(float)
        # Perishables. A unit short costs its margin (Cu); a unit written off costs
        # its purchase price (Co).
        # * The single-period newsvendor optimum is the critical ratio
        #   Cu / (Cu + Co) = margin / price, which is 55% for bakery. But a leftover
        #   unit gets a second selling day, so its expected overage cost is below
        #   Co and the true optimum is higher.
        # * A 98% "A" class target, on the other hand, writes off a large share
        #   of the bakery stock.
        # The configured level is the net-margin optimum from `dispo tune`.
        inv = cfg["inventory"]
        self.perishable = skus["shelf_life"].to_numpy() <= inv["perishable_max_shelf_life"]
        self.critical_ratio = (skus["unit_margin"] / skus["unit_price"]).to_numpy()
        self.set_perishable_service(inv.get("perishable_service_level", "newsvendor"))
        self.truck_capacity = truck_capacity                 # (S,) handling units
        tc = cfg["topsis"]["criteria"]
        self.criteria = list(tc)
        self.expert_weights = np.array([tc[c][0] for c in self.criteria], float)
        self.benefit = np.array([tc[c][1] == "benefit" for c in self.criteria])
        self.unit_margin = skus["unit_margin"].to_numpy()
        self.unit_cost = skus["unit_cost"].to_numpy()
        self.shelf_life = skus["shelf_life"].to_numpy()
        self.volume = skus["volume"].to_numpy()

    def set_perishable_service(self, level) -> None:
        sl = self.cfg["inventory"]["service_level"]
        base = np.vectorize(sl.get)(self.abc).astype(float)
        if level == "newsvendor":
            per = np.broadcast_to(self.critical_ratio, base.shape)
        else:
            per = np.full(base.shape, float(level))
        self.service = np.where(self.perishable[None, :], np.minimum(base, per), base)

    # ------------------------------------------------------------------ needs
    def needs(self, on_hand: np.ndarray, fc: ForecastResult):
        target = order_up_to(fc.mean, fc.sigma, self.service)
        need = np.maximum(target - on_hand, 0).astype(int)
        cycle = np.maximum(np.ceil(fc.mean) - on_hand, 0).astype(int)
        return target, need, np.minimum(cycle, need)

    def build_lines(self, on_hand, fc: ForecastResult) -> pd.DataFrame:
        target, need, cycle = self.needs(on_hand, fc)
        s_idx, k_idx = np.nonzero(need > 0)
        crit = decision_criteria(
            on_hand=on_hand[s_idx, k_idx], need=need[s_idx, k_idx], mean=fc.mean[s_idx, k_idx],
            sigma=fc.sigma[s_idx, k_idx], unit_margin=self.unit_margin[k_idx],
            unit_cost=self.unit_cost[k_idx], shelf_life=self.shelf_life[k_idx], abc=self.abc[s_idx, k_idx])
        lines = pd.DataFrame({
            "s": s_idx, "k": k_idx, "on_hand": on_hand[s_idx, k_idx], "forecast": fc.mean[s_idx, k_idx],
            "sigma": fc.sigma[s_idx, k_idx], "target": target[s_idx, k_idx], "need": need[s_idx, k_idx],
            "cycle_need": cycle[s_idx, k_idx], "abc": self.abc[s_idx, k_idx], **crit,
        })
        return lines

    # ------------------------------------------------------------------ ranking
    def rank(self, lines: pd.DataFrame, policy: str) -> tuple[np.ndarray, np.ndarray | None]:
        """Return (priority order of row positions, weights used or None)."""
        n = len(lines)
        if n == 0:
            return np.array([], int), None
        if policy in ("topsis", "topsis_entropy", "topsis_line"):
            X = lines[self.criteria].to_numpy(float)
            w = self.expert_weights if policy != "topsis_entropy" else entropy_weights(X)
            res = topsis(X, w, self.benefit)
            lines["score"] = res.score
            lines["rank"] = res.rank
            return np.argsort(-res.score, kind="stable"), res.weights
        if policy == "max_risk":
            lines["score"] = lines["stockout_risk"]
            return np.argsort(-lines["stockout_risk"].to_numpy(), kind="stable"), None
        if policy == "fifo":
            lines["score"] = np.nan
            return np.lexsort((lines["k"].to_numpy(), lines["s"].to_numpy())), None
        if policy == "pro_rata":
            lines["score"] = np.nan
            return np.arange(n), None
        raise ValueError(policy)

    # ------------------------------------------------------------------ allocation
    def allocate(self, lines: pd.DataFrame, order: np.ndarray, supply: np.ndarray,
                 policy: str) -> np.ndarray:
        """Shipped quantity per line under warehouse supply and truck capacity."""
        n = len(lines)
        shipped = np.zeros(n, int)
        if n == 0:
            return shipped
        s = lines["s"].to_numpy()
        k = lines["k"].to_numpy()
        need = lines["need"].to_numpy()
        vol = self.volume[k]
        min_units = self.cfg["constraints"]["min_line_units"]
        if policy == "pro_rata":
            return self._pro_rata(s, k, need, vol, supply)
        sup = supply.astype(float).copy()
        cap = self.truck_capacity.astype(float).copy()
        passes = [lines["cycle_need"].to_numpy(), need - lines["cycle_need"].to_numpy()]
        order_l = order.tolist()
        s_l, k_l, v_l = s.tolist(), k.tolist(), vol.tolist()
        for want in passes:
            want_l = want.tolist()
            for i in order_l:
                w = want_l[i]
                if w <= 0:
                    continue
                si, ki, vi = s_l[i], k_l[i], v_l[i]
                room = cap[si] / vi
                q = min(w, int(sup[ki]), w if room == math.inf else int(math.floor(room + 1e-9)))
                if q < min_units:
                    continue
                shipped[i] += q
                sup[ki] -= q
                cap[si] -= q * vi
        return shipped

    @staticmethod
    def _apportion(group: np.ndarray, quota: np.ndarray, total: np.ndarray) -> np.ndarray:
        """Largest-remainder (Hamilton) rounding of real quotas to integers within each group.

        Plain flooring of many small quotas (e.g. 0.9 x 1 unit -> 0) would leave much
        of the supply undistributed and make pro-rata look worse than it is.
        """
        base = np.floor(quota).astype(int)
        left = np.floor(total + 1e-9 - np.bincount(group, weights=base, minlength=len(total))).astype(int)
        frac = quota - base
        order = np.lexsort((-frac, group))          # by group, then largest remainder first
        g_sorted = group[order]
        first = np.searchsorted(g_sorted, g_sorted)
        pos_in_group = np.arange(len(order)) - first
        bump = pos_in_group < left[g_sorted]
        out = base.copy()
        out[order[bump & (frac[order] > 0)]] += 1
        return out

    def _pro_rata(self, s, k, need, vol, supply) -> np.ndarray:
        """Fair share: every line gets the same fraction of its need, per SKU and per truck."""
        need_k = np.bincount(k, weights=need, minlength=len(supply))
        ratio = np.minimum(1.0, np.divide(supply, need_k, out=np.ones_like(supply, dtype=float),
                                          where=need_k > 0))
        quota = need * ratio[k]
        q = self._apportion(k, quota, np.bincount(k, weights=quota, minlength=len(supply)))
        q = np.minimum(q, need)
        cap = self.truck_capacity
        load = np.bincount(s, weights=q * vol, minlength=len(cap))
        over = load > cap
        if over.any():
            scale = np.where(over, np.divide(cap, load, out=np.ones_like(load), where=load > 0), 1.0)
            quota2 = q * scale[s]
            q2 = np.floor(quota2).astype(int)
            # Greedy remainder fill within each over-capacity station, largest fraction first.
            room = cap - np.bincount(s, weights=q2 * vol, minlength=len(cap))
            frac = quota2 - q2
            for i in np.lexsort((-frac, s)):
                if over[s[i]] and frac[i] > 0 and room[s[i]] >= vol[i] and q2[i] < q[i]:
                    q2[i] += 1
                    room[s[i]] -= vol[i]
            q = np.where(over[s], q2, q)
        q[q < self.cfg["constraints"]["min_line_units"]] = 0
        return q

    # ------------------------------------------------------------------ increments
    def build_increments(self, lines: pd.DataFrame) -> dict:
        """Expand lines into unit increments with marginal criteria (arrays, one per increment)."""
        need = lines["need"].to_numpy()
        if need.sum() == 0:
            return {"line": np.zeros(0, int)}
        mean, sigma = lines["forecast"].to_numpy(), lines["sigma"].to_numpy()
        on_hand = np.floor(lines["on_hand"].to_numpy()).astype(int)
        k = lines["k"].to_numpy()
        line = np.repeat(np.arange(len(lines)), need)
        j = np.concatenate([np.arange(n) for n in need])            # 0-based unit index
        stock_before = on_hand[line] + j
        J = int(stock_before.max()) + 2
        sf = nb_survival_matrix(mean, sigma, J)                      # P(D > x) per line
        p_short = sf[line, stock_before]                             # P(D > stock_before)
        # P(unit unsold before expiry) = P(D over shelf life <= stock_before)
        sl = np.minimum(self.shelf_life[k], 30)
        perishable = self.shelf_life[k] <= 30
        sf_sl = nb_survival_matrix(mean * sl, sigma * np.sqrt(sl), J)
        p_expire = np.where(perishable[line], 1.0 - sf_sl[line, stock_before], 0.0)
        um, uc = self.unit_margin[k][line], self.unit_cost[k][line]
        imp = np.select([lines["abc"].to_numpy() == "A", lines["abc"].to_numpy() == "B"], [3.0, 2.0], 1.0)
        return {
            "line": line, "j": j,
            "stockout_risk": p_short,
            "days_of_cover": np.minimum((stock_before + 1) / np.maximum(mean[line], 1e-9), 30.0),
            "margin_at_risk": p_short * um,
            "spoilage_risk": p_expire * uc,
            "abc_importance": imp[line],
            "net_value": p_short * um - p_expire * uc,
        }

    def allocate_increments(self, lines: pd.DataFrame, inc: dict, score: np.ndarray,
                            supply: np.ndarray, min_value: float | None = None) -> np.ndarray:
        """Greedy fill of increments in score order under supply and truck capacity."""
        shipped = np.zeros(len(lines), int)
        if len(inc["line"]) == 0:
            return shipped
        order = np.argsort(-score, kind="stable")
        s_l = lines["s"].to_numpy().tolist()
        k_l = lines["k"].to_numpy().tolist()
        vol = self.volume[lines["k"].to_numpy()].tolist()
        sup = supply.astype(float).copy()
        cap = self.truck_capacity.astype(float).copy()
        line_l, j_l = inc["line"].tolist(), inc["j"].tolist()
        val = inc["net_value"].tolist() if min_value is not None else None
        for idx in order.tolist():
            i = line_l[idx]
            if j_l[idx] != shipped[i]:          # units of one line are taken in sequence
                continue
            if val is not None and val[idx] <= min_value:
                continue                        # an increment that destroys value is not shipped
            ki, si = k_l[i], s_l[i]
            if sup[ki] < 1 or cap[si] < vol[i] - 1e-9:
                continue
            shipped[i] += 1
            sup[ki] -= 1
            cap[si] -= vol[i]
        return shipped

    # ------------------------------------------------------------------ full run
    def plan(self, on_hand: np.ndarray, fc: ForecastResult, policy: str,
             supply_ratio: float | None = None) -> Plan:
        lines = self.build_lines(on_hand, fc)
        ratio = self.cfg["constraints"]["supply_ratio"] if supply_ratio is None else supply_ratio
        need_k = np.bincount(lines["k"], weights=lines["need"], minlength=len(self.skus))
        if np.isinf(ratio):
            supply = need_k.copy()                       # unconstrained warehouse
        else:
            supply = np.minimum(np.floor(fc.mean.sum(axis=0) * ratio), need_k)
        if policy in INCREMENT_POLICIES:
            inc = self.build_increments(lines)
            w = None
            if len(inc["line"]) == 0:
                score = np.zeros(0)
            elif policy == "marginal_value":
                score = inc["net_value"]
            else:
                X = np.column_stack([inc[c] for c in self.criteria])
                w = self.expert_weights if policy == "topsis" else entropy_weights(X)
                score = topsis(X, w, self.benefit).score
            lines["shipped"] = self.allocate_increments(
                lines, inc, score, supply, min_value=0.0 if policy == "marginal_value" else None)
            # Line score for reporting = score of the line's first increment.
            first = np.full(len(lines), np.nan)
            if len(score):
                m = inc["j"] == 0
                first[inc["line"][m]] = score[m]
            lines["score"] = first
            order = np.argsort(-np.nan_to_num(first, nan=-1), kind="stable")
            w = w if w is None else np.asarray(w) / np.sum(w)
        else:
            order, w = self.rank(lines, policy)
            lines["shipped"] = self.allocate(lines, order, supply, policy)
        lines["priority"] = np.empty(len(lines), int)
        lines.loc[lines.index[order], "priority"] = np.arange(1, len(lines) + 1)
        shipment = np.zeros(on_hand.shape, int)
        shipment[lines["s"].to_numpy(), lines["k"].to_numpy()] = lines["shipped"].to_numpy()
        return Plan(lines=lines, shipment=shipment, weights=w, supply=supply,
                    truck_capacity=self.truck_capacity)
