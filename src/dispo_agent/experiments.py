"""Reproducible experiments behind the README: forecast backtest, perishable tuning,
policy comparison across supply scenarios, and TOPSIS weight sensitivity."""

from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd

from dispo_agent import plots
from dispo_agent.config import resolve
from dispo_agent.engine import POLICIES, DispoEngine
from dispo_agent.network import Network
from dispo_agent.simulate import setup, simulate
from dispo_agent.topsis import sensitivity

log = logging.getLogger(__name__)

SCENARIOS = [  # (name, supply ratio, truck capacity factor)
    ("Unconstrained", np.inf, np.inf),
    ("Supply 95%, trucks 130%", 0.95, 1.30),
    ("Supply 95%, trucks 105%", 0.95, 1.05),
    ("Supply 85%, trucks 130%", 0.85, 1.30),
    ("Supply 85%, trucks 105%", 0.85, 1.05),
]


def md_table(df: pd.DataFrame, fmt: dict | None = None) -> str:
    fmt = fmt or {}
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for row in df.itertuples(index=False):
        cells = []
        for c, v in zip(cols, row, strict=True):
            if c in fmt:
                cells.append(fmt[c].format(v))
            elif isinstance(v, float):
                cells.append(f"{v:,.3f}")
            else:
                cells.append(str(v))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def forecast_report(cfg, net: Network, fc, t_hist: int) -> dict:
    bt = fc.backtest_table.copy()
    chosen = {c: m for c, (m, _) in fc.choice.items()}
    # Out-of-sample June: rolling one-step forecasts vs. actual and vs. the oracle mean.
    start = net.day_index(cfg["calendar"]["sim_start"])
    end = net.day_index(cfg["calendar"]["sim_end"])
    hist = net.demand.astype(float)
    err, oerr, act = [], [], []
    for t in range(start, end + 1):
        f = fc.predict(hist[..., :t], net.dates[:t], net.dates[t]).mean
        y = net.demand[..., t]
        err.append(f - y)
        oerr.append(net.expected[..., t] - y)
        act.append(y)
    e, o, y = np.stack(err, -1), np.stack(oerr, -1), np.stack(act, -1)
    cat = net.skus["category"].to_numpy()
    rows = []
    for c in sorted(np.unique(cat)):
        m = cat == c
        rows.append({"category": c, "method": chosen[c],
                     "wape": np.abs(e[:, m]).sum() / y[:, m].sum(),
                     "oracle_wape": np.abs(o[:, m]).sum() / y[:, m].sum(),
                     "bias": e[:, m].sum() / y[:, m].sum()})
    june = pd.DataFrame(rows)
    totals = {
        "line_wape": float(np.abs(e).sum() / y.sum()),
        "line_oracle_wape": float(np.abs(o).sum() / y.sum()),
        "station_total_wape": float(np.abs(e.sum(axis=1)).sum() / y.sum()),
        "network_sku_wape": float(np.abs(e.sum(axis=0)).sum() / y.sum()),
        "bias": float(e.sum() / y.sum()),
    }
    return {"backtest": bt, "june": june, "totals": totals}


def tune_perishables(cfg, net, engine, fc, t_hist, grid=(0.55, 0.65, 0.75, 0.85, 0.90, 0.95, 0.98)) -> pd.DataFrame:
    rows = []
    free = DispoEngine(cfg, net.skus, engine.abc, np.full(len(net.stations), np.inf))
    nv = float(np.nanmean(np.where(free.perishable, free.critical_ratio, np.nan)))
    for level in grid:
        free.set_perishable_service(level)
        r = simulate(cfg, net, "topsis", free, fc, t_hist, supply_ratio=np.inf)
        rows.append({"service_level": level, **{k: r.kpis[k] for k in
                     ("net_margin", "gross_margin", "waste_cost", "fill_rate")}})
        log.info("tune %.2f -> net margin %.0f", level, r.kpis["net_margin"])
    df = pd.DataFrame(rows)
    df.attrs["newsvendor_ratio"] = nv
    return df


def policy_grid(cfg, net, engine, fc, t_hist, days=None) -> pd.DataFrame:
    base_truck = engine.truck_capacity / cfg["constraints"]["truck_capacity_factor"]
    rows, daily = [], {}
    for name, ratio, tf in SCENARIOS:
        truck = np.full(len(base_truck), np.inf) if np.isinf(tf) else base_truck * tf
        eng = DispoEngine(cfg, net.skus, engine.abc, truck)
        pols = ["topsis"] if np.isinf(ratio) else POLICIES
        for pol in pols:
            r = simulate(cfg, net, pol, eng, fc, t_hist, supply_ratio=ratio, days=days)
            rows.append({"scenario": name, **r.kpis})
            daily[(name, pol)] = r.daily
            log.info("%s | %-15s net %.0f fill %.4f", name, pol, r.kpis["net_margin"], r.kpis["fill_rate"])
    df = pd.DataFrame(rows)
    df.attrs["daily"] = daily
    return df


def weight_sensitivity(cfg, net, engine, fc, t_hist) -> dict:
    """TOPSIS increment ranking on the first shortage planning day under perturbed weights."""
    start = net.day_index(cfg["calendar"]["sim_start"])
    obs = net.demand[..., :start].astype(float)
    f = fc.predict(obs, net.dates[:start], net.dates[start])
    # Plan from half the target stock, so there is a real need to prioritise.
    target, _, _ = engine.needs(np.zeros(f.mean.shape), f)
    lines = engine.build_lines(np.floor(target * 0.5), f)
    inc = engine.build_increments(lines)
    X = np.column_stack([inc[c] for c in engine.criteria])
    supply_units = int(np.floor(f.mean.sum() * cfg["constraints"]["supply_ratio"]))
    top_n = min(len(X), max(1, supply_units // 3))
    res = sensitivity(X, engine.expert_weights, engine.benefit, draws=cfg["topsis"]["sensitivity_draws"],
                      perturbation=cfg["topsis"]["sensitivity_perturbation"], top_n=top_n, seed=1)
    corr = pd.DataFrame(X, columns=engine.criteria).corr(method="spearman")
    res["criteria_corr"] = corr
    res["n_increments"] = len(X)
    return res


def run_all(cfg, net: Network, days=None) -> dict:
    out_dir = resolve(cfg["paths"]["reports"])
    fig_dir = resolve(cfg["paths"]["figures"])
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    engine, fc, abc, xyz, t_hist = setup(cfg, net)

    fr = forecast_report(cfg, net, fc, t_hist)
    tune = tune_perishables(cfg, net, engine, fc, t_hist)
    grid = policy_grid(cfg, net, engine, fc, t_hist, days=days)
    sens = weight_sensitivity(cfg, net, engine, fc, t_hist)

    plots.network_map(net, fig_dir / "network_map.png")
    plots.forecast_june(fr["june"], fig_dir / "forecast_accuracy.png")
    plots.tuning_curve(tune, fig_dir / "perishable_tuning.png")
    plots.policy_comparison(grid, fig_dir / "policy_comparison.png")
    plots.sensitivity_plot(sens, fig_dir / "topsis_sensitivity.png")
    plots.daily_fill(grid.attrs["daily"], "Supply 85%, trucks 105%", fig_dir / "daily_fill.png")

    # ---- markdown report
    g = grid.copy()
    g["net_margin_k"] = g["net_margin"] / 1000
    g["waste_k"] = g["waste_cost"] / 1000
    view = g[["scenario", "policy", "fill_rate", "a_fill_rate", "station_fill_p10", "net_margin_k",
              "waste_k", "truck_util"]]
    pct = "{:.1%}"
    fmt = {"fill_rate": pct, "a_fill_rate": pct, "station_fill_p10": pct, "truck_util": pct,
           "net_margin_k": "{:,.1f}", "waste_k": "{:,.1f}"}
    uplift = []
    for sc in g["scenario"].unique():
        sub = g[g["scenario"] == sc].set_index("policy")
        if "pro_rata" in sub.index:
            for pol in sub.index:
                uplift.append({"scenario": sc, "policy": pol,
                               "net_margin_vs_pro_rata": sub.loc[pol, "net_margin"] - sub.loc["pro_rata", "net_margin"],
                               "fill_vs_pro_rata_pp": 100 * (sub.loc[pol, "fill_rate"] - sub.loc["pro_rata", "fill_rate"])})
    up = pd.DataFrame(uplift)
    up_piv = up.pivot(index="policy", columns="scenario", values="net_margin_vs_pro_rata").reindex(POLICIES)
    up_piv = up_piv.reset_index()

    bt = fr["backtest"]
    bt_best = bt.loc[bt.groupby("category")["rmse_scaled"].idxmin()]
    bt_cmp = bt[bt["method"].isin(["moving_average", "trend_ma", "top_down", "seasonal_naive"])].pivot_table(
        index="category", columns="method", values="bias").reset_index()
    text = [
        "# Experiment results", "",
        f"Network: {net.shape[0]} stations x {net.shape[1]} SKUs. "
        f"Simulation: {cfg['calendar']['sim_start']} to {cfg['calendar']['sim_end']}.", "",
        "## 1. Forecast model selection (backtest, last 4 weeks of May)", "",
        "Method chosen per category by scaled RMSE:", "",
        md_table(bt_best[["category", "method", "wape", "bias", "rmse_scaled"]],
                 {"wape": pct, "bias": "{:+.1%}", "rmse_scaled": "{:.3f}"}), "",
        "Bias by method. WAPE-based selection would have picked the downward-biased moving average:", "",
        md_table(bt_cmp, {c: "{:+.1%}" for c in bt_cmp.columns if c != "category"}), "",
        "## 2. Out-of-sample accuracy, June (rolling one-step forecasts)", "",
        md_table(fr["june"], {"wape": pct, "oracle_wape": pct, "bias": "{:+.1%}"}), "",
        "Totals: " + ", ".join(f"{k} = {v:.1%}" for k, v in fr["totals"].items()) + ". "
        "The oracle uses the simulator's true mean, so its WAPE is the irreducible noise floor.", "",
        "## 3. Perishable service level (unconstrained network)", "",
        f"Single-period newsvendor critical ratio for bakery: {tune.attrs['newsvendor_ratio']:.0%}.", "",
        md_table(tune.assign(net_margin_k=tune.net_margin / 1000, waste_k=tune.waste_cost / 1000)[
            ["service_level", "net_margin_k", "waste_k", "fill_rate"]],
            {"service_level": "{:.0%}", "net_margin_k": "{:,.1f}", "waste_k": "{:,.1f}", "fill_rate": pct}), "",
        "## 4. Policy comparison (30 days)", "",
        md_table(view, fmt), "",
        "### Net margin difference vs. pro-rata ($)", "",
        md_table(up_piv, {c: "{:+,.0f}" for c in up_piv.columns if c != "policy"}), "",
        "## 5. TOPSIS weight sensitivity", "",
        f"{sens['draws']} draws, each weight multiplied by U(0.8, 1.2), on {sens['n_increments']:,} "
        f"unit increments of one shortage day.", "",
        f"* Spearman rank correlation with the baseline: mean {sens['spearman_mean']:.3f}, "
        f"5th percentile {sens['spearman_p05']:.3f}.",
        f"* Overlap of the top {sens['top_n']:,} increments (those that get stock): mean "
        f"{sens['top_overlap_mean']:.1%}, 5th percentile {sens['top_overlap_p05']:.1%}.", "",
        "Spearman correlation between the criteria:", "",
        md_table(sens["criteria_corr"].round(2).reset_index().rename(columns={"index": "criterion"})), "",
    ]
    (out_dir / "experiments.md").write_text("\n".join(text))
    grid.drop(columns=[], errors="ignore").to_csv(out_dir / "policy_grid.csv", index=False)
    tune.to_csv(out_dir / "perishable_tuning.csv", index=False)
    fr["june"].to_csv(out_dir / "forecast_june.csv", index=False)
    summary = {"forecast": fr["totals"], "sensitivity": {k: v for k, v in sens.items()
                                                         if isinstance(v, (int, float))},
               "tuning": tune.to_dict(orient="records"),
               "grid": grid.to_dict(orient="records")}
    (out_dir / "experiments.json").write_text(json.dumps(summary, indent=2, default=float))
    return summary
