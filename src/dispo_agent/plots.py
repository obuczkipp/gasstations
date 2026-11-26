"""Figures for the README."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

COL = {"topsis": "#2b6cb0", "topsis_entropy": "#90cdf4", "marginal_value": "#2f855a",
       "topsis_line": "#805ad5", "pro_rata": "#dd6b20", "fifo": "#a0aec0"}
ARCH = {"Lower Manhattan": "#c53030", "Hell's Kitchen": "#dd6b20", "Astoria": "#2b6cb0"}
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 140, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.alpha": .3, "font.size": 9.5})


def _save(fig, path: Path):
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def network_map(net, path: Path):
    st = net.stations
    fig, ax = plt.subplots(figsize=(7.5, 6))
    for a, c in ARCH.items():
        m = st["archetype"] == a
        ax.scatter(st.loc[m, "longitude"], st.loc[m, "latitude"], s=st.loc[m, "size_factor"] * 120,
                   c=c, alpha=.65, edgecolor="white", linewidth=.4, label=f"{a} archetype ({m.sum()})")
    ax.scatter([13.405], [52.52], marker="*", s=180, c="black", label="Centre (Mitte)")
    ax.set(xlabel="Longitude", ylabel="Latitude",
           title=f"Berlin fuel-station shop network ({len(st)} stations)\nbubble size = station size factor")
    ax.set_aspect(1 / np.cos(np.radians(52.5)))
    ax.legend(fontsize=8, loc="lower left")
    _save(fig, path)


def forecast_june(june: pd.DataFrame, path: Path):
    d = june.sort_values("wape")
    y = np.arange(len(d))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4), gridspec_kw={"width_ratios": [1.4, 1]})
    a1.barh(y - .2, d["wape"], .4, color="#2b6cb0", label="forecast")
    a1.barh(y + .2, d["oracle_wape"], .4, color="#cbd5e0", label="oracle (true mean)")
    a1.set_yticks(y, d["category"])
    a1.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    a1.set(title="June WAPE per station x SKU line vs. irreducible noise", xlabel="WAPE")
    a1.legend(fontsize=8)
    a2.barh(y, d["bias"], color=np.where(d["bias"] > 0, "#dd6b20", "#2b6cb0"))
    a2.axvline(0, color="black", lw=.8)
    a2.set_yticks(y, [""] * len(d))
    a2.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    a2.set(title="June forecast bias", xlabel="bias (+ = over-forecast)")
    _save(fig, path)


def tuning_curve(tune: pd.DataFrame, path: Path):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(tune["service_level"], tune["net_margin"] / 1e3, marker="o", color="#2b6cb0", label="net margin")
    ax2 = ax.twinx()
    ax2.plot(tune["service_level"], tune["waste_cost"] / 1e3, marker="s", color="#dd6b20", ls="--",
             label="waste cost")
    ax2.spines["right"].set_visible(True)
    best = tune.loc[tune["net_margin"].idxmax()]
    ax.axvline(best["service_level"], color="#2f855a", ls=":", lw=1.2)
    nv = tune.attrs.get("newsvendor_ratio")
    if nv:
        ax.axvline(nv, color="grey", ls=":", lw=1.2)
        ax.text(nv, ax.get_ylim()[0], " newsvendor\n critical ratio", fontsize=8, va="bottom", color="grey")
    ax.text(best["service_level"], ax.get_ylim()[1], f" optimum {best['service_level']:.0%}", fontsize=8,
            va="top", color="#2f855a")
    ax.set(xlabel="Bakery service level", ylabel="30-day net margin ($k)",
           title="Perishables: service level vs. net margin and waste")
    ax2.set_ylabel("waste cost ($k)")
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="lower center")
    _save(fig, path)


def policy_comparison(grid: pd.DataFrame, path: Path):
    g = grid[grid["scenario"] != "Unconstrained"]
    scen = list(dict.fromkeys(g["scenario"]))
    pols = list(dict.fromkeys(g["policy"]))
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    metrics = [("net_margin", "Net margin vs. pro-rata ($k)", True),
               ("fill_rate", "Fill rate (units)", False),
               ("station_fill_p10", "Worst-10% station fill rate (P10)", False)]
    width = .8 / len(pols)
    x = np.arange(len(scen))
    for ax, (m, title, rel) in zip(axes, metrics, strict=True):
        for i, p in enumerate(pols):
            vals = []
            for sc in scen:
                sub = g[(g["scenario"] == sc)].set_index("policy")
                v = sub.loc[p, m]
                vals.append((v - sub.loc["pro_rata", m]) / 1e3 if rel else v)
            ax.bar(x + (i - len(pols) / 2 + .5) * width, vals, width, color=COL.get(p), label=p)
        ax.set_xticks(x, [s.replace(", ", "\n") for s in scen], fontsize=8)
        ax.set_title(title)
        if rel:
            ax.axhline(0, color="black", lw=.8)
        else:
            lo = min(g[m].min(), 1) - .02
            ax.set_ylim(lo, 1)
            ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    axes[0].legend(fontsize=8, ncol=2)
    fig.suptitle("Allocation policies under shortage (30 simulated days, 302 stations)", fontweight="bold")
    _save(fig, path)


def sensitivity_plot(sens: dict, path: Path):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.8))
    a1.hist(sens["rho"], bins=30, color="#2b6cb0", alpha=.8)
    a1.set(title="Rank stability under +/-20% weight changes", xlabel="Spearman rho vs. baseline ranking",
           ylabel="draws")
    a2.hist(sens["overlap"], bins=30, color="#2f855a", alpha=.8)
    a2.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    a2.set(title=f"Overlap of the top {sens['top_n']:,} increments (the ones that get stock)",
           xlabel="share of baseline top set retained")
    _save(fig, path)


def daily_fill(daily: dict, scenario: str, path: Path):
    fig, ax = plt.subplots(figsize=(9, 3.8))
    for (sc, pol), d in daily.items():
        if sc != scenario:
            continue
        ax.plot(d["date"], d["sales"] / d["demand"], label=pol, color=COL.get(pol),
                lw=2 if pol == "topsis" else 1.2)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    ax.set(title=f"Daily network fill rate - {scenario}", ylabel="sales / demand")
    ax.legend(fontsize=8, ncol=3)
    fig.autofmt_xdate()
    _save(fig, path)
