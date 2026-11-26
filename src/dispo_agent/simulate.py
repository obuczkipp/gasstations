"""Day-by-day simulation of the network under a replenishment policy.

Timeline of one simulated day t
-------------------------------
1. Morning: yesterday evening's shipment arrives (lead time = 1 night).
2. Daytime: demand comes from the network's demand array. Sales are filled
   FIFO from the oldest stock. Unmet demand is lost: customers buy elsewhere,
   there is no backorder.
3. Evening: stock ages by one day. Units that reach their shelf life are
   written off as waste.
4. Evening: the agent sees *sales*, not true demand, and plans tomorrow's
   shipment.

Censored demand
---------------
When a station runs out (stock is 0 at the end of the day), sales understate
demand: we only learn that D >= sales. This includes days that started with
no stock at all, where sales are 0. Feeding raw sales back into the forecast
creates a downward spiral: lower forecast, smaller order, more stockouts.

For censored cells the agent records the *conditional expectation* under
the NB forecast for that day:

    E[D | D >= s] = s + E[(D - s)+] / P(D >= s)

A first version imputed max(sales, forecast mean) and only flagged days with
sales > 0. In simulation, observed bakery demand then fell to 74% of true
demand within two weeks, and the forecast drift alert fired. The conditional
expectation keeps observed demand unbiased.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from dispo_agent.engine import DispoEngine, Plan
from dispo_agent.forecast import Forecaster
from dispo_agent.inventory import abc_classes, expected_shortfall, prob_exceed, xyz_classes
from dispo_agent.network import Network

log = logging.getLogger(__name__)
MAX_AGE = 31


@dataclass
class SimResult:
    policy: str
    daily: pd.DataFrame
    station: pd.DataFrame
    kpis: dict
    last_plan: Plan | None = None
    weights_log: list = field(default_factory=list)
    final_on_hand: np.ndarray | None = None    # (S, K) stock after the last simulated evening
    observed: np.ndarray | None = None         # what the agent has seen (censoring-corrected sales)
    t_last: int | None = None                  # index of the last simulated day


def setup(cfg: dict, net: Network):
    """Classification, truck capacities and a fitted forecaster, all from history only."""
    t_hist = net.day_index(cfg["calendar"]["history_end"]) + 1
    hist = net.demand[..., :t_hist].astype(float)
    price = net.skus["unit_price"].to_numpy()
    revenue = hist[..., -56:].sum(axis=-1) * price
    abc = abc_classes(revenue, tuple(cfg["inventory"]["abc_cutoffs"]))
    xyz = xyz_classes(hist[..., -56:], tuple(cfg["inventory"]["xyz_cutoffs"]))
    vol = net.skus["volume"].to_numpy()
    daily_hu = (hist[..., -28:] * vol[None, :, None]).sum(axis=1).mean(axis=-1)
    truck = cfg["constraints"]["truck_capacity_factor"] * daily_hu
    arche_id = net.stations["archetype"].map({a: i for i, a in enumerate(net.archetypes)}).to_numpy()
    fc = Forecaster(cfg, net.skus["category"].to_numpy(), arche_id)
    fc.fit(hist, net.dates[:t_hist])
    engine = DispoEngine(cfg, net.skus, abc, truck)
    return engine, fc, abc, xyz, t_hist


def _sell_fifo(inv: np.ndarray, demand: np.ndarray) -> np.ndarray:
    """Remove `demand` from age buckets, oldest first. Mutates inv, returns units sold."""
    remaining = demand.astype(np.int64).copy()
    for a in range(inv.shape[-1] - 1, -1, -1):
        take = np.minimum(inv[..., a], remaining)
        inv[..., a] -= take
        remaining -= take
    return demand - remaining


def simulate(cfg: dict, net: Network, policy: str, engine: DispoEngine, fc: Forecaster,
             t_hist: int, supply_ratio: float | None = None, days: int | None = None) -> SimResult:
    S, K, T = net.shape
    start = net.day_index(cfg["calendar"]["sim_start"])
    end = net.day_index(cfg["calendar"]["sim_end"])
    if days:
        end = min(end, start + days - 1)
    shelf = np.minimum(net.skus["shelf_life"].to_numpy(), MAX_AGE)
    expires = net.skus["shelf_life"].to_numpy() <= 30          # long-life SKUs never expire here
    margin = net.skus["unit_margin"].to_numpy()
    cost = net.skus["unit_cost"].to_numpy()
    price = net.skus["unit_price"].to_numpy()
    vol = net.skus["volume"].to_numpy()
    is_a = engine.abc == "A"

    observed = net.demand.astype(float).copy()
    observed[..., start:] = np.nan                               # the future is unknown

    # Initial stock: order-up-to level computed from history, all fresh.
    f0 = fc.predict(observed[..., :start], net.dates[:start], net.dates[start])
    inv = np.zeros((S, K, MAX_AGE), np.int64)
    target0, _, _ = engine.needs(np.zeros((S, K)), f0)
    inv[..., 0] = target0.astype(np.int64)
    incoming = np.zeros((S, K), np.int64)

    rows, st_dem, st_sales = [], np.zeros(S), np.zeros(S)
    plan = None
    weights_log = []
    for t in range(start, end + 1):
        inv[..., 0] += incoming
        demand = net.demand[..., t]
        sold = _sell_fifo(inv, demand)
        lost = demand - sold
        stockout = inv.sum(axis=-1) == 0           # censored: demand may have exceeded what we had
        # evening: age and expire
        oldest = inv[..., -1] + inv[..., -2]       # the last bucket collects everything >= MAX_AGE-1
        inv[..., 1:] = inv[..., :-1].copy()
        inv[..., -1] = oldest
        inv[..., 0] = 0
        age = np.arange(MAX_AGE)
        expired_mask = (age[None, :] >= shelf[:, None]) & expires[:, None]   # (K, A)
        waste = (inv * expired_mask[None]).sum(axis=-1)
        inv[:, expired_mask] = 0
        # what the agent learns
        f_today = fc.predict(observed[..., :t], net.dates[:t], net.dates[t])
        obs_t = sold.astype(float)
        cs, ck = np.nonzero(stockout & (f_today.mean > 1e-6))
        if len(cs):
            m_, sg_, s_ = f_today.mean[cs, ck], f_today.sigma[cs, ck], sold[cs, ck].astype(float)
            p_ge = np.maximum(prob_exceed(m_, sg_, s_ - 1), 1e-6)          # P(D >= s)
            obs_t[cs, ck] = s_ + expected_shortfall(m_, sg_, s_) / p_ge
        observed[..., t] = obs_t
        # plan tomorrow
        on_hand = inv.sum(axis=-1)
        if t < T - 1:
            f = fc.predict(observed[..., :t + 1], net.dates[:t + 1], net.dates[t + 1])
            plan = engine.plan(on_hand.astype(float), f, policy, supply_ratio)
            incoming = plan.shipment.astype(np.int64)
            if plan.weights is not None:
                weights_log.append(plan.weights)
        else:
            incoming = np.zeros_like(incoming)
        rows.append({
            "date": net.dates[t], "demand": int(demand.sum()), "sales": int(sold.sum()),
            "lost": int(lost.sum()), "waste_units": int(waste.sum()),
            "revenue": float((sold * price).sum()), "gross_margin": float((sold * margin).sum()),
            "lost_margin": float((lost * margin).sum()), "waste_cost": float((waste * cost).sum()),
            "a_demand": int(demand[is_a].sum()), "a_sales": int(sold[is_a].sum()),
            "shipped_units": int(incoming.sum()),
            "truck_util": float(((incoming * vol).sum(axis=1) / engine.truck_capacity).mean()),
            "stock_units": int(on_hand.sum()),
        })
        st_dem += demand.sum(axis=1)
        st_sales += sold.sum(axis=1)

    daily = pd.DataFrame(rows)
    station = pd.DataFrame({"station_id": net.stations["station_id"], "fill_rate": st_sales / st_dem})
    tot = daily.sum(numeric_only=True)
    kpis = {
        "policy": policy,
        "fill_rate": tot["sales"] / tot["demand"],
        "a_fill_rate": tot["a_sales"] / tot["a_demand"],
        "lost_units": int(tot["lost"]),
        "waste_units": int(tot["waste_units"]),
        "gross_margin": tot["gross_margin"],
        "lost_margin": tot["lost_margin"],
        "waste_cost": tot["waste_cost"],
        "net_margin": tot["gross_margin"] - tot["waste_cost"],
        "station_fill_p10": float(np.percentile(station["fill_rate"], 10)),
        "truck_util": daily["truck_util"].mean(),
        "avg_stock_units": daily["stock_units"].mean(),
    }
    return SimResult(policy, daily, station, kpis, plan, weights_log,
                     final_on_hand=on_hand, observed=observed, t_last=end)
