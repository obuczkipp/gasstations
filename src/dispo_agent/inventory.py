"""Inventory policy and the per-line decision criteria.

Demand distribution
-------------------
Daily station x SKU demand is a small count with variance > mean, so we model
it as **negative binomial** (NB). The parameters come from the method of
moments: with mean m and variance v > m, NB(n = m^2 / (v - m), p = m / v).
When v <= m we fall back to Poisson(m). A normal approximation would put
probability on negative demand and understate the right tail for small means.

Classification
--------------
* ABC (value): SKUs per station sorted by revenue. A = the first 80% of
  cumulative revenue, B = the next 15%, C = the rest. The cutoffs are in the config.
* XYZ (predictability): the coefficient of variation of daily demand. X < 0.5,
  Y < 1.0, Z otherwise. Used for reporting: high-CV items need relatively
  more safety stock.

Replenishment policy: periodic review, order-up-to (R, S)
---------------------------------------------------------
Each evening the agent orders up to S = the service-level quantile of demand
over the protection period. Delivery arrives overnight (lead time 1) and the
next delivery comes 24 hours later, so the protection period is one day of
demand. The target cycle service level depends on the ABC class (A 98%,
B 95%, C 90%). The safety stock is S minus mean demand.

Perishables are the exception. For products with a 2-day shelf life the
service level is the newsvendor critical ratio margin / price, not the ABC
target (see engine.py). A simulation with a 98% target for bakery wasted a
large share of all bakery units delivered.
"""

from __future__ import annotations

import numpy as np
from scipy import stats


def nb_params(mean: np.ndarray, sigma: np.ndarray):
    """Method-of-moments NB parameters. Returns (n, p, is_poisson mask)."""
    mean = np.maximum(np.asarray(mean, float), 1e-9)
    var = np.maximum(np.asarray(sigma, float) ** 2, mean * 1.0001)
    n = mean ** 2 / (var - mean)
    p = mean / var
    return n, p


def demand_quantile(mean, sigma, q):
    n, p = nb_params(mean, sigma)
    out = stats.nbinom.ppf(q, n, p)
    return np.where(np.asarray(mean) < 1e-6, 0, out)


def prob_exceed(mean, sigma, stock):
    """P(D > stock) under the NB model."""
    n, p = nb_params(mean, sigma)
    out = stats.nbinom.sf(np.floor(stock), n, p)
    return np.where(np.asarray(mean) < 1e-6, 0.0, out)


def nb_survival_matrix(mean, sigma, n_units: int) -> np.ndarray:
    """P(D > j) for j = 0..n_units-1, one row per line.

    It uses the NB pmf recursion p(0) = p^n, p(j+1) = p(j) * (j + n) / (j + 1) * (1 - p),
    which is exact and around 50x faster than calling scipy's sf on a full matrix.
    """
    n, p = nb_params(mean, sigma)
    j = np.arange(n_units - 1, dtype=float)[None, :]
    ratio = (j + n[:, None]) / (j + 1) * (1 - p[:, None])
    log_p0 = n * np.log(p)
    pmf = np.exp(log_p0)[:, None] * np.concatenate([np.ones((len(n), 1)), np.cumprod(ratio, axis=1)], axis=1)
    return np.clip(1.0 - np.cumsum(pmf, axis=1), 0.0, 1.0)


def _units_needed(mean, sigma, stock, cap):
    hi = np.max(np.concatenate([np.asarray(stock, float).ravel(),
                                (np.asarray(mean) + 12 * np.asarray(sigma)).ravel(), [1.0]]))
    return int(min(cap, np.ceil(hi) + 2))


def expected_shortfall(mean, sigma, stock, max_units: int = 2000):
    """E[(D - stock)+] = sum_{j >= stock} P(D > j), the expected lost units.

    Computed exactly from the NB survival function. The normal loss function
    sigma * L(z) would be inaccurate for small means.
    """
    mean = np.asarray(mean, float)
    stock = np.maximum(np.floor(np.asarray(stock, float)), 0)
    if len(mean) == 0:
        return np.zeros(0)
    J = _units_needed(mean, sigma, stock, max_units)
    sf = nb_survival_matrix(mean, sigma, J)
    j = np.arange(J)[None, :]
    out = np.where(j >= stock[:, None], sf, 0.0).sum(axis=1)
    return np.where(mean < 1e-6, 0.0, out)


def expected_leftover(mean, sigma, stock, max_units: int = 2000):
    """E[(stock - D)+] = stock - E[min(D, stock)], where E[min(D, s)] = sum_{j<s} P(D > j)."""
    mean = np.asarray(mean, float)
    stock = np.maximum(np.floor(np.asarray(stock, float)), 0)
    if len(mean) == 0:
        return np.zeros(0)
    J = _units_needed(mean, sigma, stock, max_units)
    sf = nb_survival_matrix(mean, sigma, J)
    j = np.arange(J)[None, :]
    e_min = np.where(j < stock[:, None], sf, 0.0).sum(axis=1)
    return np.where(mean < 1e-6, stock, stock - e_min)


def abc_classes(revenue: np.ndarray, cutoffs=(0.80, 0.95)) -> np.ndarray:
    """ABC class per (station, SKU) from revenue, within each station. Returns 'A'/'B'/'C'."""
    S, K = revenue.shape
    out = np.full((S, K), "C", dtype="<U1")
    for s in range(S):
        order = np.argsort(-revenue[s])
        share = np.cumsum(revenue[s, order]) / max(revenue[s].sum(), 1e-9)
        prev = np.concatenate([[0], share[:-1]])     # share *before* adding the item
        cls = np.where(prev < cutoffs[0], "A", np.where(prev < cutoffs[1], "B", "C"))
        out[s, order] = cls
    return out


def xyz_classes(hist: np.ndarray, cutoffs=(0.5, 1.0)) -> np.ndarray:
    m = hist.mean(axis=-1)
    cv = np.where(m > 0, hist.std(axis=-1) / np.where(m > 0, m, 1), np.inf)
    return np.where(cv < cutoffs[0], "X", np.where(cv < cutoffs[1], "Y", "Z"))


def order_up_to(mean, sigma, service_level):
    """S = NB quantile at the target cycle service level (protection period = 1 day)."""
    return demand_quantile(mean, sigma, service_level)


def decision_criteria(on_hand, need, mean, sigma, unit_margin, unit_cost, shelf_life, abc):
    """TOPSIS criteria for every candidate line (all inputs 1-D arrays of equal length).

    * stockout_risk (benefit): P(D > on_hand) if nothing is shipped.
    * days_of_cover (cost): on_hand / mean demand, capped at 30.
    * margin_at_risk (benefit): E[lost units without delivery] x unit margin.
    * spoilage_risk (cost): expected units that will expire if the full need
      is shipped. Demand over the shelf life is modelled as NB with mean and
      variance scaled by the shelf-life days (independent days). The value is
      E[(stock after delivery - demand over shelf life)+] x unit cost.
    * abc_importance (benefit): A = 3, B = 2, C = 1.
    """
    stockout = prob_exceed(mean, sigma, on_hand)
    cover = np.minimum(np.where(mean > 0, on_hand / np.maximum(mean, 1e-9), 30.0), 30.0)
    margin_risk = expected_shortfall(mean, sigma, on_hand) * unit_margin
    sl = np.minimum(shelf_life, 30)          # beyond a month spoilage is negligible here
    after = on_hand + need
    spoil_units = expected_leftover(mean * sl, sigma * np.sqrt(sl), after)
    spoil_units = np.where(shelf_life > 30, 0.0, spoil_units)
    spoilage = spoil_units * unit_cost
    imp = np.select([abc == "A", abc == "B"], [3.0, 2.0], 1.0)
    return {
        "stockout_risk": stockout,
        "days_of_cover": cover,
        "margin_at_risk": margin_risk,
        "spoilage_risk": spoilage,
        "abc_importance": imp,
    }
