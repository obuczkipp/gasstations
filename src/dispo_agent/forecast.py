"""Demand forecasting for every station x SKU series.

Three candidate methods, selected per product category by backtest:

* seasonal_naive: tomorrow = same weekday last week. Hard to beat for strongly
  weekly retail series, and the standard benchmark.
* moving_average: mean of the last 28 days. Stable, but ignores weekday effects
  and lags behind a trend: its "centre of mass" is 14.5 days in the past.
* trend_ma: the moving average corrected for growth. The growth rate
  g = (mean of the last 28 days) / (mean of the 28 days before) is estimated per
  archetype x category, pooled over stations. The 28-day mean is then projected
  forward by g ** (14.5 / 28). This matters because the source shops roughly
  doubled their volume between January and June 2023.
* top_down: a hierarchical forecast.
  - It forecasts the *pooled* archetype x SKU series (all stations of an archetype
    summed) with the trend-corrected moving average. The pooled series is
    smooth, so the trend estimate is reliable.
  - It then disaggregates by each station's share of archetype volume over the
    last 56 days, measured on the station's *total* sales across all SKUs.
    That share is estimated precisely, unlike a per-SKU share.
  - This is the standard remedy when the bottom-level series are too sparse
    to forecast on their own.
  - Caveat: the simulation generates stations as scaled archetypes, which
    favours this method by construction. On real station data, station-specific
    product mixes should be checked before relying on it.
* weekday_ewma: level x weekday index.
  - The level is an exponentially weighted moving average (EWMA) of the
    *deseasonalised* demand, L_t = a * y_t / w(t) + (1 - a) * L_{t-1}. A small
    smoothing constant a reacts slowly but filters noise; a large one adapts fast.
  - The weekday index w is estimated per archetype x SKU, pooled over all
    stations of that archetype. A single station sells a product perhaps 2-3
    times a day, so its own weekday profile would be mostly noise. Pooling (a
    simple form of hierarchical shrinkage) borrows strength across stations.

Uncertainty
-----------
The spread of tomorrow's demand comes from the one-step-ahead forecast errors
over the last 28 days. Demand is count data and overdispersed, so downstream code
uses a negative binomial distribution with that mean and variance, not a normal one.

Accuracy metrics and model selection
------------------------------------
* WAPE = sum|error| / sum(actual). It is scale-free and, unlike MAPE, defined when the actual is 0.
* Bias = sum(error) / sum(actual). Positive values mean over-forecasting.
* RMSE (scaled by mean demand): **used for model selection**.

Why not select on WAPE? An absolute-error metric is minimised by the *median*
of the demand distribution, while squared error is minimised by the *mean*.
Station x SKU demand is a small, right-skewed count (median < mean), so
selecting on WAPE systematically rewards forecasts that are biased *downwards*.
On this data, WAPE preferred a plain moving average with a -7% to -20% bias.
Inventory maths needs an unbiased mean, because the safety stock is added on
top of it. Selecting on RMSE fixes this.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


def weekday_index(arche_hist: np.ndarray, dates: pd.DatetimeIndex, weeks: int) -> np.ndarray:
    """(A, K, 7) multiplicative weekday index from the last `weeks` weeks, mean 1 per series."""
    n = min(weeks * 7, arche_hist.shape[-1])
    h = arche_hist[..., -n:]
    wd = dates[-n:].dayofweek.to_numpy()
    idx = np.ones(arche_hist.shape[:2] + (7,))
    overall = h.mean(axis=-1)
    for d in range(7):
        m = h[..., wd == d].mean(axis=-1)
        idx[..., d] = np.where(overall > 0, m / np.where(overall > 0, overall, 1), 1.0)
    idx = np.clip(idx, 0.2, 5.0)
    return idx / idx.mean(axis=-1, keepdims=True)


@dataclass
class ForecastResult:
    mean: np.ndarray       # (S, K) forecast for the target day
    sigma: np.ndarray      # (S, K) std of one-step error
    method: np.ndarray     # (K,) method name per SKU


class Forecaster:
    """Per-category method selection by backtest, then daily one-step forecasts."""

    def __init__(self, cfg: dict, sku_category: np.ndarray, arche_id: np.ndarray):
        self.cfg = cfg["forecast"]
        self.cat = np.asarray(sku_category)
        self.arche_id = np.asarray(arche_id)
        self.choice: dict[str, tuple[str, float]] = {}
        self.backtest_table: pd.DataFrame | None = None

    # ------------------------------------------------------------ core methods
    def _pooled_growth(self, ma: np.ndarray, prev: np.ndarray) -> np.ndarray:
        """Growth ratio per archetype, pooled over stations and SKUs of the passed block.

        Pooling is necessary: a single station x SKU ratio of two small counts is
        extremely noisy. The ratio is clipped to [0.5, 2] as a guard rail.
        """
        g = np.ones_like(ma)
        for a in np.unique(self.arche_id):
            m = self.arche_id == a
            num = np.nansum(ma[m], axis=(0, 1))
            den = np.nansum(prev[m], axis=(0, 1))
            ratio = np.where(den > 0, num / np.where(den > 0, den, 1), 1.0)
            g[m] = np.clip(ratio, 0.5, 2.0)
        return g

    def _weekday_idx_station(self, hist: np.ndarray, dates: pd.DatetimeIndex) -> np.ndarray:
        A = int(self.arche_id.max()) + 1
        pooled = np.stack([hist[self.arche_id == a].sum(axis=0) for a in range(A)])
        return weekday_index(pooled, dates, self.cfg["weekday_index_weeks"])[self.arche_id]  # (S,K,7)

    def _top_down(self, hist: np.ndarray, path: bool) -> np.ndarray:
        """Pooled trend_ma forecast x station share of archetype volume (last 56 days)."""
        S, K, T = hist.shape
        A = int(self.arche_id.max()) + 1
        pooled = np.stack([hist[self.arche_id == a].sum(axis=0) for a in range(A)])  # (A,K,T)
        saved = self.arche_id
        self.arche_id = np.arange(A)            # each pooled series is its own "archetype"
        try:
            if path:
                fp = self.one_step_path(pooled, None, "trend_ma")
            else:
                fp = self.next_day(pooled, None, None, "trend_ma")
        finally:
            self.arche_id = saved
        win = 56
        st_tot = hist.sum(axis=1)                                            # (S,T)
        ar_tot = np.stack([st_tot[self.arche_id == a].sum(axis=0) for a in range(A)])  # (A,T)
        if path:
            cs = np.cumsum(np.concatenate([np.zeros((S, 1)), st_tot], axis=-1), axis=-1)
            ca = np.cumsum(np.concatenate([np.zeros((A, 1)), ar_tot], axis=-1), axis=-1)
            share = np.full((S, T), np.nan)
            num = cs[:, win:-1] - cs[:, :-win - 1]
            den = (ca[:, win:-1] - ca[:, :-win - 1])[self.arche_id]
            share[:, win:] = np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)
            return fp[self.arche_id] * share[:, None, :]
        num = st_tot[:, -win:].sum(axis=-1)
        den = ar_tot[:, -win:].sum(axis=-1)[self.arche_id]
        share = np.where(den > 0, num / np.where(den > 0, den, 1), 0.0)
        return fp[self.arche_id] * share[:, None]

    def one_step_path(self, hist: np.ndarray, dates: pd.DatetimeIndex, method: str,
                      alpha: float = 0.1, index_until: int | None = None) -> np.ndarray:
        """In-sample one-step-ahead forecasts f[..., t] for y[..., t] (NaN where undefined).

        `index_until` limits the data used for the weekday index, so a backtest does
        not peek at the hold-out weeks.
        """
        S, K, T = hist.shape
        f = np.full((S, K, T), np.nan)
        if method == "seasonal_naive":
            f[..., 7:] = hist[..., :-7]
        elif method == "moving_average":
            w = self.cfg["ma_window"]
            c = np.cumsum(np.concatenate([np.zeros((S, K, 1)), hist], axis=-1), axis=-1)
            f[..., w:] = (c[..., w:-1] - c[..., :-w - 1]) / w
        elif method == "trend_ma":
            w = self.cfg["ma_window"]
            c = np.cumsum(np.concatenate([np.zeros((S, K, 1)), hist], axis=-1), axis=-1)
            ma = np.full((S, K, T), np.nan)
            ma[..., w:] = (c[..., w:-1] - c[..., :-w - 1]) / w
            prev = np.full((S, K, T), np.nan)
            prev[..., 2 * w:] = (c[..., w:-w - 1] - c[..., :-2 * w - 1]) / w
            g = self._pooled_growth(ma, prev)
            f = ma * g ** ((w / 2 + 0.5) / w)
        elif method == "top_down":
            f = self._top_down(hist, path=True)
        elif method == "weekday_ewma":
            n = index_until or T
            widx = self._weekday_idx_station(hist[..., :n], dates[:n])
            wd = dates.dayofweek.to_numpy()
            level = hist[..., :28].mean(axis=-1)
            for t in range(28, T):
                f[..., t] = level * widx[..., wd[t]]
                level = alpha * hist[..., t] / widx[..., wd[t]] + (1 - alpha) * level
        else:
            raise ValueError(method)
        return f

    def next_day(self, hist: np.ndarray, dates: pd.DatetimeIndex, target: pd.Timestamp,
                 method: str, alpha: float = 0.1) -> np.ndarray:
        S, K, T = hist.shape
        if method == "seasonal_naive":
            lag = (target - dates[-1]).days
            return hist[..., T - 7 + lag - 1].astype(float)
        if method == "moving_average":
            return hist[..., -self.cfg["ma_window"]:].mean(axis=-1)
        if method == "trend_ma":
            w = self.cfg["ma_window"]
            ma = hist[..., -w:].mean(axis=-1)[..., None]
            prev = hist[..., -2 * w:-w].mean(axis=-1)[..., None]
            g = self._pooled_growth(ma, prev)[..., 0]
            return ma[..., 0] * g ** ((w / 2 + 0.5) / w)
        if method == "top_down":
            return self._top_down(hist, path=False)
        widx = self._weekday_idx_station(hist, dates)
        wd = dates.dayofweek.to_numpy()
        level = hist[..., :28].mean(axis=-1)
        for t in range(28, T):
            level = alpha * hist[..., t] / widx[..., wd[t]] + (1 - alpha) * level
        return level * widx[..., target.dayofweek]

    # ------------------------------------------------------------ selection
    def fit(self, hist: np.ndarray, dates: pd.DatetimeIndex) -> pd.DataFrame:
        """Backtest every method on the last `backtest_weeks` weeks and pick the best per category."""
        n_bt = self.cfg["backtest_weeks"] * 7
        rows = []
        candidates = [("seasonal_naive", np.nan), ("moving_average", np.nan), ("trend_ma", np.nan),
                      ("top_down", np.nan)] + [
            ("weekday_ewma", a) for a in self.cfg["ewma_alpha_grid"]]
        for m, a in candidates:
            f = self.one_step_path(hist, dates, m, a if not np.isnan(a) else 0.1,
                                   index_until=hist.shape[-1] - n_bt)[..., -n_bt:]
            y = hist[..., -n_bt:]
            for cat in np.unique(self.cat):
                mask = self.cat == cat
                err = f[:, mask] - y[:, mask]
                tot = y[:, mask].sum()
                rows.append({"category": cat, "method": m, "alpha": a,
                             "wape": np.abs(err).sum() / tot, "bias": err.sum() / tot,
                             "rmse_scaled": np.sqrt(np.mean(err ** 2)) / y[:, mask].mean()})
        bt = pd.DataFrame(rows)
        best = bt.loc[bt.groupby("category")["rmse_scaled"].idxmin()]
        self.choice = {r.category: (r.method, 0.1 if np.isnan(r.alpha) else r.alpha) for r in best.itertuples()}
        self.backtest_table = bt
        return bt

    def predict(self, hist: np.ndarray, dates: pd.DatetimeIndex, target) -> ForecastResult:
        target = pd.Timestamp(target)
        S, K, _ = hist.shape
        mean = np.zeros((S, K))
        sigma = np.zeros((S, K))
        methods = np.empty(K, dtype=object)
        for cat, (m, a) in self.choice.items():
            mask = self.cat == cat
            h = hist[:, mask]
            mean[:, mask] = self.next_day(h, dates, target, m, a)
            path = self.one_step_path(h, dates, m, a)[..., -28:]
            resid = h[..., -28:] - path
            sigma[:, mask] = np.sqrt(np.nanmean(resid ** 2, axis=-1))
            methods[mask] = m
        mean = np.maximum(mean, 0)
        # Floor sigma at the Poisson level sqrt(mean): count demand is never less variable.
        sigma = np.maximum(sigma, np.sqrt(mean))
        return ForecastResult(mean=mean, sigma=sigma, method=methods)
