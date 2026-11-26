"""TOPSIS: Technique for Order of Preference by Similarity to Ideal Solution.

Hwang & Yoon (1981). It ranks alternatives (here: replenishment lines that compete
for scarce stock and truck space) on several criteria at once.

Algorithm
---------
1. Decision matrix X (m alternatives x n criteria).
2. Vector normalisation: r_ij = x_ij / sqrt(sum_i x_ij^2). This makes criteria
   with different units (probability, days, euros) comparable.
3. Weighting: v_ij = w_j * r_ij, with sum w = 1.
4. Ideal solution A+ = best value per criterion (max for benefit, min for cost),
   and anti-ideal A- = worst value.
5. Euclidean distances: d+_i to A+, d-_i to A-.
6. Closeness coefficient C_i = d-_i / (d+_i + d-_i), in [0, 1]. Higher = closer
   to the ideal, so the line is shipped earlier.

Properties used in the tests
----------------------------
* A dominating alternative (best on every criterion) gets C = 1, a dominated one C = 0.
* Rescaling a criterion column (e.g. euros -> cents) leaves the ranking unchanged.
* Turning a criterion from "benefit" to "cost" is the same as negating its preference direction.

Weights
-------
* Expert weights come from the config, reflecting business priorities.
* Entropy weights (Shannon) are derived from the data: a criterion whose
  values barely differ between alternatives carries little information for
  the decision, so it gets a low weight. With p_ij = x_ij / sum_i x_ij,
  E_j = -sum_i p_ij ln p_ij / ln m, and w_j proportional to (1 - E_j).

Known limitation: TOPSIS can suffer *rank reversal*. Adding or removing an
alternative can change the order of the others, because the normalisation and
the ideal points depend on the whole set. For daily dispatch planning this is
acceptable, since the set of lines is fixed for the decision. The README discusses it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass
class TopsisResult:
    score: np.ndarray          # closeness coefficient per alternative
    rank: np.ndarray           # 1 = best
    d_plus: np.ndarray
    d_minus: np.ndarray
    weights: np.ndarray
    ideal: np.ndarray
    anti_ideal: np.ndarray
    weighted: np.ndarray       # weighted normalised matrix (for explanations)


def topsis(X: np.ndarray, weights, benefit) -> TopsisResult:
    X = np.asarray(X, float)
    w = np.asarray(weights, float)
    w = w / w.sum()
    benefit = np.asarray(benefit, bool)
    if X.ndim != 2 or X.shape[1] != len(w) or len(w) != len(benefit):
        raise ValueError("X must be (m, n) with n weights and n directions")
    norm = np.sqrt((X ** 2).sum(axis=0))
    R = np.divide(X, norm, out=np.zeros_like(X), where=norm > 0)
    V = R * w
    ideal = np.where(benefit, V.max(axis=0), V.min(axis=0))
    anti = np.where(benefit, V.min(axis=0), V.max(axis=0))
    d_plus = np.sqrt(((V - ideal) ** 2).sum(axis=1))
    d_minus = np.sqrt(((V - anti) ** 2).sum(axis=1))
    denom = d_plus + d_minus
    score = np.divide(d_minus, denom, out=np.full(len(X), 0.5), where=denom > 0)
    rank = stats.rankdata(-score, method="min").astype(int)
    return TopsisResult(score, rank, d_plus, d_minus, w, ideal, anti, V)


def entropy_weights(X: np.ndarray) -> np.ndarray:
    """Shannon-entropy objective weights. Columns must be non-negative."""
    X = np.asarray(X, float)
    m = X.shape[0]
    col = X.sum(axis=0)
    P = np.divide(X, col, out=np.full_like(X, 1.0 / m), where=col > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        e = -np.nansum(np.where(P > 0, P * np.log(P), 0.0), axis=0) / np.log(m)
    d = 1 - e
    if d.sum() <= 0:
        return np.full(X.shape[1], 1.0 / X.shape[1])
    return d / d.sum()


def sensitivity(X, weights, benefit, draws: int = 500, perturbation: float = 0.2,
                top_n: int = 100, seed: int = 0) -> dict:
    """How robust is the ranking to the choice of weights?

    Each weight is multiplied by an independent U(1 - p, 1 + p) factor and the
    weights are re-normalised, `draws` times. For each draw we report:
    * Spearman's rank correlation with the baseline ranking;
    * the overlap of the top-N set: the share of baseline top-N lines that stay
      in the top N. These are the lines that actually get stock when supply is short.
    """
    rng = np.random.default_rng(seed)
    base = topsis(X, weights, benefit)
    w0 = np.asarray(weights, float) / np.sum(weights)
    top_n = min(top_n, len(X))
    base_top = set(np.argsort(-base.score)[:top_n])
    rho, overlap = [], []
    for _ in range(draws):
        w = w0 * rng.uniform(1 - perturbation, 1 + perturbation, size=len(w0))
        r = topsis(X, w / w.sum(), benefit)
        rho.append(stats.spearmanr(base.score, r.score).statistic)
        overlap.append(len(base_top & set(np.argsort(-r.score)[:top_n])) / top_n)
    rho, overlap = np.array(rho), np.array(overlap)
    return {"spearman_mean": float(rho.mean()), "spearman_p05": float(np.percentile(rho, 5)),
            "top_overlap_mean": float(overlap.mean()), "top_overlap_p05": float(np.percentile(overlap, 5)),
            "top_n": top_n, "draws": draws, "rho": rho, "overlap": overlap}
