"""Conformal selection, query coverage and feedback-covariate-shift intervals.

* #43: one-sided conformal p-values for "outcome exceeds c" (Jin and Candes,
  2023) and Benjamini-Hochberg selection, so a plate shortlist carries a
  false-discovery-rate statement.
* #42: query coverage, the coverage of each acquired candidate's interval as
  predicted before its label is revealed, and feedback-covariate-shift (FCS)
  weighted intervals for a softmax-randomized acquisition rule (Fannjiang et
  al., 2022), built on :func:`lab_decide.conformal.weighted_conformal_quantile`.
* #46: selection-aware calibration for deterministic acquisition (argmax, UCB,
  qEI). FCS weighting needs a known sampling density, so it does not apply to
  rules that take the top-`k` candidates by their own predicted value and
  width. That is a selection effect, and the correction here conditions the
  calibration set on the same acquisition score instead: an acquisition-score
  Mondrian bin (:func:`acquisition_bin_threshold`) and a selection-conditional
  bin anchored at the batch's own selection threshold
  (:func:`selection_bin_threshold`), in the style of Jin and Ren (2024).
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .conformal import conformal_quantile, weighted_conformal_quantile


def conformal_selection_pvalues(
    y_cal: Sequence[float] | np.ndarray,
    mu_cal: Sequence[float] | np.ndarray,
    mu_test: Sequence[float] | np.ndarray,
    threshold: float,
    *,
    clipped: bool = True,
) -> np.ndarray:
    """Conformal p-values for H_j: Y_j <= ``threshold`` (Jin and Candes, 2023).

    The score is ``V(x, y) = y - mu(x)``; the test score uses ``c - mu(x)``.
    With ``clipped=True`` calibration points with ``y > c`` get score ``+inf``
    (the clipped score of the paper), which keeps validity and adds power.
    ``p_j = (1 + #{i : V_i <= V_hat_j}) / (n + 1)``; ties are broken
    conservatively.
    """
    y = np.asarray(y_cal, dtype=np.float64)
    mc = np.asarray(mu_cal, dtype=np.float64)
    mt = np.asarray(mu_test, dtype=np.float64)
    if y.shape != mc.shape or y.ndim != 1 or y.size == 0:
        raise ValueError("y_cal and mu_cal must be equal-length non-empty 1D arrays")
    v_cal = y - mc
    if clipped:
        v_cal = np.where(y > threshold, np.inf, float(threshold) - mc)
    v_test = float(threshold) - mt
    v_sorted = np.sort(v_cal)
    n_le = np.searchsorted(v_sorted, v_test, side="right")
    return (1.0 + n_le) / (y.size + 1.0)


def benjamini_hochberg(pvalues: Sequence[float] | np.ndarray, q: float) -> np.ndarray:
    """Indices selected by BH at level ``q`` (sorted by p-value)."""
    if not (0.0 < q < 1.0):
        raise ValueError("q must lie in (0, 1)")
    p = np.asarray(pvalues, dtype=np.float64)
    m = p.size
    if m == 0:
        return np.empty(0, dtype=int)
    order = np.argsort(p, kind="stable")
    ok = p[order] <= q * np.arange(1, m + 1) / m
    if not np.any(ok):
        return np.empty(0, dtype=int)
    k = int(np.max(np.nonzero(ok)[0])) + 1
    return order[:k]


@dataclass(frozen=True)
class SelectionResult:
    selected: np.ndarray  # indices into the candidate pool
    pvalues: np.ndarray
    n_candidates: int
    q: float
    threshold: float


def conformal_select(
    y_cal: np.ndarray,
    mu_cal: np.ndarray,
    mu_pool: np.ndarray,
    threshold: float,
    q: float,
    *,
    prefilter_top: int | None = None,
    clipped: bool = True,
) -> SelectionResult:
    """BH conformal selection over a pool, optionally pre-filtered to the
    ``prefilter_top`` highest predictions.

    The pre-filter is kept for comparison only: candidates chosen by their own
    predictions are no longer exchangeable with the calibration set, and in
    ``results/conformal_selection_power.json`` it loses FDR control.
    """
    mu_pool = np.asarray(mu_pool, dtype=np.float64)
    cand = np.arange(mu_pool.size)
    if prefilter_top is not None and prefilter_top < mu_pool.size:
        cand = np.sort(np.argsort(-mu_pool, kind="stable")[:prefilter_top])
    p = conformal_selection_pvalues(y_cal, mu_cal, mu_pool[cand], threshold, clipped=clipped)
    sel = cand[benjamini_hochberg(p, q)]
    return SelectionResult(sel, p, int(cand.size), float(q), float(threshold))


def realized_fdr(y_selected: Sequence[float] | np.ndarray, threshold: float) -> float:
    """Fraction of selected outcomes at or below ``threshold`` (0 if none selected)."""
    y = np.asarray(y_selected, dtype=np.float64)
    return float(np.mean(y <= threshold)) if y.size else 0.0


def query_coverage(
    y_true: Sequence[float] | np.ndarray,
    lo: Sequence[float] | np.ndarray,
    hi: Sequence[float] | np.ndarray,
) -> dict[str, float]:
    """Coverage, median finite width and infinite fraction of query intervals."""
    y = np.asarray(y_true, dtype=np.float64)
    lo = np.asarray(lo, dtype=np.float64)
    hi = np.asarray(hi, dtype=np.float64)
    if not (y.shape == lo.shape == hi.shape):
        raise ValueError("y_true, lo and hi must have the same shape")
    if y.size == 0:
        return {"n": 0, "coverage": float("nan"), "median_width": float("nan"), "infinite_fraction": float("nan")}
    finite = np.isfinite(lo) & np.isfinite(hi)
    covered = (y >= lo) & (y <= hi)
    widths = (hi - lo)[finite]
    return {
        "n": int(y.size),
        "coverage": float(np.mean(covered)),
        "median_width": float(np.median(widths)) if widths.size else float("inf"),
        "infinite_fraction": float(1.0 - np.mean(finite)),
    }


def softmax_selection_weights(acq: Sequence[float] | np.ndarray, temperature: float) -> np.ndarray:
    """Unnormalized softmax weights ``exp(acq / T)`` (max-shifted for stability).

    For an acquisition that samples pool points with probability proportional
    to these weights, the density ratio between the queried distribution and
    the (exchangeable) calibration distribution is proportional to the same
    weights, which is what FCS conformal prediction needs.
    """
    if not (temperature > 0.0 and math.isfinite(temperature)):
        raise ValueError("temperature must be positive and finite")
    a = np.asarray(acq, dtype=np.float64) / float(temperature)
    return np.exp(a - np.max(a))


def softmax_sample_without_replacement(
    acq: np.ndarray, temperature: float, k: int, rng: np.random.Generator
) -> np.ndarray:
    """Draw ``k`` distinct indices with Gumbel-top-k (sequential softmax sampling)."""
    a = np.asarray(acq, dtype=np.float64) / float(temperature)
    g = rng.gumbel(size=a.size)
    return np.argsort(-(a + g), kind="stable")[: min(k, a.size)]


def fcs_weighted_halfwidth(
    cal_scores: np.ndarray,
    cal_acq: np.ndarray,
    test_acq: float,
    temperature: float,
    alpha: float = 0.10,
) -> float:
    """FCS-weighted conformal quantile of nonconformity scores for one query.

    Calibration weights are ``exp(acq(X_i)/T)`` and the test weight
    ``exp(acq(x)/T)``, shifted by a common constant. Returns ``inf`` when the
    calibration weight cannot reach the target level.
    """
    a_all = np.concatenate([np.asarray(cal_acq, dtype=np.float64), [float(test_acq)]]) / float(temperature)
    w_all = np.exp(a_all - np.max(a_all))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return weighted_conformal_quantile(cal_scores, w_all[:-1], alpha=alpha, test_weight=float(w_all[-1]))


def acquisition_bin_threshold(
    cal_acq: Sequence[float] | np.ndarray, *, top_fraction: float = 0.20
) -> float:
    """Acquisition score that cuts off the top ``top_fraction`` of calibration points.

    Calibrating on this bin only is an acquisition-score Mondrian split: the
    picks come from the high-acquisition tail of the pool, so the calibration
    scores of low-acquisition points say little about them.
    """
    if not (0.0 < top_fraction <= 1.0):
        raise ValueError("top_fraction must lie in (0, 1]")
    a = np.asarray(cal_acq, dtype=np.float64)
    if a.ndim != 1 or a.size == 0:
        raise ValueError("cal_acq must be a non-empty 1D sequence")
    if top_fraction >= 1.0:
        return float(-np.inf)
    return float(np.quantile(a, 1.0 - float(top_fraction)))


def selection_bin_threshold(
    cal_acq: Sequence[float] | np.ndarray,
    pool_acq: Sequence[float] | np.ndarray,
    batch_size: int,
    *,
    min_cal: int = 20,
) -> float:
    """Selection-conditional calibration cutoff for a top-``batch_size`` acquisition rule.

    A calibration point would itself have been selected, had it been swapped
    into the pool, exactly when its acquisition score reaches the
    ``batch_size``-th largest pool score. That event is usually far too rare to
    calibrate on (a pool of thousands against a calibration set of hundreds), so
    the cutoff is relaxed until at least ``min_cal`` calibration points survive;
    the returned threshold is therefore the lower (more permissive) of the
    selection threshold and that floor. Coverage conditional on selection is
    approached from the conservative side, not guaranteed.
    """
    if int(batch_size) < 1:
        raise ValueError("batch_size must be >= 1")
    if int(min_cal) < 1:
        raise ValueError("min_cal must be >= 1")
    a_cal = np.asarray(cal_acq, dtype=np.float64)
    a_pool = np.asarray(pool_acq, dtype=np.float64)
    if a_cal.ndim != 1 or a_cal.size == 0 or a_pool.ndim != 1 or a_pool.size == 0:
        raise ValueError("cal_acq and pool_acq must be non-empty 1D sequences")
    k = min(int(batch_size), a_pool.size)
    pick_threshold = float(np.sort(a_pool)[-k])
    if int(min_cal) >= a_cal.size:
        return float(-np.inf)
    floor_threshold = float(np.sort(a_cal)[-int(min_cal)])
    return min(pick_threshold, floor_threshold)


def acquisition_bin_conformal_quantile(
    cal_scores: Sequence[float] | np.ndarray,
    cal_acq: Sequence[float] | np.ndarray,
    threshold: float,
    *,
    alpha: float = 0.10,
) -> tuple[float, int]:
    """Finite-sample conformal quantile of the calibration scores with ``acq >= threshold``.

    Returns ``(quantile, n_bin)``, with ``inf`` when the bin holds too few
    points for distribution-free ``1 - alpha`` coverage.
    """
    s = np.asarray(cal_scores, dtype=np.float64)
    a = np.asarray(cal_acq, dtype=np.float64)
    if s.shape != a.shape or s.ndim != 1:
        raise ValueError("cal_scores and cal_acq must be equal-length 1D arrays")
    keep = a >= float(threshold)
    n_bin = int(np.count_nonzero(keep))
    if n_bin == 0:
        return float("inf"), 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return float(conformal_quantile(s[keep], alpha)), n_bin


__all__ = [
    "SelectionResult",
    "acquisition_bin_conformal_quantile",
    "acquisition_bin_threshold",
    "benjamini_hochberg",
    "conformal_select",
    "conformal_selection_pvalues",
    "fcs_weighted_halfwidth",
    "query_coverage",
    "realized_fdr",
    "selection_bin_threshold",
    "softmax_sample_without_replacement",
    "softmax_selection_weights",
]
