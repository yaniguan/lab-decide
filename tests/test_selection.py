from __future__ import annotations

import numpy as np
import pytest

from lab_decide.selection import (
    benjamini_hochberg,
    conformal_select,
    conformal_selection_pvalues,
    fcs_weighted_halfwidth,
    query_coverage,
    realized_fdr,
    softmax_sample_without_replacement,
    softmax_selection_weights,
)


def test_pvalues_range_and_monotone_in_prediction():
    rng = np.random.default_rng(0)
    mu = rng.normal(size=200)
    y = mu + rng.normal(scale=0.5, size=200)
    mt = np.linspace(-3, 3, 50)
    p = conformal_selection_pvalues(y, mu, mt, threshold=1.0)
    assert np.all((p > 0) & (p <= 1))
    assert np.all(np.diff(p) <= 1e-12)  # higher prediction -> smaller p-value


def test_clipped_pvalues_shape():
    rng = np.random.default_rng(1)
    mu = rng.normal(size=100)
    y = mu + rng.normal(size=100)
    mt = rng.normal(size=30)
    pc = conformal_selection_pvalues(y, mu, mt, 0.5, clipped=True)
    assert pc.shape == (30,)


def test_bh_known_case():
    p = np.array([0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205, 0.212, 0.216])
    assert sorted(benjamini_hochberg(p, 0.05).tolist()) == [0, 1]
    assert benjamini_hochberg(np.array([0.9, 0.8]), 0.1).size == 0
    with pytest.raises(ValueError):
        benjamini_hochberg(p, 0.0)


def test_conformal_select_controls_fdr_on_exchangeable_data():
    rng = np.random.default_rng(2)
    fdrs, sizes = [], []
    for _ in range(200):
        x = rng.normal(size=600)
        y = x + rng.normal(scale=0.7, size=600)
        cal, pool = slice(0, 200), slice(200, 600)
        c = 1.5
        res = conformal_select(y[cal], x[cal], x[pool], c, 0.2)
        fdrs.append(realized_fdr(y[pool][res.selected], c))
        sizes.append(res.selected.size)
    assert np.mean(fdrs) <= 0.2 + 0.03
    assert np.mean(sizes) > 0


def test_prefilter_restricts_candidates():
    rng = np.random.default_rng(3)
    x = rng.normal(size=300)
    y = x + rng.normal(size=300)
    res = conformal_select(y[:100], x[:100], x[100:], 1.0, 0.2, prefilter_top=20)
    assert res.n_candidates == 20
    top = set(np.argsort(-x[100:])[:20].tolist())
    assert set(res.selected.tolist()) <= top


def test_query_coverage():
    out = query_coverage([1.0, 2.0, 3.0], [0.0, 2.5, -np.inf], [2.0, 3.0, np.inf])
    assert out["n"] == 3
    assert out["coverage"] == pytest.approx(2 / 3)
    assert out["infinite_fraction"] == pytest.approx(1 / 3)
    assert out["median_width"] == pytest.approx(1.25)
    assert np.isnan(query_coverage([], [], [])["coverage"])
    with pytest.raises(ValueError):
        query_coverage([1.0], [0.0, 1.0], [2.0])


def test_softmax_weights_and_sampling():
    w = softmax_selection_weights([0.0, 1.0, 2.0], 1.0)
    assert w[-1] == pytest.approx(1.0)
    assert w[1] / w[0] == pytest.approx(np.e)
    with pytest.raises(ValueError):
        softmax_selection_weights([0.0], 0.0)
    idx = softmax_sample_without_replacement(np.arange(10.0), 0.5, 4, np.random.default_rng(0))
    assert len(set(idx.tolist())) == 4
    counts = np.zeros(10)
    rng = np.random.default_rng(1)
    for _ in range(500):
        counts[softmax_sample_without_replacement(np.arange(10.0), 1.0, 1, rng)] += 1
    assert counts[9] > counts[0]


def test_fcs_halfwidth_equal_weights_matches_split_conformal():
    scores = np.arange(1.0, 100.0)
    h = fcs_weighted_halfwidth(scores, np.zeros(99), 0.0, 1.0, alpha=0.1)
    assert h == pytest.approx(np.sort(scores)[int(np.ceil(0.9 * 100)) - 1])


def test_fcs_halfwidth_upweights_high_acquisition_scores():
    rng = np.random.default_rng(4)
    acq = rng.normal(size=300)
    scores = np.abs(rng.normal(size=300)) * (1 + 2 * (acq > 0))
    h_hi = fcs_weighted_halfwidth(scores, acq, 2.0, 0.5)
    h_lo = fcs_weighted_halfwidth(scores, acq, -2.0, 0.5)
    assert h_hi > h_lo


def test_fcs_halfwidth_infinite_when_test_weight_dominates():
    assert np.isinf(fcs_weighted_halfwidth(np.ones(5), np.zeros(5), 50.0, 0.1))


def test_conformal_selection_breaks_ties_conservatively():
    """Issue #45: constant predictor with ties must not suffer FDR inflation."""
    rng = np.random.default_rng(0)
    y_cal = rng.normal(size=100)
    thr = float(np.quantile(y_cal, 0.9))
    mu_cal = np.zeros(100)
    mu_test = np.zeros(500)
    pvals = conformal_selection_pvalues(y_cal, mu_cal, mu_test, threshold=thr, clipped=True)
    # All non-exceeding cal points tie with test score -> pvals must be >= 0.9
    assert float(np.min(pvals)) >= 0.85
    res = conformal_select(y_cal, mu_cal, mu_test, threshold=thr, q=0.1, clipped=True)
    assert res.selected.size == 0
