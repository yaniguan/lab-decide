"""Regression tests for Issues #46, #47 and #48.

* #46: selection-aware calibration for deterministic acquisition rules.
* #47: campaign verdicts no longer break regret ties by the OOD fraction, and
  report non-saturating metrics (AUC regret, first-optimum round, top-k hits).
* #48: README is byte-for-byte synchronized with every committed result file,
  and CI runs the drift check plus a benchmark smoke step.
"""
from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from lab_decide import HAS_RDKIT
from lab_decide.conformal import conformal_quantile
from lab_decide.selection import (
    acquisition_bin_conformal_quantile,
    acquisition_bin_threshold,
    selection_bin_threshold,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results"


def _load_script_module(name: str, rel_path: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# Issue #46: selection-aware calibration
# ---------------------------------------------------------------------------


def test_acquisition_bin_threshold_keeps_requested_tail() -> None:
    acq = np.arange(100.0)
    thr = acquisition_bin_threshold(acq, top_fraction=0.20)
    assert thr == pytest.approx(np.quantile(acq, 0.80))
    assert int(np.sum(acq >= thr)) == 20
    # The whole calibration set is a valid (unconditional) bin.
    assert acquisition_bin_threshold(acq, top_fraction=1.0) == -math.inf
    for bad in (0.0, -0.1, 1.5):
        with pytest.raises(ValueError):
            acquisition_bin_threshold(acq, top_fraction=bad)
    with pytest.raises(ValueError):
        acquisition_bin_threshold(np.empty(0), top_fraction=0.2)


def test_selection_bin_threshold_is_the_stricter_of_pick_and_floor() -> None:
    cal = np.arange(50.0)
    pool = np.arange(1000.0)
    # The 8th largest pool score (992.0) exceeds every calibration score, so the
    # min_cal floor binds and exactly min_cal calibration points survive.
    thr = selection_bin_threshold(cal, pool, 8, min_cal=20)
    assert thr == 30.0
    assert int(np.sum(cal >= thr)) == 20
    # A selection threshold that already retains at least min_cal points binds instead.
    thr_pick = selection_bin_threshold(cal, np.array([10.0, 11.0, 12.0]), 2, min_cal=20)
    assert thr_pick == 11.0
    assert int(np.sum(cal >= thr_pick)) == 39
    # Asking for more calibration points than exist falls back to the full set.
    assert selection_bin_threshold(cal, pool, 8, min_cal=50) == -math.inf
    with pytest.raises(ValueError):
        selection_bin_threshold(cal, pool, 0)
    with pytest.raises(ValueError):
        selection_bin_threshold(cal, pool, 8, min_cal=0)


def test_acquisition_bin_conformal_quantile_matches_subset_quantile() -> None:
    rng = np.random.default_rng(0)
    acq = rng.normal(size=200)
    scores = np.abs(rng.normal(size=200))
    thr = acquisition_bin_threshold(acq, top_fraction=0.25)
    q, n_bin = acquisition_bin_conformal_quantile(scores, acq, thr, alpha=0.10)
    assert n_bin == int(np.sum(acq >= thr))
    assert q == pytest.approx(conformal_quantile(scores[acq >= thr], 0.10))
    # A bin too small for distribution-free 1 - alpha coverage abstains with inf.
    q_small, n_small = acquisition_bin_conformal_quantile(scores[:5], acq[:5], -math.inf, alpha=0.10)
    assert n_small == 5 and math.isinf(q_small)
    # An empty bin abstains too, rather than raising.
    q_empty, n_empty = acquisition_bin_conformal_quantile(scores, acq, math.inf, alpha=0.10)
    assert n_empty == 0 and math.isinf(q_empty)
    with pytest.raises(ValueError):
        acquisition_bin_conformal_quantile(scores, acq[:10], 0.0)


def test_selection_aware_quantile_widens_when_residuals_grow_with_acquisition() -> None:
    """The failure mode of #46: picks sit where the model is worst, so a bin-conditional
    quantile must exceed the marginal one."""
    rng = np.random.default_rng(3)
    acq = np.linspace(0.0, 10.0, 400)
    scores = np.abs(rng.normal(scale=0.2 + 0.5 * acq))
    marginal = conformal_quantile(scores, 0.10)
    thr = acquisition_bin_threshold(acq, top_fraction=0.20)
    binned, n_bin = acquisition_bin_conformal_quantile(scores, acq, thr, alpha=0.10)
    assert n_bin == 80
    assert binned > marginal

    # Marginal calibration undercovers the selected tail; the bin-conditional
    # quantile restores coverage there.
    picked = acq >= thr
    cov_marginal = float(np.mean(scores[picked] <= marginal))
    cov_binned = float(np.mean(scores[picked] <= binned))
    assert cov_marginal < 0.90 <= cov_binned


def test_query_coverage_benchmark_acquisition_scores() -> None:
    qcov = _load_script_module("_qcov_test_mod", "scripts/benchmark_query_coverage.py")
    pred = np.array([0.0, 1.0, 2.0])
    lo = np.array([-1.0, 0.0, 1.5])
    hi = np.array([1.0, 2.5, 2.5])

    assert np.allclose(qcov.acquisition_scores("greedy", pred, lo, hi, 0.0, 0.10), pred)
    assert np.allclose(
        qcov.acquisition_scores("tr_conformal_ucb", pred, lo, hi, 0.0, 0.10), pred + (hi - pred)
    )
    for ei_method in ("tr_conformal_ei", "tr_plate_qei", "conformal_selection"):
        ei = qcov.acquisition_scores(ei_method, pred, lo, hi, 0.5, 0.10)
        assert ei is not None and np.all(ei > 0.0)
        # Expected improvement increases with the prediction at equal width.
        flat = qcov.acquisition_scores(ei_method, np.array([0.0, 1.0]), np.array([-1.0, 0.0]),
                                      np.array([1.0, 2.0]), 0.5, 0.10)
        assert flat[1] > flat[0]
    # Randomized rules have no deterministic acquisition score.
    assert qcov.acquisition_scores("random", pred, lo, hi, 0.0, 0.10) is None
    assert qcov.acquisition_scores("softmax_ucb_T1.0", pred, lo, hi, 0.0, 0.10) is None
    # Abstained (infinite) intervals do not poison the score.
    inf_scores = qcov.acquisition_scores(
        "tr_conformal_ucb", pred, np.array([-np.inf, 0.0, 1.5]), np.array([np.inf, 2.5, 2.5]), 0.0, 0.10
    )
    assert np.all(np.isfinite(inf_scores))


def test_query_coverage_arms_only_change_intervals_not_picks() -> None:
    """The selection-aware arms recalibrate the same picks: same labels, same centers."""
    qcov = _load_script_module("_qcov_arms_mod", "scripts/benchmark_query_coverage.py")
    rng = np.random.default_rng(7)
    n, d = 160, 24
    X = (rng.random((n, d)) < 0.3).astype(np.float64)
    y = X[:, :4].sum(axis=1) * 2.0 + rng.normal(scale=0.5, size=n)
    ds = {"id": "synthetic", "X": X, "y": y, "fracs": (0.25, 0.45, 0.15, 0.15), "bounds": (-20.0, 20.0)}

    run = qcov.run_method(ds, "greedy", seed=0, rounds=2, B=4)
    recs = run["records"]
    assert len(recs) == 8
    for rec in recs:
        for arm in ("acq_mondrian", "sel_cond"):
            assert f"{arm}_lo" in rec and f"{arm}_hi" in rec
            if math.isfinite(rec[f"{arm}_lo"]) and math.isfinite(rec[f"{arm}_hi"]):
                # Same pick, same center: only the half-width is recalibrated.
                assert 0.5 * (rec[f"{arm}_lo"] + rec[f"{arm}_hi"]) == pytest.approx(
                    0.5 * (rec["lo"] + rec["hi"]), abs=1e-6
                )
            assert rec[f"{arm}_hi"] >= rec[f"{arm}_lo"]
    assert set(run["calibration_bin_sizes"]) == {"acq_mondrian", "sel_cond"}

    summary = qcov.summarize([run], rounds=2)
    for arm in ("acq_mondrian", "sel_cond"):
        assert set(summary[f"{arm}_cumulative"]) >= {"coverage", "median_width", "infinite_fraction"}
        assert len(summary[f"{arm}_per_round_coverage"]) == 2
        assert summary[f"{arm}_min_calibration_bin_size"] >= 1

    # Randomized arms carry no selection-aware columns.
    rnd = qcov.run_method(ds, "random", seed=0, rounds=1, B=4)
    assert rnd["calibration_bin_sizes"] == {}
    assert "acq_mondrian_lo" not in rnd["records"][0]


def test_committed_query_coverage_reports_selection_aware_arms() -> None:
    payload = json.loads((RESULTS_DIR / "query_coverage_campaign.json").read_text(encoding="utf-8"))
    assert 46 in payload["issues"]
    gate = payload["selection_aware_gate"]
    assert {"acq_mondrian", "sel_cond"} <= set(gate)
    for ds_id, methods in payload["datasets"].items():
        for m_name in ("greedy", "tr_conformal_ucb", "tr_plate_qei", "conformal_selection"):
            blk = methods[m_name]
            for arm in ("acq_mondrian", "sel_cond"):
                assert f"{arm}_cumulative" in blk, f"{ds_id}/{m_name} is missing the {arm} arm"
                assert len(blk[f"{arm}_per_round_coverage"]) == payload["rounds"]
                # The arms recalibrate exactly the picks the uncorrected interval covered.
                assert blk[f"{arm}_cumulative"]["n"] == blk["cumulative"]["n"]
                assert blk[f"{arm}_min_calibration_bin_size"] >= 1
        # The randomized arms keep the FCS column and carry no selection-aware arms.
        assert "fcs_cumulative" in methods["softmax_ucb_T1.0"]
        assert "acq_mondrian_cumulative" not in methods["random"]


def test_readme_documents_direct_arylation_query_coverage() -> None:
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    payload = json.loads((RESULTS_DIR / "query_coverage_campaign.json").read_text(encoding="utf-8"))
    assert "query_coverage_campaign.json" in readme
    da = payload["datasets"]["direct_arylation_shields"]["tr_plate_qei"]
    assert f"{da['cumulative']['coverage']:.4f}" in readme
    gate = payload["selection_aware_gate"]
    if gate["documented_as_known_limitation"]:
        assert "Known limitation" in readme


# ---------------------------------------------------------------------------
# Issue #47: campaign verdicts and non-saturating metrics
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def camp_mod() -> Any:
    return _load_script_module("_camp_test_mod", "scripts/benchmark_campaign.py")


def test_sign_test_pvalue_known_values(camp_mod: Any) -> None:
    assert camp_mod.sign_test_pvalue(0, 0) == 1.0
    assert camp_mod.sign_test_pvalue(5, 5) == 1.0
    assert camp_mod.sign_test_pvalue(10, 0) == pytest.approx(2.0 / 1024.0, abs=1e-6)
    assert camp_mod.sign_test_pvalue(9, 1) == pytest.approx(2.0 * 11.0 / 1024.0, abs=1e-6)
    assert camp_mod.sign_test_pvalue(0, 10) == camp_mod.sign_test_pvalue(10, 0)
    assert camp_mod.sign_test_pvalue(1, 0) == 1.0


def test_summarize_seed_history_metrics(camp_mod: Any) -> None:
    history = [
        {"round": 1, "simple_regret": 2.0, "round_acquired_y": [1.0, 9.0]},
        {"round": 2, "simple_regret": 1.0, "round_acquired_y": [5.0, 6.0]},
        {"round": 3, "simple_regret": 0.0, "round_acquired_y": [10.0, 2.0]},
    ]
    out = camp_mod.summarize_seed_history(history, rounds=3, top1_cutoff=9.5, top3_cutoff=5.5, maximize=True)
    assert out["auc_simple_regret"] == pytest.approx(1.0)
    assert out["first_hit_round"] == 3
    assert out["first_hit_round_censored"] == 3.0
    assert out["cumulative_top1pct_hits"] == 1
    assert out["cumulative_top3pct_hits"] == 3

    never = [{"round": r, "simple_regret": 1.0, "round_acquired_y": [0.0]} for r in (1, 2, 3)]
    out_never = camp_mod.summarize_seed_history(never, rounds=3, top1_cutoff=9.5, top3_cutoff=5.5, maximize=True)
    assert out_never["first_hit_round"] is None
    assert out_never["first_hit_round_censored"] == 4.0

    # Minimization datasets count hits below the low-percentile cutoffs.
    mini = [{"round": 1, "simple_regret": 0.5, "round_acquired_y": [0.1, 7.0]}]
    out_min = camp_mod.summarize_seed_history(mini, rounds=1, top1_cutoff=0.2, top3_cutoff=1.0, maximize=False)
    assert out_min["cumulative_top1pct_hits"] == 1
    assert out_min["cumulative_top3pct_hits"] == 1


def _fake_summary(method: str, regret: float, auc: float, ood: float, sd: float = 0.0) -> dict[str, Any]:
    return {
        "method": method,
        "final_simple_regret": {"mean": regret, "sd": sd},
        "auc_simple_regret": {"mean": auc, "sd": sd},
        "final_cumulative_ood_fraction": {"mean": ood, "sd": 0.0},
        "final_best_so_far": {"mean": 1.0, "sd": 0.0},
        "first_hit_round_censored": {"mean": 3.0, "sd": 0.0},
        "cumulative_top1pct_hits": {"mean": 1.0, "sd": 0.0},
        "cumulative_top3pct_hits": {"mean": 2.0, "sd": 0.0},
        "n_seeds_reached_pool_optimum": 5,
        "rounds": [{"round": 1, "best_so_far": {"mean": 0.5, "sd": 0.0}}],
    }


def test_exact_regret_tie_names_no_winner(camp_mod: Any) -> None:
    """A tie must not be resolved by the OOD fraction, which trust-region arms win by construction."""
    summaries = {
        "greedy": _fake_summary("greedy", 0.0, 0.5, 0.25),
        "tr_conformal_ucb": _fake_summary("tr_conformal_ucb", 0.0, 0.7, 0.0),
        "random": _fake_summary("random", 3.0, 3.0, 0.4),
    }
    verdict = camp_mod.resolve_regret_verdicts(summaries, n_seeds=10)
    assert verdict["lowest_mean_regret_method"] is None
    assert verdict["final_regret_is_tied"] is True
    assert verdict["tied_lowest_mean_regret_methods"] == ["greedy", "tr_conformal_ucb"]
    # The tied set is not repeated in the within-1-SE list.
    assert "greedy" not in verdict["methods_within_1se_of_best_regret"]
    assert "tr_conformal_ucb" not in verdict["methods_within_1se_of_best_regret"]
    # AUC regret still separates the two.
    assert verdict["lowest_mean_auc_regret_method"] == "greedy"
    assert verdict["lowest_regret_trust_region_safe_method"] == "tr_conformal_ucb"

    payload = {
        "n_seeds": 10,
        "rounds": 6,
        "batch_size": 8,
        "datasets": [
            {
                "dataset_id": "ds",
                "target_unit": "yield_pct",
                "objective_direction": "maximize",
                "methods": summaries,
                **verdict,
            }
        ],
        "trust_region_regret_claim": camp_mod.trust_region_regret_claim(
            [{"dataset_id": "ds", "trust_region_methods_beating_greedy_auc_regret": []}]
        ),
    }
    md = camp_mod.render_campaign_markdown(payload)
    assert "Lowest mean final simple regret: **tie** between `greedy`, `tr_conformal_ucb`" in md
    # No verdict line names a single lowest-regret method.
    assert not [ln for ln in md.splitlines() if ln.startswith("- Lowest mean final simple regret: **`")]
    assert "AUC Regret" in md and "Top-3% Hits" in md


def test_unique_lowest_regret_is_still_named(camp_mod: Any) -> None:
    summaries = {
        "greedy": _fake_summary("greedy", 0.5, 0.9, 0.25),
        "tr_conformal_ucb": _fake_summary("tr_conformal_ucb", 0.1, 0.4, 0.0),
    }
    verdict = camp_mod.resolve_regret_verdicts(summaries, n_seeds=10)
    assert verdict["lowest_mean_regret_method"] == "tr_conformal_ucb"
    assert verdict["final_regret_is_tied"] is False


def test_paired_sign_tests_are_attached(camp_mod: Any) -> None:
    summaries = {
        "greedy": _fake_summary("greedy", 0.5, 1.0, 0.25),
        "tr_conformal_ucb": _fake_summary("tr_conformal_ucb", 0.5, 0.5, 0.0),
    }
    seed_metrics = {
        "greedy": [{"auc_simple_regret": 1.0} for _ in range(10)],
        "tr_conformal_ucb": [{"auc_simple_regret": 0.5} for _ in range(10)],
    }
    camp_mod.add_paired_sign_tests(summaries, seed_metrics)
    blk = summaries["tr_conformal_ucb"]["paired_sign_test_vs_greedy_auc_regret"]
    assert blk["seeds_better_than_greedy"] == 10
    assert blk["seeds_worse_than_greedy"] == 0
    assert blk["beats_greedy"] is True
    assert blk["p_value"] == pytest.approx(2.0 / 1024.0, abs=1e-6)
    assert "paired_sign_test_vs_greedy_auc_regret" not in summaries["greedy"]


def test_trust_region_claim_requires_two_of_three_datasets(camp_mod: Any) -> None:
    losing = [
        {"dataset_id": f"ds{i}", "trust_region_methods_beating_greedy_auc_regret": []} for i in range(3)
    ]
    claim = camp_mod.trust_region_regret_claim(losing)
    assert claim["lowest_regret_claim_supported"] is False
    assert "zero out-of-domain picks at no regret cost" in claim["statement"]
    assert "does **not** have the lowest" in claim["statement"]

    winning = [
        {"dataset_id": "ds0", "trust_region_methods_beating_greedy_auc_regret": ["tr_conformal_ucb"]},
        {"dataset_id": "ds1", "trust_region_methods_beating_greedy_auc_regret": ["tr_conformal_ei"]},
        {"dataset_id": "ds2", "trust_region_methods_beating_greedy_auc_regret": []},
    ]
    claim_win = camp_mod.trust_region_regret_claim(winning)
    assert claim_win["lowest_regret_claim_supported"] is True
    assert claim_win["datasets_with_trust_region_auc_win"] == 2


def test_campaign_history_records_acquired_labels() -> None:
    from lab_decide import fit_and_calibrate  # noqa: F401  (import kept close to the campaign call)
    from lab_decide.acquisition import run_sequential_bo_campaign

    rng = np.random.default_rng(0)
    n = 140
    X = rng.normal(size=(n, 6))
    y = X[:, 0] * 2.0 + rng.normal(scale=0.3, size=n)
    idx = np.arange(n)
    hist = run_sequential_bo_campaign(
        X, y, train_idx=idx[:60], pool_idx=idx[60:120], cal_idx=idx[120:], method="greedy",
        rounds=2, batch_size=4, seed=0,
    )
    assert len(hist) == 2
    for row in hist:
        assert len(row["round_acquired_y"]) == row["n_acquired_batch"]
        assert all(isinstance(v, float) for v in row["round_acquired_y"])
    assert max(hist[0]["round_acquired_y"]) <= hist[0]["best_so_far"]


def test_committed_campaign_benchmark_contract(camp_mod: Any) -> None:
    payload = json.loads((RESULTS_DIR / "campaign_benchmark.json").read_text(encoding="utf-8"))
    assert payload["schema_version"] == "lab-decide-campaign-benchmark/v2"
    claim = payload["trust_region_regret_claim"]
    assert "statement" in claim and claim["statement"]
    for ds in payload["datasets"]:
        tied = ds["tied_lowest_mean_regret_methods"]
        # No single winner is reported when two or more arms share the mean final regret.
        assert (ds["lowest_mean_regret_method"] is None) == (len(tied) > 1)
        assert ds["final_regret_is_tied"] == (len(tied) > 1)
        assert not set(tied) & set(ds["methods_within_1se_of_best_regret"])
        # Small starting train fraction, so final regret is not saturated at zero.
        assert ds["split_fractions"][0] <= 0.06
        for m_name, m_blk in ds["methods"].items():
            for key in ("auc_simple_regret", "cumulative_top1pct_hits", "cumulative_top3pct_hits",
                        "first_hit_round_censored"):
                assert key in m_blk, f"{ds['dataset_id']}/{m_name} is missing {key}"
            assert m_blk["n_seeds_reached_pool_optimum"] <= ds["n_seeds"]
            if m_name != "greedy":
                sign = m_blk["paired_sign_test_vs_greedy_auc_regret"]
                assert sign["seeds_better_than_greedy"] + sign["seeds_worse_than_greedy"] + sign["seeds_tied"] == ds["n_seeds"]
                assert 0.0 <= sign["p_value"] <= 1.0


def test_readme_campaign_verdicts_match_json() -> None:
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    payload = json.loads((RESULTS_DIR / "campaign_benchmark.json").read_text(encoding="utf-8"))
    assert payload["trust_region_regret_claim"]["statement"].replace("**", "") in readme.replace("**", "")
    for ds in payload["datasets"]:
        if ds["final_regret_is_tied"]:
            tied = ", ".join(f"`{t}`" for t in ds["tied_lowest_mean_regret_methods"])
            assert f"Lowest mean final simple regret: **tie** between {tied}" in readme
        else:
            assert f"Lowest mean final simple regret: **`{ds['lowest_mean_regret_method']}`**" in readme


# ---------------------------------------------------------------------------
# Issue #48: README drift check in CI, and every result file rendered
# ---------------------------------------------------------------------------


def test_readme_is_byte_for_byte_synchronized() -> None:
    sync = _load_script_module("_sync_readme_mod", "scripts/sync_readme.py")
    expected = sync.build_readme_text()
    actual = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert actual == expected, "README.md is out of sync; run python scripts/sync_readme.py"


def test_every_committed_result_file_is_referenced_in_readme() -> None:
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    result_files = sorted(p.name for p in RESULTS_DIR.glob("*.json"))
    assert len(result_files) >= 6
    for name in result_files:
        assert f"results/{name}" in readme, f"results/{name} is not referenced in README.md"


def test_sync_readme_reads_every_result_file() -> None:
    source = (REPO_ROOT / "scripts" / "sync_readme.py").read_text(encoding="utf-8")
    for path in sorted(RESULTS_DIR.glob("*.json")):
        assert path.name in source, f"scripts/sync_readme.py does not render {path.name}"


def test_sync_readme_check_detects_drift(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sync = _load_script_module("_sync_drift_mod", "scripts/sync_readme.py")
    readme_path = REPO_ROOT / "README.md"
    original = readme_path.read_text(encoding="utf-8")
    backup = tmp_path / "README.md"
    backup.write_text(original, encoding="utf-8")
    monkeypatch.setattr("sys.argv", ["sync_readme.py", "--check"])
    try:
        readme_path.write_text(original + "\ndrift\n", encoding="utf-8", newline="\n")
        assert sync.main() == 1
    finally:
        readme_path.write_text(backup.read_text(encoding="utf-8"), encoding="utf-8", newline="\n")
    assert sync.main() == 0


def test_ci_runs_readme_drift_check_and_benchmark_smoke() -> None:
    workflow = (REPO_ROOT / ".github" / "workflows" / "demo.yml").read_text(encoding="utf-8")
    assert "python scripts/sync_readme.py --check" in workflow
    assert "scripts/benchmark_conformal_selection.py" in workflow
    assert "--datasets esol_delaney" in workflow


def test_benchmark_render_functions_cover_the_new_result_files() -> None:
    sel = _load_script_module("_sel_render_mod", "scripts/benchmark_conformal_selection.py")
    qcov = _load_script_module("_qcov_render_mod", "scripts/benchmark_query_coverage.py")
    formal = _load_script_module("_formal_render_mod", "benchmarks/formal_molecular_discovery_bench.py")

    sel_md = sel.render_conformal_selection_markdown(
        json.loads((RESULTS_DIR / "conformal_selection_power.json").read_text(encoding="utf-8"))
    )
    qcov_md = qcov.render_query_coverage_markdown(
        json.loads((RESULTS_DIR / "query_coverage_campaign.json").read_text(encoding="utf-8"))
    )
    formal_md = formal.render_formal_discovery_markdown(
        json.loads((RESULTS_DIR / "formal_molecular_discovery.json").read_text(encoding="utf-8"))
    )
    assert "results/conformal_selection_power.json" in sel_md
    assert "results/query_coverage_campaign.json" in qcov_md
    assert "results/formal_molecular_discovery.json" in formal_md
    for md in (sel_md, qcov_md, formal_md):
        assert md == md.rstrip()
        assert md.count("|---") >= 1


@pytest.mark.skipif(
    not HAS_RDKIT, reason="RDKit required for Morgan fingerprints on ESOL"
)
def test_conformal_selection_benchmark_dataset_filter() -> None:
    sel = _load_script_module("_sel_filter_mod", "scripts/benchmark_conformal_selection.py")
    loaded = sel.load_benchmark_datasets(["esol_delaney"])
    assert [d["id"] for d in loaded] == ["esol_delaney"]
    assert loaded[0]["X"].shape[0] == loaded[0]["y"].shape[0]
    with pytest.raises(ValueError):
        sel.load_benchmark_datasets(["not_a_dataset"])


@pytest.mark.skipif(
    not HAS_RDKIT, reason="RDKit required for Morgan fingerprints on ESOL"
)
def test_query_coverage_benchmark_dataset_filter() -> None:
    qcov = _load_script_module("_qcov_filter_mod", "scripts/benchmark_query_coverage.py")
    loaded = qcov.datasets(["esol_delaney"])
    assert [d["id"] for d in loaded] == ["esol_delaney"]
