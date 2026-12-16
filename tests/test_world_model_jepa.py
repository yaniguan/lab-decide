"""Unit and Leave-Group-Out (LOAO) integration tests for `lab_decide.world_model_jepa`."""
from __future__ import annotations

import dataclasses
import sys
from typing import Any

import numpy as np
import pytest

import lab_decide
import lab_decide.chemistry as chem_mod
import lab_decide.world_model_jepa as wm_mod
from lab_decide.world_model_jepa import (
    AUNP_LEAKAGE_COLUMNS,
    BUNDLED_AUNP_CAMPAIGN_CSV,
    BUNDLED_DELANEY_CSV,
    BUNDLED_THINFILM_CAMPAIGN_CSV,
    DELANEY_LEAKAGE_COLUMNS,
    SUPPORTED_JEPA_DATASETS,
    THINFILM_LEAKAGE_COLUMNS,
    CampaignJEPA,
    CampaignJEPASpec,
    TrainOnlyRobustScaler,
    check_analytical_gradients_max_rel_error,
    deterministic_smiles_scaffold_key,
    effective_rank,
    evaluate_loao_world_model_benchmark,
    load_bundled_campaign_jepa_dataset,
    partition_loao_groups,
    read_comment_stripped_csv_rows,
    run_all_bundled_jepa_benchmarks,
    smiles_shingle_kmer_counts,
)


@pytest.fixture(scope="module")
def loao_suite_report() -> dict[str, Any]:
    """Run real 3-dataset LOAO benchmark once for fast (<15s) end-to-end verification."""
    return run_all_bundled_jepa_benchmarks(seed=0)


def test_immutable_campaign_jepa_spec_and_validation() -> None:
    spec = CampaignJEPASpec()
    with pytest.raises(dataclasses.FrozenInstanceError):
        spec.d_model = 64  # type: ignore[misc]

    with pytest.raises(ValueError, match="divisible by n_heads"):
        CampaignJEPASpec(d_model=30, n_heads=4)
    with pytest.raises(ValueError, match="ema_tau"):
        CampaignJEPASpec(ema_tau=1.0)
    with pytest.raises(ValueError, match="mask_ratio"):
        CampaignJEPASpec(mask_ratio=0.98)
    with pytest.raises(ValueError, match="conformal_alpha"):
        CampaignJEPASpec(conformal_alpha=0.0)
    with pytest.raises(ValueError, match="lr"):
        CampaignJEPASpec(lr=-1e-3)


def test_analytical_numpy_gradients_match_finite_differences() -> None:
    rel_err = check_analytical_gradients_max_rel_error(seed=0, eps=1e-6)
    assert rel_err < 1e-4, f"Expected analytical vs finite-difference error < 1e-4, got {rel_err}"


def test_comment_stripped_csv_loaders_and_strict_leakage_exclusion() -> None:
    # Verify raw CSVs with leading '#' provenance comment lines parse cleanly
    aunp_rows = read_comment_stripped_csv_rows(BUNDLED_AUNP_CAMPAIGN_CSV)
    tf_rows = read_comment_stripped_csv_rows(BUNDLED_THINFILM_CAMPAIGN_CSV)
    del_rows = read_comment_stripped_csv_rows(BUNDLED_DELANEY_CSV)
    assert len(aunp_rows) == 119
    assert len(tf_rows) == 72
    assert len(del_rows) == 1128

    aunp_ds = load_bundled_campaign_jepa_dataset("sdl_aunp")
    tf_ds = load_bundled_campaign_jepa_dataset("sdl_thinfilm")
    del_ds = load_bundled_campaign_jepa_dataset("esol_delaney")

    assert len(aunp_ds.y) == 117 and aunp_ds.n_quarantined_qc == 2
    assert len(tf_ds.y) == 64 and tf_ds.n_quarantined_qc == 8
    assert len(del_ds.y) == 1123

    # Verify zero post-measurement or ESOL-predicted leakage columns enter X or controls
    assert AUNP_LEAKAGE_COLUMNS.isdisjoint(set(aunp_ds.feature_names) | set(aunp_ds.control_names))
    assert THINFILM_LEAKAGE_COLUMNS.isdisjoint(set(tf_ds.feature_names) | set(tf_ds.control_names))
    assert DELANEY_LEAKAGE_COLUMNS.isdisjoint(set(del_ds.feature_names) | set(del_ds.control_names))
    assert "ESOL predicted log solubility in mols per litre" not in del_ds.feature_names


def test_zero_group_overlap_across_loao_splits() -> None:
    for ds_id in SUPPORTED_JEPA_DATASETS:
        ds = load_bundled_campaign_jepa_dataset(ds_id)
        n = len(ds.y)
        for seed in (0, 1, 2):
            sp = partition_loao_groups(ds.group_ids, fracs=(0.60, 0.20, 0.20), seed=seed)
            assert sp.train_groups.isdisjoint(sp.calib_groups)
            assert sp.train_groups.isdisjoint(sp.test_groups)
            assert sp.calib_groups.isdisjoint(sp.test_groups)
            assert (sp.train_groups | sp.calib_groups | sp.test_groups) == frozenset(ds.group_ids)

            all_idx = np.concatenate([sp.train_idx, sp.calib_idx, sp.test_idx])
            assert len(all_idx) == n
            assert np.array_equal(np.sort(all_idx), np.arange(n, dtype=np.int64))

            tr_g_emp = {ds.group_ids[i] for i in sp.train_idx}
            ca_g_emp = {ds.group_ids[i] for i in sp.calib_idx}
            te_g_emp = {ds.group_ids[i] for i in sp.test_idx}
            assert tr_g_emp.isdisjoint(ca_g_emp)
            assert tr_g_emp.isdisjoint(te_g_emp)
            assert ca_g_emp.isdisjoint(te_g_emp)


def test_fit_only_on_train_robust_scaler_non_leakage() -> None:
    rng = np.random.default_rng(42)
    x_train = rng.normal(loc=10.0, scale=2.0, size=(80, 6))
    x_test_clean = rng.normal(loc=10.0, scale=2.0, size=(30, 6))
    x_test_outliers = x_test_clean.copy()
    x_test_outliers[0, :] = 1.0e12
    x_test_outliers[1, :] = -1.0e12

    scaler_a = TrainOnlyRobustScaler().fit(x_train)
    scaler_b = TrainOnlyRobustScaler().fit(x_train.copy())

    assert scaler_a.q25_ is not None and scaler_b.q25_ is not None
    assert scaler_a.clip_lo_ is not None and scaler_a.clip_hi_ is not None
    assert scaler_a.center_ is not None and scaler_a.scale_ is not None

    np.testing.assert_array_equal(scaler_a.q25_, scaler_b.q25_)
    np.testing.assert_array_equal(scaler_a.clip_lo_, scaler_b.clip_lo_)
    np.testing.assert_array_equal(scaler_a.clip_hi_, scaler_b.clip_hi_)
    np.testing.assert_array_equal(scaler_a.center_, scaler_b.center_)
    np.testing.assert_array_equal(scaler_a.scale_, scaler_b.scale_)

    # Verify [Q25 - 3*IQR, Q75 + 3*IQR] clipping bounds extreme OOD test corruptions cleanly
    z_outliers = scaler_a.transform(x_test_outliers)
    max_bound = (scaler_a.clip_hi_ - scaler_a.center_) / scaler_a.scale_
    min_bound = (scaler_a.clip_lo_ - scaler_a.center_) / scaler_a.scale_
    np.testing.assert_allclose(z_outliers[0], max_bound, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(z_outliers[1], min_bound, rtol=1e-12, atol=1e-12)


def test_batch_metatoken_zeroing_invariance_at_inference() -> None:
    ds = load_bundled_campaign_jepa_dataset("sdl_aunp")
    sp = partition_loao_groups(ds.group_ids, seed=0)
    spec = CampaignJEPASpec(epochs=4, d_model=16, n_heads=4, seed=0)
    model = CampaignJEPA(
        d_state=ds.X.shape[1],
        d_action=ds.controls.shape[1],
        n_platforms=4,
        spec=spec,
    ).fit(ds, sp)

    x_probe = ds.X[sp.test_idx[:8]]
    p_zero = np.zeros(len(x_probe), dtype=np.int64)
    p_two = np.full(len(x_probe), 2, dtype=np.int64)
    p_unseen = np.full(len(x_probe), 99, dtype=np.int64)

    # Active batch metatoken distinguishes campaign/platform context during training
    z_train_p0 = model.encode(x_probe, platform_ids=p_zero, inference_zero_metatoken=False)
    z_train_p2 = model.encode(x_probe, platform_ids=p_two, inference_zero_metatoken=False)
    assert float(np.max(np.abs(z_train_p0 - z_train_p2))) > 1e-4

    # Zeroing batch metatoken at inference yields exact 0.0 platform drift for OOD transfer
    z_inf_p0 = model.encode(x_probe, platform_ids=p_zero, inference_zero_metatoken=True)
    z_inf_p2 = model.encode(x_probe, platform_ids=p_two, inference_zero_metatoken=True)
    z_inf_unseen = model.encode(x_probe, platform_ids=p_unseen, inference_zero_metatoken=True)
    assert float(np.max(np.abs(z_inf_p0 - z_inf_p2))) == 0.0
    assert float(np.max(np.abs(z_inf_p0 - z_inf_unseen))) == 0.0
    np.testing.assert_allclose(np.linalg.norm(z_inf_p0, axis=-1), 1.0, atol=1e-6)


def test_sigreg_anti_collapse_effective_rank(loao_suite_report: dict[str, Any]) -> None:
    collapsed = np.ones((32, 32), dtype=np.float64)
    assert effective_rank(collapsed) == pytest.approx(1.0)

    for ds_id, rep in loao_suite_report["datasets"].items():
        erank = rep["arms"]["campaign_jepa"]["effective_rank"]
        assert erank > 5.0, f"Expected non-collapsed effective_rank > 5.0 on {ds_id}, got {erank}"


def test_real_loao_evaluation_all_three_csvs_vs_baselines(
    loao_suite_report: dict[str, Any],
) -> None:
    assert set(loao_suite_report["datasets"].keys()) == set(SUPPORTED_JEPA_DATASETS)

    for ds_id, rep in loao_suite_report["datasets"].items():
        assert rep["loao_splits"]["zero_group_overlap"] is True
        dumb = rep["arms"]["predict_mean_persistence"]
        classical = rep["arms"]["descriptor_ridge_bc"]
        jepa = rep["arms"]["campaign_jepa"]

        # Beats Predict-Mean / Persistence across representation probe & planning metrics
        assert jepa["probe_r2"] > 0.45, f"Low LOAO probe R2 on {ds_id}: {jepa['probe_r2']}"
        assert jepa["probe_r2"] > dumb["probe_r2"]
        assert jepa["probe_mae"] < dumb["probe_mae"]
        assert jepa["intent_goal_cosine"] > dumb["intent_goal_cosine"]

        # Competitive with or outperforming Classical Morgan/Stoich Descriptor + Ridge
        assert jepa["probe_r2"] >= classical["probe_r2"] - 0.02
        assert jepa["probe_mae"] <= classical["probe_mae"] * 1.02

        # Closed-loop 1-step & multi-step latent rollout + Split-Conformal test coverage
        assert jepa["rollout_1step_cosine"] > 0.72
        assert jepa["rollout_multistep_cosine"] > 0.58
        assert 0.75 <= jepa["conformal_test_coverage"] <= 1.0


def test_virtual_counterfactual_knockout_beats_dual_null_controls(
    loao_suite_report: dict[str, Any],
) -> None:
    for ds_id, rep in loao_suite_report["datasets"].items():
        jepa = rep["arms"]["campaign_jepa"]
        w2_act = jepa["counterfactual_w2_active"]
        w2_inert = jepa["counterfactual_w2_inert_null"]
        w2_rand = jepa["counterfactual_w2_random_null"]
        snr = jepa["counterfactual_snr"]

        assert w2_inert > 0.0, f"Degenerate zero inert null on {ds_id}"
        assert w2_rand > 0.0, f"Degenerate zero random-permutation null on {ds_id}"
        assert w2_act > max(w2_inert, w2_rand), (
            f"Active knockout W2 ({w2_act}) failed to beat dual nulls ({w2_inert}, {w2_rand}) on {ds_id}"
        )
        assert snr > 1.5, f"Expected counterfactual SNR > 1.5 on {ds_id}, got {snr}"
        assert jepa["beats_dual_nulls"] is True


def test_conformal_latent_cem_intent_to_doe_action_and_physical_shield(
    loao_suite_report: dict[str, Any],
) -> None:
    # 1. Verify 0.0% physical bound violation across all 3 datasets (nominal & 2.2x stress intents)
    for ds_id, rep in loao_suite_report["datasets"].items():
        jepa = rep["arms"]["campaign_jepa"]
        classical = rep["arms"]["descriptor_ridge_bc"]
        assert jepa["nominal_bound_violation_rate"] == 0.0, f"Nominal bound violation on {ds_id}"
        assert jepa["stress_bound_violation_rate"] == 0.0, f"Stress bound violation on {ds_id}"
        assert classical["stress_bound_violation_rate"] > 0.40

    # 2. Direct single-step scalar target-property Intent-to-DOE-Action verification on ThinFilm
    ds = load_bundled_campaign_jepa_dataset("sdl_thinfilm")
    sp = partition_loao_groups(ds.group_ids, seed=0)
    model = CampaignJEPA(
        d_state=ds.X.shape[1],
        d_action=ds.controls.shape[1],
        n_platforms=2,
        spec=CampaignJEPASpec(epochs=6, seed=0),
    ).fit(ds, sp)
    model.calibrate_conformal(ds, sp)

    idx0 = int(sp.test_idx[0])
    plan = model.plan_intent_to_doe_action(
        ds.X[idx0],
        ds.controls[idx0],
        ds.bounds,
        target_property=3200.0,  # high LPR polarization resistance intent (Ohm)
        use_physical_shield=True,
        seed=0,
    )
    assert plan.physical_bounds_satisfied is True
    u_prop = plan.proposed_controls
    # Verify coupled 120 mL reactor dosing conservation: Ni_M + 10*Fe_M <= 1.0
    assert float(u_prop[0] + 10.0 * u_prop[1]) <= 1.0 + 1e-6
    assert np.isfinite(plan.predicted_property)
    assert plan.conformal_error_radius > 0.0
    assert plan.to_dict()["physical_bounds_satisfied"] is True


def test_rdkit_free_execution_and_cli_json(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Simulate test-without-rdkit CI job where HAS_RDKIT is False and rdkit cannot be imported
    monkeypatch.setattr(lab_decide, "HAS_RDKIT", False)
    monkeypatch.setattr(chem_mod, "HAS_RDKIT", False)
    monkeypatch.setitem(sys.modules, "rdkit", None)

    scaf_a = deterministic_smiles_scaffold_key("Cc1ccccc1")
    scaf_b = deterministic_smiles_scaffold_key("c1ccccc1CC")
    assert scaf_a == scaf_b  # traversal-order & homolog invariant aromatic scaffold
    assert smiles_shingle_kmer_counts("CCO", n_bins=8).shape == (8,)

    rep = evaluate_loao_world_model_benchmark(
        "esol_delaney",
        spec=CampaignJEPASpec(epochs=1, cem_candidates=8, cem_iters=1, seed=0),
        seed=0,
    )
    assert rep["loao_splits"]["zero_group_overlap"] is True
    assert rep["arms"]["campaign_jepa"]["probe_r2"] > 0.45
    assert rep["arms"]["campaign_jepa"]["beats_dual_nulls"] is True
    assert rep["arms"]["campaign_jepa"]["stress_bound_violation_rate"] == 0.0

    rc = wm_mod.main(["--dataset", "sdl_thinfilm", "--epochs", "3", "--json"])
    assert rc == 0
    captured = capsys.readouterr().out
    assert '"dataset_id": "sdl_thinfilm"' in captured
