"""Unit and integration tests for Pipeline 6: SDL Closed-Loop Campaign History Pipeline."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from lab_decide.campaign_log_pipeline import (
    BUNDLED_AUNP_CSV,
    BUNDLED_THINFILM_CSV,
    SDL_CAMPAIGN_DATASETS,
    HardwareQCGateConfig,
    SDLCampaignRecord,
    assert_strictly_causal_prefix,
    audit_aunp_run_qc,
    audit_thinfilm_run_qc,
    build_causal_expanding_prefixes,
    extract_uv_vis_plasmon_features,
    load_bundled_sdl_campaign_records,
    main as cli_main,
    parse_aunp_synthesis_json,
    parse_scatterlab_campaign_table,
    parse_thinfilm_campaign_log_text,
    replay_sdl_campaign_benchmark,
    run_bundled_sdl_campaign_suite,
    verify_campaign_license,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MAX_RESOURCE_BYTES = 45 * 1024


def _load_fetch_sdl_script() -> Any:
    script_path = REPO_ROOT / "scripts" / "fetch_sdl_campaign_logs.py"
    spec = importlib.util.spec_from_file_location("_fetch_sdl_logs_mod", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_bundled_cc_by_resources_size_and_provenance_headers() -> None:
    for csv_path, expected_doi in (
        (BUNDLED_THINFILM_CSV, "10.5281/zenodo.16901298"),
        (BUNDLED_AUNP_CSV, "10.5281/zenodo.17786205"),
    ):
        assert csv_path.is_file(), f"Missing bundled SDL resource CSV: {csv_path}"
        size_b = csv_path.stat().st_size
        assert 1024 < size_b <= MAX_RESOURCE_BYTES, (
            f"Expected compact resource <= 45 KB, got {size_b} B for {csv_path}"
        )
        head_lines = csv_path.read_text(encoding="utf-8").splitlines()[:8]
        header_blob = "\n".join(head_lines)
        assert expected_doi in header_blob
        assert "CC-BY-4.0" in header_blob
        assert "SHA-256" in header_blob

    for ds_id, spec in SDL_CAMPAIGN_DATASETS.items():
        assert verify_campaign_license(spec.spdx_license, commercial_only=True) is True
        assert spec.commercial_use_ok is True
        assert spec.to_dict()["dataset_id"] == ds_id

    with pytest.raises(ValueError, match="Non-commercial"):
        verify_campaign_license("CC-BY-NC-4.0", commercial_only=True)


def test_thinfilm_raw_log_parser_and_hardware_qc_gate() -> None:
    sample_log = "\n".join(
        [
            "29-07-2025 10:06:30 - INFO - RUN 1 x 1",
            "29-07-2025 10:07:02 - INFO - Optimization Variable Values: Ni 0.237 M, Fe 0.0464 M, i_dep 7.2 mA/cm2, t_dep 463 s",
            "29-07-2025 10:07:02 - INFO - Water: 35.829 mL, Ni: 28.464 mL & Fe: 55.707 mL",
            "29-07-2025 10:07:02 - INFO - Deposition script updated successfully with i (mA/cm2) = -7.18697 -> (-2.57 mA), t = 463",
            "29-07-2025 10:07:02 - INFO - Starting withdrawal of 35.829 mL at 100 mL/min",
            "29-07-2025 10:07:24 - INFO - Withdrawal finished",
            "29-07-2025 10:07:27 - INFO - Starting infusion of 35.829 mL at 100 mL/min",
            "29-07-2025 10:07:49 - INFO - Infusion finished",
            "29-07-2025 10:47:16 - INFO - RUN 1 x 1: COMPLETED",
            "31-07-2025 14:11:13 - INFO - RUN 6 x 6",
            "31-07-2025 14:11:39 - INFO - Optimization Variable Values: Ni 0.088 M, Fe 0.012 M, i_dep 4.9 mA/cm2, t_dep 202 s",
            "31-07-2025 14:12:00 - INFO - Starting withdrawal of 40 mL at 100 mL/min",
            "31-07-2025 14:12:25 - INFO - Withdrawal finished",
            "31-07-2025 14:12:30 - INFO - Starting infusion of 40 mL at 100 mL/min",
            "31-07-2025 14:12:55 - INFO - Infusion finished",
            "31-07-2025 14:47:43 - INFO - RUN 6 x 6: COMPLETED",
            "31-07-2025 14:47:43 - INFO - Experiment was not reproducible! Model not updated.",
        ]
    )
    parsed = parse_thinfilm_campaign_log_text(sample_log, campaign_id="campaign_test")
    assert len(parsed) == 2
    assert parsed[0]["Ni_M"] == pytest.approx(0.237)
    assert parsed[0]["i_dep_mA_cm2"] == pytest.approx(7.187)
    assert parsed[0]["pump_withdrawal_s"] == pytest.approx(22.0)
    assert parsed[0]["pump_infusion_s"] == pytest.approx(22.0)
    assert parsed[0]["controller_reproducible"] is True
    assert parsed[1]["controller_reproducible"] is False

    # Bundled real Thin-Film dataset must quarantine all 8 Campaign 2 rail-saturation runs
    tf_recs = load_bundled_sdl_campaign_records("sdl_thinfilm_16901298")
    assert len(tf_recs) == 72
    quarantined = [r for r in tf_recs if not r.qc_passed]
    assert len(quarantined) == 8
    quarantined_ids = {r.run_id for r in quarantined}
    assert quarantined_ids == {
        "RUN_47",
        "RUN_52",
        "RUN_58",
        "RUN_61",
        "RUN_64",
        "RUN_66",
        "RUN_67",
        "RUN_72",
    }
    for r in quarantined:
        assert "POTENTIOSTAT_RAIL_SATURATION" in r.qc_flags
        assert "CONTROLLER_NON_REPRODUCIBLE" in r.qc_flags


def test_aunp_json_uv_vis_parser_and_qc_gate() -> None:
    wl = np.linspace(250.0, 860.0, 611)
    # Synthesize realistic transverse (522 nm) + strong longitudinal (755 nm) AuNR LSPR spectrum
    absorb = (
        0.04
        + 0.28 * np.exp(-0.5 * ((wl - 522.0) / 22.0) ** 2)
        + 1.12 * np.exp(-0.5 * ((wl - 755.0) / 38.0) ** 2)
    )
    feats = extract_uv_vis_plasmon_features(wl, absorb)
    assert feats["spectrum_valid"] is True
    assert feats["plasmon_detected"] is True
    assert abs(feats["plasmon_lambda_max_nm"] - 755.0) <= 2.5
    assert feats["plasmon_peak_abs"] == pytest.approx(1.16, abs=0.05)
    assert 60.0 <= feats["plasmon_fwhm_nm"] <= 125.0

    mock_json = {
        "metadata": {
            "jobStatus": "1/5:DB-->store in DB",
            "temperature": 25,
            "humidity": "68%",
            "jobSubmitTime": "2025-03-10 10:00:00",
            "jobStartTime": "2025-03-10 10:00:02",
            "jobWaitingTime(sec)": 2.0,
            "jobFinishTime": "2025-03-10 11:40:02",
            "jobTurnAroundTime(sec)": 6000.0,
        },
        "algorithm": {
            "surrogateModel": "GPC",
            "utilityType": "active",
            "sampling_method": "latin",
        },
        "process": {
            "Synthesis": [
                {
                    "Module": "BatchSynthesis",
                    "Data": [
                        {"Task": "BatchSynthesis_Heat", "Data": {"Temperature": {"Value": 30}, "Device": {"Stirrer_0": {"Temperature": 25}}}},
                        {"Task": "BatchSynthesis_Stir", "Data": {"StirRate": {"Value": 800}}},
                        {"Task": "BatchSynthesis_AddSolution", "Data": {"Solution": "gold", "Volume": 400.0}},
                        {"Task": "BatchSynthesis_AddSolution", "Data": {"Solution": "AgNO3", "Volume": 80.0}},
                        {"Task": "BatchSynthesis_AddSolution", "Data": {"Solution": "HCl", "Volume": 150.0}},
                        {"Task": "BatchSynthesis_AddSolution", "Data": {"Solution": "AscorbicAcid", "Volume": {"Value": 80}}},
                        {"Task": "BatchSynthesis_AddSolution", "Data": {"Solution": "goldSeed", "Volume": 2000.0}},
                        {"Task": "BatchSynthesis_Mix", "Data": {"Time": {"Value": 90}}},
                    ],
                }
            ]
        },
        "result": {
            "UV_GetAbs": {
                "Data": {
                    "Name": "C:/Data/20250310_114002_Abs_AgNP.json",
                    "Wavelength": wl.tolist(),
                    "RawSpectrum": absorb.tolist(),
                    "lambdamax": 0.0,
                    "intensity": 0.0,
                }
            }
        },
    }
    row = parse_aunp_synthesis_json(mock_json, source_file="21.json", source_split="train_al")
    assert row["qc_passed"] is True
    assert row["gold_uL"] == 400.0
    assert abs(row["plasmon_lambda_max_nm"] - 755.0) <= 2.5

    # Inject detector saturation + queue stall + aborted status -> quarantined by Stage 2 QC Gate
    bad_row = dict(row, vis_max_abs=4.1, queue_wait_s=25_000.0, job_status="ABORTED_BY_ROBOT")
    qc_ok, qc_flags = audit_aunp_run_qc(bad_row, HardwareQCGateConfig())
    assert qc_ok is False
    assert "JOB_STATUS_ABORTED_OR_ERROR" in qc_flags
    assert "SPECTROMETER_DETECTOR_SATURATION" in qc_flags
    assert "EXCESSIVE_QUEUE_STALL_SEED_AGING" in qc_flags


def test_strictly_causal_expanding_prefixes_zero_leakage() -> None:
    aunp_recs = load_bundled_sdl_campaign_records("sdl_aunp_17786205")
    assert len(aunp_recs) == 119

    prefixes = build_causal_expanding_prefixes(
        aunp_recs, min_history=30, step_size=20, min_pool=15, quarantine_qc_failures=True
    )
    assert len(prefixes) >= 4
    prev_hist_size = 0
    for p in prefixes:
        assert p.cutoff_timestamp <= p.next_pool_timestamp
        assert set(p.history_run_ids).isdisjoint(set(p.pool_run_ids))
        assert len(p.history_run_ids) > prev_hist_size
        prev_hist_size = len(p.history_run_ids)

    # Deliberately violate temporal causality and verify fail-closed ValueError
    future_rec = aunp_recs[-1]
    past_rec = aunp_recs[0]
    with pytest.raises(ValueError, match="Temporal causality violation"):
        assert_strictly_causal_prefix([future_rec], [past_rec])


def test_scatterlab_generic_parser_and_counterfactual_replay_suite(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    rows = []
    for idx in range(1, 46):
        x0 = float(rng.uniform(0.0, 1.0))
        x1 = float(rng.uniform(0.0, 1.0))
        aborted = idx == 17
        sat = idx == 29
        y = 9999.0 if sat else float(2.5 * np.exp(-((x0 - 0.7) ** 2 + (x1 - 0.3) ** 2) / 0.12))
        rows.append(
            {
                "run_id": f"SL_{idx:03d}",
                "campaign_id": "scatterlab_demo",
                "iteration": idx,
                "timestamp": f"2026-04-01T12:{idx:02d}:00",
                "param_0": round(x0, 4),
                "param_1": round(x1, 4),
                "objective": round(y, 5),
                "aborted": aborted,
                "sensor_saturated": sat,
                "turnaround_s": 95.0,
            }
        )
    jsonl_path = tmp_path / "scatterlab_campaign.jsonl"
    jsonl_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    slab_recs = parse_scatterlab_campaign_table(jsonl_path)
    assert len(slab_recs) == 45
    assert sum(1 for r in slab_recs if not r.qc_passed) == 2

    slab_rep = replay_sdl_campaign_benchmark(
        slab_recs,
        surrogate="gbdt",
        min_history=20,
        step_size=10,
        min_pool=8,
        batch_size=4,
    )
    assert slab_rep["n_qc_quarantined"] == 2
    assert slab_rep["policy_summary"]["tr_conformal_ucb"]["mean_selected_ood_fraction"] == 0.0

    # End-to-end bundled replay suite & QC Gate ablation on real Zenodo campaigns
    suite = run_bundled_sdl_campaign_suite(batch_size=5, seed=0)
    tf_rep = suite["datasets"]["sdl_thinfilm_16901298"]
    aunp_rep = suite["datasets"]["sdl_aunp_17786205"]
    ablation = suite["qc_gate_ablation_thinfilm_campaign2"]

    assert tf_rep["policy_summary"]["tr_conformal_ucb"]["mean_simple_regret"] < (
        tf_rep["policy_summary"]["random"]["mean_simple_regret"]
    )
    assert aunp_rep["policy_summary"]["tr_conformal_ucb"]["mean_simple_regret"] < (
        aunp_rep["policy_summary"]["random"]["mean_simple_regret"]
    )
    assert aunp_rep["mean_cov_in"] >= 0.85
    assert ablation["with_qc_gate_mae_all"] * 100.0 < ablation["without_qc_gate_mae_all"]


def test_cli_entrypoints_and_fetch_script_list(capsys: pytest.CaptureFixture[str]) -> None:
    rc_list = cli_main(["--list-datasets", "--json"])
    assert rc_list == 0
    listed = json.loads(capsys.readouterr().out)
    assert len(listed) == 3

    rc_tf = cli_main(["--dataset", "sdl_thinfilm_16901298", "--json"])
    assert rc_tf == 0
    tf_out = json.loads(capsys.readouterr().out)
    assert tf_out["dataset_id"] == "sdl_thinfilm_16901298"
    assert tf_out["n_qc_quarantined"] == 8

    fetch_mod = _load_fetch_sdl_script()
    rc_fetch_list = fetch_mod.main(["--list", "--json"])
    assert rc_fetch_list == 0
    fetch_listed = json.loads(capsys.readouterr().out)
    assert {item["dataset_id"] for item in fetch_listed} == set(SDL_CAMPAIGN_DATASETS.keys())
