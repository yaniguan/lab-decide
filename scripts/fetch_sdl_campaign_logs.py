"""Fetch, SHA-256 verify, and extract compact CC-BY-4.0 SDL closed-loop campaign tables.

Downloads or reads cached Zenodo archives for:
- `sdl_thinfilm_16901298` (`10.5281/zenodo.16901298`, `CC-BY-4.0`, `Experiment_Data.zip`)
- `sdl_aunp_17786205` (`10.5281/zenodo.17786205`, `CC-BY-4.0`, `TrainSet_withAL.zip` + `eval_set.zip`)

Raw `.zip` archives (`> 500 KB`) are stored strictly in gitignored `data/sdl_logs/` (never committed),
while compact (`<= 45 KB`) extracted campaign telemetry tables with full DOI + `CC-BY-4.0` provenance
headers are written to `src/lab_decide/resources/sdl_thinfilm_campaign.csv` and
`src/lab_decide/resources/sdl_aunp_campaign.csv`.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import sys
import urllib.request
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = str(REPO_ROOT / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from lab_decide.campaign_log_pipeline import (  # noqa: E402
    AUNP_EVAL_ZENODO_SHA256,
    AUNP_TRAIN_ZENODO_SHA256,
    BUNDLED_AUNP_CSV,
    BUNDLED_THINFILM_CSV,
    SDL_CAMPAIGN_DATASETS,
    THINFILM_ZENODO_SHA256,
    SDLCampaignRecord,
    parse_aunp_sdl_archives,
    parse_thinfilm_sdl_archive,
    run_bundled_sdl_campaign_suite,
)

DEFAULT_SDL_CACHE_DIR = REPO_ROOT / "data" / "sdl_logs"
MAX_RESOURCE_CSV_BYTES = 45 * 1024

ZENODO_ARCHIVE_FILENAMES: dict[str, tuple[str, str]] = {
    "thinfilm": (
        "16901298_Experiment_Data.zip",
        "https://zenodo.org/api/records/16901298/files/Experiment_Data.zip/content",
    ),
    "aunp_train": (
        "17786205_TrainSet_withAL.zip",
        "https://zenodo.org/api/records/17786205/files/TrainSet_withAL.zip/content",
    ),
    "aunp_eval": (
        "17786205_eval_set.zip",
        "https://zenodo.org/api/records/17786205/files/eval_set.zip/content",
    ),
}

ZENODO_ARCHIVE_SHA256: dict[str, str] = {
    "thinfilm": THINFILM_ZENODO_SHA256,
    "aunp_train": AUNP_TRAIN_ZENODO_SHA256,
    "aunp_eval": AUNP_EVAL_ZENODO_SHA256,
}


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def ensure_zenodo_archive(
    key: str,
    *,
    cache_dir: Path,
    timeout: float = 90.0,
    force: bool = False,
) -> Path:
    """Resolve or atomically download a SHA-256-verified Zenodo archive into gitignored cache."""
    fname, url = ZENODO_ARCHIVE_FILENAMES[key]
    expected_sha = ZENODO_ARCHIVE_SHA256[key]
    dest = cache_dir / fname

    if dest.is_file() and not force:
        actual = compute_sha256(dest)
        if actual.lower() == expected_sha.lower():
            return dest
        dest.unlink(missing_ok=True)

    cache_dir.mkdir(parents=True, exist_ok=True)
    part = cache_dir / f"{fname}.part.{os.getpid()}"
    req = urllib.request.Request(url, headers={"User-Agent": "lab-decide-sdl-fetcher/0.2.0"})
    hasher = hashlib.sha256()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp, part.open("wb") as out:
            while True:
                chunk = resp.read(65536)
                if not chunk:
                    break
                hasher.update(chunk)
                out.write(chunk)
        digest = hasher.hexdigest()
        if digest.lower() != expected_sha.lower():
            raise ValueError(
                f"SHA-256 mismatch for {fname}: expected {expected_sha}, got {digest}"
            )
        os.replace(part, dest)
        return dest
    except Exception:
        part.unlink(missing_ok=True)
        raise


def write_thinfilm_resource_csv(records: Sequence[SDLCampaignRecord], out_path: Path) -> int:
    """Write compact `CC-BY-4.0` Thin-Film SDL campaign table with provenance header (`<= 45 KB`)."""
    header_comments = [
        "# Dataset: Optimization of Thin Alloy Films in a Self-Driving Lab",
        "# Source DOI: https://doi.org/10.5281/zenodo.16901298",
        "# License: CC-BY-4.0 (https://creativecommons.org/licenses/by/4.0/)",
        f"# Source Archive SHA-256 (Experiment_Data.zip): {THINFILM_ZENODO_SHA256}",
        "# Extracted Telemetry: LOG_Campaign1.txt, LOG_Campaign2.txt, CPs/RUN_01..72, LPRs/RUN_01..72",
    ]
    columns = [
        "run_id",
        "campaign_id",
        "iteration",
        "timestamp",
        "grid_x",
        "grid_y",
        "Ni_M",
        "Fe_M",
        "i_dep_mA_cm2",
        "t_dep_s",
        "water_mL",
        "ni_vol_mL",
        "fe_vol_mL",
        "pump_withdrawal_s",
        "pump_infusion_s",
        "turnaround_s",
        "cell1_dep_potential_V",
        "cell2_dep_potential_V",
        "avg_deposition_potential_V",
        "cell1_lpr_ohm",
        "cell2_lpr_ohm",
        "lpr_resistance_ohm",
        "controller_reproducible",
        "qc_passed",
        "qc_flags",
    ]
    buf = io.StringIO()
    for c in header_comments:
        buf.write(c + "\n")
    writer = csv.DictWriter(buf, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    for r in records:
        tel = r.telemetry
        writer.writerow(
            {
                "run_id": r.run_id,
                "campaign_id": r.campaign_id,
                "iteration": r.iteration,
                "timestamp": r.timestamp,
                "grid_x": tel["grid_x"],
                "grid_y": tel["grid_y"],
                "Ni_M": r.parameters["Ni_M"],
                "Fe_M": r.parameters["Fe_M"],
                "i_dep_mA_cm2": r.parameters["i_dep_mA_cm2"],
                "t_dep_s": r.parameters["t_dep_s"],
                "water_mL": tel["water_mL"],
                "ni_vol_mL": tel["ni_vol_mL"],
                "fe_vol_mL": tel["fe_vol_mL"],
                "pump_withdrawal_s": tel["pump_withdrawal_s"],
                "pump_infusion_s": tel["pump_infusion_s"],
                "turnaround_s": tel["turnaround_s"],
                "cell1_dep_potential_V": tel["cell1_dep_potential_V"],
                "cell2_dep_potential_V": tel["cell2_dep_potential_V"],
                "avg_deposition_potential_V": tel["avg_deposition_potential_V"],
                "cell1_lpr_ohm": tel["cell1_lpr_ohm"],
                "cell2_lpr_ohm": tel["cell2_lpr_ohm"],
                "lpr_resistance_ohm": r.target_value,
                "controller_reproducible": tel["controller_reproducible"],
                "qc_passed": r.qc_passed,
                "qc_flags": ";".join(r.qc_flags),
            }
        )
    raw_bytes = buf.getvalue().encode("utf-8")
    if len(raw_bytes) > MAX_RESOURCE_CSV_BYTES:
        raise ValueError(
            f"Extracted Thin-Film CSV exceeds {MAX_RESOURCE_CSV_BYTES} B limit: {len(raw_bytes)} B"
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(raw_bytes)
    return len(raw_bytes)


def write_aunp_resource_csv(records: Sequence[SDLCampaignRecord], out_path: Path) -> int:
    """Write compact `CC-BY-4.0` Autonomous AuNP campaign table with provenance header (`<= 45 KB`)."""
    header_comments = [
        "# Dataset: Synthesis data of gold nanoparticle using autonomous lab (KIST_CSRC)",
        "# Source DOI: https://doi.org/10.5281/zenodo.17786205",
        "# License: CC-BY-4.0 (https://creativecommons.org/licenses/by/4.0/)",
        f"# Source Archive SHA-256 (TrainSet_withAL.zip): {AUNP_TRAIN_ZENODO_SHA256}",
        f"# Source Archive SHA-256 (eval_set.zip): {AUNP_EVAL_ZENODO_SHA256}",
        "# Extracted Telemetry: metadata (queue/ambient), algorithm, process.Synthesis, result.UV_GetAbs",
    ]
    columns = [
        "run_id",
        "campaign_id",
        "iteration",
        "source_split",
        "source_file",
        "timestamp",
        "queue_wait_s",
        "turnaround_s",
        "ambient_temp_c",
        "ambient_humidity_pct",
        "surrogate_model",
        "utility_type",
        "sampling_method",
        "gold_uL",
        "AgNO3_uL",
        "HCl_uL",
        "AscorbicAcid_uL",
        "goldSeed_uL",
        "heat_setpoint_c",
        "stirrer_actual_c",
        "stir_rate_rpm",
        "mix_time_s",
        "plasmon_detected",
        "plasmon_lambda_max_nm",
        "plasmon_peak_abs",
        "plasmon_prominence",
        "plasmon_fwhm_nm",
        "nir_shoulder_ratio",
        "nir_plasmon_score",
        "uv_cutoff_min_abs",
        "vis_baseline_abs",
        "vis_max_abs",
        "spectrometer_spike_abs",
        "qc_passed",
        "qc_flags",
    ]
    buf = io.StringIO()
    for c in header_comments:
        buf.write(c + "\n")
    writer = csv.DictWriter(buf, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    for r in records:
        tel = r.telemetry
        writer.writerow(
            {
                "run_id": r.run_id,
                "campaign_id": r.campaign_id,
                "iteration": r.iteration,
                "source_split": tel["source_split"],
                "source_file": tel["source_file"],
                "timestamp": r.timestamp,
                "queue_wait_s": tel["queue_wait_s"],
                "turnaround_s": tel["turnaround_s"],
                "ambient_temp_c": tel["ambient_temp_c"],
                "ambient_humidity_pct": tel["ambient_humidity_pct"],
                "surrogate_model": tel["surrogate_model"],
                "utility_type": tel["utility_type"],
                "sampling_method": tel["sampling_method"],
                "gold_uL": r.parameters["gold_uL"],
                "AgNO3_uL": r.parameters["AgNO3_uL"],
                "HCl_uL": r.parameters["HCl_uL"],
                "AscorbicAcid_uL": r.parameters["AscorbicAcid_uL"],
                "goldSeed_uL": r.parameters["goldSeed_uL"],
                "heat_setpoint_c": tel["heat_setpoint_c"],
                "stirrer_actual_c": tel["stirrer_actual_c"],
                "stir_rate_rpm": tel["stir_rate_rpm"],
                "mix_time_s": tel["mix_time_s"],
                "plasmon_detected": tel["plasmon_detected"],
                "plasmon_lambda_max_nm": tel["plasmon_lambda_max_nm"],
                "plasmon_peak_abs": tel["plasmon_peak_abs"],
                "plasmon_prominence": tel["plasmon_prominence"],
                "plasmon_fwhm_nm": tel["plasmon_fwhm_nm"],
                "nir_shoulder_ratio": tel["nir_shoulder_ratio"],
                "nir_plasmon_score": tel["nir_plasmon_score"],
                "uv_cutoff_min_abs": tel["uv_cutoff_min_abs"],
                "vis_baseline_abs": tel["vis_baseline_abs"],
                "vis_max_abs": tel["vis_max_abs"],
                "spectrometer_spike_abs": tel["spectrometer_spike_abs"],
                "qc_passed": r.qc_passed,
                "qc_flags": ";".join(r.qc_flags),
            }
        )
    raw_bytes = buf.getvalue().encode("utf-8")
    if len(raw_bytes) > MAX_RESOURCE_CSV_BYTES:
        raise ValueError(
            f"Extracted AuNP CSV exceeds {MAX_RESOURCE_CSV_BYTES} B limit: {len(raw_bytes)} B"
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(raw_bytes)
    return len(raw_bytes)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fetch_sdl_campaign_logs.py",
        description="Fetch Zenodo SDL archives, verify SHA-256, and export compact CC-BY-4.0 resource CSVs.",
    )
    parser.add_argument("--list", action="store_true", help="List registered SDL campaign datasets.")
    parser.add_argument(
        "--cache-dir",
        type=str,
        default=str(DEFAULT_SDL_CACHE_DIR),
        help="Directory for raw gitignored .zip archives (default: data/sdl_logs/).",
    )
    parser.add_argument(
        "--export-resources",
        action="store_true",
        help="Parse raw Zenodo archives and write compact CC-BY-4.0 CSVs into src/lab_decide/resources/.",
    )
    parser.add_argument("--thinfilm-out", type=str, default=str(BUNDLED_THINFILM_CSV))
    parser.add_argument("--aunp-out", type=str, default=str(BUNDLED_AUNP_CSV))
    parser.add_argument("--replay", action="store_true", help="Run TrustRegionAdvisor replay suite.")
    parser.add_argument("--force", action="store_true", help="Force re-download if cached.")
    parser.add_argument("--timeout", type=float, default=90.0, help="HTTP timeout in seconds.")
    parser.add_argument("--json", action="store_true", help="Emit JSON summary.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.list:
        payload = [s.to_dict() for s in SDL_CAMPAIGN_DATASETS.values()]
        if args.json:
            print(json.dumps(payload, indent=2))
        else:
            for s in SDL_CAMPAIGN_DATASETS.values():
                print(f"{s.dataset_id:<24} {s.spdx_license:<10} {s.citation_doi:<24} {s.title}")
        return 0

    cache_dir = Path(args.cache_dir)
    tf_zip = ensure_zenodo_archive("thinfilm", cache_dir=cache_dir, timeout=args.timeout, force=args.force)
    aunp_tr_zip = ensure_zenodo_archive("aunp_train", cache_dir=cache_dir, timeout=args.timeout, force=args.force)
    aunp_ev_zip = ensure_zenodo_archive("aunp_eval", cache_dir=cache_dir, timeout=args.timeout, force=args.force)

    tf_records = parse_thinfilm_sdl_archive(tf_zip)
    aunp_records = parse_aunp_sdl_archives(aunp_tr_zip, aunp_ev_zip)

    summary: dict[str, Any] = {
        "thinfilm": {
            "archive": str(tf_zip),
            "n_records": len(tf_records),
            "n_qc_passed": sum(1 for r in tf_records if r.qc_passed),
            "n_qc_quarantined": sum(1 for r in tf_records if not r.qc_passed),
        },
        "aunp": {
            "train_archive": str(aunp_tr_zip),
            "eval_archive": str(aunp_ev_zip),
            "n_records": len(aunp_records),
            "n_qc_passed": sum(1 for r in aunp_records if r.qc_passed),
            "n_qc_quarantined": sum(1 for r in aunp_records if not r.qc_passed),
        },
    }

    if args.export_resources:
        tf_bytes = write_thinfilm_resource_csv(tf_records, Path(args.thinfilm_out))
        aunp_bytes = write_aunp_resource_csv(aunp_records, Path(args.aunp_out))
        summary["thinfilm"]["resource_csv"] = str(args.thinfilm_out)
        summary["thinfilm"]["resource_bytes"] = tf_bytes
        summary["aunp"]["resource_csv"] = str(args.aunp_out)
        summary["aunp"]["resource_bytes"] = aunp_bytes

    if args.replay:
        summary["replay"] = run_bundled_sdl_campaign_suite()

    if args.json:
        print(json.dumps(summary, indent=2, default=str))
    else:
        print(
            f"Verified Zenodo SDL archives: Thin-Film={len(tf_records)} runs "
            f"(qc_ok={summary['thinfilm']['n_qc_passed']}), "
            f"AuNP={len(aunp_records)} runs (qc_ok={summary['aunp']['n_qc_passed']})"
        )
        if args.export_resources:
            print(
                f"Exported CC-BY-4.0 resource CSVs: "
                f"sdl_thinfilm_campaign.csv ({summary['thinfilm']['resource_bytes']} B), "
                f"sdl_aunp_campaign.csv ({summary['aunp']['resource_bytes']} B)"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
