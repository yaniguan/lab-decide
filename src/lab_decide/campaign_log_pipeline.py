"""Self-Driving Lab (SDL) Closed-Loop Campaign History Pipeline (Pipeline 6).

Ingests real chronological autonomous laboratory campaign execution logs, applies a
pre-BO Hardware Execution QC Gate to quarantine corrupted hardware runs before surrogate
fitting, builds strictly causal expanding-prefix splits `(history[0:t], candidate_pool[t:])`
with zero future leakage, and benchmarks counterfactual `TrustRegionAdvisor` replay,
conformal coverage, and kNN applicability-domain drift.

Supported public SDL log families:
1. `sdl_thinfilm_16901298` (`CC-BY-4.0`, DOI `10.5281/zenodo.16901298`):
   Optimization of Thin Alloy Films in a Self-Driving Lab (`LOG_Campaign1.txt`,
   `LOG_Campaign2.txt`, `CPs/RUN_01..72`, `LPRs/RUN_01..72`; 72 Ni-Fe electrodeposition runs).
2. `sdl_aunp_17786205` (`CC-BY-4.0`, DOI `10.5281/zenodo.17786205`):
   Autonomous Gold Nanoparticle Synthesis (`KIST_CSRC`, `TrainSet_withAL.zip` + `eval_set.zip`;
   119 robotic dispensing, thermal/stirring, queue-telemetry, and UV-Vis spectral JSON logs).
3. `scatterlab_bo_logs` (`Apache-2.0`, `https://github.com/scattering-central/ScatterLab`):
   Generic closed-loop tabular Bayesian optimization campaign logs (CSV / JSONL).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import re
import sys
import zipfile
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from lab_decide.acquisition import TrustRegionAdvisor
from lab_decide.conformal import ConformalTrustModel, fit_and_calibrate, summarize
from lab_decide.datasets import APPROVED_COMMERCIAL_SPDX_LICENSES

RESOURCES_DIR = Path(__file__).resolve().parent / "resources"
BUNDLED_THINFILM_CSV = RESOURCES_DIR / "sdl_thinfilm_campaign.csv"
BUNDLED_AUNP_CSV = RESOURCES_DIR / "sdl_aunp_campaign.csv"

THINFILM_ZENODO_SHA256 = "772f86d5dae80388f03f63b1ec041285fd767b2d21347e74cb5c95b98b23c3c8"
AUNP_TRAIN_ZENODO_SHA256 = "c8932d2b05aa83091048516e68a71ca321c4ecc3f1ef2a9902fba2489c781895"
AUNP_EVAL_ZENODO_SHA256 = "f33bf294ea52ba12967123a4d8d6ca38bf539b3baf9a2c119d1d5331ecc7406e"

THINFILM_FEATURE_COLUMNS: tuple[str, ...] = (
    "Ni_M",
    "Fe_M",
    "i_dep_mA_cm2",
    "t_dep_s",
)

AUNP_FEATURE_COLUMNS: tuple[str, ...] = (
    "gold_uL",
    "AgNO3_uL",
    "HCl_uL",
    "AscorbicAcid_uL",
    "goldSeed_uL",
    "ag_to_au_ratio",
    "au_to_seed_ratio",
)


@dataclass(frozen=True)
class SDLCampaignDatasetSpec:
    """Metadata and license provenance contract for an open SDL campaign log source."""

    dataset_id: str
    title: str
    citation_doi: str
    landing_url: str
    download_urls: tuple[str, ...]
    expected_sha256s: tuple[str, ...]
    spdx_license: str
    commercial_use_ok: bool
    n_total_runs: int
    feature_columns: tuple[str, ...]
    target_column: str
    target_unit: str
    maximize: bool
    bundled_resource_csv: str | None = None

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["download_urls"] = list(self.download_urls)
        payload["expected_sha256s"] = list(self.expected_sha256s)
        payload["feature_columns"] = list(self.feature_columns)
        return payload


SDL_CAMPAIGN_DATASETS: dict[str, SDLCampaignDatasetSpec] = {
    "sdl_thinfilm_16901298": SDLCampaignDatasetSpec(
        dataset_id="sdl_thinfilm_16901298",
        title="Optimization of Thin Alloy Films in a Self-Driving Lab",
        citation_doi="10.5281/zenodo.16901298",
        landing_url="https://doi.org/10.5281/zenodo.16901298",
        download_urls=(
            "https://zenodo.org/api/records/16901298/files/Experiment_Data.zip/content",
        ),
        expected_sha256s=(THINFILM_ZENODO_SHA256,),
        spdx_license="CC-BY-4.0",
        commercial_use_ok=True,
        n_total_runs=72,
        feature_columns=THINFILM_FEATURE_COLUMNS,
        target_column="lpr_resistance_ohm",
        target_unit="Ohm",
        maximize=True,
        bundled_resource_csv=str(BUNDLED_THINFILM_CSV),
    ),
    "sdl_aunp_17786205": SDLCampaignDatasetSpec(
        dataset_id="sdl_aunp_17786205",
        title="Synthesis data of gold nanoparticle using autonomous lab (KIST_CSRC)",
        citation_doi="10.5281/zenodo.17786205",
        landing_url="https://doi.org/10.5281/zenodo.17786205",
        download_urls=(
            "https://zenodo.org/api/records/17786205/files/TrainSet_withAL.zip/content",
            "https://zenodo.org/api/records/17786205/files/eval_set.zip/content",
        ),
        expected_sha256s=(AUNP_TRAIN_ZENODO_SHA256, AUNP_EVAL_ZENODO_SHA256),
        spdx_license="CC-BY-4.0",
        commercial_use_ok=True,
        n_total_runs=119,
        feature_columns=AUNP_FEATURE_COLUMNS,
        target_column="plasmon_peak_abs",
        target_unit="AU",
        maximize=True,
        bundled_resource_csv=str(BUNDLED_AUNP_CSV),
    ),
    "scatterlab_bo_logs": SDLCampaignDatasetSpec(
        dataset_id="scatterlab_bo_logs",
        title="ScatterLab Self-Driving Lab Closed-Loop Bayesian Optimization Campaign Logs",
        citation_doi="10.5281/zenodo.10697995",
        landing_url="https://github.com/scattering-central/ScatterLab",
        download_urls=("https://github.com/scattering-central/ScatterLab",),
        expected_sha256s=(),
        spdx_license="Apache-2.0",
        commercial_use_ok=True,
        n_total_runs=50,
        feature_columns=("param_0", "param_1", "param_2"),
        target_column="objective",
        target_unit="arbitrary_units",
        maximize=True,
        bundled_resource_csv=None,
    ),
}


def verify_campaign_license(spdx_license: str, *, commercial_only: bool = True) -> bool:
    """Fail-closed SPDX open-license check for SDL campaign datasets."""
    clean = (spdx_license or "").strip()
    if not clean:
        raise ValueError("spdx_license must be non-empty")
    if "-NC" in clean.upper() or "NONCOMMERCIAL" in clean.upper():
        if commercial_only:
            raise ValueError(f"Non-commercial license {clean!r} blocked by commercial_only policy")
        return False
    if commercial_only and clean not in APPROVED_COMMERCIAL_SPDX_LICENSES:
        raise ValueError(
            f"Unapproved SPDX license {clean!r}; expected one of {sorted(APPROVED_COMMERCIAL_SPDX_LICENSES)}"
        )
    return True


@dataclass(frozen=True)
class HardwareQCGateConfig:
    """Thresholds for Stage 2 Hardware Execution QC Gate prior to surrogate ingestion."""

    # Thin-Film SDL potentiostat & fluidic thresholds
    min_deposition_potential_v: float = -5.50
    max_abs_lpr_resistance_ohm: float = 100_000.0
    max_replicate_rel_diff: float = 0.50
    min_pump_duration_s: float = 10.0
    max_pump_duration_s: float = 3600.0
    max_thinfilm_turnaround_s: float = 7200.0

    # Autonomous AuNP robot, queue & UV-Vis thresholds
    max_absorbance_au: float = 3.20
    min_vis_absorbance_au: float = -0.12
    max_spectrometer_spike_au: float = 0.48
    max_queue_stall_s: float = 18_000.0
    min_spectrum_channels: int = 100


@dataclass(frozen=True)
class SDLCampaignRecord:
    """Normalized chronological SDL closed-loop execution & measurement record."""

    run_id: str
    dataset_id: str
    campaign_id: str
    iteration: int
    timestamp: str
    parameters: dict[str, float]
    target_value: float
    target_name: str
    telemetry: dict[str, Any] = field(default_factory=dict)
    qc_passed: bool = True
    qc_flags: tuple[str, ...] = ()
    spdx_license: str = "CC-BY-4.0"
    citation_doi: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "dataset_id": self.dataset_id,
            "campaign_id": self.campaign_id,
            "iteration": int(self.iteration),
            "timestamp": self.timestamp,
            "parameters": {k: float(v) for k, v in self.parameters.items()},
            "target_value": float(self.target_value),
            "target_name": self.target_name,
            "telemetry": dict(self.telemetry),
            "qc_passed": bool(self.qc_passed),
            "qc_flags": list(self.qc_flags),
            "spdx_license": self.spdx_license,
            "citation_doi": self.citation_doi,
        }


# ---------------------------------------------------------------------------
# Stage 1 & 2: Raw SDL Log & Telemetry Parsers + Hardware Execution QC Gate
# ---------------------------------------------------------------------------

_THINFILM_RUN_START_RE = re.compile(
    r"^(\d{2}-\d{2}-\d{4} \d{2}:\d{2}:\d{2}) - INFO - RUN (\d+) x (\d+)\s*$"
)
_THINFILM_RUN_DONE_RE = re.compile(
    r"^(\d{2}-\d{2}-\d{4} \d{2}:\d{2}:\d{2}) - INFO - RUN (\d+) x (\d+): COMPLETED\s*$"
)
_THINFILM_OPT_VARS_RE = re.compile(
    r"Optimization Variable Values:\s*Ni\s*([-\d.]+)\s*M,\s*Fe\s*([-\d.]+)\s*M,\s*"
    r"i_dep\s*([-\d.]+)\s*mA/cm.*,\s*t_dep\s*([-\d.]+)\s*s"
)
_THINFILM_DEP_SCRIPT_RE = re.compile(
    r"Deposition script updated successfully with i \(mA/cm2\)\s*=\s*-?([\d.]+)\s*->.*t\s*=\s*([\d.]+)"
)
_THINFILM_DOSING_RE = re.compile(
    r"Water:\s*([\d.]+)\s*mL,\s*Ni:\s*([\d.]+)\s*mL\s*&\s*Fe:\s*([\d.]+)\s*mL"
)


def _parse_ddmmyyyy_ts(raw: str) -> datetime:
    return datetime.strptime(raw.strip(), "%d-%m-%Y %H:%M:%S")


def parse_thinfilm_campaign_log_text(
    log_text: str,
    *,
    campaign_id: str = "campaign_1",
    global_run_offset: int = 0,
) -> list[dict[str, Any]]:
    """Parse a raw `LOG_Campaign*.txt` execution trace into per-run fluidic & timing dicts."""
    lines = [ln.strip() for ln in log_text.splitlines() if ln.strip()]
    start_indices: list[tuple[int, datetime, int, int]] = []
    for idx, line in enumerate(lines):
        m = _THINFILM_RUN_START_RE.match(line)
        if m:
            start_indices.append(
                (idx, _parse_ddmmyyyy_ts(m.group(1)), int(m.group(2)), int(m.group(3)))
            )

    parsed_runs: list[dict[str, Any]] = []
    for iter_idx, (s_idx, t_start, grid_x, grid_y) in enumerate(start_indices, start=1):
        e_idx = start_indices[iter_idx][0] if iter_idx < len(start_indices) else len(lines)
        segment = lines[s_idx:e_idx]
        t_end = t_start
        ni_m = float("nan")
        fe_m = float("nan")
        i_dep = float("nan")
        t_dep = float("nan")
        water_ml = 0.0
        ni_ml = 0.0
        fe_ml = 0.0
        withdrawal_s = 0.0
        infusion_s = 0.0
        pending_w: list[datetime] = []
        pending_inf: list[datetime] = []
        controller_reproducible = True

        for seg_line in segment:
            if len(seg_line) >= 19 and seg_line[2] == "-" and seg_line[5] == "-":
                try:
                    cur_ts = _parse_ddmmyyyy_ts(seg_line[:19])
                    t_end = cur_ts
                except ValueError:
                    cur_ts = t_end
            else:
                cur_ts = t_end

            msg = seg_line.split(" - INFO - ", 1)[1] if " - INFO - " in seg_line else seg_line
            m_done = _THINFILM_RUN_DONE_RE.match(seg_line)
            if m_done:
                t_end = _parse_ddmmyyyy_ts(m_done.group(1))
                continue

            m_opt = _THINFILM_OPT_VARS_RE.search(msg)
            if m_opt:
                ni_m = float(m_opt.group(1))
                fe_m = float(m_opt.group(2))
                i_dep = float(m_opt.group(3))
                t_dep = float(m_opt.group(4))
                continue

            m_dep = _THINFILM_DEP_SCRIPT_RE.search(msg)
            if m_dep:
                i_dep = round(float(m_dep.group(1)), 4)
                t_dep = round(float(m_dep.group(2)), 2)
                continue

            m_dose = _THINFILM_DOSING_RE.search(msg)
            if m_dose:
                water_ml = round(float(m_dose.group(1)), 3)
                ni_ml = round(float(m_dose.group(2)), 3)
                fe_ml = round(float(m_dose.group(3)), 3)
                continue

            if msg.startswith("Starting withdrawal"):
                pending_w.append(cur_ts)
            elif msg == "Withdrawal finished" and pending_w:
                withdrawal_s += max(0.0, (cur_ts - pending_w.pop(0)).total_seconds())
            elif msg.startswith("Starting infusion"):
                pending_inf.append(cur_ts)
            elif msg == "Infusion finished" and pending_inf:
                infusion_s += max(0.0, (cur_ts - pending_inf.pop(0)).total_seconds())
            elif "Experiment was not reproducible" in msg:
                controller_reproducible = False

        global_run = global_run_offset + iter_idx
        parsed_runs.append(
            {
                "run_id": f"RUN_{global_run:02d}",
                "global_run": global_run,
                "campaign_id": campaign_id,
                "iteration": iter_idx,
                "timestamp": t_start.isoformat(),
                "grid_x": grid_x,
                "grid_y": grid_y,
                "Ni_M": ni_m,
                "Fe_M": fe_m,
                "i_dep_mA_cm2": i_dep,
                "t_dep_s": t_dep,
                "water_mL": water_ml,
                "ni_vol_mL": ni_ml,
                "fe_vol_mL": fe_ml,
                "pump_withdrawal_s": round(withdrawal_s, 2),
                "pump_infusion_s": round(infusion_s, 2),
                "turnaround_s": round(max(0.0, (t_end - t_start).total_seconds()), 2),
                "controller_reproducible": controller_reproducible,
            }
        )
    return parsed_runs


def audit_thinfilm_run_qc(
    row: Mapping[str, Any],
    config: HardwareQCGateConfig | None = None,
) -> tuple[bool, tuple[str, ...]]:
    """Stage 2 Hardware Execution QC Gate for Thin-Film SDL electrodeposition runs."""
    cfg = config or HardwareQCGateConfig()
    flags: list[str] = []

    for pcol in THINFILM_FEATURE_COLUMNS:
        val = float(row.get(pcol, float("nan")))
        if not math.isfinite(val):
            flags.append(f"NONFINITE_PARAM_{pcol.upper()}")

    vp1 = float(row.get("cell1_dep_potential_V", float("nan")))
    vp2 = float(row.get("cell2_dep_potential_V", float("nan")))
    rp1 = float(row.get("cell1_lpr_ohm", float("nan")))
    rp2 = float(row.get("cell2_lpr_ohm", float("nan")))

    if not (math.isfinite(vp1) and math.isfinite(vp2) and math.isfinite(rp1) and math.isfinite(rp2)):
        flags.append("MISSING_CELL_TELEMETRY")
    else:
        if min(vp1, vp2) <= cfg.min_deposition_potential_v:
            flags.append("POTENTIOSTAT_RAIL_SATURATION")
        if (
            rp1 <= 0.0
            or rp2 <= 0.0
            or max(abs(rp1), abs(rp2)) > cfg.max_abs_lpr_resistance_ohm
        ):
            flags.append("INVALID_LPR_POLARIZATION_RESISTANCE")
        denom = max(1e-6, 0.5 * (abs(rp1) + abs(rp2)))
        if abs(rp1 - rp2) / denom > cfg.max_replicate_rel_diff:
            flags.append("REPLICATE_CELL_DIVERGENCE")

    if not bool(row.get("controller_reproducible", True)):
        flags.append("CONTROLLER_NON_REPRODUCIBLE")

    pw = float(row.get("pump_withdrawal_s", 0.0))
    pi = float(row.get("pump_infusion_s", 0.0))
    tat = float(row.get("turnaround_s", 0.0))
    if not (cfg.min_pump_duration_s <= pw <= cfg.max_pump_duration_s):
        flags.append("ABNORMAL_PUMP_WITHDRAWAL_DURATION")
    if not (cfg.min_pump_duration_s <= pi <= cfg.max_pump_duration_s):
        flags.append("ABNORMAL_PUMP_INFUSION_DURATION")
    if not (0.0 < tat <= cfg.max_thinfilm_turnaround_s):
        flags.append("ABNORMAL_TURNAROUND_TIME")

    dedup_flags = tuple(dict.fromkeys(flags))
    return (len(dedup_flags) == 0), dedup_flags


def _read_archive_member_text(zf_or_dir: zipfile.ZipFile | Path, rel_path: str) -> str:
    if isinstance(zf_or_dir, zipfile.ZipFile):
        return zf_or_dir.read(rel_path).decode("utf-8", errors="replace")
    return (zf_or_dir / rel_path).read_text(encoding="utf-8", errors="replace")


def parse_thinfilm_sdl_archive(
    archive_or_dir: str | os.PathLike[str],
    *,
    qc_config: HardwareQCGateConfig | None = None,
) -> list[SDLCampaignRecord]:
    """Parse Zenodo `16901298` (`Experiment_Data.zip` or extracted folder) into 72 `SDLCampaignRecord`s."""
    src_path = Path(archive_or_dir)
    if not src_path.exists():
        raise FileNotFoundError(f"Thin-Film SDL archive/directory not found: {src_path}")

    def _extract_from(reader: zipfile.ZipFile | Path, prefix: str) -> list[SDLCampaignRecord]:
        c1_txt = _read_archive_member_text(reader, f"{prefix}02_LOGs&Models/LOG_Campaign1.txt")
        c2_txt = _read_archive_member_text(reader, f"{prefix}02_LOGs&Models/LOG_Campaign2.txt")
        runs_raw = parse_thinfilm_campaign_log_text(
            c1_txt, campaign_id="campaign_1", global_run_offset=0
        ) + parse_thinfilm_campaign_log_text(
            c2_txt, campaign_id="campaign_2", global_run_offset=36
        )

        out: list[SDLCampaignRecord] = []
        for r in runs_raw:
            rtag = r["run_id"]
            cp1 = _read_archive_member_text(reader, f"{prefix}CPs/{rtag}/Deposition_Stats_CELL1.txt")
            cp2 = _read_archive_member_text(reader, f"{prefix}CPs/{rtag}/Deposition_Stats_CELL2.txt")
            lp1 = _read_archive_member_text(reader, f"{prefix}LPRs/{rtag}/LPR_Resistance_CELL1.txt")
            lp2 = _read_archive_member_text(reader, f"{prefix}LPRs/{rtag}/LPR_Resistance_CELL2.txt")

            m_vp1 = re.search(r"Average Potential:\s*([-\d.]+)", cp1)
            m_vp2 = re.search(r"Average Potential:\s*([-\d.]+)", cp2)
            m_rp1 = re.search(r"Polarization Resistance \(Ohm\):\s*([-\d.]+)", lp1)
            m_rp2 = re.search(r"Polarization Resistance \(Ohm\):\s*([-\d.]+)", lp2)

            vp1 = float(m_vp1.group(1)) if m_vp1 else float("nan")
            vp2 = float(m_vp2.group(1)) if m_vp2 else float("nan")
            rp1 = float(m_rp1.group(1)) if m_rp1 else float("nan")
            rp2 = float(m_rp2.group(1)) if m_rp2 else float("nan")

            merged = dict(r)
            merged["cell1_dep_potential_V"] = round(vp1, 4)
            merged["cell2_dep_potential_V"] = round(vp2, 4)
            merged["avg_deposition_potential_V"] = round(0.5 * (vp1 + vp2), 4)
            merged["cell1_lpr_ohm"] = round(rp1, 2)
            merged["cell2_lpr_ohm"] = round(rp2, 2)
            merged["lpr_resistance_ohm"] = round(0.5 * (rp1 + rp2), 2)

            qc_ok, qc_flags = audit_thinfilm_run_qc(merged, qc_config)
            out.append(
                SDLCampaignRecord(
                    run_id=rtag,
                    dataset_id="sdl_thinfilm_16901298",
                    campaign_id=str(merged["campaign_id"]),
                    iteration=int(merged["iteration"]),
                    timestamp=str(merged["timestamp"]),
                    parameters={col: float(merged[col]) for col in THINFILM_FEATURE_COLUMNS},
                    target_value=float(merged["lpr_resistance_ohm"]),
                    target_name="lpr_resistance_ohm",
                    telemetry={
                        "global_run": int(merged["global_run"]),
                        "grid_x": int(merged["grid_x"]),
                        "grid_y": int(merged["grid_y"]),
                        "water_mL": float(merged["water_mL"]),
                        "ni_vol_mL": float(merged["ni_vol_mL"]),
                        "fe_vol_mL": float(merged["fe_vol_mL"]),
                        "pump_withdrawal_s": float(merged["pump_withdrawal_s"]),
                        "pump_infusion_s": float(merged["pump_infusion_s"]),
                        "turnaround_s": float(merged["turnaround_s"]),
                        "cell1_dep_potential_V": float(merged["cell1_dep_potential_V"]),
                        "cell2_dep_potential_V": float(merged["cell2_dep_potential_V"]),
                        "avg_deposition_potential_V": float(merged["avg_deposition_potential_V"]),
                        "cell1_lpr_ohm": float(merged["cell1_lpr_ohm"]),
                        "cell2_lpr_ohm": float(merged["cell2_lpr_ohm"]),
                        "controller_reproducible": bool(merged["controller_reproducible"]),
                    },
                    qc_passed=qc_ok,
                    qc_flags=qc_flags,
                    spdx_license="CC-BY-4.0",
                    citation_doi="10.5281/zenodo.16901298",
                )
            )
        return out

    if src_path.is_file() and zipfile.is_zipfile(src_path):
        with zipfile.ZipFile(src_path) as zf:
            prefix = "Experiment_Data/" if any(n.startswith("Experiment_Data/") for n in zf.namelist()) else ""
            return _extract_from(zf, prefix)

    prefix_dir = src_path / "Experiment_Data" if (src_path / "Experiment_Data").is_dir() else src_path
    return _extract_from(prefix_dir, "")


def extract_uv_vis_plasmon_features(
    wavelength_nm: Sequence[float] | np.ndarray,
    absorbance: Sequence[float] | np.ndarray,
    *,
    boxcar_size: int = 10,
    wl_min: float = 300.0,
    wl_max: float = 849.0,
    plasmon_min_nm: float = 500.0,
    prominence_min: float = 0.01,
    min_peak_width_nm: float = 18.0,
) -> dict[str, Any]:
    """Deterministic pure-NumPy UV-Vis LSPR peak, prominence, FWHM & baseline extractor."""
    wl = np.asarray(wavelength_nm, dtype=np.float64)
    sp = np.asarray(absorbance, dtype=np.float64)
    if wl.ndim != 1 or sp.ndim != 1 or wl.size != sp.size or wl.size < 20:
        return {
            "spectrum_valid": False,
            "plasmon_detected": False,
            "plasmon_lambda_max_nm": 0.0,
            "plasmon_peak_abs": 0.0,
            "plasmon_prominence": 0.0,
            "plasmon_fwhm_nm": 0.0,
            "nir_shoulder_ratio": 0.0,
            "uv_cutoff_min_abs": float("nan"),
            "vis_baseline_abs": float("nan"),
            "vis_max_abs": float("nan"),
            "spectrometer_spike_abs": float("nan"),
            "nir_plasmon_score": 0.0,
        }
    if not (np.all(np.isfinite(wl)) and np.all(np.isfinite(sp))):
        return {
            "spectrum_valid": False,
            "plasmon_detected": False,
            "plasmon_lambda_max_nm": 0.0,
            "plasmon_peak_abs": 0.0,
            "plasmon_prominence": 0.0,
            "plasmon_fwhm_nm": 0.0,
            "nir_shoulder_ratio": 0.0,
            "uv_cutoff_min_abs": float("nan"),
            "vis_baseline_abs": float("nan"),
            "vis_max_abs": float("nan"),
            "spectrometer_spike_abs": float("nan"),
            "nir_plasmon_score": 0.0,
        }

    order = np.argsort(wl, kind="stable")
    wl = wl[order]
    sp = sp[order]

    uv_mask = wl < wl_min
    uv_cutoff_min = float(np.min(sp[uv_mask])) if np.any(uv_mask) else 0.0

    vis_mask = (wl >= wl_min) & (wl <= wl_max)
    if int(np.sum(vis_mask)) < 20:
        vis_mask = np.ones_like(wl, dtype=bool)
    w_vis = wl[vis_mask]
    s_vis = sp[vis_mask]

    k = max(1, min(int(boxcar_size), w_vis.size // 4))
    if k > 1:
        pad_l = k // 2
        pad_r = k - 1 - pad_l
        padded = np.pad(s_vis, (pad_l, pad_r), mode="edge")
        smooth = np.convolve(padded, np.ones(k, dtype=np.float64) / float(k), mode="valid")
    else:
        smooth = s_vis.copy()

    spike_abs = float(np.max(np.abs(s_vis - smooth)))
    vis_min = float(np.min(s_vis))
    vis_max = float(np.max(s_vis))

    # Candidate interior local maxima in the plasmonic window >= plasmon_min_nm
    n_pts = smooth.size
    best_idx = -1
    best_height = -float("inf")
    best_prom = 0.0
    best_fwhm = 0.0

    for idx in range(2, n_pts - 2):
        if w_vis[idx] < plasmon_min_nm:
            continue
        val = float(smooth[idx])
        if val < float(smooth[idx - 1]) or val < float(smooth[idx + 1]):
            continue
        if val == float(smooth[idx - 1]) and val > float(smooth[idx + 1]):
            pass
        elif val > float(smooth[idx - 1]) and val >= float(smooth[idx + 1]):
            pass
        else:
            continue

        # Topographic prominence: min valley on left and right before any higher peak
        left_higher = np.where(smooth[:idx] > val)[0]
        l_bound = int(left_higher[-1]) if left_higher.size > 0 else 0
        left_min = float(np.min(smooth[l_bound : idx + 1]))

        right_higher = np.where(smooth[idx + 1 :] > val)[0]
        r_bound = (idx + 1 + int(right_higher[0])) if right_higher.size > 0 else (n_pts - 1)
        right_min = float(np.min(smooth[idx : r_bound + 1]))

        ref_base = max(left_min, right_min)
        prom = val - ref_base
        if prom < prominence_min:
            continue

        half_prom_y = val - 0.5 * prom
        l_scan = idx
        while l_scan > l_bound and smooth[l_scan] > half_prom_y:
            l_scan -= 1
        r_scan = idx
        while r_scan < r_bound and smooth[r_scan] > half_prom_y:
            r_scan += 1
        width_nm = float(w_vis[r_scan] - w_vis[l_scan])
        if width_nm < min_peak_width_nm:
            continue

        if val > best_height:
            best_height = val
            best_idx = idx
            best_prom = prom

            # Full-width at half-maximum relative to non-negative visible baseline
            bl_floor = max(0.0, float(np.min(smooth[w_vis >= 380.0])) if np.any(w_vis >= 380.0) else 0.0)
            half_abs_y = bl_floor + 0.5 * max(prom, val - bl_floor)
            lf = idx
            while lf > 0 and smooth[lf] > half_abs_y:
                lf -= 1
            rf = idx
            while rf < n_pts - 1 and smooth[rf] > half_abs_y:
                rf += 1
            best_fwhm = float(w_vis[rf] - w_vis[lf])

    nir_mask = (w_vis >= 780.0) & (w_vis <= 845.0)
    nir_mean = float(np.mean(smooth[nir_mask])) if np.any(nir_mask) else 0.0

    if best_idx >= 0:
        lmax_nm = float(w_vis[best_idx])
        pk_abs = max(0.0, float(best_height))
        nir_ratio = float(np.clip(nir_mean / max(pk_abs, 1e-4), 0.0, 2.0))
        nir_score = float(pk_abs * math.exp(-0.5 * ((lmax_nm - 760.0) / 90.0) ** 2))
        return {
            "spectrum_valid": True,
            "plasmon_detected": True,
            "plasmon_lambda_max_nm": round(lmax_nm, 3),
            "plasmon_peak_abs": round(pk_abs, 5),
            "plasmon_prominence": round(best_prom, 5),
            "plasmon_fwhm_nm": round(best_fwhm, 3),
            "nir_shoulder_ratio": round(nir_ratio, 4),
            "uv_cutoff_min_abs": round(uv_cutoff_min, 4),
            "vis_baseline_abs": round(vis_min, 4),
            "vis_max_abs": round(vis_max, 4),
            "spectrometer_spike_abs": round(spike_abs, 4),
            "nir_plasmon_score": round(nir_score, 5),
        }

    # Clean non-plasmonic / un-nucleated colloid: peak absorbance at 500..845 nm baseline
    tail_mask = w_vis >= plasmon_min_nm
    residual_abs = max(0.0, float(np.percentile(smooth[tail_mask], 90))) if np.any(tail_mask) else 0.0
    return {
        "spectrum_valid": True,
        "plasmon_detected": False,
        "plasmon_lambda_max_nm": 0.0,
        "plasmon_peak_abs": round(min(residual_abs, 0.08), 5),
        "plasmon_prominence": 0.0,
        "plasmon_fwhm_nm": 0.0,
        "nir_shoulder_ratio": round(float(np.clip(nir_mean / max(residual_abs, 0.05), 0.0, 2.0)), 4),
        "uv_cutoff_min_abs": round(uv_cutoff_min, 4),
        "vis_baseline_abs": round(vis_min, 4),
        "vis_max_abs": round(vis_max, 4),
        "spectrometer_spike_abs": round(spike_abs, 4),
        "nir_plasmon_score": 0.0,
    }


def audit_aunp_run_qc(
    row: Mapping[str, Any],
    config: HardwareQCGateConfig | None = None,
) -> tuple[bool, tuple[str, ...]]:
    """Stage 2 Hardware Execution QC Gate for Autonomous AuNP robotic synthesis runs."""
    cfg = config or HardwareQCGateConfig()
    flags: list[str] = []

    status_lower = str(row.get("job_status", "")).lower()
    if any(tok in status_lower for tok in ("abort", "error", "fail", "exception")):
        flags.append("JOB_STATUS_ABORTED_OR_ERROR")

    if float(row.get("gold_uL", 0.0)) <= 0.0 or float(row.get("goldSeed_uL", 0.0)) <= 0.0:
        flags.append("INCOMPLETE_REAGENT_DISPENSE")

    if not bool(row.get("spectrum_valid", True)) or int(row.get("n_wavelengths", 0)) < cfg.min_spectrum_channels:
        flags.append("MISSING_OR_CORRUPT_SPECTRUM")
    else:
        vis_max = float(row.get("vis_max_abs", 0.0))
        vis_min = float(row.get("vis_baseline_abs", 0.0))
        spike = float(row.get("spectrometer_spike_abs", 0.0))
        if vis_max > cfg.max_absorbance_au:
            flags.append("SPECTROMETER_DETECTOR_SATURATION")
        if vis_min < cfg.min_vis_absorbance_au:
            flags.append("SPECTROMETER_DARK_BASELINE_DRIFT")
        if spike > cfg.max_spectrometer_spike_au:
            flags.append("SPECTROMETER_TRANSIENT_SPIKE")

    queue_s = float(row.get("queue_wait_s", 0.0))
    if queue_s > cfg.max_queue_stall_s or queue_s < -1.0:
        flags.append("EXCESSIVE_QUEUE_STALL_SEED_AGING")

    dedup_flags = tuple(dict.fromkeys(flags))
    return (len(dedup_flags) == 0), dedup_flags


def _parse_iso_or_space_dt(raw: Any) -> datetime | None:
    if not raw or not isinstance(raw, str):
        return None
    s = raw.strip()
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%Y%m%d_%H%M%S"):
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            continue
    return None


def parse_aunp_synthesis_json(
    payload: Mapping[str, Any],
    *,
    source_file: str = "1.json",
    source_split: str = "train_al",
    qc_config: HardwareQCGateConfig | None = None,
) -> dict[str, Any]:
    """Parse one KIST Autonomous AuNP synthesis + UV-Vis JSON log into a flat telemetry dict."""
    md = dict(payload.get("metadata") or {})
    alg = dict(payload.get("algorithm") or {})
    synth_modules = list((payload.get("process") or {}).get("Synthesis") or [])

    reagents: dict[str, float] = {
        "gold": 0.0,
        "AgNO3": 0.0,
        "HCl": 0.0,
        "AscorbicAcid": 0.0,
        "goldSeed": 0.0,
    }
    heat_setpoint_c = 30.0
    stirrer_actual_c = 25.0
    stir_rate_rpm = 800.0
    mix_time_s = 0.0
    react_time_s = 0.0

    for mod in synth_modules:
        for task_entry in list(mod.get("Data") or []):
            tname = str(task_entry.get("Task") or "")
            tdata = dict(task_entry.get("Data") or {})
            if tname == "BatchSynthesis_AddSolution":
                sol = str(tdata.get("Solution") or "")
                vol_raw = tdata.get("Volume", 0.0)
                if isinstance(vol_raw, Mapping):
                    vol_val = float(vol_raw.get("Value", 0.0))
                else:
                    vol_val = float(vol_raw or 0.0)
                reagents[sol] = round(reagents.get(sol, 0.0) + vol_val, 3)
            elif tname == "BatchSynthesis_Heat":
                temp_obj = tdata.get("Temperature")
                if isinstance(temp_obj, Mapping) and temp_obj.get("Value") is not None:
                    heat_setpoint_c = float(temp_obj["Value"])
                dev_s0 = (tdata.get("Device") or {}).get("Stirrer_0") or {}
                if isinstance(dev_s0, Mapping) and dev_s0.get("Temperature") is not None:
                    stirrer_actual_c = float(dev_s0["Temperature"])
            elif tname == "BatchSynthesis_Stir":
                sr_obj = tdata.get("StirRate")
                if isinstance(sr_obj, Mapping) and sr_obj.get("Value") is not None:
                    stir_rate_rpm = float(sr_obj["Value"])
            elif tname == "BatchSynthesis_Mix":
                tm_obj = tdata.get("Time")
                if isinstance(tm_obj, Mapping) and tm_obj.get("Value") is not None:
                    mix_time_s += float(tm_obj["Value"])
            elif tname == "BatchSynthesis_React":
                tr_obj = tdata.get("Time")
                if isinstance(tr_obj, Mapping) and tr_obj.get("Value") is not None:
                    react_time_s += float(tr_obj["Value"])

    uv_root = dict((payload.get("result") or {}).get("UV_GetAbs") or {})
    uv_data = dict(uv_root.get("Data") or {})
    wl = uv_data.get("Wavelength") or []
    raw_spec = uv_data.get("RawSpectrum") or uv_data.get("Spectrum") or []
    spec_feats = extract_uv_vis_plasmon_features(wl, raw_spec)

    t_sub = _parse_iso_or_space_dt(md.get("jobSubmitTime"))
    t_start = _parse_iso_or_space_dt(md.get("jobStartTime"))
    t_fin = _parse_iso_or_space_dt(md.get("jobFinishTime"))

    m_uv_ts = re.search(r"(\d{8}_\d{6})", str(uv_data.get("Name") or ""))
    t_uv = _parse_iso_or_space_dt(m_uv_ts.group(1)) if m_uv_ts else None

    logged_wait = md.get("jobWaitingTime(sec)", 0.0)
    logged_wait_s = float(logged_wait) if isinstance(logged_wait, (int, float)) else 0.0
    if t_sub is not None and t_start is not None:
        queue_wait_s = max(logged_wait_s, (t_start - t_sub).total_seconds())
    else:
        queue_wait_s = logged_wait_s

    raw_tat = md.get("jobTurnAroundTime(sec)")
    if isinstance(raw_tat, (int, float)) and math.isfinite(float(raw_tat)):
        turnaround_s = float(raw_tat)
    elif t_start is not None and t_fin is not None and t_fin > t_start:
        turnaround_s = (t_fin - t_start).total_seconds()
    elif t_start is not None and t_uv is not None and t_uv > t_start:
        turnaround_s = (t_uv - t_start).total_seconds()
    else:
        turnaround_s = round(mix_time_s + react_time_s + 120.0, 2)

    # Effective causal completion/measurement timestamp without template-header rollback
    if t_uv is not None and t_start is not None and t_uv >= t_start:
        eff_dt = t_uv
    elif t_fin is not None and t_start is not None and t_fin >= t_start:
        eff_dt = t_fin
    elif t_start is not None:
        eff_dt = t_start
    elif t_sub is not None:
        eff_dt = t_sub
    else:
        eff_dt = datetime(2025, 3, 6, 0, 0, 0)

    hum_str = str(md.get("humidity", "68%")).replace("%", "").strip()
    try:
        humidity_pct = float(hum_str)
    except ValueError:
        humidity_pct = 68.0
    ambient_temp_c = float(md.get("temperature", 25.0) or 25.0)

    digits = "".join(ch for ch in os.path.basename(source_file) if ch.isdigit())
    file_num = int(digits) if digits else 0

    gold_ul = float(reagents.get("gold", 0.0))
    ag_ul = float(reagents.get("AgNO3", 0.0))
    hcl_ul = float(reagents.get("HCl", 0.0))
    aa_ul = float(reagents.get("AscorbicAcid", 0.0))
    seed_ul = float(reagents.get("goldSeed", 0.0))

    row: dict[str, Any] = {
        "source_split": source_split,
        "source_file": os.path.basename(source_file),
        "source_num": file_num,
        "campaign_id": "aunp_eval_20250306" if source_split == "eval_set" else "aunp_active_20250310",
        "submit_time": t_sub.isoformat() if t_sub else "",
        "start_time": t_start.isoformat() if t_start else "",
        "finish_time": t_fin.isoformat() if t_fin else "",
        "uv_acq_timestamp": t_uv.isoformat() if t_uv else "",
        "timestamp": eff_dt.isoformat(),
        "job_status": str(md.get("jobStatus") or ""),
        "queue_wait_s": round(queue_wait_s, 2),
        "logged_waiting_s": round(logged_wait_s, 3),
        "turnaround_s": round(turnaround_s, 2),
        "ambient_temp_c": round(ambient_temp_c, 2),
        "ambient_humidity_pct": round(humidity_pct, 2),
        "surrogate_model": str(alg.get("surrogateModel") or "grid_eval"),
        "utility_type": str(alg.get("utilityType") or "evaluation"),
        "sampling_method": str(alg.get("sampling_method") or "grid"),
        "gold_uL": round(gold_ul, 2),
        "AgNO3_uL": round(ag_ul, 2),
        "HCl_uL": round(hcl_ul, 2),
        "AscorbicAcid_uL": round(aa_ul, 2),
        "goldSeed_uL": round(seed_ul, 2),
        "ag_to_au_ratio": round(ag_ul / max(gold_ul, 1.0), 5),
        "au_to_seed_ratio": round(gold_ul / max(seed_ul, 1.0), 5),
        "heat_setpoint_c": round(heat_setpoint_c, 2),
        "stirrer_actual_c": round(stirrer_actual_c, 2),
        "stir_rate_rpm": round(stir_rate_rpm, 1),
        "mix_time_s": round(mix_time_s, 1),
        "react_time_s": round(react_time_s, 1),
        "n_wavelengths": len(wl),
        **spec_feats,
    }
    qc_ok, qc_flags = audit_aunp_run_qc(row, qc_config)
    row["qc_passed"] = qc_ok
    row["qc_flags"] = qc_flags
    return row


def _iter_json_entries(zip_or_dir: str | os.PathLike[str]) -> list[tuple[str, Mapping[str, Any]]]:
    p = Path(zip_or_dir)
    if not p.exists():
        raise FileNotFoundError(f"AuNP JSON source not found: {p}")
    items: list[tuple[str, Mapping[str, Any]]] = []
    if p.is_file() and zipfile.is_zipfile(p):
        with zipfile.ZipFile(p) as zf:
            names = sorted(n for n in zf.namelist() if n.lower().endswith(".json"))
            for name in names:
                items.append((name, json.loads(zf.read(name).decode("utf-8"))))
    else:
        for jp in sorted(p.rglob("*.json")):
            items.append((jp.name, json.loads(jp.read_text(encoding="utf-8"))))
    return items


def parse_aunp_sdl_archives(
    train_zip_or_dir: str | os.PathLike[str],
    eval_zip_or_dir: str | os.PathLike[str] | None = None,
    *,
    target_column: str = "plasmon_peak_abs",
    qc_config: HardwareQCGateConfig | None = None,
) -> list[SDLCampaignRecord]:
    """Parse KIST Autonomous AuNP archives into strictly chronological `SDLCampaignRecord`s."""
    parsed_rows: list[dict[str, Any]] = []
    if eval_zip_or_dir is not None:
        for fname, obj in _iter_json_entries(eval_zip_or_dir):
            parsed_rows.append(
                parse_aunp_synthesis_json(
                    obj, source_file=fname, source_split="eval_set", qc_config=qc_config
                )
            )
    for fname, obj in _iter_json_entries(train_zip_or_dir):
        parsed_rows.append(
            parse_aunp_synthesis_json(
                obj, source_file=fname, source_split="train_al", qc_config=qc_config
            )
        )

    # Strictly causal chronological ordering by effective completion/start timestamp
    parsed_rows.sort(
        key=lambda r: (
            str(r["timestamp"]),
            0 if r["source_split"] == "eval_set" else 1,
            int(r["source_num"]),
            str(r["source_file"]),
        )
    )

    camp_counters: dict[str, int] = {}
    records: list[SDLCampaignRecord] = []
    for global_i, row in enumerate(parsed_rows, start=1):
        cid = str(row["campaign_id"])
        camp_counters[cid] = camp_counters.get(cid, 0) + 1
        iter_i = camp_counters[cid]
        prefix = "EVAL" if row["source_split"] == "eval_set" else "AL"
        run_id = f"AUNP_{prefix}_{int(row['source_num']):03d}"

        params = {col: float(row[col]) for col in AUNP_FEATURE_COLUMNS}
        telemetry = {
            k: v
            for k, v in row.items()
            if k not in AUNP_FEATURE_COLUMNS and k not in ("qc_passed", "qc_flags", "campaign_id", "timestamp")
        }
        telemetry["global_chronological_index"] = global_i

        records.append(
            SDLCampaignRecord(
                run_id=run_id,
                dataset_id="sdl_aunp_17786205",
                campaign_id=cid,
                iteration=iter_i,
                timestamp=str(row["timestamp"]),
                parameters=params,
                target_value=float(row[target_column]),
                target_name=target_column,
                telemetry=telemetry,
                qc_passed=bool(row["qc_passed"]),
                qc_flags=tuple(row["qc_flags"]),
                spdx_license="CC-BY-4.0",
                citation_doi="10.5281/zenodo.17786205",
            )
        )
    return records


def load_bundled_sdl_campaign_records(
    dataset_id: str,
    *,
    csv_path: str | os.PathLike[str] | None = None,
    target_column: str | None = None,
    qc_config: HardwareQCGateConfig | None = None,
) -> list[SDLCampaignRecord]:
    """Load extracted `CC-BY-4.0` SDL campaign CSV (`sdl_thinfilm_16901298` or `sdl_aunp_17786205`)."""
    if dataset_id not in SDL_CAMPAIGN_DATASETS:
        raise KeyError(f"Unknown SDL campaign dataset_id {dataset_id!r}")
    spec = SDL_CAMPAIGN_DATASETS[dataset_id]
    verify_campaign_license(spec.spdx_license, commercial_only=True)

    resolved_path = Path(csv_path) if csv_path is not None else Path(spec.bundled_resource_csv or "")
    if not resolved_path.is_file():
        raise FileNotFoundError(f"Bundled SDL campaign CSV not found: {resolved_path}")

    df = pd.read_csv(resolved_path, comment="#")
    eff_target = target_column or spec.target_column
    if eff_target not in df.columns:
        raise ValueError(f"Target column {eff_target!r} missing from {resolved_path}")

    records: list[SDLCampaignRecord] = []
    for _, row_s in df.iterrows():
        row = row_s.to_dict()
        if dataset_id == "sdl_thinfilm_16901298":
            qc_ok, qc_flags = audit_thinfilm_run_qc(row, qc_config)
            fcols = THINFILM_FEATURE_COLUMNS
        elif dataset_id == "sdl_aunp_17786205":
            row["ag_to_au_ratio"] = float(row["AgNO3_uL"]) / max(float(row["gold_uL"]), 1.0)
            row["au_to_seed_ratio"] = float(row["gold_uL"]) / max(float(row["goldSeed_uL"]), 1.0)
            row["spectrum_valid"] = True
            row["n_wavelengths"] = int(row.get("n_wavelengths", 2048))
            qc_ok, qc_flags = audit_aunp_run_qc(row, qc_config)
            fcols = AUNP_FEATURE_COLUMNS
        else:
            fcols = spec.feature_columns
            raw_flags = str(row.get("qc_flags", "") or "").strip()
            qc_flags = tuple(f for f in raw_flags.split(";") if f and f.lower() != "nan")
            qc_ok = bool(row.get("qc_passed", True)) and len(qc_flags) == 0

        params = {c: float(row[c]) for c in fcols}
        skip_keys = set(fcols) | {
            "run_id",
            "campaign_id",
            "iteration",
            "timestamp",
            "qc_passed",
            "qc_flags",
        }
        telemetry = {
            k: (None if isinstance(v, float) and math.isnan(v) else v)
            for k, v in row.items()
            if k not in skip_keys
        }
        records.append(
            SDLCampaignRecord(
                run_id=str(row["run_id"]),
                dataset_id=dataset_id,
                campaign_id=str(row["campaign_id"]),
                iteration=int(row["iteration"]),
                timestamp=str(row["timestamp"]),
                parameters=params,
                target_value=float(row[eff_target]),
                target_name=eff_target,
                telemetry=telemetry,
                qc_passed=qc_ok,
                qc_flags=qc_flags,
                spdx_license=spec.spdx_license,
                citation_doi=spec.citation_doi,
            )
        )
    return records


def parse_scatterlab_campaign_table(
    source: str | os.PathLike[str] | Sequence[Mapping[str, Any]],
    *,
    parameter_columns: Sequence[str] | None = None,
    target_column: str = "objective",
    campaign_id_column: str = "campaign_id",
    iteration_column: str = "iteration",
    timestamp_column: str = "timestamp",
    spdx_license: str = "Apache-2.0",
    max_turnaround_s: float = 14_400.0,
) -> list[SDLCampaignRecord]:
    """Parse generic `ScatterLab` (`Apache-2.0`) tabular BO campaign logs (CSV, JSONL, or mappings)."""
    verify_campaign_license(spdx_license, commercial_only=True)
    if isinstance(source, (str, os.PathLike)):
        path = Path(source)
        if not path.is_file():
            raise FileNotFoundError(f"ScatterLab log file not found: {path}")
        if path.suffix.lower() in (".jsonl", ".ndjson"):
            rows = [
                json.loads(ln)
                for ln in path.read_text(encoding="utf-8").splitlines()
                if ln.strip() and not ln.lstrip().startswith("#")
            ]
        else:
            rows = pd.read_csv(path, comment="#").to_dict(orient="records")
    else:
        rows = [dict(r) for r in source]

    if not rows:
        return []

    if parameter_columns is None:
        inferred = [k for k in rows[0].keys() if str(k).startswith(("param_", "x_"))]
        if not inferred:
            reserved = {
                target_column,
                campaign_id_column,
                iteration_column,
                timestamp_column,
                "run_id",
                "status",
                "aborted",
                "sensor_saturated",
                "turnaround_s",
                "qc_passed",
                "qc_flags",
            }
            inferred = [
                k
                for k, v in rows[0].items()
                if k not in reserved and isinstance(v, (int, float)) and not isinstance(v, bool)
            ]
        param_cols = tuple(inferred)
    else:
        param_cols = tuple(parameter_columns)

    if not param_cols:
        raise ValueError("Could not infer ScatterLab parameter_columns; pass parameter_columns explicitly")

    records: list[SDLCampaignRecord] = []
    for idx, r in enumerate(rows, start=1):
        flags: list[str] = []
        status = str(r.get("status", "ok") or "ok").strip().lower()
        if bool(r.get("aborted", False)) or status in ("aborted", "error", "failed", "timeout"):
            flags.append("EXECUTION_ABORTED")
        if bool(r.get("sensor_saturated", False)):
            flags.append("SENSOR_SATURATION")
        tat = float(r.get("turnaround_s", 60.0) or 60.0)
        if not math.isfinite(tat) or tat <= 0.0 or tat > max_turnaround_s:
            flags.append("ABNORMAL_TURNAROUND_TIME")

        params: dict[str, float] = {}
        for col in param_cols:
            v = float(r.get(col, float("nan")))
            if not math.isfinite(v):
                flags.append(f"NONFINITE_PARAM_{col.upper()}")
            params[col] = v

        y_raw = r.get(target_column, float("nan"))
        try:
            y_val = float(y_raw)
        except (TypeError, ValueError):
            y_val = float("nan")
        if not math.isfinite(y_val):
            flags.append("MISSING_OR_NONFINITE_TARGET")

        cid = str(r.get(campaign_id_column, "scatterlab_campaign_1"))
        it = int(r.get(iteration_column, idx))
        ts = str(r.get(timestamp_column, f"2026-01-01T00:{idx // 60:02d}:{idx % 60:02d}"))
        rid = str(r.get("run_id", f"SLAB_{idx:04d}"))

        records.append(
            SDLCampaignRecord(
                run_id=rid,
                dataset_id="scatterlab_bo_logs",
                campaign_id=cid,
                iteration=it,
                timestamp=ts,
                parameters=params,
                target_value=y_val if math.isfinite(y_val) else 0.0,
                target_name=target_column,
                telemetry={"status": status, "turnaround_s": tat},
                qc_passed=(len(flags) == 0),
                qc_flags=tuple(dict.fromkeys(flags)),
                spdx_license=spdx_license,
                citation_doi="10.5281/zenodo.10697995",
            )
        )
    return records


# ---------------------------------------------------------------------------
# Stage 3: Strictly Causal Expanding-Prefix Dataset Builder
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CausalPrefixSlice:
    """Single leak-free chronological expanding prefix `(history[0:t], candidate_pool[t:])`."""

    prefix_end: int
    cutoff_timestamp: str
    next_pool_timestamp: str
    feature_names: tuple[str, ...]
    X_train: np.ndarray
    y_train: np.ndarray
    X_cal: np.ndarray
    y_cal: np.ndarray
    X_pool: np.ndarray
    y_pool: np.ndarray
    history_run_ids: tuple[str, ...]
    pool_run_ids: tuple[str, ...]
    n_history_raw: int
    n_history_quarantined_qc: int
    n_pool_clean: int
    n_pool_quarantined_qc: int


def sort_records_chronologically(records: Sequence[SDLCampaignRecord]) -> list[SDLCampaignRecord]:
    """Order SDL records strictly monotonically by `(timestamp, campaign_id, iteration, run_id)`."""
    return sorted(
        records,
        key=lambda r: (r.timestamp, r.campaign_id, int(r.iteration), r.run_id),
    )


def assert_strictly_causal_prefix(
    history_records: Sequence[SDLCampaignRecord],
    pool_records: Sequence[SDLCampaignRecord],
) -> None:
    """Fail-closed invariant check ensuring zero future-to-past temporal or run-ID leakage."""
    if not history_records:
        raise ValueError("Causal prefix history_records must be non-empty")
    if not pool_records:
        raise ValueError("Causal prefix pool_records must be non-empty")

    hist_ids = {r.run_id for r in history_records}
    pool_ids = {r.run_id for r in pool_records}
    overlap = hist_ids & pool_ids
    if overlap:
        raise ValueError(f"Run-ID leakage between history and future pool: {sorted(overlap)}")

    for idx in range(1, len(history_records)):
        if history_records[idx].timestamp < history_records[idx - 1].timestamp:
            raise ValueError(
                f"History not chronologically ordered at index {idx}: "
                f"{history_records[idx - 1].timestamp} > {history_records[idx].timestamp}"
            )
    for idx in range(1, len(pool_records)):
        if pool_records[idx].timestamp < pool_records[idx - 1].timestamp:
            raise ValueError(
                f"Candidate pool not chronologically ordered at index {idx}: "
                f"{pool_records[idx - 1].timestamp} > {pool_records[idx].timestamp}"
            )

    max_hist_ts = history_records[-1].timestamp
    min_pool_ts = pool_records[0].timestamp
    if max_hist_ts > min_pool_ts:
        raise ValueError(
            f"Temporal causality violation: history max timestamp {max_hist_ts!r} "
            f"exceeds future pool min timestamp {min_pool_ts!r}"
        )


def _records_to_xy(
    records: Sequence[SDLCampaignRecord],
    feature_names: Sequence[str],
) -> tuple[np.ndarray, np.ndarray]:
    if not records:
        return np.zeros((0, len(feature_names)), dtype=np.float64), np.zeros(0, dtype=np.float64)
    X = np.asarray(
        [[float(r.parameters[col]) for col in feature_names] for r in records],
        dtype=np.float64,
    )
    y = np.asarray([float(r.target_value) for r in records], dtype=np.float64)
    return X, y


def build_causal_expanding_prefixes(
    records: Sequence[SDLCampaignRecord],
    *,
    min_history: int = 24,
    step_size: int = 8,
    min_pool: int = 8,
    cal_fraction: float = 0.30,
    min_cal_size: int = 10,
    quarantine_qc_failures: bool = True,
    feature_names: Sequence[str] | None = None,
) -> list[CausalPrefixSlice]:
    """Construct leak-free expanding prefixes `(history[0:t], candidate_pool[t:])`.

    Records are first sorted strictly by chronological `(timestamp, campaign_id, iteration)`.
    Within `history[0:t]`, when `quarantine_qc_failures=True`, hardware-failed runs
    (`qc_passed=False`) are quarantined before splitting clean history into `(train, cal)`
    using an interleaved causal strided holdout (`history_clean` only, zero future points).
    Evaluation on `candidate_pool[t:]` is always measured against QC-verified ground truth so
    corrupted sensor spikes (e.g. `+32.4M Ohm` rail saturation) are never rewarded as false hits.
    """
    if not records:
        raise ValueError("records must be non-empty")
    if not (0.10 <= float(cal_fraction) <= 0.50):
        raise ValueError(f"cal_fraction must lie in [0.10, 0.50], got {cal_fraction}")

    ordered = sort_records_chronologically(records)
    fcols = tuple(feature_names) if feature_names is not None else tuple(ordered[0].parameters.keys())
    n_total = len(ordered)

    slices: list[CausalPrefixSlice] = []
    t = int(min_history)
    while t <= n_total - int(min_pool):
        raw_hist = ordered[:t]
        raw_pool = ordered[t:]
        assert_strictly_causal_prefix(raw_hist, raw_pool)

        if quarantine_qc_failures:
            usable_hist = [r for r in raw_hist if r.qc_passed]
            n_hist_quarantined = len(raw_hist) - len(usable_hist)
        else:
            usable_hist = [
                r
                for r in raw_hist
                if math.isfinite(r.target_value)
                and all(math.isfinite(float(r.parameters[c])) for c in fcols)
            ]
            n_hist_quarantined = len(raw_hist) - len(usable_hist)

        clean_pool = [r for r in raw_pool if r.qc_passed]
        n_pool_quarantined = len(raw_pool) - len(clean_pool)

        if len(usable_hist) >= max(8, min_cal_size + 4) and len(clean_pool) >= min_pool:
            n_h = len(usable_hist)
            n_cal = max(int(min_cal_size), int(round(n_h * float(cal_fraction))))
            n_cal = min(n_cal, n_h - 4)

            # Causal recency-weighted strided calibration subset strictly inside usable_hist[0:t]
            stride = max(2, n_h // n_cal)
            cal_mask = np.zeros(n_h, dtype=bool)
            # Anchor calibration toward the most recent causal prefix entries + strided coverage
            recent_half = max(1, n_cal // 2)
            cal_mask[n_h - recent_half :] = True
            idx_cursor = n_h - recent_half - 1
            while int(np.sum(cal_mask)) < n_cal and idx_cursor >= 0:
                cal_mask[idx_cursor] = True
                idx_cursor -= stride
            if int(np.sum(cal_mask)) < n_cal:
                for back_i in range(n_h - 1, -1, -1):
                    if not cal_mask[back_i]:
                        cal_mask[back_i] = True
                        if int(np.sum(cal_mask)) >= n_cal:
                            break

            tr_recs = [usable_hist[i] for i in range(n_h) if not cal_mask[i]]
            cal_recs = [usable_hist[i] for i in range(n_h) if cal_mask[i]]

            X_tr, y_tr = _records_to_xy(tr_recs, fcols)
            X_cal, y_cal = _records_to_xy(cal_recs, fcols)
            X_pool, y_pool = _records_to_xy(clean_pool, fcols)

            slices.append(
                CausalPrefixSlice(
                    prefix_end=t,
                    cutoff_timestamp=raw_hist[-1].timestamp,
                    next_pool_timestamp=raw_pool[0].timestamp,
                    feature_names=fcols,
                    X_train=X_tr,
                    y_train=y_tr,
                    X_cal=X_cal,
                    y_cal=y_cal,
                    X_pool=X_pool,
                    y_pool=y_pool,
                    history_run_ids=tuple(r.run_id for r in usable_hist),
                    pool_run_ids=tuple(r.run_id for r in clean_pool),
                    n_history_raw=len(raw_hist),
                    n_history_quarantined_qc=n_hist_quarantined,
                    n_pool_clean=len(clean_pool),
                    n_pool_quarantined_qc=n_pool_quarantined,
                )
            )
        t += max(1, int(step_size))

    return slices


# ---------------------------------------------------------------------------
# Stage 4: Counterfactual TrustRegionAdvisor Replay & Conformal Drift Benchmark
# ---------------------------------------------------------------------------


def _evaluate_policy_selection(
    model: ConformalTrustModel,
    X_pool: np.ndarray,
    y_pool: np.ndarray,
    *,
    policy: str,
    batch_size: int,
    maximize: bool,
    best_train_y: float,
    seed: int,
) -> dict[str, float]:
    n_take = min(int(batch_size), len(X_pool))
    res = model.predict(X_pool, use_mondrian=True, include_unclipped=True)
    pred = np.asarray(res["pred"], dtype=np.float64)
    pred_u = np.asarray(res["pred_unclipped"], dtype=np.float64)
    lo = np.asarray(res["lo"], dtype=np.float64)
    hi = np.asarray(res["hi"], dtype=np.float64)
    dists = np.asarray(res["distance"], dtype=np.float64)
    trusted = np.asarray(res["trusted"], dtype=bool)
    pool_idx = np.arange(len(X_pool), dtype=int)

    if policy == "random":
        rng = np.random.default_rng(seed)
        chosen = np.sort(rng.choice(len(X_pool), size=n_take, replace=False))
    elif policy == "greedy":
        dir_p = pred if maximize else -pred
        dir_pu = pred_u if maximize else -pred_u
        chosen = pool_idx[np.lexsort((pool_idx, -dir_pu, -dir_p))[:n_take]]
    elif policy == "unconstrained_conformal_ucb":
        up_rad = np.maximum(hi - pred, 0.0)
        lo_rad = np.maximum(pred - lo, 0.0)
        ucb = (pred + up_rad) if maximize else -(pred - lo_rad)
        dir_pu = pred_u if maximize else -pred_u
        chosen = pool_idx[np.lexsort((pool_idx, -dir_pu, -ucb))[:n_take]]
    elif policy == "tr_conformal_ucb":
        props = TrustRegionAdvisor(model).propose(
            X_pool, mode="conformal_ucb", batch_size=n_take, maximize=maximize
        )
        chosen = np.asarray([p.pool_index for p in props], dtype=int)
    elif policy == "tr_conformal_ei":
        props = TrustRegionAdvisor(model).propose(
            X_pool,
            mode="conformal_ei",
            batch_size=n_take,
            maximize=maximize,
            best_y=best_train_y,
        )
        chosen = np.asarray([p.pool_index for p in props], dtype=int)
    else:
        raise ValueError(f"Unsupported replay policy {policy!r}")

    sel_y = y_pool[chosen]
    pool_opt = float(np.max(y_pool) if maximize else np.min(y_pool))
    best_sel = float(np.max(sel_y) if maximize else np.min(sel_y))
    regret = max(0.0, (pool_opt - best_sel) if maximize else (best_sel - pool_opt))
    return {
        "selected_best_y": best_sel,
        "selected_mean_y": float(np.mean(sel_y)),
        "simple_regret": regret,
        "selected_pred_mae": float(np.mean(np.abs(sel_y - pred[chosen]))),
        "selected_ood_fraction": float(np.mean(~trusted[chosen])),
        "selected_mean_distance": float(np.mean(dists[chosen])),
    }


def replay_sdl_campaign_benchmark(
    records: Sequence[SDLCampaignRecord],
    *,
    maximize: bool = True,
    min_history: int = 24,
    step_size: int = 8,
    min_pool: int = 8,
    batch_size: int = 5,
    alpha: float = 0.10,
    trust_pct: float = 80.0,
    k: int = 5,
    surrogate: str = "frontier_ensemble",
    distance_metric: str = "euclidean",
    nonconformity: str = "normalized",
    domain_bounds: tuple[float, float] | None = None,
    quarantine_qc_failures: bool = True,
    policies: Sequence[str] = (
        "tr_conformal_ucb",
        "tr_conformal_ei",
        "unconstrained_conformal_ucb",
        "greedy",
        "random",
    ),
    seed: int = 0,
) -> dict[str, Any]:
    """Replay `TrustRegionAdvisor`, conformal coverage & kNN drift across causal SDL prefixes."""
    prefixes = build_causal_expanding_prefixes(
        records,
        min_history=min_history,
        step_size=step_size,
        min_pool=min_pool,
        quarantine_qc_failures=quarantine_qc_failures,
    )
    if not prefixes:
        raise ValueError("No valid causal prefixes constructed; reduce min_history or min_pool")

    step_reports: list[dict[str, Any]] = []
    policy_accum: dict[str, list[dict[str, float]]] = {p: [] for p in policies}

    for step_i, pslice in enumerate(prefixes):
        eff_k = min(int(k), max(1, len(pslice.X_train) - 1))
        model = fit_and_calibrate(
            pslice.X_train,
            pslice.y_train,
            pslice.X_cal,
            pslice.y_cal,
            alpha=alpha,
            k=eff_k,
            trust_pct=trust_pct,
            seed=seed,
            nonconformity=nonconformity,
            distance_metric=distance_metric,
            surrogate=surrogate,
            domain_bounds=domain_bounds,
            feature_names=pslice.feature_names,
        )

        res = model.predict(pslice.X_pool, use_mondrian=True)
        inside = np.asarray(res["trusted"], dtype=bool)
        outside = ~inside
        dists = np.asarray(res["distance"], dtype=np.float64)

        cov_in, width_in, mae_in = summarize(
            pslice.y_pool, res["lo"], res["hi"], inside, pred=res["pred"]
        )
        cov_out, width_out, mae_out = summarize(
            pslice.y_pool, res["lo"], res["hi"], outside, pred=res["pred"]
        )
        cov_all, width_all, mae_all = summarize(
            pslice.y_pool,
            res["lo"],
            res["hi"],
            np.ones(len(pslice.y_pool), dtype=bool),
            pred=res["pred"],
        )

        best_tr = float(np.max(pslice.y_train) if maximize else np.min(pslice.y_train))
        pol_step: dict[str, dict[str, float]] = {}
        for pol in policies:
            p_metrics = _evaluate_policy_selection(
                model,
                pslice.X_pool,
                pslice.y_pool,
                policy=pol,
                batch_size=batch_size,
                maximize=maximize,
                best_train_y=best_tr,
                seed=seed * 997 + step_i + 1,
            )
            pol_step[pol] = p_metrics
            policy_accum[pol].append(p_metrics)

        step_reports.append(
            {
                "prefix_end": pslice.prefix_end,
                "cutoff_timestamp": pslice.cutoff_timestamp,
                "next_pool_timestamp": pslice.next_pool_timestamp,
                "n_train": int(len(pslice.X_train)),
                "n_cal": int(len(pslice.X_cal)),
                "n_history_quarantined_qc": pslice.n_history_quarantined_qc,
                "n_pool_clean": pslice.n_pool_clean,
                "n_pool_quarantined_qc": pslice.n_pool_quarantined_qc,
                "threshold": float(model.threshold),
                "mean_pool_knn_distance": float(np.mean(dists)),
                "drift_ratio_to_threshold": float(np.mean(dists) / max(model.threshold, 1e-9)),
                "ood_pool_fraction": float(np.mean(outside)),
                "answered_fraction": float(np.mean(inside)),
                "cov_in": cov_in,
                "cov_out": cov_out,
                "cov_all": cov_all,
                "mae_in": mae_in,
                "mae_out": mae_out,
                "mae_all": mae_all,
                "width_in": width_in,
                "width_all": width_all,
                "policies": pol_step,
            }
        )

    def _finite_mean(vals: Sequence[float]) -> float:
        arr = np.asarray(vals, dtype=np.float64)
        fin = arr[np.isfinite(arr)]
        return float(np.mean(fin)) if fin.size > 0 else float("nan")

    policy_summary = {
        pol: {
            "mean_selected_best_y": _finite_mean([m["selected_best_y"] for m in mlist]),
            "mean_selected_mean_y": _finite_mean([m["selected_mean_y"] for m in mlist]),
            "mean_simple_regret": _finite_mean([m["simple_regret"] for m in mlist]),
            "mean_selected_pred_mae": _finite_mean([m["selected_pred_mae"] for m in mlist]),
            "mean_selected_ood_fraction": _finite_mean([m["selected_ood_fraction"] for m in mlist]),
        }
        for pol, mlist in policy_accum.items()
    }

    total_qc_failed = sum(1 for r in records if not r.qc_passed)
    return {
        "dataset_id": records[0].dataset_id,
        "target_name": records[0].target_name,
        "spdx_license": records[0].spdx_license,
        "citation_doi": records[0].citation_doi,
        "n_total_records": len(records),
        "n_qc_passed": len(records) - total_qc_failed,
        "n_qc_quarantined": total_qc_failed,
        "quarantine_qc_failures": bool(quarantine_qc_failures),
        "n_causal_prefixes": len(step_reports),
        "mean_cov_in": _finite_mean([s["cov_in"] for s in step_reports]),
        "mean_cov_all": _finite_mean([s["cov_all"] for s in step_reports]),
        "mean_mae_in": _finite_mean([s["mae_in"] for s in step_reports]),
        "mean_mae_all": _finite_mean([s["mae_all"] for s in step_reports]),
        "mean_ood_pool_fraction": _finite_mean([s["ood_pool_fraction"] for s in step_reports]),
        "mean_drift_ratio": _finite_mean([s["drift_ratio_to_threshold"] for s in step_reports]),
        "policy_summary": policy_summary,
        "prefix_steps": step_reports,
    }


def run_bundled_sdl_campaign_suite(
    *,
    alpha: float = 0.10,
    trust_pct: float = 80.0,
    batch_size: int = 5,
    seed: int = 0,
) -> dict[str, Any]:
    """Run full counterfactual replay + QC-gate ablation across both bundled Zenodo SDL campaigns."""
    tf_records = load_bundled_sdl_campaign_records("sdl_thinfilm_16901298")
    aunp_records = load_bundled_sdl_campaign_records("sdl_aunp_17786205")

    # Extend Thin-Film prefix scan into Campaign 2 (min_history=48..60) so QC-gate ablation
    # directly tests what happens when Campaign 2's -13.6M / +32.4M Ohm rail-saturation runs
    # enter history without quarantine vs with Stage 2 Hardware Execution QC Gate.
    tf_clean = replay_sdl_campaign_benchmark(
        tf_records,
        maximize=True,
        min_history=24,
        step_size=10,
        min_pool=8,
        batch_size=batch_size,
        alpha=alpha,
        trust_pct=trust_pct,
        quarantine_qc_failures=True,
        seed=seed,
    )
    tf_unquarantined = replay_sdl_campaign_benchmark(
        tf_records,
        maximize=True,
        min_history=48,
        step_size=8,
        min_pool=8,
        batch_size=batch_size,
        alpha=alpha,
        trust_pct=trust_pct,
        quarantine_qc_failures=False,
        seed=seed,
    )
    tf_camp2_clean = replay_sdl_campaign_benchmark(
        tf_records,
        maximize=True,
        min_history=48,
        step_size=8,
        min_pool=8,
        batch_size=batch_size,
        alpha=alpha,
        trust_pct=trust_pct,
        quarantine_qc_failures=True,
        seed=seed,
    )

    aunp_clean = replay_sdl_campaign_benchmark(
        aunp_records,
        maximize=True,
        min_history=30,
        step_size=15,
        min_pool=12,
        batch_size=batch_size,
        alpha=alpha,
        trust_pct=trust_pct,
        quarantine_qc_failures=True,
        seed=seed,
    )

    return {
        "schema_version": "lab-decide-sdl-campaign-replay/v1",
        "datasets": {
            "sdl_thinfilm_16901298": tf_clean,
            "sdl_aunp_17786205": aunp_clean,
        },
        "qc_gate_ablation_thinfilm_campaign2": {
            "with_qc_gate_mae_all": tf_camp2_clean["mean_mae_all"],
            "without_qc_gate_mae_all": tf_unquarantined["mean_mae_all"],
            "with_qc_gate_regret_tr_ucb": tf_camp2_clean["policy_summary"]["tr_conformal_ucb"][
                "mean_simple_regret"
            ],
            "without_qc_gate_regret_tr_ucb": tf_unquarantined["policy_summary"]["tr_conformal_ucb"][
                "mean_simple_regret"
            ],
        },
    }


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, float):
        return round(obj, 6) if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    return obj


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m lab_decide.campaign_log_pipeline",
        description="SDL Closed-Loop Campaign History Pipeline (QC Gate + Causal Prefix Replay).",
    )
    parser.add_argument(
        "--dataset",
        choices=("all", "sdl_thinfilm_16901298", "sdl_aunp_17786205", "scatterlab_bo_logs"),
        default="all",
        help="Registered SDL campaign dataset to replay (default: all bundled Zenodo campaigns).",
    )
    parser.add_argument(
        "--scatterlab-path",
        type=str,
        default=None,
        help="Path to CSV/JSONL campaign table when --dataset scatterlab_bo_logs is used.",
    )
    parser.add_argument("--alpha", type=float, default=0.10, help="Target miscoverage rate alpha.")
    parser.add_argument("--trust-pct", type=float, default=80.0, help="kNN applicability-domain percentile.")
    parser.add_argument("--batch-size", type=int, default=5, help="Counterfactual top-B batch size.")
    parser.add_argument("--seed", type=int, default=0, help="Deterministic random seed.")
    parser.add_argument("--list-datasets", action="store_true", help="List registered SDL log specs.")
    parser.add_argument("--json", action="store_true", help="Emit JSON report to stdout.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.list_datasets:
        payload = [spec.to_dict() for spec in SDL_CAMPAIGN_DATASETS.values()]
        if args.json:
            print(json.dumps(payload, indent=2))
        else:
            for s in SDL_CAMPAIGN_DATASETS.values():
                print(
                    f"{s.dataset_id:<24} {s.spdx_license:<10} runs={s.n_total_runs:<4} "
                    f"target={s.target_column} ({s.citation_doi})"
                )
        return 0

    if args.dataset == "all":
        suite = _json_safe(
            run_bundled_sdl_campaign_suite(
                alpha=args.alpha,
                trust_pct=args.trust_pct,
                batch_size=args.batch_size,
                seed=args.seed,
            )
        )
        if args.json:
            print(json.dumps(suite, indent=2))
        else:
            for ds_id, rep in suite["datasets"].items():
                tr_m = rep["policy_summary"]["tr_conformal_ucb"]
                gr_m = rep["policy_summary"]["greedy"]
                rd_m = rep["policy_summary"]["random"]
                print(
                    f"[{ds_id}] runs={rep['n_total_records']} (qc_ok={rep['n_qc_passed']}, "
                    f"quarantined={rep['n_qc_quarantined']}) | prefixes={rep['n_causal_prefixes']} "
                    f"| cov_in={rep['mean_cov_in']} mae_in={rep['mean_mae_in']}"
                )
                print(
                    f"  tr_conformal_ucb regret={tr_m['mean_simple_regret']} (ood={tr_m['mean_selected_ood_fraction']}) "
                    f"| greedy regret={gr_m['mean_simple_regret']} (ood={gr_m['mean_selected_ood_fraction']}) "
                    f"| random regret={rd_m['mean_simple_regret']}"
                )
            ab = suite["qc_gate_ablation_thinfilm_campaign2"]
            print(
                f"[QC Gate Ablation - Thin-Film Campaign 2] "
                f"MAE with QC gate={ab['with_qc_gate_mae_all']} vs without QC gate={ab['without_qc_gate_mae_all']}"
            )
        return 0

    if args.dataset == "scatterlab_bo_logs":
        if not args.scatterlab_path:
            print("Error: --scatterlab-path is required for --dataset scatterlab_bo_logs", file=sys.stderr)
            return 2
        recs = parse_scatterlab_campaign_table(args.scatterlab_path)
        rep = _json_safe(
            replay_sdl_campaign_benchmark(
                recs,
                alpha=args.alpha,
                trust_pct=args.trust_pct,
                batch_size=args.batch_size,
                seed=args.seed,
            )
        )
    else:
        spec = SDL_CAMPAIGN_DATASETS[args.dataset]
        recs = load_bundled_sdl_campaign_records(args.dataset)
        rep = _json_safe(
            replay_sdl_campaign_benchmark(
                recs,
                maximize=spec.maximize,
                alpha=args.alpha,
                trust_pct=args.trust_pct,
                batch_size=args.batch_size,
                seed=args.seed,
            )
        )

    if args.json:
        print(json.dumps(rep, indent=2))
    else:
        print(
            f"[{rep['dataset_id']}] runs={rep['n_total_records']} qc_ok={rep['n_qc_passed']} "
            f"cov_in={rep['mean_cov_in']} mae_in={rep['mean_mae_in']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
