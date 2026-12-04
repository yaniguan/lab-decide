# Self-Driving Lab (SDL) Closed-Loop Campaign History Pipeline

`src/lab_decide/campaign_log_pipeline.py` implements **Pipeline 6** of the Auto-Lab public lab-log suite: end-to-end ingestion, pre-BO hardware execution quality control, strictly causal expanding-prefix splitting, and counterfactual `TrustRegionAdvisor` + Mondrian conformal replay over real autonomous laboratory campaign histories.

## 1. Verified Public SDL Campaign Datasets

| `dataset_id` | Public Source & DOI | SPDX License | Runs | Inputs | Measured Objective | Bundled Compact Asset |
|---|---|---|---:|---|---|---|
| `sdl_thinfilm_16901298` | *Optimization of Thin Alloy Films in a Self-Driving Lab* ([`10.5281/zenodo.16901298`](https://doi.org/10.5281/zenodo.16901298)) | `CC-BY-4.0` | `72` (`64` QC-clean, `8` quarantined) | `Ni_M`, `Fe_M`, `i_dep_mA_cm2`, `t_dep_s` | `lpr_resistance_ohm` (`Ohm`, maximize) | `src/lab_decide/resources/sdl_thinfilm_campaign.csv` (`13.7 KB`) |
| `sdl_aunp_17786205` | *Synthesis data of gold nanoparticle using autonomous lab* — `KIST_CSRC` ([`10.5281/zenodo.17786205`](https://doi.org/10.5281/zenodo.17786205)) | `CC-BY-4.0` | `119` (`117` QC-clean, `2` quarantined) | `gold_uL`, `AgNO3_uL`, `HCl_uL`, `AscorbicAcid_uL`, `goldSeed_uL`, molar volume ratios | `plasmon_peak_abs` (`AU`, maximize), $\lambda_{\max}$, FWHM | `src/lab_decide/resources/sdl_aunp_campaign.csv` (`30.2 KB`) |
| `scatterlab_bo_logs` | `ScatterLab` Closed-Loop BO Campaign Logs ([`scattering-central/ScatterLab`](https://github.com/scattering-central/ScatterLab), `10.5281/zenodo.10697995`) | `Apache-2.0` | Variable | `param_*` / numeric BO columns | `objective` | Generic CSV / JSONL parser |

Raw multi-megabyte `.zip` archives (`Experiment_Data.zip`, `TrainSet_withAL.zip`, `eval_set.zip`) are fetched and SHA-256 verified on demand into gitignored `data/sdl_logs/` via `scripts/fetch_sdl_campaign_logs.py` and are never committed to Git.

## 2. Four-Stage Pipeline Architecture

### Stage 1: Raw SDL Execution Log & Telemetry Parser
- **Thin-Film Alloy SDL (`parse_thinfilm_sdl_archive`, `parse_thinfilm_campaign_log_text`)**: Parses timestamped fluidic & robotic execution traces (`LOG_Campaign1.txt`, `LOG_Campaign2.txt`) to recover grid coordinates, Ni/Fe molarity and current/time setpoints, dispensed water/Ni/Fe volumes, cumulative syringe-pump withdrawal & infusion durations (`s`), run turnaround times, and controller non-reproducibility warnings, joined with dual-cell chronopotentiometry (`CPs/RUN_01..72`) and linear polarization resistance (`LPRs/RUN_01..72`) readouts.
- **Autonomous AuNP Synthesis (`parse_aunp_sdl_archives`, `parse_aunp_synthesis_json`, `extract_uv_vis_plasmon_features`)**: Parses `KIST_CSRC` robotic synthesis JSONs (`metadata`, `algorithm`, `process.Synthesis` pump dispenses and heating/stirring setpoints, and `result.UV_GetAbs` 2,048-channel spectra). Recomputes plasmonic peak wavelength $\lambda_{\max}$, peak absorbance height, topographic prominence, and FWHM directly from `Wavelength` and boxcar-smoothed `RawSpectrum` (recovering true per-vial LSPR peaks where template `lambdamax` metadata fields were left cached).
- **ScatterLab Generic BO Logs (`parse_scatterlab_campaign_table`)**: Parses CSV/JSONL closed-loop campaign tables with automatic parameter inference and SPDX license validation (`verify_campaign_license`).

### Stage 2: Hardware Execution QC Gate (`audit_thinfilm_run_qc`, `audit_aunp_run_qc`)
Audits physical execution telemetry **before** surrogate fitting so corrupted hardware runs are quarantined (`qc_passed=False`) rather than poisoning GP/GBDT/`FrontierEnsembleRegressor` surrogates or conformal quantiles:
- **Thin-Film Campaign 2 Real Fault Detection**: Automatically flags all `8` real hardware-corrupted runs (`RUN_47, 52, 58, 61, 64, 66, 67, 72`) where `CELL1` hit potentiostat compliance rail saturation (`-6.2667 V`), causing `LPR` polarization resistance to explode to `-13.61M Ohm` .. `+32.44M Ohm` (`POTENTIOSTAT_RAIL_SATURATION`, `INVALID_LPR_POLARIZATION_RESISTANCE`, `REPLICATE_CELL_DIVERGENCE`, `CONTROLLER_NON_REPRODUCIBLE`).
- **Autonomous AuNP Real Fault Detection**: Flags aborted/incomplete dispenses, spectrometer saturation (`> 3.2 AU`), dark-reference baseline drift (`< -0.12 AU`), transient cosmic/lamp spikes, and severe queue stalls (`> 18,000 s` / `> 5 h` colloidal seed aging in `eval49.json` and `eval50.json`).

### Stage 3: Strictly Causal Expanding-Prefix Dataset Builder (`build_causal_expanding_prefixes`)
- Sorts runs monotonically by real execution timestamp (`sort_records_chronologically`) — resolving non-monotonic file numbering such as `TrainSet_withAL/21..30.json` (`2025-03-10`) preceding `1..20.json` (`2025-03-11`).
- Enforces `assert_strictly_causal_prefix(history[0:t], candidate_pool[t:])` so future rounds never leak into past training or conformal calibration sets.

### Stage 4: Counterfactual `TrustRegionAdvisor` Replay & Conformal Drift Benchmark
Evaluates `TrustRegionAdvisor` (`tr_conformal_ucb`, `tr_conformal_ei`) against `unconstrained_conformal_ucb`, `greedy`, and `random` across expanding causal prefixes (`seed=0`, `batch_size=5`, `alpha=0.10`, `trust_pct=80.0`):
- **`sdl_thinfilm_16901298`**: `tr_conformal_ucb` achieves **`113.56 Ohm`** mean simple regret (`0.0%` OOD picks) vs `193.21 Ohm` (`greedy`, `10.0%` OOD) and `230.84 Ohm` (`random`). Quarantining the `8` rail-saturated Campaign 2 runs via the Hardware QC Gate reduces out-of-sample surrogate MAE from **`283,298.50 Ohm`** down to **`389.15 Ohm`** (`728x` error reduction).
- **`sdl_aunp_17786205`**: `tr_conformal_ucb` achieves **`0.118 AU`** mean simple regret (`0.0%` OOD picks, `96.9%` inside-domain empirical conformal coverage) vs `0.155 AU` (`greedy`) and `0.267 AU` (`random`).

## 3. CLI Usage

```bash
python -m lab_decide.campaign_log_pipeline --list-datasets
python -m lab_decide.campaign_log_pipeline
python -m lab_decide.campaign_log_pipeline --dataset sdl_thinfilm_16901298 --json
python scripts/fetch_sdl_campaign_logs.py --list
```
