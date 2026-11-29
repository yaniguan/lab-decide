"""Round 13 (`R13`) Performance & Campaign Efficiency Benchmark (`results/r13_batch_qei_squeeze.json`).

Measures:
1. Before vs After Molecular Pairwise Tanimoto + Nearest-Neighbor Conformal Trust Gate Latency
   (`candidates/sec`, `ms`, memory compression, and `100.0%` exact distance/gate parity) on a
   `5,500`-candidate real molecular pool (`AqSolDB` 1024-bit Morgan fingerprints) and `5,500`-candidate
   tiled `ESOL` Morgan fingerprint pool across:
   - Per-molecule Python/NumPy dot-product & sort loop (`tanimoto_knn_loop_reference`),
   - Off-the-shelf `scikit-learn` `NearestNeighbors(metric="jaccard")`,
   - Vectorized `uint8` LUT popcount (`backend="bitpacked_lut"`),
   - Vectorized `uint8` LUT popcount + exact `float32` SIMD BLAS SGEMM (`backend="blas"` & `gate_packed`),
   - Vectorized `PyTorch` tensor path (`backend="torch"`).
2. 10-Seed (`0..9`) Step-by-Step Parallel `B = 8` (8-Channel Pipette) Plate Campaign Cumulative
   Top-Hit Discovery, Simple Regret, Intra-Plate Tanimoto Diversity, and OOD Fraction across:
   - `esol_delaney` (real SHA-pinned Delaney 2004 aqueous solubility, `1,123` deduplicated molecules),
   - `direct_arylation_shields` (real Shields et al. *Nature* 2021 Pd C-H arylation yields, `1,728` reactions),
   - `buchwald_hartwig_doyle` (real Ahneman et al. *Science* 2018 C-N coupling yields, `4,312` clean reactions).
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from sklearn.neighbors import NearestNeighbors

REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = str(REPO_ROOT / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from lab_decide import (  # noqa: E402
    BUNDLED_ESOL_RESOURCE_PATH,
    HAS_RDKIT,
    HAS_TORCH,
    BatchPlateAdvisor,
    BitPackedTanimotoConformalGate,
    TrustRegionAdvisor,
    conformal_threshold,
    default_dataset_cache_path,
    fetch_open_dataset,
    fit_and_calibrate,
    load_dataset,
    load_open_dataset,
    pack_binary_fingerprints,
    partition_splits,
    tanimoto_knn_loop_reference,
    tanimoto_similarity_matrix,
)

DEFAULT_OUTPUT_PATH = REPO_ROOT / "results" / "r13_batch_qei_squeeze.json"


def _mean_sd(vals: Sequence[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    sd = float(np.std(arr, ddof=1)) if arr.size >= 2 else 0.0
    return {"mean": round(float(np.mean(arr)), 6), "sd": round(sd, 6)}


def _featurize_binary_morgan_1024(smiles_list: Sequence[str]) -> np.ndarray:
    if not HAS_RDKIT:
        raise ImportError("RDKit is required to compute real Morgan fingerprints for R13 benchmark.")
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator

    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)
    out = np.zeros((len(smiles_list), 1024), dtype=np.uint8)
    for idx, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(str(smi).strip())
        if mol is not None:
            out[idx] = gen.GetFingerprintAsNumPy(mol)
    return out


def benchmark_tanimoto_conformal_gate_latency(
    *,
    n_ref: int = 1000,
    n_cal: int = 500,
    n_pool: int = 5500,
    k: int = 5,
    trust_pct: float = 80.0,
    repeats: int = 7,
) -> dict[str, Any]:
    """Benchmark Before vs After Tanimoto + conformal trust-region gate on 5,500+ real molecules."""
    aq_path = default_dataset_cache_path("aqsoldb")
    if os.path.isfile(aq_path):
        aq_bundle = load_open_dataset("aqsoldb", path=aq_path, offline=True)
        needed = n_ref + n_cal + n_pool
        fps_all = _featurize_binary_morgan_1024(aq_bundle.smiles[:needed])
        pool_dataset = "aqsoldb_real_morgan1024"
    else:
        esol_bundle = load_dataset(csv_path=BUNDLED_ESOL_RESOURCE_PATH, offline=True)
        base_fps = _featurize_binary_morgan_1024(esol_bundle.smiles)
        reps = int(np.ceil((n_ref + n_cal + n_pool) / len(base_fps)))
        fps_all = np.vstack([base_fps] * reps)[: n_ref + n_cal + n_pool]
        pool_dataset = "esol_real_morgan1024_tiled"

    X_tr_u8 = np.ascontiguousarray(fps_all[:n_ref], dtype=np.uint8)
    X_cal_u8 = np.ascontiguousarray(fps_all[n_ref : n_ref + n_cal], dtype=np.uint8)
    X_pool_u8 = np.ascontiguousarray(fps_all[n_ref + n_cal : n_ref + n_cal + n_pool], dtype=np.uint8)

    X_tr_f64 = X_tr_u8.astype(np.float64)
    X_cal_f64 = X_cal_u8.astype(np.float64)
    X_pool_f64 = X_pool_u8.astype(np.float64)
    Q_packed, Q_popcounts = pack_binary_fingerprints(X_pool_u8)

    # 1. Before Baseline A: Per-molecule Python/NumPy dot-product + sort loop
    t0 = time.perf_counter()
    d_cal_ref = tanimoto_knn_loop_reference(X_cal_f64, X_tr_f64, k=k)
    thr_ref = conformal_threshold(d_cal_ref, trust_pct=trust_pct)
    t_loop_start = time.perf_counter()
    d_pool_ref = tanimoto_knn_loop_reference(X_pool_f64, X_tr_f64, k=k)
    gate_ref = d_pool_ref <= thr_ref
    loop_sec = time.perf_counter() - t_loop_start
    _ = time.perf_counter() - t0

    # 2. Before Baseline B: Off-the-shelf scikit-learn NearestNeighbors(metric='jaccard')
    nn_jac = NearestNeighbors(n_neighbors=k, metric="jaccard").fit(X_tr_u8.astype(bool))
    _ = nn_jac.kneighbors(X_pool_u8[:64].astype(bool))
    sk_times: list[float] = []
    for _ in range(3):
        ts = time.perf_counter()
        d_sk, _ = nn_jac.kneighbors(X_pool_u8.astype(bool))
        _ = d_sk.mean(axis=1) <= thr_ref
        sk_times.append(time.perf_counter() - ts)
    sklearn_sec = float(np.median(sk_times))

    # 3. After: BitPackedTanimotoConformalGate across backends
    gate = BitPackedTanimotoConformalGate.fit(X_tr_u8, X_cal_u8, k=k, trust_pct=trust_pct)

    # Warmup
    _ = gate.gate(X_pool_u8, backend="blas")
    _ = gate.gate_packed(Q_packed, Q_popcounts, backend="blas")

    blas_times: list[float] = []
    for _ in range(repeats):
        ts = time.perf_counter()
        d_blas, g_blas = gate.gate(X_pool_u8, backend="blas")
        blas_times.append(time.perf_counter() - ts)
    blas_sec = float(np.median(blas_times))

    packed_times: list[float] = []
    for _ in range(repeats):
        ts = time.perf_counter()
        d_pack, g_pack = gate.gate_packed(Q_packed, Q_popcounts, backend="blas")
        packed_times.append(time.perf_counter() - ts)
    packed_sec = float(np.median(packed_times))

    lut_times: list[float] = []
    for _ in range(max(3, repeats // 2)):
        ts = time.perf_counter()
        d_lut, g_lut = gate.gate_packed(Q_packed, Q_popcounts, backend="bitpacked_lut")
        lut_times.append(time.perf_counter() - ts)
    lut_sec = float(np.median(lut_times))

    torch_info: dict[str, Any] = {"available": bool(HAS_TORCH)}
    if HAS_TORCH:
        import torch

        dev = "cuda" if torch.cuda.is_available() else "cpu"
        _ = gate.gate(X_pool_u8[:128], backend="torch", device=dev)
        pt_times: list[float] = []
        for _ in range(max(3, repeats // 2)):
            ts = time.perf_counter()
            d_pt, g_pt = gate.gate(X_pool_u8, backend="torch", device=dev)
            pt_times.append(time.perf_counter() - ts)
        pt_sec = float(np.median(pt_times))
        torch_info = {
            "available": True,
            "torch_version": str(torch.__version__),
            "device": dev,
            "latency_ms": round(pt_sec * 1000.0, 3),
            "candidates_per_sec": round(float(n_pool) / pt_sec, 1),
            "speedup_vs_loop_x": round(loop_sec / pt_sec, 2),
            "max_abs_distance_diff": float(np.max(np.abs(d_pt - d_pool_ref))),
            "exact_gate_parity_pct": round(100.0 * float(np.mean(g_pt == gate_ref)), 4),
        }

    max_diff_blas = float(np.max(np.abs(d_blas - d_pool_ref)))
    max_diff_pack = float(np.max(np.abs(d_pack - d_pool_ref)))
    max_diff_lut = float(np.max(np.abs(d_lut - d_pool_ref)))
    parity_pct = round(100.0 * float(np.mean(g_blas == gate_ref)), 4)
    assert parity_pct == 100.0
    assert float(np.mean(g_pack == gate_ref)) == 1.0
    assert float(np.mean(g_lut == gate_ref)) == 1.0

    return {
        "pool_dataset": pool_dataset,
        "n_reference_train": n_ref,
        "n_calibration": n_cal,
        "n_pool_candidates": n_pool,
        "fingerprint_bits": 1024,
        "k_neighbors": k,
        "trust_pct": trust_pct,
        "calibrated_threshold": round(float(gate.threshold), 6),
        "trusted_fraction": round(float(np.mean(gate_ref)), 6),
        "memory_footprint_bytes": {
            "float64_pool": int(X_pool_f64.nbytes),
            "bitpacked_uint8_pool": int(Q_packed.nbytes),
            "compression_ratio_vs_float64_x": round(float(X_pool_f64.nbytes) / float(Q_packed.nbytes), 1),
        },
        "before_per_molecule_loop": {
            "latency_ms": round(loop_sec * 1000.0, 3),
            "candidates_per_sec": round(float(n_pool) / loop_sec, 1),
        },
        "before_sklearn_jaccard_knn": {
            "latency_ms": round(sklearn_sec * 1000.0, 3),
            "candidates_per_sec": round(float(n_pool) / sklearn_sec, 1),
        },
        "after_bitpacked_blas_gate": {
            "latency_ms": round(blas_sec * 1000.0, 3),
            "candidates_per_sec": round(float(n_pool) / blas_sec, 1),
            "speedup_vs_loop_x": round(loop_sec / blas_sec, 2),
            "speedup_vs_sklearn_jaccard_x": round(sklearn_sec / blas_sec, 2),
        },
        "after_prepacked_u8_blas_gate": {
            "latency_ms": round(packed_sec * 1000.0, 3),
            "candidates_per_sec": round(float(n_pool) / packed_sec, 1),
            "speedup_vs_loop_x": round(loop_sec / packed_sec, 2),
            "speedup_vs_sklearn_jaccard_x": round(sklearn_sec / packed_sec, 2),
        },
        "after_bitpacked_u8_lut_popcount_gate": {
            "latency_ms": round(lut_sec * 1000.0, 3),
            "candidates_per_sec": round(float(n_pool) / lut_sec, 1),
            "speedup_vs_loop_x": round(loop_sec / lut_sec, 2),
            "max_abs_distance_diff": max_diff_lut,
        },
        "after_pytorch_tensor_gate": torch_info,
        "speedup_vs_per_molecule_loop_x": round(loop_sec / blas_sec, 2),
        "speedup_vs_sklearn_jaccard_x": round(sklearn_sec / blas_sec, 2),
        "max_abs_distance_diff": max(max_diff_blas, max_diff_pack),
        "exact_gate_decision_parity_pct": parity_pct,
    }


def _plate_diversity(X_plate: np.ndarray, fp_cols: np.ndarray | None = None) -> float:
    """Mean pairwise Tanimoto distance `1 - T(x_i, x_j)` across the `B` wells in a plate."""
    if len(X_plate) < 2:
        return 0.0
    sub = X_plate[:, fp_cols] if fp_cols is not None and fp_cols.size > 0 else X_plate
    sim = tanimoto_similarity_matrix(sub, backend="blas")
    tri = np.triu_indices(len(X_plate), k=1)
    return float(np.mean(1.0 - sim[tri]))


def _binary_cols(X: np.ndarray) -> np.ndarray | None:
    mask = np.all((np.abs(X) <= 1e-12) | (np.abs(X - 1.0) <= 1e-12), axis=0)
    return np.where(mask)[0] if int(np.sum(mask)) >= 8 else None


def benchmark_single_dataset_plate_campaign(
    dataset_id: str,
    X: np.ndarray,
    y: np.ndarray,
    *,
    target_unit: str,
    encoding_name: str,
    distance_metric: str,
    surrogate: str,
    domain_bounds: tuple[float, float],
    fracs: tuple[float, float, float, float],
    seeds: Sequence[int],
    rounds: int = 6,
    batch_size: int = 8,
    cal_update_frac: float = 0.20,
) -> dict[str, Any]:
    methods = ("random", "greedy", "tr_conformal_ei", "tr_conformal_ucb", "tr_plate_qei")
    top1pct_cutoff = float(np.percentile(y, 99.0))
    top3pct_cutoff = float(np.percentile(y, 97.0))
    fp_cols = _binary_cols(X)

    method_runs: dict[str, list[list[dict[str, Any]]]] = {m: [] for m in methods}

    for seed in seeds:
        sp = partition_splits(len(y), strategy="random", seed=int(seed), fracs=fracs)
        pool_opt = float(np.max(y[sp.pool_idx]))

        for method in methods:
            cur_tr = sp.train_idx.copy()
            cur_cal = sp.cal_idx.copy()
            cur_pool = sp.pool_idx.copy()

            acq_y_all: list[float] = []
            total_picks = 0
            total_ood = 0
            top1_hits = 0
            top3_hits = 0
            plate_divs: list[float] = []
            round_rows: list[dict[str, Any]] = []

            for r in range(1, rounds + 1):
                n_take = min(batch_size, len(cur_pool))
                advisor = fit_and_calibrate(
                    X[cur_tr],
                    y[cur_tr],
                    X[cur_cal],
                    y[cur_cal],
                    alpha=0.10,
                    k=5,
                    trust_pct=80.0,
                    seed=int(seed),
                    nonconformity="normalized",
                    distance_metric=distance_metric,
                    surrogate=surrogate,
                    domain_bounds=domain_bounds,
                )
                X_p = X[cur_pool]
                res_p = advisor.predict(X_p, use_mondrian=True, include_unclipped=True)
                trusted_p = np.asarray(res_p["trusted"], dtype=bool)
                pred_p = np.asarray(res_p["pred"], dtype=np.float64)
                pred_u = np.asarray(res_p["pred_unclipped"], dtype=np.float64)
                p_idx = np.arange(len(cur_pool), dtype=int)
                cur_best_obs = float(np.max(y[cur_tr]))

                if method == "random":
                    rng = np.random.default_rng(int(seed) * 10007 + r)
                    take_pos = np.sort(rng.choice(len(cur_pool), size=n_take, replace=False))
                elif method == "greedy":
                    take_pos = p_idx[np.lexsort((p_idx, -pred_u, -pred_p))[:n_take]]
                elif method == "tr_conformal_ei":
                    props = TrustRegionAdvisor(advisor).propose(
                        X_p, mode="conformal_ei", batch_size=n_take, maximize=True, best_y=cur_best_obs
                    )
                    take_pos = np.asarray([p.pool_index for p in props], dtype=int)
                elif method == "tr_conformal_ucb":
                    props = TrustRegionAdvisor(advisor).propose(
                        X_p, mode="conformal_ucb", batch_size=n_take, maximize=True, beta=1.0
                    )
                    take_pos = np.asarray([p.pool_index for p in props], dtype=int)
                elif method == "tr_plate_qei":
                    p_props = BatchPlateAdvisor(
                        advisor,
                        X_train=X[cur_tr],
                        y_train=y[cur_tr],
                        seed=int(seed) * 101 + r,
                    ).propose_plate(
                        X_p,
                        batch_size=n_take,
                        maximize=True,
                        best_y=cur_best_obs,
                    )
                    take_pos = np.asarray([p.pool_index for p in p_props], dtype=int)
                else:
                    raise AssertionError(f"Unknown method {method!r}")

                div_r = _plate_diversity(X_p[take_pos], fp_cols=fp_cols)
                plate_divs.append(div_r)

                got_global = cur_pool[take_pos]
                got_y = y[got_global]
                acq_y_all.extend(float(v) for v in got_y.tolist())
                top1_hits += int(np.sum(got_y >= top1pct_cutoff))
                top3_hits += int(np.sum(got_y >= top3pct_cutoff))
                ood_r = int(np.sum(~trusted_p[take_pos]))
                total_ood += ood_r
                total_picks += int(take_pos.size)

                best_so_far = float(max(acq_y_all))
                regret = max(0.0, pool_opt - best_so_far)
                round_rows.append(
                    {
                        "round": r,
                        "n_acquired_total": total_picks,
                        "best_so_far": best_so_far,
                        "simple_regret": regret,
                        "cumulative_top1pct_hits": top1_hits,
                        "cumulative_top_hits": top3_hits,
                        "intra_plate_diversity": div_r,
                        "mean_intra_plate_diversity_so_far": float(np.mean(plate_divs)),
                        "cumulative_ood_fraction": float(total_ood) / float(total_picks),
                    }
                )

                cur_pool = np.delete(cur_pool, take_pos)
                n_to_cal = int(round(got_global.size * cal_update_frac))
                if n_to_cal > 0 and got_global.size >= 4:
                    step = max(1, got_global.size // n_to_cal)
                    cal_mask = np.zeros(got_global.size, dtype=bool)
                    cal_mask[::step][:n_to_cal] = True
                    cur_cal = np.concatenate([cur_cal, got_global[cal_mask]])
                    cur_tr = np.concatenate([cur_tr, got_global[~cal_mask]])
                else:
                    cur_tr = np.concatenate([cur_tr, got_global])

            method_runs[method].append(round_rows)

    method_summaries: dict[str, Any] = {}
    for method in methods:
        sh_list = method_runs[method]
        rounds_agg: list[dict[str, Any]] = []
        for r_idx in range(rounds):
            rows_r = [sh[r_idx] for sh in sh_list]
            rounds_agg.append(
                {
                    "round": r_idx + 1,
                    "n_acquired_total": int(rows_r[0]["n_acquired_total"]),
                    "best_so_far": _mean_sd([x["best_so_far"] for x in rows_r]),
                    "simple_regret": _mean_sd([x["simple_regret"] for x in rows_r]),
                    "cumulative_top1pct_hits": _mean_sd([x["cumulative_top1pct_hits"] for x in rows_r]),
                    "cumulative_top_hits": _mean_sd([x["cumulative_top_hits"] for x in rows_r]),
                    "intra_plate_diversity": _mean_sd([x["intra_plate_diversity"] for x in rows_r]),
                    "cumulative_ood_fraction": _mean_sd([x["cumulative_ood_fraction"] for x in rows_r]),
                }
            )
        fin = rounds_agg[-1]
        auc_best = _mean_sd([float(np.mean([row["best_so_far"] for row in sh])) for sh in sh_list])
        mean_div = _mean_sd([sh[-1]["mean_intra_plate_diversity_so_far"] for sh in sh_list])
        method_summaries[method] = {
            "method": method,
            "round1_best_so_far": rounds_agg[0]["best_so_far"],
            "final_best_so_far": fin["best_so_far"],
            "final_simple_regret": fin["simple_regret"],
            "campaign_auc_best_so_far": auc_best,
            "final_cumulative_top1pct_hits": fin["cumulative_top1pct_hits"],
            "final_cumulative_top_hits": fin["cumulative_top_hits"],
            "mean_intra_plate_diversity": mean_div,
            "final_cumulative_ood_fraction": fin["cumulative_ood_fraction"],
            "rounds": rounds_agg,
        }

    return {
        "dataset_id": dataset_id,
        "target_unit": target_unit,
        "data_source": "real_csv",
        "encoding": encoding_name,
        "distance_metric": distance_metric,
        "surrogate": surrogate,
        "split_fractions": list(fracs),
        "n_clean": int(len(y)),
        "n_seeds": len(seeds),
        "rounds": rounds,
        "batch_size": batch_size,
        "top1pct_threshold": round(top1pct_cutoff, 4),
        "top3pct_threshold": round(top3pct_cutoff, 4),
        "methods": method_summaries,
    }


def _fmt_pm(stat: dict[str, Any], prec: int = 3) -> str:
    return f"{float(stat['mean']):.{prec}f} +- {float(stat['sd']):.{prec}f}"


def render_r13_squeeze_markdown(payload: dict[str, Any]) -> str:
    """Render deterministic Markdown summary from `results/r13_batch_qei_squeeze.json`."""
    lat = payload["tanimoto_conformal_gate_latency"]
    camp = payload["parallel_plate_b8_campaigns"]
    lines: list[str] = []
    lines.append(
        "### Bit-Packed Vectorized Tanimoto Conformal Gate & Parallel `B=8` Plate `qEI` (`results/r13_batch_qei_squeeze.json`)"
    )
    lines.append("")
    lines.append(
        f"- **Conformal Gate Throughput (`{lat['n_pool_candidates']}` real `1,024`-bit Morgan candidates vs `{lat['n_reference_train']}` train + `{lat['n_calibration']}` cal)**: "
        f"`{lat['before_per_molecule_loop']['latency_ms']:.2f} ms` (`{lat['before_per_molecule_loop']['candidates_per_sec']:.1f} cand/s`, per-molecule loop) / "
        f"`{lat['before_sklearn_jaccard_knn']['latency_ms']:.2f} ms` (`{lat['before_sklearn_jaccard_knn']['candidates_per_sec']:.1f} cand/s`, `scikit-learn` Jaccard kNN) -> "
        f"**`{lat['after_bitpacked_blas_gate']['latency_ms']:.2f} ms` (`{lat['after_bitpacked_blas_gate']['candidates_per_sec']:.1f} cand/s`, `{lat['speedup_vs_per_molecule_loop_x']:.2f}x` speedup)** "
        f"with `{lat['memory_footprint_bytes']['compression_ratio_vs_float64_x']:.0f}x` bit-packed memory compression and **`{lat['exact_gate_decision_parity_pct']:.1f}%` exact gate parity** (`max_abs_diff = {lat['max_abs_distance_diff']:.2e}`)."
    )
    lines.append("")
    for ds_blk in camp["datasets"]:
        ds_id = ds_blk["dataset_id"]
        unit = ds_blk["target_unit"]
        prec = 3 if "log" in unit else 2
        lines.append(
            f"#### Parallel `B={camp['batch_size']}` Plate Campaign: `{ds_id}` (`{unit}`, `{camp['n_seeds']}` seeds x `{camp['rounds']}` rounds)"
        )
        lines.append("")
        lines.append(
            "| Method | Round 1 Best | Final Best-So-Far | Final Simple Regret | Top-1% Hits | Top-3% Hits | Intra-Plate Diversity | OOD Pick Frac |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for m_name in ("random", "greedy", "tr_conformal_ei", "tr_conformal_ucb", "tr_plate_qei"):
            m_blk = ds_blk["methods"][m_name]
            lines.append(
                f"| `{m_name}` | `{_fmt_pm(m_blk['round1_best_so_far'], prec)}` | "
                f"`{_fmt_pm(m_blk['final_best_so_far'], prec)}` | "
                f"`{_fmt_pm(m_blk['final_simple_regret'], prec)}` | "
                f"`{_fmt_pm(m_blk['final_cumulative_top1pct_hits'], 2)}` | "
                f"`{_fmt_pm(m_blk['final_cumulative_top_hits'], 2)}` | "
                f"`{_fmt_pm(m_blk['mean_intra_plate_diversity'], 3)}` | "
                f"`{_fmt_pm(m_blk['final_cumulative_ood_fraction'], 3)}` |"
            )
        lines.append("")
    return "\n".join(lines).rstrip()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run R13 Tanimoto squeeze & B=8 qEI plate benchmarks.")
    parser.add_argument("--seeds", type=int, default=10, help="Number of seeds (>= 10).")
    parser.add_argument("--rounds", type=int, default=6, help="Sequential rounds per seed.")
    parser.add_argument("--batch-size", type=int, default=8, help="Parallel wells per plate round.")
    parser.add_argument("--fetch", action="store_true", help="Fetch uncached open datasets first.")
    parser.add_argument("--output", type=str, default=str(DEFAULT_OUTPUT_PATH), help="Output JSON path.")
    args = parser.parse_args(argv)

    if args.seeds < 10:
        raise ValueError("R13 benchmark requires at least 10 seeds.")

    t_start = time.perf_counter()
    if args.fetch:
        for ds_id in ("esol_delaney", "direct_arylation_shields", "buchwald_hartwig_doyle", "aqsoldb"):
            fetch_open_dataset(ds_id)

    latency_res = benchmark_tanimoto_conformal_gate_latency()

    seeds = list(range(int(args.seeds)))
    datasets_out: list[dict[str, Any]] = []

    # 1. ESOL (real SHA-verified CSV: 6D descriptors + 1024-bit binary Morgan fingerprint)
    esol_6d = load_dataset(csv_path=BUNDLED_ESOL_RESOURCE_PATH, offline=True, encoding="descriptors")
    esol_fp = _featurize_binary_morgan_1024(esol_6d.smiles).astype(np.float64)
    X_esol = np.hstack([esol_6d.X, esol_fp])
    datasets_out.append(
        benchmark_single_dataset_plate_campaign(
            "esol_delaney",
            X_esol,
            esol_6d.y,
            target_unit="log10(mol/L)",
            encoding_name="descriptors_plus_morgan1024_binary",
            distance_metric="tanimoto",
            surrogate="hist_gbdt",
            domain_bounds=(-15.0, 1.75),
            fracs=(0.06, 0.74, 0.10, 0.10),
            seeds=seeds,
            rounds=args.rounds,
            batch_size=args.batch_size,
        )
    )

    # 2. Direct Arylation (real Shields et al. Nature 2021 Pd C-H arylation yields)
    da_path = default_dataset_cache_path("direct_arylation_shields")
    da_bundle = load_open_dataset(
        "direct_arylation_shields", path=da_path, offline=True, encoding="onehot_morgan"
    )
    datasets_out.append(
        benchmark_single_dataset_plate_campaign(
            "direct_arylation_shields",
            da_bundle.X,
            da_bundle.y,
            target_unit="yield_pct",
            encoding_name="onehot_morgan",
            distance_metric="tanimoto",
            surrogate="hist_gbdt",
            domain_bounds=(0.0, 100.0),
            fracs=(0.04, 0.80, 0.08, 0.08),
            seeds=seeds,
            rounds=args.rounds,
            batch_size=args.batch_size,
        )
    )

    # 3. Buchwald-Hartwig (real Ahneman et al. Science 2018 C-N coupling yields)
    bh_path = default_dataset_cache_path("buchwald_hartwig_doyle")
    bh_bundle = load_open_dataset(
        "buchwald_hartwig_doyle", path=bh_path, offline=True, encoding="onehot_morgan"
    )
    datasets_out.append(
        benchmark_single_dataset_plate_campaign(
            "buchwald_hartwig_doyle",
            bh_bundle.X,
            bh_bundle.y,
            target_unit="yield_pct",
            encoding_name="onehot_morgan",
            distance_metric="tanimoto",
            surrogate="hist_gbdt",
            domain_bounds=(0.0, 100.0),
            fracs=(0.03, 0.81, 0.08, 0.08),
            seeds=seeds,
            rounds=args.rounds,
            batch_size=args.batch_size,
        )
    )

    elapsed = round(time.perf_counter() - t_start, 3)
    payload: dict[str, Any] = {
        "schema_version": "lab-decide-r13-squeeze/v1",
        "round": "R13",
        "data_source": "real_csv",
        "elapsed_seconds": elapsed,
        "hardware": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "python_version": sys.version.split()[0],
            "numpy_version": str(np.__version__),
            "cpu_count": os.cpu_count(),
        },
        "tanimoto_conformal_gate_latency": latency_res,
        "parallel_plate_b8_campaigns": {
            "n_seeds": int(args.seeds),
            "rounds": int(args.rounds),
            "batch_size": int(args.batch_size),
            "datasets": datasets_out,
        },
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"Wrote {out_path} in {elapsed:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
