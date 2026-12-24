"""Offline power check for conformal plate selection (#43).

On the round-0 splits used by ``results/r13_batch_qei_squeeze.json``
(``esol_delaney`` and ``direct_arylation_shields``, same split fractions and
surrogate), compute Jin-Candes conformal p-values for every pool candidate at
the top-3% and top-10% thresholds and run Benjamini-Hochberg at
q in {0.1, 0.2, 0.3}. Reports the mean number selected and the realized FDR
against the true labels over 10 seeds, for four variants:

* ``base``: calibration split only;
* ``prefilter50``: BH restricted to the 50 highest predictions;
* ``cv_pool``: calibration scores pooled with 5-fold cross-fitted scores
  from the training split (test predictions averaged over fold models);
* ``cv_pool+prefilter50``.

Pre-filtering picks test points by their own predictions, and the pooled
cross-fitted scores come from different models than the pool predictions, so
neither keeps the exchangeability the p-values rely on. The realized FDR is
reported for every variant, and the gate and kill decisions only count
variants whose mean realized FDR stayed at or below q.

Usage::

    python scripts/benchmark_conformal_selection.py \
        --output results/conformal_selection_power.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from lab_decide import (  # noqa: E402
    BUNDLED_ESOL_RESOURCE_PATH,
    default_dataset_cache_path,
    fit_and_calibrate,
    load_dataset,
    load_open_dataset,
    partition_splits,
)
from lab_decide.conformal import _make_tree_regressor  # noqa: E402
from lab_decide.selection import conformal_select, realized_fdr  # noqa: E402


DATASET_IDS: tuple[str, ...] = ("esol_delaney", "direct_arylation_shields")


def load_benchmark_datasets(dataset_ids: Sequence[str] = DATASET_IDS) -> list[dict[str, Any]]:
    """Load the requested benchmark datasets.

    `esol_delaney` comes from the SHA-verified CSV bundled with the package, so
    it can be benchmarked offline; `direct_arylation_shields` needs its
    gitignored `data/` cache.
    """
    unknown = [d for d in dataset_ids if d not in DATASET_IDS]
    if unknown:
        raise ValueError(f"Unknown dataset ids {unknown}; expected a subset of {list(DATASET_IDS)}")

    from benchmark_r13_squeeze import _featurize_binary_morgan_1024

    out: list[dict[str, Any]] = []
    if "esol_delaney" in dataset_ids:
        esol = load_dataset(csv_path=BUNDLED_ESOL_RESOURCE_PATH, offline=True, encoding="descriptors")
        X_esol = np.hstack([esol.X, _featurize_binary_morgan_1024(esol.smiles).astype(np.float64)])
        out.append(
            {"id": "esol_delaney", "X": X_esol, "y": esol.y, "fracs": (0.06, 0.74, 0.10, 0.10), "bounds": (-15.0, 1.75)}
        )
    if "direct_arylation_shields" in dataset_ids:
        da = load_open_dataset(
            "direct_arylation_shields", path=default_dataset_cache_path("direct_arylation_shields"),
            offline=True, encoding="onehot_morgan",
        )
        out.append(
            {"id": "direct_arylation_shields", "X": da.X, "y": da.y, "fracs": (0.04, 0.80, 0.08, 0.08),
             "bounds": (0.0, 100.0)}
        )
    return out


def render_conformal_selection_markdown(payload: Mapping[str, Any]) -> str:
    """Render the README block from `results/conformal_selection_power.json`."""
    lines: list[str] = []
    lines.append("### Conformal Plate Selection Power & Realized FDR (`results/conformal_selection_power.json`)")
    lines.append("")
    lines.append(
        f"Jin-Candes conformal p-values for \"outcome exceeds `c`\" with Benjamini-Hochberg selection on the "
        f"round-0 plate splits (`{payload['n_seeds']}` seeds, `alpha`-free, `q in "
        f"{{{', '.join(str(q) for q in payload['q_levels'])}}}`). Only `base` (calibration split) and `cv_pool` "
        "(calibration pooled with 5-fold cross-fitted training scores) keep the realized FDR at or below `q`; "
        "the `prefilter50` variants pick candidates by their own predictions, break exchangeability and are "
        "reported as negative results:"
    )
    lines.append("")
    for ds in payload["datasets"]:
        thr = ds["thresholds"]
        lines.append(
            f"#### `{ds['dataset_id']}` (`n = {ds['n']}`, top-3% threshold `{thr['top3pct']}`, "
            f"top-10% threshold `{thr['top10pct']}`)"
        )
        lines.append("")
        lines.append("| Threshold | `q` | Variant | Mean Selected | Min Selected | Mean Realized FDR | Max Realized FDR | Mean FDR `<= q` |")
        lines.append("|---|---:|---|---:|---:|---:|---:|---|")
        for row in ds["summary"]:
            lines.append(
                f"| `{row['threshold']}` | `{row['q']}` | `{row['variant']}` | `{row['mean_selected']:.2f}` | "
                f"`{row['min_selected']}` | `{row['mean_realized_fdr']:.4f}` | `{row['max_realized_fdr']:.4f}` | "
                f"`{str(row['mean_fdr_le_q']).lower()}` |"
            )
        lines.append("")
        lines.append(
            f"- Largest FDR-controlled mean shortlist at `q <= 0.3`: **`{ds['max_mean_selected_at_q_le_0_3_fdr_controlled']:.2f}`** "
            f"candidates; fills a `B = 8` plate: "
            f"`{str(payload['gate_to_plate_loop_mean_selected_ge_8'][ds['dataset_id']]).lower()}`."
        )
        lines.append("")
    lines.append(
        f"- Kill rule (fewer than `4` FDR-controlled selections everywhere): "
        f"`{str(payload['kill_rule_fewer_than_4_everywhere']).lower()}`."
    )
    return "\n".join(lines).rstrip()


def cross_fitted(X_tr: np.ndarray, y_tr: np.ndarray, X_pool: np.ndarray, seed: int, k: int = 5):
    rng = np.random.default_rng(seed)
    folds = np.array_split(rng.permutation(len(y_tr)), k)
    mu_oof = np.empty(len(y_tr))
    mu_pool = np.zeros(len(X_pool))
    for f in folds:
        mask = np.ones(len(y_tr), dtype=bool)
        mask[f] = False
        m = _make_tree_regressor(int(mask.sum()), seed)
        m.fit(X_tr[mask], y_tr[mask])
        mu_oof[f] = m.predict(X_tr[f])
        mu_pool += m.predict(X_pool) / k
    return mu_oof, mu_pool


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument(
        "--datasets", nargs="+", default=list(DATASET_IDS),
        help="Subset of datasets to benchmark; 'esol_delaney' alone runs fully offline from the bundled CSV.",
    )
    ap.add_argument("--output", default=str(REPO_ROOT / "results" / "conformal_selection_power.json"))
    ap.add_argument("--print-markdown", action="store_true", help="Print the rendered README block.")
    args = ap.parse_args(argv)
    t0 = time.perf_counter()
    qs = (0.1, 0.2, 0.3)
    out: dict[str, Any] = {"issue": 43, "n_seeds": args.seeds, "q_levels": list(qs), "datasets": []}
    for ds in load_benchmark_datasets(args.datasets):
        X, y = ds["X"], ds["y"]
        thresholds = {"top3pct": float(np.percentile(y, 97.0)), "top10pct": float(np.percentile(y, 90.0))}
        rows: dict[str, list[dict[str, float]]] = {}
        for seed in range(args.seeds):
            sp = partition_splits(len(y), strategy="random", seed=seed, fracs=ds["fracs"])
            adv = fit_and_calibrate(
                X[sp.train_idx], y[sp.train_idx], X[sp.cal_idx], y[sp.cal_idx], alpha=0.10, k=5,
                trust_pct=80.0, seed=seed, nonconformity="normalized", distance_metric="tanimoto",
                surrogate="hist_gbdt", domain_bounds=ds["bounds"],
            )
            mu_cal = np.asarray(adv.model.predict(X[sp.cal_idx]), dtype=np.float64)
            mu_pool = np.asarray(adv.model.predict(X[sp.pool_idx]), dtype=np.float64)
            mu_oof, mu_pool_cv = cross_fitted(X[sp.train_idx], y[sp.train_idx], X[sp.pool_idx], seed)
            y_cal_cv = np.concatenate([y[sp.cal_idx], y[sp.train_idx]])
            mu_cal_cv = np.concatenate([mu_cal, mu_oof])
            y_pool = y[sp.pool_idx]
            for tname, c in thresholds.items():
                for q in qs:
                    for variant, (yc, mc, mp, pf) in {
                        "base": (y[sp.cal_idx], mu_cal, mu_pool, None),
                        "prefilter50": (y[sp.cal_idx], mu_cal, mu_pool, 50),
                        "cv_pool": (y_cal_cv, mu_cal_cv, mu_pool_cv, None),
                        "cv_pool+prefilter50": (y_cal_cv, mu_cal_cv, mu_pool_cv, 50),
                    }.items():
                        res = conformal_select(yc, mc, mp, c, q, prefilter_top=pf)
                        key = f"{tname}|q={q}|{variant}"
                        rows.setdefault(key, []).append(
                            {"n_selected": int(res.selected.size), "fdr": realized_fdr(y_pool[res.selected], c),
                             "n_cal": int(len(yc)), "n_pool_true": int(np.sum(y_pool > c))}
                        )
        summary = []
        for key, rs in rows.items():
            tname, qtxt, variant = key.split("|")
            summary.append({
                "threshold": tname, "q": float(qtxt[2:]), "variant": variant,
                "mean_selected": round(float(np.mean([r["n_selected"] for r in rs])), 2),
                "min_selected": int(min(r["n_selected"] for r in rs)),
                "mean_realized_fdr": round(float(np.mean([r["fdr"] for r in rs])), 4),
                "max_realized_fdr": round(float(max(r["fdr"] for r in rs)), 4),
                "mean_n_cal": round(float(np.mean([r["n_cal"] for r in rs])), 1),
                "mean_true_exceedances_in_pool": round(float(np.mean([r["n_pool_true"] for r in rs])), 1),
            })
        for row in summary:
            row["mean_fdr_le_q"] = bool(row["mean_realized_fdr"] <= row["q"])
        # Gate and kill use only variants whose realized FDR stayed at or below q.
        best_q03 = max(
            (s["mean_selected"] for s in summary if s["q"] <= 0.3 and s["mean_fdr_le_q"]), default=0.0
        )
        out["datasets"].append({
            "dataset_id": ds["id"], "n": int(len(y)), "thresholds": {k: round(v, 4) for k, v in thresholds.items()},
            "summary": summary,
            "max_mean_selected_at_q_le_0_3_fdr_controlled": best_q03,
        })
    out["kill_rule_fewer_than_4_everywhere"] = all(d["max_mean_selected_at_q_le_0_3_fdr_controlled"] < 4 for d in out["datasets"])
    out["gate_to_plate_loop_mean_selected_ge_8"] = {
        d["dataset_id"]: d["max_mean_selected_at_q_le_0_3_fdr_controlled"] >= 8 for d in out["datasets"]
    }
    out["elapsed_seconds"] = round(time.perf_counter() - t0, 1)
    Path(args.output).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    for d in out["datasets"]:
        print(d["dataset_id"], d["thresholds"])
        for s in d["summary"]:
            print("  ", s["threshold"], s["q"], f"{s['variant']:22s}", s["mean_selected"], s["mean_realized_fdr"], s["max_realized_fdr"])
    print("kill:", out["kill_rule_fewer_than_4_everywhere"], "gate:", out["gate_to_plate_loop_mean_selected_ge_8"], out["elapsed_seconds"], "s")
    if args.print_markdown:
        print(render_conformal_selection_markdown(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
