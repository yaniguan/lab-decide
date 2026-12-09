"""Query coverage under feedback covariate shift, and conformal plate selection (#42, #43).

Reruns the B=8 plate campaign of ``results/r13_batch_qei_squeeze.json``
(10 seeds, 6 rounds, esol_delaney, direct_arylation_shields,
buchwald_hartwig_doyle, same splits and surrogate) and records each pick's
predicted interval before its label is revealed. Methods:

* the five committed methods (random, greedy, tr_conformal_ei,
  tr_conformal_ucb, tr_plate_qei);
* ``softmax_ucb_T{t}``: UCB sampled with a softmax at temperature
  ``t * std(UCB over pool)`` (Gumbel top-k), for which an FCS-weighted
  interval is also built from marginal normalized calibration scores with
  weights ``exp(UCB(x)/T)``;
* ``conformal_selection``: BH at q=0.2 on Jin-Candes p-values for the
  top-3% threshold, remaining wells filled by tr_plate_qei.

Reports per-round and cumulative query coverage, median width and infinite
fraction, plus cumulative top-3% hits, final simple regret and, for
conformal_selection, the number selected and the realized FDR.

Usage::

    python scripts/benchmark_query_coverage.py --output results/query_coverage_campaign.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from lab_decide import (  # noqa: E402
    BUNDLED_ESOL_RESOURCE_PATH,
    BatchPlateAdvisor,
    TrustRegionAdvisor,
    default_dataset_cache_path,
    fit_and_calibrate,
    load_dataset,
    load_open_dataset,
    partition_splits,
)
from lab_decide.selection import (  # noqa: E402
    conformal_select,
    fcs_weighted_halfwidth,
    query_coverage,
    realized_fdr,
    softmax_sample_without_replacement,
)

BASE_METHODS = ("random", "greedy", "tr_conformal_ei", "tr_conformal_ucb", "tr_plate_qei")
TEMPS = (0.25, 1.0, 4.0)


def datasets() -> list[dict[str, Any]]:
    from benchmark_r13_squeeze import _featurize_binary_morgan_1024

    esol = load_dataset(csv_path=BUNDLED_ESOL_RESOURCE_PATH, offline=True, encoding="descriptors")
    X_esol = np.hstack([esol.X, _featurize_binary_morgan_1024(esol.smiles).astype(np.float64)])
    out = [{"id": "esol_delaney", "X": X_esol, "y": esol.y, "fracs": (0.06, 0.74, 0.10, 0.10), "bounds": (-15.0, 1.75)}]
    for ds_id, fr in (("direct_arylation_shields", (0.04, 0.80, 0.08, 0.08)), ("buchwald_hartwig_doyle", (0.03, 0.81, 0.08, 0.08))):
        b = load_open_dataset(ds_id, path=default_dataset_cache_path(ds_id), offline=True, encoding="onehot_morgan")
        out.append({"id": ds_id, "X": b.X, "y": b.y, "fracs": fr, "bounds": (0.0, 100.0)})
    return out


def run_method(ds: dict[str, Any], method: str, seed: int, rounds: int, B: int, alpha: float = 0.10) -> dict[str, Any]:
    X, y = ds["X"], ds["y"]
    top3 = float(np.percentile(y, 97.0))
    sp = partition_splits(len(y), strategy="random", seed=seed, fracs=ds["fracs"])
    pool_opt = float(np.max(y[sp.pool_idx]))
    cur_tr, cur_cal, cur_pool = sp.train_idx.copy(), sp.cal_idx.copy(), sp.pool_idx.copy()
    recs: list[dict[str, Any]] = []
    hits, acq_y = 0, []
    sel_stats: list[dict[str, float]] = []
    for r in range(1, rounds + 1):
        n_take = min(B, len(cur_pool))
        adv = fit_and_calibrate(
            X[cur_tr], y[cur_tr], X[cur_cal], y[cur_cal], alpha=alpha, k=5, trust_pct=80.0, seed=seed,
            nonconformity="normalized", distance_metric="tanimoto", surrogate="hist_gbdt", domain_bounds=ds["bounds"],
        )
        X_p = X[cur_pool]
        res = adv.predict(X_p, use_mondrian=True, include_unclipped=True)
        pred = np.asarray(res["pred"], float)
        pred_u = np.asarray(res["pred_unclipped"], float)
        lo, hi = np.asarray(res["lo"], float), np.asarray(res["hi"], float)
        idx = np.arange(len(cur_pool))
        best_obs = float(np.max(y[cur_tr]))
        fcs = None
        if method == "random":
            take = np.sort(np.random.default_rng(seed * 10007 + r).choice(len(cur_pool), size=n_take, replace=False))
        elif method == "greedy":
            take = idx[np.lexsort((idx, -pred_u, -pred))[:n_take]]
        elif method in ("tr_conformal_ei", "tr_conformal_ucb"):
            mode = method[3:]
            kw = {"best_y": best_obs} if mode == "conformal_ei" else {"beta": 1.0}
            props = TrustRegionAdvisor(adv).propose(X_p, mode=mode, batch_size=n_take, maximize=True, **kw)
            take = np.asarray([p.pool_index for p in props], int)
        elif method in ("tr_plate_qei", "conformal_selection"):
            take = np.empty(0, int)
            if method == "conformal_selection":
                mu_cal = np.asarray(adv.model.predict(X[cur_cal]), float)
                sel = conformal_select(y[cur_cal], mu_cal, pred_u, top3, 0.2)
                order = sel.selected[np.argsort(-pred_u[sel.selected], kind="stable")]
                take = order[:n_take]
                sel_stats.append({"round": r, "n_selected": int(sel.selected.size),
                                  "realized_fdr": realized_fdr(y[cur_pool[sel.selected]], top3)})
            if take.size < n_take:
                keep = np.setdiff1d(idx, take)
                props = BatchPlateAdvisor(adv, X_train=X[cur_tr], y_train=y[cur_tr], seed=seed * 101 + r).propose_plate(
                    X_p[keep], batch_size=n_take - take.size, maximize=True, best_y=best_obs)
                take = np.concatenate([take, keep[np.asarray([p.pool_index for p in props], int)]])
        elif method.startswith("softmax_ucb_T"):
            t_rel = float(method.split("T")[-1])
            ucb_p = pred + 1.0 * 0.5 * np.where(np.isfinite(hi - lo), hi - lo, np.nanmax(np.where(np.isfinite(hi - lo), hi - lo, 0)))
            T = t_rel * max(float(np.std(ucb_p)), 1e-8)
            take = softmax_sample_without_replacement(ucb_p, T, n_take, np.random.default_rng(seed * 7919 + r))
            # FCS-weighted interval from marginal normalized calibration scores.
            Xc = X[cur_cal]
            mu_c = np.asarray(adv.model.predict(Xc), float)
            d_c = np.asarray(adv.distance(Xc), float)
            scores = np.abs(y[cur_cal] - mu_c) / (1.0 + adv.gamma * d_c)
            rc = adv.predict(Xc, use_mondrian=True)
            wc = np.asarray(rc["hi"], float) - np.asarray(rc["lo"], float)
            ucb_c = np.asarray(rc["pred"], float) + 0.5 * np.where(np.isfinite(wc), wc, np.nanmax(np.where(np.isfinite(wc), wc, 0)))
            d_p = np.asarray(res["distance"], float)
            fcs = []
            for j in take:
                h = fcs_weighted_halfwidth(scores, ucb_c, float(ucb_p[j]), T, alpha=alpha) * (1.0 + adv.gamma * d_p[j])
                fcs.append((pred[j] - h, pred[j] + h))
        else:
            raise ValueError(method)
        got = cur_pool[take]
        yg = y[got]
        acq_y.extend(yg.tolist())
        hits += int(np.sum(yg >= top3))
        for n, j in enumerate(take):
            rec = {"round": r, "y": float(y[cur_pool[j]]), "lo": float(lo[j]), "hi": float(hi[j])}
            if fcs is not None:
                rec["fcs_lo"], rec["fcs_hi"] = float(fcs[n][0]), float(fcs[n][1])
            recs.append(rec)
        cur_pool = np.delete(cur_pool, take)
        n_cal = int(round(got.size * 0.20))
        if n_cal > 0 and got.size >= 4:
            step = max(1, got.size // n_cal)
            m = np.zeros(got.size, bool)
            m[::step][:n_cal] = True
            cur_cal, cur_tr = np.concatenate([cur_cal, got[m]]), np.concatenate([cur_tr, got[~m]])
        else:
            cur_tr = np.concatenate([cur_tr, got])
    return {"records": recs, "top3_hits": hits, "final_regret": max(0.0, pool_opt - max(acq_y)), "selection": sel_stats}


def summarize(runs: list[dict[str, Any]], rounds: int) -> dict[str, Any]:
    recs = [x for r in runs for x in r["records"]]
    y = np.array([x["y"] for x in recs])
    out: dict[str, Any] = {
        "cumulative": query_coverage(y, [x["lo"] for x in recs], [x["hi"] for x in recs]),
        "per_round_coverage": [
            round(query_coverage([x["y"] for x in recs if x["round"] == k], [x["lo"] for x in recs if x["round"] == k],
                                 [x["hi"] for x in recs if x["round"] == k])["coverage"], 4) for k in range(1, rounds + 1)
        ],
        "mean_cumulative_top3pct_hits": round(float(np.mean([r["top3_hits"] for r in runs])), 2),
        "mean_final_simple_regret": round(float(np.mean([r["final_regret"] for r in runs])), 4),
    }
    if recs and "fcs_lo" in recs[0]:
        out["fcs_cumulative"] = query_coverage(y, [x["fcs_lo"] for x in recs], [x["fcs_hi"] for x in recs])
    sel = [s for r in runs for s in r["selection"]]
    if sel:
        r1 = [s for s in sel if s["round"] == 1]
        out["selection"] = {
            "round1_mean_selected": round(float(np.mean([s["n_selected"] for s in r1])), 2),
            "round1_mean_wells_filled_by_bh": round(float(np.mean([min(8, s["n_selected"]) for s in r1])), 2),
            "mean_realized_fdr_all_rounds": round(float(np.mean([s["realized_fdr"] for s in sel])), 4),
            "max_seed_round1_realized_fdr": round(float(max(s["realized_fdr"] for s in r1)), 4),
        }
    for k in ("coverage", "median_width", "infinite_fraction"):
        out["cumulative"][k] = round(out["cumulative"][k], 4)
        if "fcs_cumulative" in out:
            out["fcs_cumulative"][k] = round(out["fcs_cumulative"][k], 4)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--output", default=str(REPO_ROOT / "results" / "query_coverage_campaign.json"))
    args = ap.parse_args(argv)
    t0 = time.perf_counter()
    methods = list(BASE_METHODS) + [f"softmax_ucb_T{t}" for t in TEMPS] + ["conformal_selection"]
    out: dict[str, Any] = {"issues": [42, 43], "alpha": 0.10, "n_seeds": args.seeds, "rounds": args.rounds,
                           "batch_size": args.batch_size, "datasets": {}}
    for ds in datasets():
        if args.datasets and ds["id"] not in args.datasets:
            continue
        out["datasets"][ds["id"]] = {}
        for m in methods:
            runs = [run_method(ds, m, s, args.rounds, args.batch_size) for s in range(args.seeds)]
            out["datasets"][ds["id"]][m] = summarize(runs, args.rounds)
            s = out["datasets"][ds["id"]][m]
            print(ds["id"], m, s["cumulative"], s.get("fcs_cumulative"), s["mean_cumulative_top3pct_hits"],
                  s["mean_final_simple_regret"], s.get("selection"), f"{time.perf_counter() - t0:.0f}s", flush=True)
    out["elapsed_seconds"] = round(time.perf_counter() - t0, 1)
    Path(args.output).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
