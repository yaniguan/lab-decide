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

For the deterministic rules (greedy, the two trust-region arms, tr_plate_qei
and conformal_selection) FCS weighting does not apply, because there is no
sampling density: the picks are the pool's top-`B` by their own predicted value
and width. Two selection-aware calibration arms are therefore evaluated on
exactly the same picks, so only the intervals change and regret is identical
(#46):

* ``acq_mondrian``: the quantile is calibrated only on calibration points whose
  acquisition score falls in the same top 20% bin as the picks;
* ``sel_cond``: selection-conditional calibration anchored at the batch's own
  selection threshold (the `B`-th largest pool acquisition score), relaxed
  until at least 20 calibration points survive.

Reports per-round and cumulative query coverage, median width and infinite
fraction for the uncorrected interval and for both arms, plus cumulative top-3%
hits, final simple regret and, for conformal_selection, the number selected and
the realized FDR.

Usage::

    python scripts/benchmark_query_coverage.py --output results/query_coverage_campaign.json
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
    BatchPlateAdvisor,
    TrustRegionAdvisor,
    default_dataset_cache_path,
    fit_and_calibrate,
    load_dataset,
    load_open_dataset,
    partition_splits,
)
from lab_decide.acquisition import _STD_NORM, _gaussian_expected_improvement  # noqa: E402
from lab_decide.selection import (  # noqa: E402
    acquisition_bin_conformal_quantile,
    acquisition_bin_threshold,
    conformal_select,
    fcs_weighted_halfwidth,
    query_coverage,
    realized_fdr,
    selection_bin_threshold,
    softmax_sample_without_replacement,
)

BASE_METHODS = ("random", "greedy", "tr_conformal_ei", "tr_conformal_ucb", "tr_plate_qei")
TEMPS = (0.25, 1.0, 4.0)
# Deterministic acquisition rules, for which FCS weighting has no sampling density to use (#46).
SELECTION_AWARE_METHODS = ("greedy", "tr_conformal_ei", "tr_conformal_ucb", "tr_plate_qei", "conformal_selection")
MONDRIAN_TOP_FRACTION = 0.20
SELECTION_BIN_MIN_CAL = 20


def _finite_radii(radii: np.ndarray) -> np.ndarray:
    """Replace infinite interval radii (abstentions) by the largest finite radius."""
    a = np.asarray(radii, dtype=np.float64)
    finite = np.isfinite(a)
    if bool(np.all(finite)):
        return a
    fill = float(np.max(a[finite])) if bool(np.any(finite)) else 0.0
    return np.where(finite, a, fill)


def acquisition_scores(method: str, pred: np.ndarray, lo: np.ndarray, hi: np.ndarray, best_y: float,
                       alpha: float) -> np.ndarray | None:
    """Scalar acquisition score of the method's own rule, for pool or calibration points.

    `greedy` ranks by the point prediction, `tr_conformal_ucb` by the conformal
    upper bound, and the EI-style rules (`tr_conformal_ei`, `tr_plate_qei`, and
    the plate fill of `conformal_selection`) by the marginal expected
    improvement, which is the single-point form of qEI. Randomized rules have no
    such score and return ``None``.
    """
    upper_rad = _finite_radii(np.maximum(hi - pred, 0.0))
    half_w = _finite_radii(np.maximum(0.5 * (hi - lo), 0.0))
    if method == "greedy":
        return pred
    if method == "tr_conformal_ucb":
        return pred + upper_rad
    if method in ("tr_conformal_ei", "tr_plate_qei", "conformal_selection"):
        z_div = max(_STD_NORM.inv_cdf(1.0 - 0.5 * min(max(alpha, 1e-6), 1.0 - 1e-6)), 1e-6)
        eff_rad = np.where(upper_rad > 1e-9, upper_rad, half_w)
        sigma = np.maximum(eff_rad / z_div, 1e-6)
        return _gaussian_expected_improvement(pred, sigma, best_y=float(best_y), maximize=True)
    return None


def datasets(dataset_ids: Sequence[str] | None = None) -> list[dict[str, Any]]:
    """Load the requested datasets; only `esol_delaney` runs without a `data/` cache."""
    from benchmark_r13_squeeze import _featurize_binary_morgan_1024

    out: list[dict[str, Any]] = []
    if dataset_ids is None or "esol_delaney" in dataset_ids:
        esol = load_dataset(csv_path=BUNDLED_ESOL_RESOURCE_PATH, offline=True, encoding="descriptors")
        X_esol = np.hstack([esol.X, _featurize_binary_morgan_1024(esol.smiles).astype(np.float64)])
        out.append({"id": "esol_delaney", "X": X_esol, "y": esol.y, "fracs": (0.06, 0.74, 0.10, 0.10),
                    "bounds": (-15.0, 1.75)})
    for ds_id, fr in (("direct_arylation_shields", (0.04, 0.80, 0.08, 0.08)), ("buchwald_hartwig_doyle", (0.03, 0.81, 0.08, 0.08))):
        if dataset_ids is not None and ds_id not in dataset_ids:
            continue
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
    bin_sizes: dict[str, list[int]] = {}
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
        # Selection-aware recalibration of the very same picks (#46): only the intervals change.
        sel_arms: dict[str, list[tuple[float, float]]] = {}
        if method in SELECTION_AWARE_METHODS:
            Xc = X[cur_cal]
            mu_c = np.asarray(adv.model.predict(Xc), float)
            d_c = np.asarray(adv.distance(Xc), float)
            cal_scores = np.abs(y[cur_cal] - mu_c) / (1.0 + adv.gamma * d_c)
            rc = adv.predict(Xc, use_mondrian=True)
            acq_cal = acquisition_scores(method, np.asarray(rc["pred"], float), np.asarray(rc["lo"], float),
                                         np.asarray(rc["hi"], float), best_obs, alpha)
            acq_pool = acquisition_scores(method, pred, lo, hi, best_obs, alpha)
            assert acq_cal is not None and acq_pool is not None
            d_p = np.asarray(res["distance"], float)
            thresholds = {
                "acq_mondrian": acquisition_bin_threshold(acq_cal, top_fraction=MONDRIAN_TOP_FRACTION),
                "sel_cond": selection_bin_threshold(acq_cal, acq_pool, n_take, min_cal=SELECTION_BIN_MIN_CAL),
            }
            for arm, thr in thresholds.items():
                q_bin, n_bin = acquisition_bin_conformal_quantile(cal_scores, acq_cal, thr, alpha=alpha)
                bin_sizes.setdefault(arm, []).append(n_bin)
                sel_arms[arm] = [
                    (pred[j] - q_bin * (1.0 + adv.gamma * d_p[j]), pred[j] + q_bin * (1.0 + adv.gamma * d_p[j]))
                    for j in take
                ]
        got = cur_pool[take]
        yg = y[got]
        acq_y.extend(yg.tolist())
        hits += int(np.sum(yg >= top3))
        for n, j in enumerate(take):
            rec = {"round": r, "y": float(y[cur_pool[j]]), "lo": float(lo[j]), "hi": float(hi[j])}
            if fcs is not None:
                rec["fcs_lo"], rec["fcs_hi"] = float(fcs[n][0]), float(fcs[n][1])
            for arm, bounds in sel_arms.items():
                rec[f"{arm}_lo"], rec[f"{arm}_hi"] = float(bounds[n][0]), float(bounds[n][1])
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
    return {"records": recs, "top3_hits": hits, "final_regret": max(0.0, pool_opt - max(acq_y)),
            "selection": sel_stats, "calibration_bin_sizes": bin_sizes}


def _coverage_block(recs: list[dict[str, Any]], prefix: str, rounds: int) -> dict[str, Any]:
    lo_key, hi_key = (f"{prefix}_lo", f"{prefix}_hi") if prefix else ("lo", "hi")
    y = np.array([x["y"] for x in recs])
    blk = {
        "cumulative": query_coverage(y, [x[lo_key] for x in recs], [x[hi_key] for x in recs]),
        "per_round_coverage": [
            round(query_coverage([x["y"] for x in recs if x["round"] == k], [x[lo_key] for x in recs if x["round"] == k],
                                 [x[hi_key] for x in recs if x["round"] == k])["coverage"], 4)
            for k in range(1, rounds + 1)
        ],
    }
    for k in ("coverage", "median_width", "infinite_fraction"):
        blk["cumulative"][k] = round(blk["cumulative"][k], 4)
    return blk


def summarize(runs: list[dict[str, Any]], rounds: int) -> dict[str, Any]:
    recs = [x for r in runs for x in r["records"]]
    y = np.array([x["y"] for x in recs])
    base = _coverage_block(recs, "", rounds)
    out: dict[str, Any] = {
        "cumulative": base["cumulative"],
        "per_round_coverage": base["per_round_coverage"],
        "mean_cumulative_top3pct_hits": round(float(np.mean([r["top3_hits"] for r in runs])), 2),
        "mean_final_simple_regret": round(float(np.mean([r["final_regret"] for r in runs])), 4),
    }
    if recs and "fcs_lo" in recs[0]:
        out["fcs_cumulative"] = query_coverage(y, [x["fcs_lo"] for x in recs], [x["fcs_hi"] for x in recs])
    for arm in ("acq_mondrian", "sel_cond"):
        if recs and f"{arm}_lo" in recs[0]:
            blk = _coverage_block(recs, arm, rounds)
            out[f"{arm}_cumulative"] = blk["cumulative"]
            out[f"{arm}_per_round_coverage"] = blk["per_round_coverage"]
            sizes = [n for r in runs for n in r["calibration_bin_sizes"].get(arm, [])]
            if sizes:
                out[f"{arm}_mean_calibration_bin_size"] = round(float(np.mean(sizes)), 1)
                out[f"{arm}_min_calibration_bin_size"] = int(min(sizes))
    sel = [s for r in runs for s in r["selection"]]
    if sel:
        r1 = [s for s in sel if s["round"] == 1]
        out["selection"] = {
            "round1_mean_selected": round(float(np.mean([s["n_selected"] for s in r1])), 2),
            "round1_mean_wells_filled_by_bh": round(float(np.mean([min(8, s["n_selected"]) for s in r1])), 2),
            "mean_realized_fdr_all_rounds": round(float(np.mean([s["realized_fdr"] for s in sel])), 4),
            "max_seed_round1_realized_fdr": round(float(max(s["realized_fdr"] for s in r1)), 4),
        }
    if "fcs_cumulative" in out:
        for k in ("coverage", "median_width", "infinite_fraction"):
            out["fcs_cumulative"][k] = round(out["fcs_cumulative"][k], 4)
    return out


def render_query_coverage_markdown(payload: Mapping[str, Any]) -> str:
    """Render the README block from `results/query_coverage_campaign.json`."""
    alpha = payload["alpha"]
    lines: list[str] = []
    lines.append("### Query Coverage of Acquired Picks (`results/query_coverage_campaign.json`)")
    lines.append("")
    lines.append(
        f"Coverage of the interval each pick carried **before** its label was revealed "
        f"(`alpha = {alpha}`, `{payload['n_seeds']}` seeds x `{payload['rounds']}` rounds x `B = "
        f"{payload['batch_size']}`, `n = {payload['n_seeds'] * payload['rounds'] * payload['batch_size']}` picks "
        "per method and dataset). Acquisition is a selection effect, so the nominal "
        f"`{1.0 - float(alpha):.2f}` marginal guarantee does not carry over to the picks: the `FCS` column is the "
        "feedback-covariate-shift-weighted interval, which applies only to the softmax arms, and "
        "`acq_mondrian` / `sel_cond` are the selection-aware calibrations of the same picks (#46):"
    )
    lines.append("")
    for ds_id, methods in payload["datasets"].items():
        lines.append(f"#### `{ds_id}`")
        lines.append("")
        lines.append(
            "| Method | Cumulative Query Coverage | Round-1 Coverage | Median Width | Infinite Frac | "
            "FCS Coverage | `acq_mondrian` Coverage (Round 1) | `sel_cond` Coverage (Round 1) | Top-3% Hits | Final Simple Regret |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for m_name, blk in methods.items():
            cum = blk["cumulative"]
            fcs = blk.get("fcs_cumulative")
            fcs_txt = f"`{fcs['coverage']:.4f}`" if fcs else "-"
            arm_txt = []
            for arm in ("acq_mondrian", "sel_cond"):
                a_cum = blk.get(f"{arm}_cumulative")
                if a_cum is None:
                    arm_txt.append("-")
                else:
                    arm_txt.append(f"`{a_cum['coverage']:.4f}` (`{blk[f'{arm}_per_round_coverage'][0]:.4f}`)")
            lines.append(
                f"| `{m_name}` | `{cum['coverage']:.4f}` | `{blk['per_round_coverage'][0]:.4f}` | "
                f"`{cum['median_width']:.3f}` | `{cum['infinite_fraction']:.4f}` | {fcs_txt} | "
                f"{arm_txt[0]} | {arm_txt[1]} | `{blk['mean_cumulative_top3pct_hits']:.2f}` | "
                f"`{blk['mean_final_simple_regret']:.4f}` |"
            )
        lines.append("")
    gate = payload["selection_aware_gate"]
    da_key = "direct_arylation_shields"
    for arm in ("acq_mondrian", "sel_cond"):
        blk = gate.get(arm)
        if not blk:
            continue
        rows = blk[da_key]
        detail = ", ".join(
            f"`{m}` `{v['cumulative_coverage']:.4f}` cumulative / `{v['round1_coverage']:.4f}` round-1 "
            f"(`{v['infinite_fraction']:.4f}` infinite)"
            for m, v in rows.items()
        )
        lines.append(
            f"- **`{arm}` on `{da_key}`**: {detail}; gate (`>= 0.85` cumulative and `>= 0.80` round-1): "
            f"`{str(blk['direct_arylation_coverage_gate_met']).lower()}`; `buchwald_hartwig_doyle` median width "
            f"growth within 25%: `{str(blk['buchwald_width_growth_within_25pct']).lower()}`."
        )
    if gate["documented_as_known_limitation"]:
        lines.append(
            "- **Known limitation**: no selection-aware arm reaches the `0.85` cumulative / `0.80` round-1 query "
            "coverage gate on `direct_arylation_shields`. Deterministic acquisition (argmax, conformal UCB/EI, "
            "plate qEI) picks exactly the candidates whose intervals are least trustworthy, and the marginal "
            "`1 - alpha` guarantee does not transfer to them. Intervals on *picked* points on that dataset are "
            "reported as undercovering, and only the randomized softmax arms carry an FCS-corrected guarantee."
        )
    else:
        lines.append(
            "- Selection-aware calibration restores the query coverage of the deterministic arms on "
            f"`{da_key}` to the `0.85` cumulative / `0.80` round-1 gate."
        )
    return "\n".join(lines).rstrip()


def selection_aware_gate(datasets: dict[str, Any]) -> dict[str, Any]:
    """Evaluate the #46 success and kill criteria from the measured arms.

    Gate: on `direct_arylation_shields`, `tr_plate_qei` and `tr_conformal_ucb`
    reach cumulative query coverage `>= 0.85` and round-1 coverage `>= 0.80`
    without an infinite fraction above `0.25`, and on `buchwald_hartwig_doyle`
    the median width grows by at most 25%.
    """
    out: dict[str, Any] = {}
    for arm in ("acq_mondrian", "sel_cond"):
        rows: dict[str, Any] = {}
        da = datasets.get("direct_arylation_shields", {})
        gate_methods = ("tr_plate_qei", "tr_conformal_ucb")
        cov_ok, r1_ok, inf_ok = True, True, True
        for m in gate_methods:
            blk = da.get(m, {})
            cum = blk.get(f"{arm}_cumulative")
            if cum is None:
                cov_ok = r1_ok = inf_ok = False
                continue
            rows[m] = {
                "cumulative_coverage": cum["coverage"],
                "round1_coverage": blk[f"{arm}_per_round_coverage"][0],
                "infinite_fraction": cum["infinite_fraction"],
            }
            cov_ok = cov_ok and cum["coverage"] >= 0.85
            r1_ok = r1_ok and blk[f"{arm}_per_round_coverage"][0] >= 0.80
            inf_ok = inf_ok and cum["infinite_fraction"] <= 0.25
        widths: dict[str, float] = {}
        width_ok = True
        bh = datasets.get("buchwald_hartwig_doyle", {})
        for m, blk in bh.items():
            cum = blk.get(f"{arm}_cumulative")
            if cum is None:
                continue
            base_w = blk["cumulative"]["median_width"]
            ratio = float(cum["median_width"] / base_w) if base_w > 0 else float("inf")
            widths[m] = round(ratio, 4)
            width_ok = width_ok and ratio <= 1.25
        out[arm] = {
            "direct_arylation_shields": rows,
            "buchwald_hartwig_doyle_median_width_ratio": widths,
            "direct_arylation_coverage_gate_met": bool(cov_ok and r1_ok and inf_ok),
            "buchwald_width_growth_within_25pct": bool(width_ok),
        }
    out["any_arm_meets_gate"] = any(
        v["direct_arylation_coverage_gate_met"] for k, v in out.items() if isinstance(v, dict)
    )
    out["documented_as_known_limitation"] = not out["any_arm_meets_gate"]
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--output", default=str(REPO_ROOT / "results" / "query_coverage_campaign.json"))
    ap.add_argument("--print-markdown", action="store_true", help="Print the rendered README block.")
    args = ap.parse_args(argv)
    t0 = time.perf_counter()
    methods = list(BASE_METHODS) + [f"softmax_ucb_T{t}" for t in TEMPS] + ["conformal_selection"]
    out: dict[str, Any] = {"issues": [42, 43, 46], "alpha": 0.10, "n_seeds": args.seeds, "rounds": args.rounds,
                           "batch_size": args.batch_size, "datasets": {}}
    for ds in datasets(args.datasets or None):
        out["datasets"][ds["id"]] = {}
        for m in methods:
            runs = [run_method(ds, m, s, args.rounds, args.batch_size) for s in range(args.seeds)]
            out["datasets"][ds["id"]][m] = summarize(runs, args.rounds)
            s = out["datasets"][ds["id"]][m]
            print(ds["id"], m, s["cumulative"], s.get("fcs_cumulative"), s.get("acq_mondrian_cumulative"),
                  s.get("sel_cond_cumulative"), s["mean_cumulative_top3pct_hits"],
                  s["mean_final_simple_regret"], s.get("selection"), f"{time.perf_counter() - t0:.0f}s", flush=True)
    out["selection_aware_gate"] = selection_aware_gate(out["datasets"])
    out["elapsed_seconds"] = round(time.perf_counter() - t0, 1)
    Path(args.output).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    if args.print_markdown:
        print(render_query_coverage_markdown(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
