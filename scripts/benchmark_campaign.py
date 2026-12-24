"""Sequential closed-loop active optimization campaign benchmark (CPU only).

Compares 8 sequential batch acquisition strategies over >=10 seeds on real cached datasets:
- `esol_delaney` (aqueous solubility maximization, `log10(mol/L)`),
- `direct_arylation_shields` (Pd C-H arylation yield maximization, `%`),
- `buchwald_hartwig_doyle` (Buchwald-Hartwig C-N coupling yield maximization, `%`).

Methods evaluated each round (`pick batch -> reveal y -> refit & recalibrate`):
- `random`
- `greedy` (GBDT point prediction)
- `unconstrained_conformal_ucb`
- `tr_conformal_ucb` (`TrustRegionAdvisor`, `conformal_ucb`)
- `tr_conformal_ei` (`TrustRegionAdvisor`, `conformal_ei`)
- `gp_ei` (`GaussianProcessRegressor` Expected Improvement)
- `lightgbm_cqr_ucb` (LightGBM + CQR-r unconstrained UCB)
- `lightgbm_cqr_tr_ucb` (LightGBM + CQR-r trust-region UCB)

Final simple regret saturates once most arms find the pool optimum, so the campaign also reports
metrics that keep separating methods (#47): the area under the best-so-far regret curve
(`auc_simple_regret`, the mean simple regret across rounds), the round at which the pool optimum
was first reached, cumulative top-1% / top-3% hits, and a paired per-seed sign test of AUC regret
against `greedy`. Starting train fractions are deliberately small so final regret is not zero for
most arms.

Writes `results/campaign_benchmark.json` and exposes `render_campaign_markdown(payload)` so the
`README.md` sequential campaign table and verdict lines are generated directly from JSON. Ties on
mean final simple regret are reported as ties: no single winner is named.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = str(REPO_ROOT / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from lab_decide.acquisition import VALID_CAMPAIGN_METHODS, run_sequential_bo_campaign  # noqa: E402
from lab_decide.data import partition_splits  # noqa: E402
from lab_decide.datasets import (  # noqa: E402
    default_dataset_cache_path,
    fetch_open_dataset,
    get_open_dataset,
    load_open_dataset,
)

DEFAULT_OUTPUT_PATH = REPO_ROOT / "results" / "campaign_benchmark.json"

# Small starting train fractions (#47): with 0.15 train the pool optimum was found by most arms
# within 6 x 8 picks, so final simple regret was exactly tied and could not separate methods.
CAMPAIGN_DATASETS: tuple[tuple[str, str, str, str, tuple[float, float, float, float]], ...] = (
    ("esol_delaney", "descriptors", "euclidean", "gbdt", (0.06, 0.74, 0.10, 0.10)),
    ("direct_arylation_shields", "onehot_morgan", "mahalanobis", "hist_gbdt", (0.04, 0.80, 0.08, 0.08)),
    ("buchwald_hartwig_doyle", "onehot_morgan", "mahalanobis", "hist_gbdt", (0.03, 0.81, 0.08, 0.08)),
)

TRUST_REGION_METHODS: tuple[str, ...] = ("tr_conformal_ucb", "tr_conformal_ei", "lightgbm_cqr_tr_ucb")
REGRET_TIE_TOL = 1e-9


def _mean_sd(vals: Sequence[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    sd = float(np.std(arr, ddof=1)) if arr.size >= 2 else 0.0
    return {"mean": round(float(np.mean(arr)), 6), "sd": round(sd, 6)}


def _fmt_pm(stat: Mapping[str, Any], prec: int = 3) -> str:
    return f"{float(stat['mean']):.{prec}f} +- {float(stat['sd']):.{prec}f}"


def sign_test_pvalue(wins: int, losses: int) -> float:
    """Two-sided exact sign-test p-value for `wins` vs `losses` decisive paired comparisons."""
    n = int(wins) + int(losses)
    if n == 0:
        return 1.0
    k = min(int(wins), int(losses))
    tail = sum(math.comb(n, i) for i in range(k + 1)) / float(2**n)
    return min(1.0, round(2.0 * tail, 6))


def summarize_seed_history(
    history: Sequence[Mapping[str, Any]],
    *,
    rounds: int,
    top1_cutoff: float,
    top3_cutoff: float,
    maximize: bool,
) -> dict[str, Any]:
    """Per-seed campaign metrics that do not saturate when final simple regret hits zero."""
    regrets = [float(row["simple_regret"]) for row in history]
    acquired = [float(v) for row in history for v in row.get("round_acquired_y", [])]
    acq = np.asarray(acquired, dtype=np.float64)
    if maximize:
        top1 = int(np.sum(acq >= top1_cutoff))
        top3 = int(np.sum(acq >= top3_cutoff))
    else:
        top1 = int(np.sum(acq <= top1_cutoff))
        top3 = int(np.sum(acq <= top3_cutoff))
    hit_rounds = [int(row["round"]) for row in history if float(row["simple_regret"]) <= 0.0]
    first_hit = hit_rounds[0] if hit_rounds else None
    return {
        # Mean simple regret across rounds = area under the best-so-far regret curve / rounds.
        "auc_simple_regret": float(np.mean(regrets)) if regrets else float("nan"),
        "first_hit_round": first_hit,
        # Censored at rounds + 1 for seeds that never reached the pool optimum.
        "first_hit_round_censored": float(first_hit if first_hit is not None else rounds + 1),
        "cumulative_top1pct_hits": top1,
        "cumulative_top3pct_hits": top3,
    }


def benchmark_dataset_campaigns(
    dataset_id: str,
    *,
    encoding: str,
    distance_metric: str,
    surrogate: str = "gbdt",
    fracs: tuple[float, float, float, float],
    seeds: Sequence[int],
    rounds: int = 6,
    batch_size: int = 8,
    methods: Sequence[str] = VALID_CAMPAIGN_METHODS,
) -> dict[str, Any]:
    spec = get_open_dataset(dataset_id)
    if spec.objective_direction not in ("maximize", "minimize"):
        raise ValueError(f"Dataset {dataset_id!r} has objective_direction={spec.objective_direction!r}")
    maximize = spec.objective_direction == "maximize"

    cache_path = default_dataset_cache_path(dataset_id)
    if not os.path.isfile(cache_path):
        raise FileNotFoundError(
            f"Real dataset {dataset_id!r} is not cached at {cache_path}; run with --fetch first."
        )

    bundle = load_open_dataset(
        dataset_id,
        path=cache_path,
        offline=True,
        encoding=encoding,
        data_source="real_csv",
    )
    assert bundle.data_source == "real_csv"

    y_all = np.asarray(bundle.y, dtype=np.float64)
    top1_cutoff = float(np.percentile(y_all, 99.0 if maximize else 1.0))
    top3_cutoff = float(np.percentile(y_all, 97.0 if maximize else 3.0))

    method_summaries: dict[str, Any] = {}
    seed_metrics: dict[str, list[dict[str, Any]]] = {}
    for method in methods:
        seed_histories: list[list[dict[str, Any]]] = []
        for seed in seeds:
            splits = partition_splits(
                len(bundle.y),
                strategy="random",
                seed=int(seed),
                fracs=fracs,
            )
            hist = run_sequential_bo_campaign(
                bundle.X,
                bundle.y,
                train_idx=splits.train_idx,
                pool_idx=splits.pool_idx,
                cal_idx=splits.cal_idx,
                method=method,
                rounds=rounds,
                batch_size=batch_size,
                maximize=maximize,
                seed=int(seed),
                distance_metric=distance_metric,
                surrogate=surrogate,
                domain_bounds=spec.domain_bounds,
                feature_names=bundle.feature_names,
            )
            seed_histories.append(hist)

        rounds_agg: list[dict[str, Any]] = []
        for r_idx in range(rounds):
            r_rows = [sh[r_idx] for sh in seed_histories if len(sh) > r_idx]
            rounds_agg.append(
                {
                    "round": r_idx + 1,
                    "n_acquired_total": int(r_rows[0]["n_acquired_total"]),
                    "best_so_far": _mean_sd([row["best_so_far"] for row in r_rows]),
                    "simple_regret": _mean_sd([row["simple_regret"] for row in r_rows]),
                    "round_ood_fraction": _mean_sd([row["round_ood_fraction"] for row in r_rows]),
                    "cumulative_ood_fraction": _mean_sd([row["cumulative_ood_fraction"] for row in r_rows]),
                }
            )

        per_seed = [
            summarize_seed_history(
                hist,
                rounds=rounds,
                top1_cutoff=top1_cutoff,
                top3_cutoff=top3_cutoff,
                maximize=maximize,
            )
            for hist in seed_histories
        ]
        seed_metrics[method] = per_seed

        final_blk = rounds_agg[-1]
        method_summaries[method] = {
            "method": method,
            "final_best_so_far": final_blk["best_so_far"],
            "final_simple_regret": final_blk["simple_regret"],
            "final_cumulative_ood_fraction": final_blk["cumulative_ood_fraction"],
            "auc_simple_regret": _mean_sd([m["auc_simple_regret"] for m in per_seed]),
            "first_hit_round_censored": _mean_sd([m["first_hit_round_censored"] for m in per_seed]),
            "n_seeds_reached_pool_optimum": int(sum(m["first_hit_round"] is not None for m in per_seed)),
            "cumulative_top1pct_hits": _mean_sd([m["cumulative_top1pct_hits"] for m in per_seed]),
            "cumulative_top3pct_hits": _mean_sd([m["cumulative_top3pct_hits"] for m in per_seed]),
            "rounds": rounds_agg,
        }

    add_paired_sign_tests(method_summaries, seed_metrics)
    verdicts = resolve_regret_verdicts(method_summaries, n_seeds=len(seeds))

    return {
        "dataset_id": dataset_id,
        "target_unit": spec.target_unit,
        "objective_direction": spec.objective_direction,
        "data_source": "real_csv",
        "encoding": encoding,
        "distance_metric": distance_metric,
        "split_fractions": list(fracs),
        "n_clean": int(len(bundle.y)),
        "n_seeds": len(seeds),
        "rounds": rounds,
        "batch_size": batch_size,
        "top1pct_threshold": round(top1_cutoff, 4),
        "top3pct_threshold": round(top3_cutoff, 4),
        **verdicts,
        "methods": method_summaries,
    }


def add_paired_sign_tests(
    method_summaries: dict[str, Any], seed_metrics: Mapping[str, Sequence[Mapping[str, Any]]]
) -> None:
    """Attach the paired per-seed sign test of AUC regret against `greedy` (lower AUC wins)."""
    if "greedy" not in seed_metrics:
        return
    base = [m["auc_simple_regret"] for m in seed_metrics["greedy"]]
    for method, per_seed in seed_metrics.items():
        if method == "greedy":
            continue
        diffs = [a["auc_simple_regret"] - b for a, b in zip(per_seed, base)]
        wins = int(sum(d < -REGRET_TIE_TOL for d in diffs))
        losses = int(sum(d > REGRET_TIE_TOL for d in diffs))
        p_value = sign_test_pvalue(wins, losses)
        method_summaries[method]["paired_sign_test_vs_greedy_auc_regret"] = {
            "seeds_better_than_greedy": wins,
            "seeds_worse_than_greedy": losses,
            "seeds_tied": int(len(diffs) - wins - losses),
            "mean_auc_regret_difference": round(float(np.mean(diffs)) if diffs else 0.0, 6),
            "p_value": p_value,
            "beats_greedy": bool(wins > losses and p_value <= 0.05),
        }


def resolve_regret_verdicts(method_summaries: Mapping[str, Any], *, n_seeds: int) -> dict[str, Any]:
    """Resolve the per-dataset verdict fields from the aggregated method summaries.

    Methods are ranked on mean final simple regret alone (#47): the cumulative OOD fraction is no
    longer a tie-break, because trust-region arms have zero OOD picks by construction and so would
    always win an exact tie. Exact ties are reported as ties, with no single winner.
    """

    def _ranked(metric: str) -> list[dict[str, Any]]:
        return sorted(method_summaries.values(), key=lambda m: (float(m[metric]["mean"]), m["method"]))

    def _tied_at_top(metric: str) -> tuple[list[str], float]:
        ranked = _ranked(metric)
        best_val = float(ranked[0][metric]["mean"])
        tied = [m["method"] for m in ranked if abs(float(m[metric]["mean"]) - best_val) <= REGRET_TIE_TOL]
        return tied, best_val

    tied_regret, best_regret = _tied_at_top("final_simple_regret")
    tied_auc, _ = _tied_at_top("auc_simple_regret")
    ordered_by_regret = _ranked("final_simple_regret")

    best_se = float(ordered_by_regret[0]["final_simple_regret"]["sd"]) / math.sqrt(float(max(1, n_seeds)))
    # Methods statistically indistinguishable from the lowest regret, excluding the tied-lowest set.
    tied_within_se = [
        m["method"]
        for m in ordered_by_regret
        if m["method"] not in tied_regret
        and float(m["final_simple_regret"]["mean"]) <= best_regret + best_se + REGRET_TIE_TOL
    ]
    safe_methods = [m for m in ordered_by_regret if float(m["final_cumulative_ood_fraction"]["mean"]) <= 0.02]
    tr_beating_greedy = [
        m
        for m in TRUST_REGION_METHODS
        if m in method_summaries
        and bool(method_summaries[m].get("paired_sign_test_vs_greedy_auc_regret", {}).get("beats_greedy", False))
    ]
    return {
        "lowest_mean_regret_method": None if len(tied_regret) > 1 else tied_regret[0],
        "tied_lowest_mean_regret_methods": tied_regret,
        "final_regret_is_tied": bool(len(tied_regret) > 1),
        "methods_within_1se_of_best_regret": tied_within_se,
        "lowest_mean_auc_regret_method": None if len(tied_auc) > 1 else tied_auc[0],
        "tied_lowest_mean_auc_regret_methods": tied_auc,
        "lowest_regret_trust_region_safe_method": safe_methods[0]["method"] if safe_methods else None,
        "trust_region_methods_beating_greedy_auc_regret": tr_beating_greedy,
    }


def render_campaign_markdown(payload: Mapping[str, Any]) -> str:
    """Render deterministic Markdown summary tables from `results/campaign_benchmark.json`."""
    lines: list[str] = []
    lines.append("### Sequential Closed-Loop Active Optimization Benchmark (`results/campaign_benchmark.json`)")
    lines.append("")
    lines.append(
        f"CPU sequential campaign evaluation (`{payload['n_seeds']}` seeds, `{payload['rounds']}` rounds x "
        f"`{payload['batch_size']}` candidates/round, refitting and recalibrating after every round on `real_csv` data):"
    )
    lines.append("")
    lines.append(
        "Final simple regret saturates once an arm finds the pool optimum, so the table also reports the area "
        "under the best-so-far regret curve (`AUC regret`, the mean simple regret across rounds), the round at "
        "which the pool optimum was first reached (censored at `rounds + 1`), cumulative top-1% / top-3% hits, "
        "and a paired per-seed sign test of AUC regret against `greedy`. When two or more arms share the same "
        "mean final regret, the verdict reports a tie instead of naming a winner."
    )
    lines.append("")
    for ds_blk in payload["datasets"]:
        ds_id = ds_blk["dataset_id"]
        unit = ds_blk["target_unit"]
        prec = 3 if "log" in unit else 2
        tied_lowest = ds_blk["tied_lowest_mean_regret_methods"]
        within_se = ds_blk["methods_within_1se_of_best_regret"]
        safe_m = ds_blk["lowest_regret_trust_region_safe_method"]
        auc_best = ds_blk["lowest_mean_auc_regret_method"]
        tied_auc = ds_blk["tied_lowest_mean_auc_regret_methods"]
        if len(tied_lowest) == 1:
            verdict = f"Lowest mean final simple regret: **`{tied_lowest[0]}`**"
        else:
            verdict = (
                "Lowest mean final simple regret: **tie** between "
                + ", ".join(f"`{t}`" for t in tied_lowest)
                + " (no single winner)"
            )
        if within_se:
            verdict += " (also within 1 SE: " + ", ".join(f"`{t}`" for t in within_se) + ")"
        verdict += "."
        if len(tied_auc) == 1:
            auc_line = f"Lowest mean AUC regret: **`{auc_best}`**."
        else:
            auc_line = "Lowest mean AUC regret: **tie** between " + ", ".join(f"`{t}`" for t in tied_auc) + "."
        tr_beat = ds_blk["trust_region_methods_beating_greedy_auc_regret"]
        if tr_beat:
            tr_line = (
                "Trust-region arms beating `greedy` on paired AUC regret (sign test, `p <= 0.05`): "
                + ", ".join(f"`{t}`" for t in tr_beat)
                + "."
            )
        else:
            tr_line = "No trust-region arm beats `greedy` on paired AUC regret (sign test, `p <= 0.05`)."
        lines.append(f"#### `{ds_id}` (`{unit}`, `{ds_blk['objective_direction']}`)")
        lines.append("")
        lines.append(f"- {verdict}")
        lines.append(f"- {auc_line}")
        lines.append(f"- Lowest-regret zero-OOD trust-region method: **`{safe_m}`**.")
        lines.append(f"- {tr_line}")
        lines.append("")
        lines.append(
            "| Method | Round 1 Best | Final Best-So-Far | Final Simple Regret | AUC Regret | "
            "First Optimum Round | Top-1% Hits | Top-3% Hits | Paired vs `greedy` (W-L, p) | Cumulative OOD Pick Frac |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for m_name in VALID_CAMPAIGN_METHODS:
            if m_name not in ds_blk["methods"]:
                continue
            m_blk = ds_blk["methods"][m_name]
            r1_best = m_blk["rounds"][0]["best_so_far"]
            sign = m_blk.get("paired_sign_test_vs_greedy_auc_regret")
            if sign is None:
                sign_txt = "-"
            else:
                sign_txt = (
                    f"{sign['seeds_better_than_greedy']}-{sign['seeds_worse_than_greedy']}, "
                    f"p = {sign['p_value']:.3f}"
                )
            lines.append(
                f"| `{m_name}` | `{_fmt_pm(r1_best, prec)}` | `{_fmt_pm(m_blk['final_best_so_far'], prec)}` | "
                f"`{_fmt_pm(m_blk['final_simple_regret'], prec)}` | `{_fmt_pm(m_blk['auc_simple_regret'], prec)}` | "
                f"`{_fmt_pm(m_blk['first_hit_round_censored'], 2)}` | "
                f"`{_fmt_pm(m_blk['cumulative_top1pct_hits'], 2)}` | `{_fmt_pm(m_blk['cumulative_top3pct_hits'], 2)}` | "
                f"`{sign_txt}` | `{_fmt_pm(m_blk['final_cumulative_ood_fraction'], 3)}` |"
            )
        lines.append("")
    claim = payload["trust_region_regret_claim"]
    lines.append(f"- **Trust-region verdict**: {claim['statement']}")
    return "\n".join(lines).rstrip()


def trust_region_regret_claim(datasets: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Resolve the trust-region claim from paired AUC-regret sign tests (#47 kill criterion).

    Unless a trust-region arm beats `greedy` on paired AUC regret on at least 2 of the datasets,
    the claim is only that the trust region buys zero out-of-domain picks at no regret cost.
    """
    wins = {
        str(d["dataset_id"]): list(d["trust_region_methods_beating_greedy_auc_regret"]) for d in datasets
    }
    n_datasets_with_win = sum(1 for v in wins.values() if v)
    supported = n_datasets_with_win >= 2
    if supported:
        statement = (
            "trust-region conformal acquisition beats `greedy` on paired AUC regret on "
            f"`{n_datasets_with_win}` of `{len(wins)}` datasets, and keeps zero out-of-domain picks."
        )
    else:
        statement = (
            "the trust region buys zero out-of-domain picks at no regret cost; it does **not** have the lowest "
            f"regret (a trust-region arm beats `greedy` on paired AUC regret on only `{n_datasets_with_win}` of "
            f"`{len(wins)}` datasets, and 2 of 3 are required)."
        )
    return {
        "datasets_with_trust_region_auc_win": n_datasets_with_win,
        "trust_region_methods_beating_greedy_by_dataset": wins,
        "lowest_regret_claim_supported": supported,
        "statement": statement,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run 10-seed sequential BO campaigns across real datasets.")
    parser.add_argument("--seeds", type=int, default=10, help="Number of random seeds (>= 10).")
    parser.add_argument("--rounds", type=int, default=6, help="Sequential rounds per seed.")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch acquisitions per round.")
    parser.add_argument("--fetch", action="store_true", help="Fetch missing datasets into data/ first.")
    parser.add_argument("--output", type=str, default=str(DEFAULT_OUTPUT_PATH), help="Output JSON path.")
    parser.add_argument("--print-markdown", action="store_true", help="Print rendered README markdown.")
    args = parser.parse_args(argv)

    if args.seeds < 10:
        raise ValueError("Issue #33 requires at least 10 seeds")

    t0 = time.perf_counter()
    if args.fetch:
        for ds_id, _, _, _, _ in CAMPAIGN_DATASETS:
            fetch_open_dataset(ds_id)

    seeds = list(range(int(args.seeds)))
    ds_results = []
    for ds_id, enc, d_metric, surr, fracs in CAMPAIGN_DATASETS:
        ds_res = benchmark_dataset_campaigns(
            ds_id,
            encoding=enc,
            distance_metric=d_metric,
            surrogate=surr,
            fracs=fracs,
            seeds=seeds,
            rounds=args.rounds,
            batch_size=args.batch_size,
        )
        ds_results.append(ds_res)

    elapsed = round(time.perf_counter() - t0, 3)
    payload: dict[str, Any] = {
        "schema_version": "lab-decide-campaign-benchmark/v2",
        "data_source": "real_csv",
        "elapsed_seconds": elapsed,
        "n_seeds": int(args.seeds),
        "rounds": int(args.rounds),
        "batch_size": int(args.batch_size),
        "methods": list(VALID_CAMPAIGN_METHODS),
        "trust_region_regret_claim": trust_region_regret_claim(ds_results),
        "datasets": ds_results,
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")

    if args.print_markdown:
        print(render_campaign_markdown(payload))
    else:
        print(f"Wrote {out_path} in {elapsed:.1f}s across {len(ds_results)} datasets x {args.seeds} seeds.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
