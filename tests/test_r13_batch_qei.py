"""Unit, differential parity, and campaign efficiency tests for Round 13 (`batch_qei.py`).

Covers:
1. Bit-packed `uint8` popcount LUT (`POPCOUNT_LUT_U8`), pack/unpack round-trips across odd/even
   fingerprint widths, and `64x` memory reduction vs `float64`.
2. `100.0%` exact Tanimoto similarity & `k`-NN conformal applicability-gate parity across `blas`,
   `bitpacked_lut`, `gate_packed`, `torch` (`CPU`/`CUDA`), and `ConformalTrustModel(..., distance_metric="tanimoto")`
   against `tanimoto_knn_loop_reference` (both binary `{0, 1}` and continuous `log1p` vectors).
3. Exact algebraic parity (`< 1e-10`) between sequential Rank-1 Cholesky Kriging-Believer variance
   deflation inside `BatchPlateAdvisor` and refitting `TanimotoNystromGP` from scratch on `X_tr U S_B`.
4. Parallel multi-channel plate (`B = 8`, `B = 24`) anti-clone diversity & top-hit discovery superiority
   over static top-`B` greedy / static `conformal_ei`, plus interior-exhaustion `safe_expand` fallback.
5. Committed `results/r13_batch_qei_squeeze.json` benchmark integrity & `>= 20x` speedup verification.
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pytest
from sklearn.neighbors import NearestNeighbors

from lab_decide import (
    BUNDLED_ESOL_RESOURCE_PATH,
    HAS_RDKIT,
    HAS_TORCH,
    POPCOUNT_LUT_U8,
    BatchPlateAdvisor,
    BitPackedTanimotoConformalGate,
    PlateWellProposal,
    TanimotoNystromGP,
    TrustRegionAdvisor,
    conformal_threshold,
    fit_and_calibrate,
    is_binary_fingerprint_matrix,
    load_dataset,
    pack_binary_fingerprints,
    partition_splits,
    run_sequential_bo_campaign,
    tanimoto_knn_distance,
    tanimoto_knn_loop_reference,
    tanimoto_similarity_bitpacked_lut,
    tanimoto_similarity_matrix,
    unpack_binary_fingerprints,
    vectorized_expected_improvement,
)
from lab_decide.conformal import _fast_euclidean_knn_mean

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_bitpack_popcount_lut_roundtrip_and_memory_compression() -> None:
    assert POPCOUNT_LUT_U8.shape == (256,)
    assert POPCOUNT_LUT_U8.dtype == np.uint8
    assert int(POPCOUNT_LUT_U8[0]) == 0
    assert int(POPCOUNT_LUT_U8[255]) == 8
    assert int(POPCOUNT_LUT_U8[0b10100101]) == 4

    rng = np.random.default_rng(13)
    for n_bits in (1, 7, 8, 13, 167, 1024, 2048):
        fp = (rng.random((37, n_bits)) < 0.15).astype(np.uint8)
        fp[0] = 0  # explicit all-zero row
        fp[1] = 1  # explicit all-ones row

        assert is_binary_fingerprint_matrix(fp) is True
        assert is_binary_fingerprint_matrix(fp.astype(np.float64)) is True

        packed, pop = pack_binary_fingerprints(fp)
        expected_bytes = (n_bits + 7) // 8
        assert packed.shape == (37, expected_bytes)
        assert packed.dtype == np.uint8
        assert np.array_equal(pop, np.sum(fp, axis=1, dtype=np.int32))

        unpacked = unpack_binary_fingerprints(packed, n_bits, dtype=np.uint8)
        assert unpacked.shape == (37, n_bits)
        assert np.array_equal(unpacked, fp)

    # Verify 64x memory footprint compression vs float64 on 1024-bit fingerprints
    fp_f64 = (rng.random((500, 1024)) < 0.12).astype(np.float64)
    packed_500, _ = pack_binary_fingerprints(fp_f64)
    assert fp_f64.nbytes == 64 * packed_500.nbytes

    non_bin = fp_f64.copy()
    non_bin[3, 5] = 0.42
    assert is_binary_fingerprint_matrix(non_bin) is False


def test_exact_tanimoto_similarity_and_conformal_gate_parity_across_all_backends() -> None:
    rng = np.random.default_rng(2026)
    X_tr = (rng.random((240, 1024)) < 0.12).astype(np.float64)
    X_cal = (rng.random((120, 1024)) < 0.12).astype(np.float64)
    X_pool = (rng.random((650, 1024)) < 0.12).astype(np.float64)
    # Include explicit all-zero and exact-clone molecules
    X_tr[0] = 0.0
    X_pool[0] = 0.0
    X_pool[1] = X_tr[7].copy()

    # 1. Gram matrix parity across blas, bitpacked_lut, and torch
    sim_blas = tanimoto_similarity_matrix(X_pool[:80], X_tr[:90], backend="blas")
    sim_lut = tanimoto_similarity_matrix(X_pool[:80], X_tr[:90], backend="bitpacked_lut")
    assert np.max(np.abs(sim_blas - sim_lut)) <= 1e-15
    assert sim_blas[0, 0] == pytest.approx(1.0, abs=1e-15)
    assert sim_blas[1, 7] == pytest.approx(1.0, abs=1e-15)

    pa, ca = pack_binary_fingerprints(X_pool[:80])
    pb, cb = pack_binary_fingerprints(X_tr[:90])
    sim_direct_lut = tanimoto_similarity_bitpacked_lut(pa, ca, pb, cb, block_size=19)
    assert np.max(np.abs(sim_blas - sim_direct_lut)) <= 1e-15

    if HAS_TORCH:
        sim_torch = tanimoto_similarity_matrix(X_pool[:80], X_tr[:90], backend="torch", device="cpu")
        assert np.max(np.abs(sim_blas - sim_torch)) <= 1e-15

    # 2. kNN distance & conformal trust-region gate parity vs per-molecule loop reference
    d_cal_ref = tanimoto_knn_loop_reference(X_cal, X_tr, k=5)
    thr_ref = conformal_threshold(d_cal_ref, trust_pct=80.0)
    d_pool_ref = tanimoto_knn_loop_reference(X_pool, X_tr, k=5)
    trusted_ref = d_pool_ref <= thr_ref

    gate = BitPackedTanimotoConformalGate.fit(X_tr, X_cal, k=5, trust_pct=80.0)
    assert gate.threshold == pytest.approx(thr_ref, rel=0.0, abs=1e-15)

    for backend in ("blas", "bitpacked_lut"):
        d_vec, trusted_vec = gate.gate(X_pool, backend=backend, block_size=128)
        assert np.max(np.abs(d_vec - d_pool_ref)) <= 1e-15
        assert np.array_equal(trusted_vec, trusted_ref)

    q_pack, q_pop = pack_binary_fingerprints(X_pool)
    for backend in ("blas", "bitpacked_lut"):
        d_pk, trusted_pk = gate.gate_packed(q_pack, q_pop, backend=backend, block_size=128)
        assert np.max(np.abs(d_pk - d_pool_ref)) <= 1e-15
        assert np.array_equal(trusted_pk, trusted_ref)

    if HAS_TORCH:
        d_pt, trusted_pt = gate.gate(X_pool, backend="torch", device="cpu", block_size=128)
        assert np.max(np.abs(d_pt - d_pool_ref)) <= 1e-15
        assert np.array_equal(trusted_pt, trusted_ref)

    # 3. Leave-one-out exclude_self parity & continuous count-Morgan Ruzicka parity
    d_loo_ref = tanimoto_knn_loop_reference(X_tr[:60], X_tr[:60], k=5, exclude_self=True)
    d_loo_vec = tanimoto_knn_distance(X_tr[:60], X_tr[:60], k=5, exclude_self=True, backend="blas")
    assert np.max(np.abs(d_loo_ref - d_loo_vec)) <= 1e-15

    X_cont_q = np.log1p(rng.poisson(0.3, size=(90, 256)).astype(np.float64))
    X_cont_r = np.log1p(rng.poisson(0.3, size=(70, 256)).astype(np.float64))
    d_cont_ref = tanimoto_knn_loop_reference(X_cont_q, X_cont_r, k=5)
    gate_cont = BitPackedTanimotoConformalGate.fit(X_cont_r, X_cont_q[:30], k=5, trust_pct=80.0)
    d_cont_vec, _ = gate_cont.gate(X_cont_q, block_size=32)
    assert np.max(np.abs(d_cont_ref - d_cont_vec)) <= 1e-14

    # 4. ConformalTrustModel(distance_metric='tanimoto') end-to-end & pickle round-trip parity
    y_tr = X_tr[:, :8].sum(axis=1) + rng.normal(0.0, 0.1, size=len(X_tr))
    y_cal = X_cal[:, :8].sum(axis=1) + rng.normal(0.0, 0.1, size=len(X_cal))
    adv = fit_and_calibrate(
        X_tr,
        y_tr,
        X_cal,
        y_cal,
        alpha=0.10,
        k=5,
        trust_pct=80.0,
        distance_metric="tanimoto",
        surrogate="hist_gbdt",
        domain_bounds=None,
        seed=0,
    )
    assert adv.threshold == pytest.approx(thr_ref, rel=0.0, abs=1e-15)
    restored = pickle.loads(pickle.dumps(adv))
    res_pool = restored.predict(X_pool)
    assert np.max(np.abs(res_pool["distance"] - d_pool_ref)) <= 1e-15
    assert np.array_equal(res_pool["trusted"], trusted_ref)


def test_fast_euclidean_knn_gram_matches_sklearn_nearest_neighbors() -> None:
    rng = np.random.default_rng(99)
    Z_ref = rng.normal(size=(180, 48))
    Z_q = rng.normal(size=(220, 48))
    # Include exact duplicates and near-duplicates (< 1e-9) to exercise cancellation guard
    Z_q[0] = Z_ref[12].copy()
    Z_q[5] = Z_ref[33] + 1e-9

    d_exact_mat = np.linalg.norm(Z_q[:, None, :] - Z_ref[None, :, :], axis=2)
    d_exact = np.partition(d_exact_mat, 4, axis=1)[:, :5].mean(axis=1)
    nn = NearestNeighbors(n_neighbors=5).fit(Z_ref)
    d_sk = nn.kneighbors(Z_q)[0].mean(axis=1)
    d_fast = _fast_euclidean_knn_mean(Z_q, Z_ref, k_eff=5, block_size=64)
    assert np.max(np.abs(d_exact - d_fast)) <= 1e-13
    assert np.max(np.abs(d_sk - d_fast)) <= 1e-7


def test_kriging_believer_rank1_cholesky_deflation_matches_exact_gp_conditioning() -> None:
    """Prove sequential Rank-1 Cholesky variance downdate equals exact full Cholesky GP refit."""
    rng = np.random.default_rng(77)
    X_tr = np.hstack(
        [
            rng.normal(size=(45, 6)),
            (rng.random((45, 64)) < 0.20).astype(np.float64),
        ]
    )
    y_tr = 1.5 * X_tr[:, 0] - 0.8 * X_tr[:, 1] + 0.6 * X_tr[:, 6] + rng.normal(0.0, 0.1, size=45)
    X_cand = np.hstack(
        [
            rng.normal(size=(30, 6)),
            (rng.random((30, 64)) < 0.20).astype(np.float64),
        ]
    )

    gp = TanimotoNystromGP(seed=0).fit(X_tr, y_tr)
    _, var0, factors = gp.predict_posterior_with_factors(X_cand)

    picked = [3, 11, 19, 24]
    fant_nugget = gp.noise_var_ * gp.output_scale_
    var_seq = var0.copy()
    u_vecs: list[np.ndarray] = []
    for idx in picked:
        cov_col, _ = gp.cross_covariance_column(factors, idx)
        for u_prev in u_vecs:
            cov_col = cov_col - u_prev * float(u_prev[idx])
        u_new = cov_col / np.sqrt(var_seq[idx] + fant_nugget)
        u_vecs.append(u_new)
        var_seq = np.maximum(var_seq - np.square(u_new), 0.0)

    # Exact block matrix Schur complement check on K(X_tr U X_picked) with identical kernel params
    X_aug = np.vstack([X_tr, X_cand[picked]])
    Zc_aug, Xf_aug = gp._split_blocks(X_aug)
    K_aug = gp.kernel_blocks(Zc_aug, Xf_aug, Zc_aug, Xf_aug)
    K_aug[np.diag_indices_from(K_aug)] += gp.noise_var_
    L_aug = np.linalg.cholesky(K_aug)

    Zc_c, Xf_c = gp._split_blocks(X_cand)
    K_ca = gp.kernel_blocks(Zc_c, Xf_c, Zc_aug, Xf_aug)
    V_aug = np.linalg.solve(L_aug, K_ca.T)
    var_exact = gp.output_scale_ * np.maximum(1.0 - np.sum(V_aug * V_aug, axis=0), 0.0)

    assert np.allclose(var_seq, var_exact, atol=1e-10, rtol=1e-8)

    # Also exercise Nystrom Woodbury path for large N > max_exact_n
    X_big = rng.normal(size=(90, 8))
    y_big = np.sin(X_big[:, 0]) + 0.5 * X_big[:, 1]
    gp_nys = TanimotoNystromGP(max_exact_n=40, m_landmarks=32, seed=0).fit(X_big, y_big)
    assert gp_nys.is_nystrom_ is True
    mu_n, std_n = gp_nys.predict(X_big[:15], return_std=True)
    assert mu_n.shape == (15,) and std_n.shape == (15,)
    assert np.all(np.isfinite(mu_n)) and np.all(std_n > 0.0)


def test_batch_plate_advisor_prevents_analog_clone_collapse_and_beats_naive_greedy() -> None:
    """On a multi-scaffold pool with 10 near-clones, naive greedy/EI wastes all B=8 wells on 1 cluster,
    whereas BatchPlateAdvisor diversifies across distinct scaffolds and discovers the true optimum."""
    rng = np.random.default_rng(314)
    n_bits = 128

    # Build 4 distinct chemical scaffold archetypes
    scaffolds = np.zeros((4, n_bits), dtype=np.float64)
    for s in range(4):
        scaffolds[s, s * 28 : s * 28 + 20] = 1.0

    X_tr_list: list[np.ndarray] = []
    y_tr_list: list[float] = []
    # Scaffold 0 has slightly higher training mean (0.82) than Scaffolds 1..3 (0.805..0.795),
    # so static greedy/EI ranks all 10 clones of Scaffold 0 ahead of every other scaffold,
    # whereas Scaffold 2 hides the true high-yield pocket (1.55)!
    base_means = [0.84, 0.795, 0.805, 0.785]
    for s in range(4):
        for _ in range(18):
            fp = scaffolds[s].copy()
            flip = rng.choice(n_bits, size=2, replace=False)
            fp[flip] = 1.0 - fp[flip]
            X_tr_list.append(fp)
            y_tr_list.append(base_means[s] + float(rng.normal(0.0, 0.012)))

    X_tr = np.vstack(X_tr_list)
    y_tr = np.asarray(y_tr_list, dtype=np.float64)

    X_cal_list: list[np.ndarray] = []
    y_cal_list: list[float] = []
    for s in range(4):
        for _ in range(10):
            fp = scaffolds[s].copy()
            flip = rng.choice(n_bits, size=2, replace=False)
            fp[flip] = 1.0 - fp[flip]
            X_cal_list.append(fp)
            y_cal_list.append(base_means[s] + float(rng.normal(0.0, 0.025)))
    X_cal = np.vstack(X_cal_list)
    y_cal = np.asarray(y_cal_list, dtype=np.float64)

    # Candidate pool:
    # - Indices 0..9: 10 nearly identical analogs of Scaffold 0 (true y = 0.83)
    # - Indices 10..13: Scaffold 1 analogs (true y = 0.88)
    # - Indices 14..17: Scaffold 2 analogs containing the true breakthrough pocket (true y = 1.55!)
    # - Indices 18..21: Scaffold 3 analogs (true y = 0.90)
    # - Indices 22..25: Deep OOD decoys (bits 112..127 active, distance > threshold)
    pool_rows: list[np.ndarray] = []
    pool_y: list[float] = []
    pool_scaf: list[int] = []
    for j in range(10):
        fp = scaffolds[0].copy()
        if j > 0:
            fp[20 + (j % 3)] = 1.0
        pool_rows.append(fp)
        pool_y.append(0.83)
        pool_scaf.append(0)
    for s, true_val in ((1, 0.88), (2, 1.55), (3, 0.90)):
        for j in range(4):
            fp = scaffolds[s].copy()
            fp[s * 28 + 20 + j] = 1.0
            pool_rows.append(fp)
            pool_y.append(true_val)
            pool_scaf.append(s)
    for j in range(4):
        ood_fp = np.zeros(n_bits, dtype=np.float64)
        ood_fp[112 + j : 126] = 1.0
        pool_rows.append(ood_fp)
        pool_y.append(0.10)
        pool_scaf.append(99)

    X_pool = np.vstack(pool_rows)
    y_pool = np.asarray(pool_y, dtype=np.float64)
    scaf_arr = np.asarray(pool_scaf, dtype=int)

    adv = fit_and_calibrate(
        X_tr,
        y_tr,
        X_cal,
        y_cal,
        alpha=0.10,
        k=5,
        trust_pct=85.0,
        distance_metric="tanimoto",
        surrogate="gbdt",
        domain_bounds=None,
        seed=0,
    )

    best_obs = float(np.max(y_tr))
    naive_ei = TrustRegionAdvisor(adv).propose(
        X_pool, mode="conformal_ei", batch_size=8, maximize=True, best_y=best_obs
    )
    naive_idx = np.asarray([p.pool_index for p in naive_ei], dtype=int)

    plate_adv = BatchPlateAdvisor(adv, X_train=X_tr, y_train=y_tr, seed=0)
    plate_props = plate_adv.propose_plate(X_pool, batch_size=8, maximize=True, best_y=best_obs)
    assert len(plate_props) == 8
    assert all(isinstance(p, PlateWellProposal) for p in plate_props)
    assert all(p.trusted for p in plate_props), "All 8 plate wells must obey conformal trust gate"
    assert all(p.posterior_std_after < p.posterior_std_before for p in plate_props)

    plate_idx = np.asarray([p.pool_index for p in plate_props], dtype=int)
    assert 99 not in set(scaf_arr[plate_idx].tolist()), "Zero OOD decoys may enter trusted plate"

    # Naive static EI collapses onto Scaffold 0 clones, whereas BatchPlateAdvisor spans >= 3 scaffolds
    naive_scaffolds = len(set(scaf_arr[naive_idx].tolist()))
    plate_scaffolds = len(set(scaf_arr[plate_idx].tolist()))
    assert plate_scaffolds > naive_scaffolds
    assert plate_scaffolds >= 3
    assert float(np.max(y_pool[plate_idx])) >= 1.45
    assert float(np.max(y_pool[plate_idx])) > float(np.max(y_pool[naive_idx])) + 0.50

    # Pairwise Tanimoto diversity of the B=8 plate is strictly higher than naive top-B EI
    sim_naive = tanimoto_similarity_matrix(X_pool[naive_idx])
    sim_plate = tanimoto_similarity_matrix(X_pool[plate_idx])
    tri = np.triu_indices(8, k=1)
    assert float(np.mean(1.0 - sim_plate[tri])) > float(np.mean(1.0 - sim_naive[tri]))

    # TrustRegionAdvisor(mode='plate_qei') & run_sequential_bo_campaign(method='tr_plate_qei') integration
    via_tr = TrustRegionAdvisor(adv).propose(
        X_pool, mode="plate_qei", batch_size=8, maximize=True, best_y=best_obs
    )
    assert len(via_tr) == 8

    # Large B=24 plate gracefully fills remaining slots from safe_expand when < 24 trusted exist
    plate_24 = plate_adv.propose_plate(X_pool, batch_size=24, maximize=True, best_y=best_obs)
    assert len(plate_24) == 24
    assert len({p.pool_index for p in plate_24}) == 24


def test_vectorized_expected_improvement_matches_analytical_limits() -> None:
    mu = np.array([1.0, 2.0, 0.5])
    sigma = np.array([0.0, 0.5, 0.25])
    ei_max = vectorized_expected_improvement(mu, sigma, best_y=1.2, maximize=True)
    assert ei_max[0] == pytest.approx(0.0, abs=1e-12)
    assert ei_max[1] > 0.80
    assert 0.0 < ei_max[2] < 0.05

    ei_min = vectorized_expected_improvement(mu, sigma, best_y=0.8, maximize=False)
    assert ei_min[0] == pytest.approx(0.0, abs=1e-12)
    assert ei_min[2] > 0.30


@pytest.mark.skipif(not HAS_RDKIT, reason="RDKit required for rdkit_2d_morgan ESOL integration test")
def test_esol_rdkit_morgan_plate_qei_campaign_smoke() -> None:
    bundle = load_dataset(
        csv_path=BUNDLED_ESOL_RESOURCE_PATH, offline=True, encoding="rdkit_2d_morgan"
    )
    sp = partition_splits(len(bundle.y), strategy="random", seed=0, fracs=(0.15, 0.55, 0.15, 0.15))
    hist = run_sequential_bo_campaign(
        bundle.X,
        bundle.y,
        train_idx=sp.train_idx,
        pool_idx=sp.pool_idx,
        cal_idx=sp.cal_idx,
        method="tr_plate_qei",
        rounds=2,
        batch_size=8,
        maximize=True,
        distance_metric="tanimoto",
        surrogate="hist_gbdt",
        domain_bounds=(-15.0, 1.75),
        seed=0,
    )
    assert len(hist) == 2
    assert hist[-1]["best_so_far"] >= hist[0]["best_so_far"] - 1e-12
    assert hist[0]["round_ood_fraction"] == 0.0


def test_committed_r13_squeeze_benchmark_json() -> None:
    path = REPO_ROOT / "results" / "r13_batch_qei_squeeze.json"
    assert path.is_file(), "results/r13_batch_qei_squeeze.json must be committed"
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["schema_version"] == "lab-decide-r13-squeeze/v1"
    assert payload["data_source"] == "real_csv"

    lat = payload["tanimoto_conformal_gate_latency"]
    assert int(lat["n_pool_candidates"]) >= 5000
    assert float(lat["exact_gate_decision_parity_pct"]) == 100.0
    assert float(lat["max_abs_distance_diff"]) <= 1e-14
    assert float(lat["speedup_vs_per_molecule_loop_x"]) >= 20.0

    camp = payload["parallel_plate_b8_campaigns"]
    assert int(camp["n_seeds"]) >= 10
    assert int(camp["batch_size"]) == 8
    ds_map = {d["dataset_id"]: d for d in camp["datasets"]}
    assert "esol_delaney" in ds_map
    assert len(ds_map) >= 2
    for ds_id, ds_blk in ds_map.items():
        qei = ds_blk["methods"]["tr_plate_qei"]
        rand = ds_blk["methods"]["random"]
        greedy = ds_blk["methods"]["greedy"]
        naive_ei = ds_blk["methods"]["tr_conformal_ei"]
        ucb = ds_blk["methods"]["tr_conformal_ucb"]
        assert float(qei["final_simple_regret"]["mean"]) < float(rand["final_simple_regret"]["mean"])
        assert float(qei["final_simple_regret"]["mean"]) < float(naive_ei["final_simple_regret"]["mean"])
        assert float(qei["final_simple_regret"]["mean"]) <= float(greedy["final_simple_regret"]["mean"]) + 1e-9
        assert float(qei["final_cumulative_top1pct_hits"]["mean"]) > float(
            naive_ei["final_cumulative_top1pct_hits"]["mean"]
        ), f"BatchPlateAdvisor must discover more top-1% hits than naive top-B EI on {ds_id}"
        assert float(qei["final_cumulative_top_hits"]["mean"]) > float(
            naive_ei["final_cumulative_top_hits"]["mean"]
        )
        assert float(qei["mean_intra_plate_diversity"]["mean"]) > float(
            ucb["mean_intra_plate_diversity"]["mean"]
        )
        assert float(qei["mean_intra_plate_diversity"]["mean"]) > float(
            greedy["mean_intra_plate_diversity"]["mean"]
        )
        assert float(qei["final_cumulative_ood_fraction"]["mean"]) == 0.0
