"""Tests for `lab_decide.formal_discovery` and `LabDecideLean` formal chemistry parity."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from lab_decide.formal_discovery import (
    VIOL_ELECTRONEUTRALITY,
    VIOL_REDOX_WINDOW,
    VIOL_RING_STRAIN_BREDT,
    VIOL_SALT_SOLUBILITY,
    VIOL_SINGLET_PARITY,
    VIOL_THERMO_STOICH_RATIO,
    VIOL_VALENCE_CEILING,
    AtomValenceSpec,
    ExpensiveElectrolyteQMOracle,
    FormalDiscoveryCampaign,
    SynthonFragmentSpec,
    VectorizedFormalChemKernel,
    build_combinatorial_electrolyte_space,
    check_electrolyte_charge_and_redox_gate,
    check_valence_parity_and_bounds,
    couple_synthon_fragments,
    decode_violation_flags,
    dpp_diverse_batch_select,
    evaluate_try_again_hit_rate_lift,
    main as formal_discovery_cli_main,
    synthon_port_ready,
    try_again_formal_repair,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_valence_parity_and_fragment_coupling_theorems() -> None:
    # Ethylene carbonate closed-shell witness (3 C deg 4, 3 O deg 2, 4 H deg 1 -> sum=22, |E|=11)
    ec_atoms = (
        *(AtomValenceSpec(4, 4, 0) for _ in range(3)),
        *(AtomValenceSpec(2, 2, 0) for _ in range(3)),
        *(AtomValenceSpec(1, 1, 0) for _ in range(4)),
    )
    assert check_valence_parity_and_bounds(ec_atoms, 11) == (True, None)

    # Odd degree sum radical -> rejected
    odd_atoms = (
        AtomValenceSpec(3, 4, 0),
        AtomValenceSpec(2, 2, 0),
        AtomValenceSpec(1, 1, 0),
        AtomValenceSpec(1, 1, 0),
    )
    assert check_valence_parity_and_bounds(odd_atoms, 3) == (False, "even_degree_sum_singlet_parity")

    # Hypervalent neutral carbon (degree 5 > max_valence 4) -> rejected
    hyp_atoms = (AtomValenceSpec(5, 4, 0), *(AtomValenceSpec(1, 1, 0) for _ in range(5)))
    assert check_valence_parity_and_bounds(hyp_atoms, 5) == (False, "formal_valence_ceiling")

    # Constructive coupling of two port-ready BRICS/synthon fragments preserves valence & parity
    syn_a = SynthonFragmentSpec(
        name="methyl_port",
        port_atom=AtomValenceSpec(3, 4, 0),
        internal_atoms=(AtomValenceSpec(1, 1, 0),) * 3,
        internal_bond_order_sum=3,
    )
    syn_b = SynthonFragmentSpec(
        name="methoxy_port",
        port_atom=AtomValenceSpec(1, 2, 0),
        internal_atoms=(AtomValenceSpec(4, 4, 0), *(AtomValenceSpec(1, 1, 0) for _ in range(3))),
        internal_bond_order_sum=4,
    )
    assert synthon_port_ready(syn_a, 1) is True
    assert synthon_port_ready(syn_b, 1) is True
    coupled_atoms, coupled_bonds = couple_synthon_fragments(syn_a, syn_b, 1)
    assert check_valence_parity_and_bounds(coupled_atoms, coupled_bonds) == (True, None)


def test_electroneutrality_and_linear_combination_invariance() -> None:
    charges = [1, 1, -1, -1, 0]
    n1 = [1200, 0, 1000, 200, 8000]
    n2 = [800, 200, 600, 400, 6500]
    assert check_electrolyte_charge_and_redox_gate(n1, charges, -6400, -1200, 4600) == (True, None)
    assert check_electrolyte_charge_and_redox_gate(n2, charges, -6300, -1100, 4600) == (True, None)

    # Charge-imbalanced formulation rejected
    assert check_electrolyte_charge_and_redox_gate(
        [1200, 0, 900, 200, 8000], charges, -6400, -1200, 4600
    ) == (False, "strict_electroneutrality")

    # Narrow redox stability window rejected
    assert check_electrolyte_charge_and_redox_gate(
        n1, charges, -5800, -1500, 4600
    ) == (False, "electrochemical_redox_window")

    # Linear combinations alpha * n1 + beta * n2 preserve strict electroneutrality
    rng = np.random.default_rng(42)
    for _ in range(40):
        alpha = int(rng.integers(1, 7))
        beta = int(rng.integers(1, 7))
        comb = [alpha * a + beta * b for a, b in zip(n1, n2)]
        assert check_electrolyte_charge_and_redox_gate(comb, charges, -6400, -1200, 4600) == (
            True,
            None,
        )


def test_vectorized_formal_kernel_speed_pruning_and_completeness() -> None:
    space = build_combinatorial_electrolyte_space()
    assert space.n_candidates == 270_000

    kernel = VectorizedFormalChemKernel()
    _ = kernel.evaluate_space(space)  # warm-up
    res = kernel.evaluate_space(space)

    assert res.pruned_fraction > 0.97
    assert res.us_per_candidate < 2.0
    assert res.n_valid > 1000

    # Verify every individual violation flag is exercised in the combinatorial space
    for bit_flag in (
        VIOL_SINGLET_PARITY,
        VIOL_VALENCE_CEILING,
        VIOL_RING_STRAIN_BREDT,
        VIOL_THERMO_STOICH_RATIO,
        VIOL_ELECTRONEUTRALITY,
        VIOL_SALT_SOLUBILITY,
        VIOL_REDOX_WINDOW,
    ):
        assert int(np.sum((res.violation_bitmask & bit_flag) != 0)) > 0
        names = decode_violation_flags(bit_flag)
        assert len(names) == 1

    # Audit random pruned candidates via full QM/solvation oracle: 0 false negatives
    oracle = ExpensiveElectrolyteQMOracle(space)
    pruned_ids = np.flatnonzero(~res.valid_mask)
    rng = np.random.default_rng(7)
    sample_pruned = rng.choice(pruned_ids, size=250, replace=False)
    for pid in sample_pruned:
        m = oracle.evaluate_candidate(int(pid))
        assert not (m.physically_realizable and m.stability_window_v >= 4.60 and m.pareto_utility >= 14.0)


def test_try_again_at_5_self_correction_and_dpp_campaign(capsys: pytest.CaptureFixture[str]) -> None:
    space = build_combinatorial_electrolyte_space()
    kernel = VectorizedFormalChemKernel()
    oracle = ExpensiveElectrolyteQMOracle(space)

    lift = evaluate_try_again_hit_rate_lift(space, kernel, oracle, n_proposals=160, seed=123)
    assert lift["try_again_at_5_hit_rate"] > lift["pass_at_1_hit_rate"]
    assert lift["relative_hit_rate_lift_pct"] > 50.0
    assert lift["formal_repairs_succeeded"] >= 80

    # Verify individual multi-violation candidate repairs cleanly within <= 5 steps
    k_res = kernel.evaluate_space(space)
    bad_idx = int(np.flatnonzero(k_res.violation_bitmask != 0)[0])
    trace = try_again_formal_repair(space, kernel, bad_idx, max_attempts=5)
    assert trace.repaired_valid is True
    assert 1 <= trace.attempts_used <= 5
    assert trace.final_violations == ()

    # DPP batch diversity selects unique candidates
    valid_sub = k_res.valid_indices[:120]
    utilities = np.linspace(1.0, 10.0, valid_sub.shape[0])
    dpp_sel = dpp_diverse_batch_select(space.bit_packed_fp[valid_sub], utilities, 8)
    assert dpp_sel.shape == (8,)
    assert len(set(int(x) for x in dpp_sel)) == 8

    # End-to-end campaign & CLI smoke test
    campaign = FormalDiscoveryCampaign(space, oracle, kernel=kernel, batch_size=6)
    metrics, _ = campaign.run(target_utility_threshold=16.8, max_oracle_budget=60, seed=20261205)
    assert metrics.hit_target_pareto is True
    assert metrics.oracle_evals_to_hit <= 36
    assert metrics.best_window_v >= 4.60

    rc = formal_discovery_cli_main(["--max-budget", "48", "--json"])
    assert rc == 0
    cli_out = json.loads(capsys.readouterr().out)
    assert cli_out["hit_top_0_1pct"] is True
    assert cli_out["formal_pruned_fraction"] > 0.97


def test_lean_formal_discovery_theorems_present() -> None:
    lean_src = (REPO_ROOT / "lean" / "LabDecideLean.lean").read_text(encoding="utf-8")
    audit_src = (REPO_ROOT / "lean" / "AuditAxioms.lean").read_text(encoding="utf-8")
    for thm in (
        "odd_degree_sum_or_hypervalent_rejected",
        "valid_fragment_coupling_preserves_valence",
        "charge_imbalanced_formulation_rejected",
        "neutral_salt_combination_preserves_electroneutrality",
        "formal_pruning_completeness",
        "formal_pruning_preserves_global_optimum",
    ):
        assert f"theorem {thm}" in lean_src
        assert f"#print axioms LabDecideLean.{thm}" in audit_src
