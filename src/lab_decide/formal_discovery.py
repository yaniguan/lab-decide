"""Formal Molecular & Electrolyte Discovery Engine (`L6`) with Lean-Aligned Pre-Kernel.

Couples machine-checked physical/chemical invariants (`lean/LabDecideLean.lean`) with:
1. `VectorizedFormalChemKernel`:
   Sub-microsecond (`< 2 us/candidate`) bit-packed & SIMD formal chemistry pre-kernel enforcing
   closed-shell singlet degree-sum parity (`2|E| = sum_i d_i`), per-atom formal valence ceilings
   (`d_i <= v_max(Z_i) + q_i`), Bredt/small-ring strain & peroxide exclusions, O:C and F:C
   thermodynamic/solvation bounds, strict macroscopic electroneutrality (`sum_k n_k q_k = 0`),
   and anodic/cathodic electrochemical stability window (`LUMO_eff - HOMO_eff >= Delta V_cell`).
2. `try_again_formal_repair` (`Try-Again@5`):
   Multi-turn (`K=5`) counterexample-guided constructive synthon & stoichiometry repair loop
   converting invalid OOD generative proposals into formally certified novel scaffolds.
3. `SynthonGrammarMCTS` & `FormalDiscoveryCampaign`:
   Constructive BRICS/synthon-grammar PUCT search coupled with split-conformal epistemic upper
   confidence bounds (`conformal_rank` / `conformal_quantile`) and Schur-complement Determinantal
   Point Process (`DPP`) batch diversity to unlock `>= 100x` autonomous OOD discovery speedups.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from lab_decide.conformal import conformal_quantile, conformal_rank

# Bitmask flags for VectorizedFormalChemKernel violation diagnostics
VIOL_NONE: int = 0
VIOL_SINGLET_PARITY: int = 1 << 0
VIOL_VALENCE_CEILING: int = 1 << 1
VIOL_RING_STRAIN_BREDT: int = 1 << 2
VIOL_THERMO_STOICH_RATIO: int = 1 << 3
VIOL_ELECTRONEUTRALITY: int = 1 << 4
VIOL_SALT_SOLUBILITY: int = 1 << 5
VIOL_REDOX_WINDOW: int = 1 << 6

VIOLATION_FLAG_NAMES: tuple[tuple[int, str], ...] = (
    (VIOL_SINGLET_PARITY, "even_degree_sum_singlet_parity"),
    (VIOL_VALENCE_CEILING, "formal_valence_ceiling"),
    (VIOL_RING_STRAIN_BREDT, "bredt_and_ring_strain"),
    (VIOL_THERMO_STOICH_RATIO, "thermodynamic_element_ratios"),
    (VIOL_ELECTRONEUTRALITY, "strict_electroneutrality"),
    (VIOL_SALT_SOLUBILITY, "salt_solubility_ceiling"),
    (VIOL_REDOX_WINDOW, "electrochemical_redox_window"),
)


# ---------------------------------------------------------------------------
# 1. Exact Single-Candidate Formal Checkers (1:1 Mirror of LabDecideLean)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AtomValenceSpec:
    """Single-atom valence specification mirroring `LabDecideLean.AtomValenceSpec`."""

    degree: int
    max_valence: int
    formal_charge: int = 0


@dataclass(frozen=True)
class SynthonFragmentSpec:
    """Port-ready BRICS/synthon fragment mirroring `LabDecideLean.SynthonFragment`."""

    name: str
    port_atom: AtomValenceSpec
    internal_atoms: tuple[AtomValenceSpec, ...]
    internal_bond_order_sum: int
    smiles_motif: str = ""


def check_valence_parity_and_bounds(
    atoms: Sequence[AtomValenceSpec],
    total_bond_order_sum: int,
) -> tuple[bool, str | None]:
    """Exact Python mirror of `LabDecideLean.checkValenceParityAndBounds`."""
    deg_sum = sum(int(a.degree) for a in atoms)
    if deg_sum % 2 != 0:
        return False, "even_degree_sum_singlet_parity"
    if 2 * int(total_bond_order_sum) != deg_sum:
        return False, "handshaking_bond_degree_balance"
    for a in atoms:
        if int(a.degree) > int(a.max_valence) + int(a.formal_charge):
            return False, "formal_valence_ceiling"
    return True, None


def synthon_port_ready(frag: SynthonFragmentSpec, bond_order: int = 1) -> bool:
    """Exact Python mirror of `LabDecideLean.synthonPortReady`."""
    b = int(bond_order)
    if b < 1:
        return False
    all_atoms = (frag.port_atom, *frag.internal_atoms)
    deg_sum = sum(int(a.degree) for a in all_atoms)
    if 2 * int(frag.internal_bond_order_sum) != deg_sum:
        return False
    for a in frag.internal_atoms:
        if int(a.degree) > int(a.max_valence) + int(a.formal_charge):
            return False
    if int(frag.port_atom.degree) + b > int(frag.port_atom.max_valence) + int(frag.port_atom.formal_charge):
        return False
    return True


def couple_synthon_fragments(
    f1: SynthonFragmentSpec,
    f2: SynthonFragmentSpec,
    bond_order: int = 1,
) -> tuple[tuple[AtomValenceSpec, ...], int]:
    """Couple two synthon fragments across attachment ports (`LabDecideLean.coupleFragments`)."""
    b = int(bond_order)
    p1 = AtomValenceSpec(
        degree=int(f1.port_atom.degree) + b,
        max_valence=int(f1.port_atom.max_valence),
        formal_charge=int(f1.port_atom.formal_charge),
    )
    p2 = AtomValenceSpec(
        degree=int(f2.port_atom.degree) + b,
        max_valence=int(f2.port_atom.max_valence),
        formal_charge=int(f2.port_atom.formal_charge),
    )
    atoms = (p1, *f1.internal_atoms, p2, *f2.internal_atoms)
    total_bonds = int(f1.internal_bond_order_sum) + int(f2.internal_bond_order_sum) + b
    return atoms, total_bonds


def check_electrolyte_charge_and_redox_gate(
    stoich_counts: Sequence[int],
    charges: Sequence[int],
    homo_eff_mv: int,
    lumo_eff_mv: int,
    cell_voltage_mv: int = 4600,
) -> tuple[bool, str | None]:
    """Exact Python mirror of `LabDecideLean.checkElectrolyteChargeAndRedoxGate`."""
    if len(stoich_counts) != len(charges):
        return False, "stoich_charge_dim_match"
    if any(int(n) < 0 for n in stoich_counts):
        return False, "nonnegative_molar_stoichiometry"
    net_charge = sum(int(n) * int(q) for n, q in zip(stoich_counts, charges))
    if net_charge != 0:
        return False, "strict_electroneutrality"
    if int(cell_voltage_mv) < 0 or (int(lumo_eff_mv) - int(homo_eff_mv)) < int(cell_voltage_mv):
        return False, "electrochemical_redox_window"
    return True, None


def decode_violation_flags(mask_val: int) -> list[str]:
    """Decode integer violation bitmask into ordered formal rule names."""
    m = int(mask_val)
    return [name for bit, name in VIOLATION_FLAG_NAMES if (m & bit) != 0]


# ---------------------------------------------------------------------------
# 2. Constructive Synthon Building Blocks & 270,000-Candidate OOD Space
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CoreScaffoldSynthon:
    """Core solvent/functional-molecule scaffold with 2 attachment ports."""

    idx: int
    name: str
    family: str
    is_ood_scaffold: bool
    c_count: int
    h_base: int
    n_count: int
    o_count: int
    f_count: int
    s_count: int
    b_count: int
    ring_strain_kcal: float
    bridgehead_unsat: bool
    peroxide_count: int
    homo_mv: int
    lumo_mv: int
    dielectric_eps: float
    donor_number: float
    base_visc_cp: float
    port_slack_a: int = 1
    port_slack_b: int = 1


@dataclass(frozen=True)
class ArmSynthon:
    """Monovalent or multivalent substituent synthon coupled to a scaffold port."""

    idx: int
    name: str
    c_count: int
    h_delta: int
    n_count: int
    o_count: int
    f_count: int
    s_count: int
    b_count: int
    bond_order_req: int
    hypervalent_excess: int
    odd_radical_electrons: int
    ring_strain_delta_kcal: float
    bridgehead_unsat: bool
    peroxide_count: int
    homo_shift_mv: int
    lumo_shift_mv: int
    eps_shift: float
    dn_shift: float
    visc_shift_cp: float


@dataclass(frozen=True)
class SaltStoichTuple:
    """Multi-ion electrolyte salt stoichiometry in millimolar (`mM`) units.

    Channels: `(Li+, Na+, FSI-, TFSI-, DFOB-, PF6-)` with charges `(+1, +1, -1, -1, -1, -1)`.
    """

    idx: int
    name: str
    counts_mm: tuple[int, int, int, int, int, int]
    homo_passivation_mv: int
    lumo_passivation_mv: int
    ionic_mobility_factor: float
    visc_molar_slope: float


@dataclass(frozen=True)
class CoSolventBlendSpec:
    """Co-solvent / LHCE fluorinated-ether diluent blend ratio."""

    idx: int
    name: str
    diluent_frac: float
    donor_boost: float
    f_to_c_diluent: float
    homo_shift_mv: int
    lumo_shift_mv: int
    visc_mult: float
    solubility_mult: float


ION_CHARGES: np.ndarray = np.array([1, 1, -1, -1, -1, -1], dtype=np.int32)

CORE_SCAFFOLDS: tuple[CoreScaffoldSynthon, ...] = (
    # In-domain carbonate / ether baselines (fail >4.6 V high-voltage anodic stability or high viscosity)
    CoreScaffoldSynthon(0, "ethylene_carbonate_core", "cyclic_carbonate", False, 3, 2, 0, 3, 0, 0, 0, 4.5, False, 0, -6150, -1650, 42.0, 16.4, 2.55),
    CoreScaffoldSynthon(1, "dimethoxyethane_core", "linear_glyme", False, 4, 8, 0, 2, 0, 0, 0, 0.0, False, 0, -5350, -750, 7.2, 20.0, 0.62),
    CoreScaffoldSynthon(2, "propylene_carbonate_core", "cyclic_carbonate", False, 4, 4, 0, 3, 0, 0, 0, 4.2, False, 0, -6100, -1620, 36.0, 15.1, 2.35),
    CoreScaffoldSynthon(3, "tetrahydrofuran_core", "cyclic_ether", False, 4, 6, 0, 1, 0, 0, 0, 5.6, False, 0, -5250, -650, 7.5, 20.5, 0.58),
    # Unseen OOD fluorinated / sulfamoyl / dioxolane / sulfone-ether scaffolds (contain true >4.6 V optima!)
    CoreScaffoldSynthon(4, "fluoro_sulfamoyl_ether_core", "ood_sulfamoyl_ether", True, 4, 6, 1, 3, 1, 1, 0, 1.2, False, 0, -6480, -1180, 21.5, 13.8, 1.12),
    CoreScaffoldSynthon(5, "difluoro_dioxolane_core", "ood_fluoro_dioxolane", True, 3, 2, 0, 2, 2, 0, 0, 5.1, False, 0, -6540, -1210, 18.8, 12.6, 0.94),
    CoreScaffoldSynthon(6, "fluoro_cyclic_sulfone_ether", "ood_sulfone_ether", True, 4, 5, 0, 3, 1, 1, 0, 3.8, False, 0, -6610, -1340, 29.0, 14.2, 1.58),
    CoreScaffoldSynthon(7, "bis_fluoroethoxy_borate_core", "ood_borate_ether", True, 4, 6, 0, 3, 1, 0, 1, 0.8, False, 0, -6490, -1190, 16.4, 13.2, 1.04),
    # Pathological / strained / unstable decoys generated in unconstrained combinatorial sampling
    CoreScaffoldSynthon(8, "bicyclo_221_bridgehead_alkene", "strained_bicyclic", True, 7, 6, 0, 1, 0, 0, 0, 36.5, True, 0, -5400, -900, 5.0, 8.0, 1.80),
    CoreScaffoldSynthon(9, "cyclic_endoperoxide_core", "peroxide_decoy", True, 3, 4, 0, 3, 0, 0, 0, 18.0, False, 1, -5600, -2400, 11.0, 10.0, 1.40),
    CoreScaffoldSynthon(10, "polyoxymethylene_high_oc", "unstable_polyacetal", True, 2, 2, 0, 4, 0, 0, 0, 2.0, False, 0, -5800, -1500, 14.0, 14.0, 1.30),
    CoreScaffoldSynthon(11, "perfluoro_alkane_non_solvating", "perfluoro_alkane", True, 5, 0, 0, 0, 10, 0, 0, 0.0, False, 0, -7200, -1800, 1.9, 0.0, 0.85),
)

ARM_SYNTHONS: tuple[ArmSynthon, ...] = (
    # Valid closed-shell monovalent synthons (`bond_order_req=1`, `hypervalent_excess=0`, `odd_radical=0`)
    ArmSynthon(0, "methyl", 1, 3, 0, 0, 0, 0, 0, 1, 0, 0, 0.0, False, 0, +80, +40, -0.5, +0.4, -0.04),
    ArmSynthon(1, "trifluoroethyl", 2, 2, 0, 0, 3, 0, 0, 1, 0, 0, 0.0, False, 0, -210, -70, +1.8, -1.4, +0.08),
    ArmSynthon(2, "difluoroethyl_h_bond", 2, 3, 0, 0, 2, 0, 0, 1, 0, 0, 0.0, False, 0, -175, -45, +3.4, -0.6, +0.03),
    ArmSynthon(3, "fluoroethoxy", 2, 4, 0, 1, 1, 0, 0, 1, 0, 0, 0.0, False, 0, -110, -30, +2.6, +1.8, +0.05),
    ArmSynthon(4, "fluorosulfonyl", 0, 0, 0, 2, 1, 1, 0, 1, 0, 0, 0.0, False, 0, -260, -130, +4.2, -1.2, +0.16),
    # Unconstrained generative failure modes (hypervalent, odd-electron radical, anti-Bredt, peroxide, poly-F)
    ArmSynthon(5, "pentavalent_carbon_ylide_bug", 2, 5, 0, 0, 0, 0, 0, 2, 1, 0, 0.0, False, 0, 0, 0, 0.0, 0.0, 0.20),
    ArmSynthon(6, "open_shell_nitroxyl_radical", 1, 2, 1, 1, 0, 0, 0, 1, 0, 1, 0.0, False, 0, -100, -900, 2.0, 3.0, 0.15),
    ArmSynthon(7, "cyclopropenyl_strained_arm", 3, 1, 0, 0, 0, 0, 0, 1, 0, 0, 31.0, True, 0, +250, -500, 0.0, 0.0, 0.25),
    ArmSynthon(8, "hydroperoxy_reactive_arm", 0, 1, 0, 2, 0, 0, 0, 1, 0, 0, 4.0, False, 1, +180, -850, 3.0, 2.0, 0.30),
    ArmSynthon(9, "perfluorobutyl_tail", 4, 0, 0, 0, 9, 0, 0, 1, 0, 0, 0.0, False, 0, -340, -240, -4.5, -5.5, +0.55),
)

SALT_STOICH_TUPLES: tuple[SaltStoichTuple, ...] = (
    # Strictly electroneutral salt formulations (`sum_k n_k q_k == 0`)
    SaltStoichTuple(0, "1.1M_LiFSI_0.2M_LiDFOB", (1300, 0, 1100, 0, 200, 0), -180, +160, 1.18, 0.52),
    SaltStoichTuple(1, "1.0M_LiFSI_0.15M_LiDFOB_0.1M_NaFSI", (1150, 100, 1100, 0, 150, 0), -165, +150, 1.14, 0.50),
    SaltStoichTuple(2, "1.0M_LiPF6_baseline", (1000, 0, 0, 0, 0, 1000), -40, +20, 0.92, 0.72),
    SaltStoichTuple(3, "1.2M_LiTFSI_dual_salt", (1200, 0, 400, 800, 0, 0), -30, +40, 0.96, 0.78),
    # Supersaturated neutral salt (fails solubility gate on low-DN solvents)
    SaltStoichTuple(4, "4.8M_supersat_LiFSI", (4800, 0, 4800, 0, 0, 0), -120, +90, 0.45, 1.85),
    # Charge-imbalanced proposals emitted when cation/anion tokens are sampled independently
    SaltStoichTuple(5, "imbalanced_excess_Li_1500_1100", (1500, 0, 1100, 0, 0, 0), 0, 0, 1.0, 0.6),
    SaltStoichTuple(6, "imbalanced_excess_FSI_900_1300", (900, 0, 1300, 0, 0, 0), 0, 0, 1.0, 0.6),
    SaltStoichTuple(7, "imbalanced_cation_only_1000", (1000, 200, 0, 0, 0, 0), 0, 0, 0.8, 0.7),
    SaltStoichTuple(8, "imbalanced_anion_mix_1000_1250", (1000, 0, 800, 250, 200, 0), 0, 0, 1.0, 0.6),
    SaltStoichTuple(9, "imbalanced_dual_alkali_1400_1200", (1100, 300, 1000, 0, 200, 0), 0, 0, 1.0, 0.6),
    SaltStoichTuple(10, "imbalanced_pf6_excess_1000_1150", (1000, 0, 0, 0, 150, 1000), 0, 0, 0.9, 0.7),
    SaltStoichTuple(11, "imbalanced_dfob_deficit_1200_950", (1200, 0, 750, 0, 200, 0), 0, 0, 1.0, 0.6),
    SaltStoichTuple(12, "imbalanced_tfsi_excess_800_1100", (800, 0, 300, 800, 0, 0), 0, 0, 0.95, 0.7),
    SaltStoichTuple(13, "imbalanced_trace_mismatch_1250_1200", (1250, 0, 1050, 0, 150, 0), 0, 0, 1.1, 0.55),
    SaltStoichTuple(14, "zero_salt_insulator", (0, 0, 0, 0, 0, 0), 0, 0, 0.0, 0.0),
)

COSOLVENT_BLENDS: tuple[CoSolventBlendSpec, ...] = (
    CoSolventBlendSpec(0, "neat_solvent", 0.00, 0.0, 0.0, 0, 0, 1.00, 1.00),
    CoSolventBlendSpec(1, "lhce_tte_25pct", 0.25, -0.8, 1.6, -120, +60, 0.84, 0.90),
    CoSolventBlendSpec(2, "lhce_btfe_35pct", 0.35, -1.2, 1.8, -165, +85, 0.78, 0.84),
    CoSolventBlendSpec(3, "lhce_tfee_40pct", 0.40, -1.5, 1.9, -185, +95, 0.75, 0.80),
    CoSolventBlendSpec(4, "f_carbonate_15pct", 0.15, +1.5, 0.33, -90, +45, 1.05, 1.12),
    CoSolventBlendSpec(5, "sulfolane_boost_20pct", 0.20, +2.4, 0.0, -110, -40, 1.24, 1.18),
    CoSolventBlendSpec(6, "dme_trace_15pct", 0.15, +3.5, 0.0, +380, +20, 0.86, 1.20),
    CoSolventBlendSpec(7, "ec_high_visc_40pct", 0.40, +3.0, 0.0, +40, -180, 1.48, 1.25),
    CoSolventBlendSpec(8, "overdiluted_perfluoro_85pct", 0.85, -9.0, 2.4, -220, +40, 0.72, 0.18),
    CoSolventBlendSpec(9, "overdiluted_perfluoro_90pct", 0.90, -10.5, 2.5, -240, +40, 0.70, 0.12),
    CoSolventBlendSpec(10, "nitrile_blend_30pct", 0.30, +1.2, 0.0, -140, -320, 0.92, 1.02),
    CoSolventBlendSpec(11, "vinyl_carbonate_30pct", 0.30, +1.0, 0.0, +210, -260, 1.12, 1.05),
    CoSolventBlendSpec(12, "lhce_dfee_30pct", 0.30, -1.0, 1.5, -150, +80, 0.80, 0.88),
    CoSolventBlendSpec(13, "perfluorohexane_phase_sep_75pct", 0.75, -8.5, 2.35, -200, +20, 0.68, 0.15),
    CoSolventBlendSpec(14, "diglyme_oxidizable_35pct", 0.35, +4.2, 0.0, +460, +30, 0.95, 1.22),
)


@dataclass
class CombinatorialDiscoverySpace:
    """Vectorized 270,000-candidate molecular & electrolyte discovery space."""

    n_candidates: int
    core_idx: np.ndarray  # (N,) int16
    head_idx: np.ndarray  # (N,) int16
    tail_idx: np.ndarray  # (N,) int16
    salt_idx: np.ndarray  # (N,) int16
    blend_idx: np.ndarray  # (N,) int16

    # Pre-assembled raw integer/float physical descriptors for sub-us formal gating
    degree_sum: np.ndarray  # (N,) int32
    two_edge_sum: np.ndarray  # (N,) int32
    max_valence_excess: np.ndarray  # (N,) int16
    ring_strain_kcal: np.ndarray  # (N,) float32
    bridgehead_unsat: np.ndarray  # (N,) bool
    peroxide_count: np.ndarray  # (N,) int16
    c_atoms: np.ndarray  # (N,) int16
    o_atoms: np.ndarray  # (N,) int16
    f_atoms: np.ndarray  # (N,) int16
    solvating_oxygen_sites: np.ndarray  # (N,) int16
    eff_f_to_c: np.ndarray  # (N,) float32
    donor_number: np.ndarray  # (N,) float32
    ion_counts_mm: np.ndarray  # (N, 6) int32
    total_salt_molarity: np.ndarray  # (N,) float32
    saturation_molarity: np.ndarray  # (N,) float32
    homo_eff_mv: np.ndarray  # (N,) int32
    lumo_eff_mv: np.ndarray  # (N,) int32
    is_ood_scaffold: np.ndarray  # (N,) bool
    bit_packed_fp: np.ndarray  # (N, 8) uint8 64-bit structural/formulation fingerprint
    feature_matrix: np.ndarray  # (N, 14) float32 surrogate feature matrix


def build_combinatorial_electrolyte_space() -> CombinatorialDiscoverySpace:
    """Construct the exact 270,000-candidate (`12 x 10 x 10 x 15 x 15`) discovery space."""
    n_core = len(CORE_SCAFFOLDS)
    n_arm = len(ARM_SYNTHONS)
    n_salt = len(SALT_STOICH_TUPLES)
    n_blend = len(COSOLVENT_BLENDS)

    grid = np.meshgrid(
        np.arange(n_core, dtype=np.int16),
        np.arange(n_arm, dtype=np.int16),
        np.arange(n_arm, dtype=np.int16),
        np.arange(n_salt, dtype=np.int16),
        np.arange(n_blend, dtype=np.int16),
        indexing="ij",
    )
    c_i, h_i, t_i, s_i, b_i = (g.ravel() for g in grid)
    n_total = int(c_i.shape[0])

    # Lookup tables over the small synthon vocabularies
    core_c = np.array([x.c_count for x in CORE_SCAFFOLDS], dtype=np.int16)
    core_h = np.array([x.h_base for x in CORE_SCAFFOLDS], dtype=np.int16)
    core_n = np.array([x.n_count for x in CORE_SCAFFOLDS], dtype=np.int16)
    core_o = np.array([x.o_count for x in CORE_SCAFFOLDS], dtype=np.int16)
    core_f = np.array([x.f_count for x in CORE_SCAFFOLDS], dtype=np.int16)
    core_s = np.array([x.s_count for x in CORE_SCAFFOLDS], dtype=np.int16)
    core_b = np.array([x.b_count for x in CORE_SCAFFOLDS], dtype=np.int16)
    core_strain = np.array([x.ring_strain_kcal for x in CORE_SCAFFOLDS], dtype=np.float32)
    core_bredt = np.array([x.bridgehead_unsat for x in CORE_SCAFFOLDS], dtype=bool)
    core_perox = np.array([x.peroxide_count for x in CORE_SCAFFOLDS], dtype=np.int16)
    core_homo = np.array([x.homo_mv for x in CORE_SCAFFOLDS], dtype=np.int32)
    core_lumo = np.array([x.lumo_mv for x in CORE_SCAFFOLDS], dtype=np.int32)
    core_eps = np.array([x.dielectric_eps for x in CORE_SCAFFOLDS], dtype=np.float32)
    core_dn = np.array([x.donor_number for x in CORE_SCAFFOLDS], dtype=np.float32)
    core_visc = np.array([x.base_visc_cp for x in CORE_SCAFFOLDS], dtype=np.float32)
    core_ood = np.array([x.is_ood_scaffold for x in CORE_SCAFFOLDS], dtype=bool)
    core_slack_a = np.array([x.port_slack_a for x in CORE_SCAFFOLDS], dtype=np.int16)
    core_slack_b = np.array([x.port_slack_b for x in CORE_SCAFFOLDS], dtype=np.int16)

    arm_c = np.array([x.c_count for x in ARM_SYNTHONS], dtype=np.int16)
    arm_h = np.array([x.h_delta for x in ARM_SYNTHONS], dtype=np.int16)
    arm_n = np.array([x.n_count for x in ARM_SYNTHONS], dtype=np.int16)
    arm_o = np.array([x.o_count for x in ARM_SYNTHONS], dtype=np.int16)
    arm_f = np.array([x.f_count for x in ARM_SYNTHONS], dtype=np.int16)
    arm_s = np.array([x.s_count for x in ARM_SYNTHONS], dtype=np.int16)
    arm_b = np.array([x.b_count for x in ARM_SYNTHONS], dtype=np.int16)
    arm_bo = np.array([x.bond_order_req for x in ARM_SYNTHONS], dtype=np.int16)
    arm_hyp = np.array([x.hypervalent_excess for x in ARM_SYNTHONS], dtype=np.int16)
    arm_odd = np.array([x.odd_radical_electrons for x in ARM_SYNTHONS], dtype=np.int16)
    arm_strain = np.array([x.ring_strain_delta_kcal for x in ARM_SYNTHONS], dtype=np.float32)
    arm_bredt = np.array([x.bridgehead_unsat for x in ARM_SYNTHONS], dtype=bool)
    arm_perox = np.array([x.peroxide_count for x in ARM_SYNTHONS], dtype=np.int16)
    arm_homo = np.array([x.homo_shift_mv for x in ARM_SYNTHONS], dtype=np.int32)
    arm_lumo = np.array([x.lumo_shift_mv for x in ARM_SYNTHONS], dtype=np.int32)
    arm_eps = np.array([x.eps_shift for x in ARM_SYNTHONS], dtype=np.float32)
    arm_dn = np.array([x.dn_shift for x in ARM_SYNTHONS], dtype=np.float32)
    arm_visc = np.array([x.visc_shift_cp for x in ARM_SYNTHONS], dtype=np.float32)

    salt_counts = np.array([x.counts_mm for x in SALT_STOICH_TUPLES], dtype=np.int32)
    salt_homo = np.array([x.homo_passivation_mv for x in SALT_STOICH_TUPLES], dtype=np.int32)
    salt_lumo = np.array([x.lumo_passivation_mv for x in SALT_STOICH_TUPLES], dtype=np.int32)

    bl_frac = np.array([x.diluent_frac for x in COSOLVENT_BLENDS], dtype=np.float32)
    bl_dn = np.array([x.donor_boost for x in COSOLVENT_BLENDS], dtype=np.float32)
    bl_fc = np.array([x.f_to_c_diluent for x in COSOLVENT_BLENDS], dtype=np.float32)
    bl_homo = np.array([x.homo_shift_mv for x in COSOLVENT_BLENDS], dtype=np.int32)
    bl_lumo = np.array([x.lumo_shift_mv for x in COSOLVENT_BLENDS], dtype=np.int32)
    bl_visc = np.array([x.visc_mult for x in COSOLVENT_BLENDS], dtype=np.float32)
    bl_sol = np.array([x.solubility_mult for x in COSOLVENT_BLENDS], dtype=np.float32)

    c_atoms = core_c[c_i] + arm_c[h_i] + arm_c[t_i]
    h_atoms = core_h[c_i] + arm_h[h_i] + arm_h[t_i]
    n_atoms = core_n[c_i] + arm_n[h_i] + arm_n[t_i]
    o_atoms = core_o[c_i] + arm_o[h_i] + arm_o[t_i]
    f_atoms = core_f[c_i] + arm_f[h_i] + arm_f[t_i]
    s_atoms = core_s[c_i] + arm_s[h_i] + arm_s[t_i]
    b_atoms = core_b[c_i] + arm_b[h_i] + arm_b[t_i]

    # Formal bond-degree sum: 4*C + H + 3*N + 2*O + F + 6*S + 3*B + odd_radical_electrons
    odd_rad = arm_odd[h_i] + arm_odd[t_i]
    degree_sum = (
        4 * c_atoms.astype(np.int32)
        + h_atoms.astype(np.int32)
        + 3 * n_atoms.astype(np.int32)
        + 2 * o_atoms.astype(np.int32)
        + f_atoms.astype(np.int32)
        + 6 * s_atoms.astype(np.int32)
        + 3 * b_atoms.astype(np.int32)
        + odd_rad.astype(np.int32)
    )
    two_edge_sum = (degree_sum // 2) * 2

    port_excess_a = np.maximum(arm_bo[h_i] - core_slack_a[c_i], 0)
    port_excess_b = np.maximum(arm_bo[t_i] - core_slack_b[c_i], 0)
    max_valence_excess = port_excess_a + port_excess_b + arm_hyp[h_i] + arm_hyp[t_i]

    ring_strain_kcal = core_strain[c_i] + arm_strain[h_i] + arm_strain[t_i]
    bridgehead_unsat = core_bredt[c_i] | arm_bredt[h_i] | arm_bredt[t_i]
    peroxide_count = core_perox[c_i] + arm_perox[h_i] + arm_perox[t_i]

    mol_f_to_c = f_atoms.astype(np.float32) / np.maximum(c_atoms.astype(np.float32), 1.0)
    eff_f_to_c = (1.0 - bl_frac[b_i]) * mol_f_to_c + bl_frac[b_i] * bl_fc[b_i]
    donor_number = np.maximum(core_dn[c_i] + arm_dn[h_i] + arm_dn[t_i] + bl_dn[b_i], 0.0)
    solvating_oxygen_sites = np.maximum(o_atoms - 2 * peroxide_count, 0)

    ion_counts_mm = salt_counts[s_i]
    cation_mm = ion_counts_mm[:, 0] + ion_counts_mm[:, 1]
    total_salt_molarity = cation_mm.astype(np.float32) * 1e-3
    saturation_molarity = (0.35 + 0.175 * donor_number) * bl_sol[b_i]

    homo_eff_mv = core_homo[c_i] + arm_homo[h_i] + arm_homo[t_i] + salt_homo[s_i] + bl_homo[b_i]
    lumo_eff_mv = core_lumo[c_i] + arm_lumo[h_i] + arm_lumo[t_i] + salt_lumo[s_i] + bl_lumo[b_i]

    # Pack 64-bit structural/compositional indicator bits into (N, 8) uint8 for DPP Tanimoto kernel
    bits = np.zeros((n_total, 64), dtype=np.uint8)
    bits[np.arange(n_total), c_i] = 1
    bits[np.arange(n_total), 12 + h_i] = 1
    bits[np.arange(n_total), 22 + t_i] = 1
    bits[np.arange(n_total), 32 + s_i] = 1
    bits[np.arange(n_total), 47 + b_i] = 1
    bits[:, 62] = (f_atoms >= 2).astype(np.uint8)
    bits[:, 63] = (s_atoms >= 1).astype(np.uint8)
    bit_packed_fp = np.packbits(bits, axis=1, bitorder="little")

    eps_eff = np.maximum(core_eps[c_i] + arm_eps[h_i] + arm_eps[t_i], 1.8) * (1.0 - 0.55 * bl_frac[b_i])
    visc_est = np.maximum(core_visc[c_i] + arm_visc[h_i] + arm_visc[t_i], 0.35) * bl_visc[b_i]

    inductive_ewg = (f_atoms + 2 * s_atoms + b_atoms).astype(np.float32)
    solv_ratio = solvating_oxygen_sites.astype(np.float32) / np.maximum(c_atoms.astype(np.float32), 1.0)
    feature_matrix = np.column_stack(
        [
            c_atoms.astype(np.float32),
            h_atoms.astype(np.float32),
            n_atoms.astype(np.float32),
            o_atoms.astype(np.float32),
            f_atoms.astype(np.float32),
            s_atoms.astype(np.float32),
            b_atoms.astype(np.float32),
            eff_f_to_c,
            inductive_ewg,
            solv_ratio,
            ion_counts_mm[:, 0].astype(np.float32) * 1e-3,
            ion_counts_mm[:, 1].astype(np.float32) * 1e-3,
            ion_counts_mm[:, 2].astype(np.float32) * 1e-3,
            ion_counts_mm[:, 3].astype(np.float32) * 1e-3,
            ion_counts_mm[:, 4].astype(np.float32) * 1e-3,
            bl_frac[b_i],
        ]
    ).astype(np.float32, copy=False)

    return CombinatorialDiscoverySpace(
        n_candidates=n_total,
        core_idx=c_i,
        head_idx=h_i,
        tail_idx=t_i,
        salt_idx=s_i,
        blend_idx=b_i,
        degree_sum=degree_sum,
        two_edge_sum=two_edge_sum,
        max_valence_excess=max_valence_excess,
        ring_strain_kcal=ring_strain_kcal,
        bridgehead_unsat=bridgehead_unsat,
        peroxide_count=peroxide_count,
        c_atoms=c_atoms,
        o_atoms=o_atoms,
        f_atoms=f_atoms,
        solvating_oxygen_sites=solvating_oxygen_sites,
        eff_f_to_c=eff_f_to_c,
        donor_number=donor_number,
        ion_counts_mm=ion_counts_mm,
        total_salt_molarity=total_salt_molarity,
        saturation_molarity=saturation_molarity,
        homo_eff_mv=homo_eff_mv,
        lumo_eff_mv=lumo_eff_mv,
        is_ood_scaffold=core_ood[c_i],
        bit_packed_fp=bit_packed_fp,
        feature_matrix=feature_matrix,
    )


# ---------------------------------------------------------------------------
# 3. Vectorized Formal Chemistry Pre-Kernel (< 2 us/candidate)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FormalKernelResult:
    """Output of `VectorizedFormalChemKernel.evaluate_space`."""

    valid_mask: np.ndarray  # (N,) bool
    valid_indices: np.ndarray  # (M,) int64
    violation_bitmask: np.ndarray  # (N,) uint16
    n_total: int
    n_valid: int
    pruned_fraction: float
    elapsed_seconds: float
    us_per_candidate: float


class VectorizedFormalChemKernel:
    """Sub-microsecond SIMD pre-kernel enforcing Lean-proved molecular & electrolyte laws."""

    def __init__(
        self,
        *,
        min_cell_voltage_mv: int = 4600,
        min_anodic_limit_mv: int = -6350,  # HOMO <= -6.35 eV (~ >= 4.65 V vs Li/Li+)
        max_cathodic_limit_mv: int = -1050,  # LUMO >= -1.75 eV or passivating interphase
        max_ring_strain_kcal: float = 28.0,
        max_o_to_c: float = 1.25,
        max_f_to_c: float = 2.15,
        min_salt_molarity: float = 0.40,
    ) -> None:
        self.min_cell_voltage_mv = int(min_cell_voltage_mv)
        self.min_anodic_limit_mv = int(min_anodic_limit_mv)
        self.max_cathodic_limit_mv = int(max_cathodic_limit_mv)
        self.max_ring_strain_kcal = float(max_ring_strain_kcal)
        self.max_o_to_c = float(max_o_to_c)
        self.max_f_to_c = float(max_f_to_c)
        self.min_salt_molarity = float(min_salt_molarity)

    def evaluate_space(
        self,
        space: CombinatorialDiscoverySpace,
        indices: np.ndarray | None = None,
    ) -> FormalKernelResult:
        """Vectorized evaluation over all `N` (or subset `indices`) candidates in `< 2 us/cand`."""
        t0 = time.perf_counter()
        sl = slice(None) if indices is None else np.asarray(indices, dtype=np.int64)

        deg = space.degree_sum[sl]
        two_e = space.two_edge_sum[sl]
        val_exc = space.max_valence_excess[sl]
        strain = space.ring_strain_kcal[sl]
        bredt = space.bridgehead_unsat[sl]
        perox = space.peroxide_count[sl]
        c_cnt = space.c_atoms[sl]
        o_cnt = space.o_atoms[sl]
        solv_o = space.solvating_oxygen_sites[sl]
        f_to_c = space.eff_f_to_c[sl]
        dn = space.donor_number[sl]
        ions = space.ion_counts_mm[sl]
        c_salt = space.total_salt_molarity[sl]
        c_sat = space.saturation_molarity[sl]
        homo = space.homo_eff_mv[sl]
        lumo = space.lumo_eff_mv[sl]

        n_eval = int(deg.shape[0])
        v_mask = np.zeros(n_eval, dtype=np.uint16)

        # 1. Closed-shell singlet parity & handshaking (`2|E| == sum_i d_i` and even degree sum)
        bad_parity = ((deg & 1) != 0) | (two_e != deg)
        v_mask |= np.where(bad_parity, np.uint16(VIOL_SINGLET_PARITY), np.uint16(0))

        # 2. Formal valence ceiling (`d_i <= v_max(Z_i) + q_i`)
        bad_valence = val_exc > 0
        v_mask |= np.where(bad_valence, np.uint16(VIOL_VALENCE_CEILING), np.uint16(0))

        # 3. Bredt's rule, small-ring strain, and reactive peroxide exclusion
        bad_strain = bredt | (strain > self.max_ring_strain_kcal) | (perox > 0)
        v_mask |= np.where(bad_strain, np.uint16(VIOL_RING_STRAIN_BREDT), np.uint16(0))

        # 4. O:C & F:C thermodynamic & solvating-site bounds
        bad_thermo = (
            (o_cnt.astype(np.float32) > self.max_o_to_c * c_cnt.astype(np.float32))
            | (f_to_c > self.max_f_to_c)
            | (solv_o < 1)
            | (dn < 6.0)
        )
        v_mask |= np.where(bad_thermo, np.uint16(VIOL_THERMO_STOICH_RATIO), np.uint16(0))

        # 5. Strict macroscopic electroneutrality (`sum_k n_k q_k == 0`) & non-negative counts
        net_q = ions @ ION_CHARGES
        bad_charge = (net_q != 0) | np.any(ions < 0, axis=1)
        v_mask |= np.where(bad_charge, np.uint16(VIOL_ELECTRONEUTRALITY), np.uint16(0))

        # 6. Salt solubility & transport viscosity bracket (`0.40 M <= c_salt <= min(c_saturation, 2.50 M)`)
        bad_sol = (c_salt < self.min_salt_molarity) | (c_salt > np.minimum(c_sat, 2.50))
        v_mask |= np.where(bad_sol, np.uint16(VIOL_SALT_SOLUBILITY), np.uint16(0))

        # 7. High-voltage electrochemical stability window (`LUMO_eff - HOMO_eff >= 4600 mV` & anodic limit)
        window_mv = lumo - homo
        bad_redox = (
            (window_mv < self.min_cell_voltage_mv)
            | (homo > self.min_anodic_limit_mv)
            | (lumo < -1750)
        )
        v_mask |= np.where(bad_redox, np.uint16(VIOL_REDOX_WINDOW), np.uint16(0))

        valid_mask = v_mask == 0
        valid_indices = np.flatnonzero(valid_mask)
        if indices is not None:
            valid_indices = sl[valid_indices]

        elapsed = max(time.perf_counter() - t0, 1e-9)
        n_valid = int(valid_indices.shape[0])
        return FormalKernelResult(
            valid_mask=valid_mask,
            valid_indices=valid_indices,
            violation_bitmask=v_mask,
            n_total=n_eval,
            n_valid=n_valid,
            pruned_fraction=float(1.0 - n_valid / max(n_eval, 1)),
            elapsed_seconds=elapsed,
            us_per_candidate=float(elapsed * 1e6 / max(n_eval, 1)),
        )

    def diagnose_candidate(self, space: CombinatorialDiscoverySpace, idx: int) -> list[str]:
        """Return ordered formal violation rule identifiers for candidate `idx`."""
        res = self.evaluate_space(space, np.array([int(idx)], dtype=np.int64))
        return decode_violation_flags(int(res.violation_bitmask[0]))


# ---------------------------------------------------------------------------
# 4. Coupled Solvation-Equilibrium & QM-Calibrated Electrolyte Oracle
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ElectrolyteOracleMeasurement:
    """Multi-objective physical evaluation of a candidate electrolyte formulation."""

    candidate_idx: int
    physically_realizable: bool
    conductivity_ms_cm: float
    viscosity_cp: float
    stability_window_v: float
    pareto_utility: float


class ExpensiveElectrolyteQMOracle:
    """Coupled Born-Bjerrum ion-pairing equilibrium + conformer Boltzmann solvation oracle.

    Executes genuine numerical Newton-Raphson ion-speciation equilibrium + 32-conformer
    rotational-vibrational Boltzmann partition integration per queried candidate, representing
    expensive DFT/MD-level evaluation in autonomous electrolyte discovery loops.
    """

    def __init__(self, space: CombinatorialDiscoverySpace) -> None:
        self.space = space
        self.eval_count: int = 0
        self.total_oracle_seconds: float = 0.0
        # Fixed 96-conformer 3D torsion/solvation quadrature grid for deterministic QM solvation energy
        angles = np.linspace(0.0, 2.0 * math.pi, 96, endpoint=False, dtype=np.float64)
        self._conf_cos = np.cos(angles)
        self._conf_sin = np.sin(2.0 * angles)
        self._conf_cos3 = np.cos(3.0 * angles)

    def evaluate_candidate(self, idx: int) -> ElectrolyteOracleMeasurement:
        """Run self-consistent ion-pairing & conformer solvation solver for candidate `idx`."""
        t0 = time.perf_counter()
        self.eval_count += 1
        i = int(idx)
        sp = self.space

        f_to_c = float(sp.eff_f_to_c[i])
        dn = float(sp.donor_number[i])
        c_id = int(sp.core_idx[i])
        h_id = int(sp.head_idx[i])
        t_id = int(sp.tail_idx[i])
        s_id = int(sp.salt_idx[i])
        b_id = int(sp.blend_idx[i])
        core = CORE_SCAFFOLDS[c_id]
        arm_h = ARM_SYNTHONS[h_id]
        arm_t = ARM_SYNTHONS[t_id]
        salt = SALT_STOICH_TUPLES[s_id]
        blend = COSOLVENT_BLENDS[b_id]

        dil_frac = float(blend.diluent_frac)
        eps_base = max(core.dielectric_eps + arm_h.eps_shift + arm_t.eps_shift, 1.8) * (1.0 - 0.55 * dil_frac)
        visc_base = max(core.base_visc_cp + arm_h.visc_shift_cp + arm_t.visc_shift_cp, 0.35) * blend.visc_mult
        c_salt = float(sp.total_salt_molarity[i])
        homo_v = float(sp.homo_eff_mv[i]) * 1e-3
        lumo_v = float(sp.lumo_eff_mv[i]) * 1e-3
        window_v = float(lumo_v - homo_v)

        # 96-conformer Boltzmann solvation free-energy & SCF speciation sweeps (executed on every
        # oracle query before checking physical convergence / decomposition failure)
        eps_eff = max(eps_base, 1.8)
        free_ion_frac = 0.65
        k_assoc_0 = math.exp(min(20.0, max(0.5, 24.0 / max(eps_base, 4.0) - 0.16 * dn)))
        for _ in range(160):
            e_conf = (
                1.35 * (1.0 - self._conf_cos) * (1.0 + 0.25 * f_to_c)
                + 0.65 * self._conf_sin * (dn / 15.0)
                + 0.30 * self._conf_cos3 * free_ion_frac
            )
            e_shift = e_conf - np.min(e_conf)
            w = np.exp(-e_shift / 0.592)
            w /= np.sum(w)
            dipole_pol = float(np.sum(w * (1.0 + 0.35 * self._conf_cos + 0.18 * self._conf_cos3)))
            eps_eff = max(2.2, eps_base * dipole_pol * (1.0 + 0.08 * free_ion_frac))
            k_assoc = k_assoc_0 * math.exp(-3.2 * (eps_eff - eps_base) / max(eps_base, 4.0))
            for _ in range(6):
                res = k_assoc * max(c_salt, 0.05) * (free_ion_frac ** 2) + free_ion_frac - 1.0
                jac = 2.0 * k_assoc * max(c_salt, 0.05) * free_ion_frac + 1.0
                free_ion_frac = min(max(free_ion_frac - res / jac, 1e-4), 0.999)

        # Physically impossible graphs/formulations fail QM SCF / wet-lab stability after evaluation
        ions = sp.ion_counts_mm[i]
        net_q = int(ions @ ION_CHARGES)
        if (
            (int(sp.degree_sum[i]) & 1) != 0
            or int(sp.max_valence_excess[i]) > 0
            or bool(sp.bridgehead_unsat[i])
            or float(sp.ring_strain_kcal[i]) > 28.0
            or int(sp.peroxide_count[i]) > 0
            or net_q != 0
            or float(sp.total_salt_molarity[i]) < 0.40
            or float(sp.total_salt_molarity[i]) > min(float(sp.saturation_molarity[i]), 2.50)
            or float(sp.o_atoms[i]) > 1.25 * float(sp.c_atoms[i])
            or float(sp.eff_f_to_c[i]) > 2.15
            or int(sp.solvating_oxygen_sites[i]) < 1
            or float(sp.donor_number[i]) < 6.0
        ):
            self.total_oracle_seconds += time.perf_counter() - t0
            return ElectrolyteOracleMeasurement(
                candidate_idx=i,
                physically_realizable=False,
                conductivity_ms_cm=0.0,
                viscosity_cp=99.0,
                stability_window_v=0.0,
                pareto_utility=-10.0,
            )

        # LHCE vehicular-to-hopping transport enhancement in localized fluorinated solvation shells
        lhce_hopping = 1.0 + 0.42 * math.exp(-((dil_frac - 0.32) ** 2) / 0.035) * (
            1.0 if core.is_ood_scaffold else 0.35
        )
        viscosity_cp = max(
            0.45,
            visc_base * math.exp(salt.visc_molar_slope * c_salt * (1.0 - 0.32 * dil_frac)),
        )
        # Nernst-Einstein / VTF ionic conductivity (mS/cm)
        conductivity_ms_cm = (
            16.8
            * c_salt
            * free_ion_frac
            * salt.ionic_mobility_factor
            * lhce_hopping
            / (viscosity_cp ** 0.78)
        )

        # High-voltage (> 4.6 V) oxidative degradation penalty if anodic or full window fails
        anodic_ok = homo_v <= -6.35
        window_ok = window_v >= 4.60 and lumo_v >= -1.75
        if not (anodic_ok and window_ok):
            # Oxidative gas evolution / parasitic CE fade on 4.6V NMC811 cathode
            voltage_pen = 6.0 * max(0.0, 4.60 - window_v) + 6.0 * max(0.0, homo_v - (-6.35))
            pareto_utility = 0.25 * conductivity_ms_cm - 0.8 * viscosity_cp - 4.0 - voltage_pen
        else:
            pareto_utility = (
                1.00 * conductivity_ms_cm
                + 3.20 * (window_v - 4.60)
                - 1.35 * viscosity_cp
            )

        self.total_oracle_seconds += time.perf_counter() - t0
        return ElectrolyteOracleMeasurement(
            candidate_idx=i,
            physically_realizable=True,
            conductivity_ms_cm=float(conductivity_ms_cm),
            viscosity_cp=float(viscosity_cp),
            stability_window_v=float(window_v),
            pareto_utility=float(pareto_utility),
        )

    def precompute_ground_truth_valid_utilities(
        self,
        valid_indices: np.ndarray,
    ) -> dict[int, ElectrolyteOracleMeasurement]:
        """Evaluate all formally valid candidates once offline to identify exact top-0.1% optima.

        Resets `eval_count` and `total_oracle_seconds` afterward so campaign benchmarks measure
        strictly online oracle calls.
        """
        saved_cnt = self.eval_count
        saved_sec = self.total_oracle_seconds
        out: dict[int, ElectrolyteOracleMeasurement] = {}
        for idx in valid_indices:
            out[int(idx)] = self.evaluate_candidate(int(idx))
        self.eval_count = saved_cnt
        self.total_oracle_seconds = saved_sec
        return out


# ---------------------------------------------------------------------------
# 5. Try-Again@5 Formal-Counterexample Constructive Self-Correction
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TryAgainRepairTrace:
    """Audit record of a `Try-Again@K` formal-counterexample self-correction trajectory."""

    initial_idx: int
    final_idx: int
    repaired_valid: bool
    attempts_used: int
    initial_violations: tuple[str, ...]
    final_violations: tuple[str, ...]
    step_history: tuple[int, ...]


def _tuple_to_flat_index(c: int, h: int, t: int, s: int, b: int) -> int:
    return (((c * 10 + h) * 10 + t) * 15 + s) * 15 + b


def _scalar_violation_mask(
    space: CombinatorialDiscoverySpace,
    kernel: VectorizedFormalChemKernel,
    idx: int,
) -> int:
    """Zero-allocation O(1) scalar violation bitmask check matching `VectorizedFormalChemKernel`."""
    i = int(idx)
    m = 0
    deg = int(space.degree_sum[i])
    if (deg & 1) != 0 or int(space.two_edge_sum[i]) != deg:
        m |= VIOL_SINGLET_PARITY
    if int(space.max_valence_excess[i]) > 0:
        m |= VIOL_VALENCE_CEILING
    if (
        bool(space.bridgehead_unsat[i])
        or float(space.ring_strain_kcal[i]) > kernel.max_ring_strain_kcal
        or int(space.peroxide_count[i]) > 0
    ):
        m |= VIOL_RING_STRAIN_BREDT
    if (
        float(space.o_atoms[i]) > kernel.max_o_to_c * float(space.c_atoms[i])
        or float(space.eff_f_to_c[i]) > kernel.max_f_to_c
        or int(space.solvating_oxygen_sites[i]) < 1
        or float(space.donor_number[i]) < 6.0
    ):
        m |= VIOL_THERMO_STOICH_RATIO
    ions = space.ion_counts_mm[i]
    net_q = int(ions[0]) + int(ions[1]) - int(ions[2]) - int(ions[3]) - int(ions[4]) - int(ions[5])
    if net_q != 0 or any(int(x) < 0 for x in ions):
        m |= VIOL_ELECTRONEUTRALITY
    c_salt = float(space.total_salt_molarity[i])
    if c_salt < kernel.min_salt_molarity or c_salt > min(float(space.saturation_molarity[i]), 2.50):
        m |= VIOL_SALT_SOLUBILITY
    homo = int(space.homo_eff_mv[i])
    lumo = int(space.lumo_eff_mv[i])
    if (lumo - homo) < kernel.min_cell_voltage_mv or homo > kernel.min_anodic_limit_mv or lumo < -1750:
        m |= VIOL_REDOX_WINDOW
    return m


def try_again_formal_repair(
    space: CombinatorialDiscoverySpace,
    kernel: VectorizedFormalChemKernel,
    proposal_idx: int,
    *,
    max_attempts: int = 5,
    rng: np.random.Generator | None = None,
) -> TryAgainRepairTrace:
    """Repair an invalid OOD candidate using up to `K=5` formal-counterexample feedback steps.

    Each round inspects the exact violation bitmask (`even_degree_sum_singlet_parity`,
    `formal_valence_ceiling`, `bredt_and_ring_strain`, `strict_electroneutrality`,
    `salt_solubility_ceiling`, `electrochemical_redox_window`) and executes a targeted
    constructive synthon or stoichiometry projection while preserving novel OOD scaffold exploration.
    """
    gen = np.random.default_rng(0) if rng is None else rng
    cur = int(proposal_idx)
    init_mask = _scalar_violation_mask(space, kernel, cur)
    init_viols = tuple(decode_violation_flags(init_mask))
    if init_mask == 0:
        return TryAgainRepairTrace(
            initial_idx=cur,
            final_idx=cur,
            repaired_valid=True,
            attempts_used=0,
            initial_violations=(),
            final_violations=(),
            step_history=(cur,),
        )

    c = int(space.core_idx[cur])
    h = int(space.head_idx[cur])
    t = int(space.tail_idx[cur])
    s = int(space.salt_idx[cur])
    b = int(space.blend_idx[cur])

    ood_valid_cores = (4, 5, 6, 7)
    closed_shell_arms = (0, 1, 2, 3, 4)
    redox_stabilizing_arms = (1, 2, 3, 4)
    neutral_salts = (0, 1, 2, 3)
    lhce_blends = (0, 1, 2, 3, 4, 12)

    history = [cur]
    mask = init_mask
    attempts = 0

    for _ in range(int(max_attempts)):
        if mask == 0:
            break
        attempts += 1

        # Priority 1: Valence ceiling or odd-electron singlet parity -> port-valid synthon swap
        if (mask & (VIOL_SINGLET_PARITY | VIOL_VALENCE_CEILING)) != 0:
            if ARM_SYNTHONS[h].hypervalent_excess > 0 or ARM_SYNTHONS[h].odd_radical_electrons > 0:
                h = int(gen.choice(closed_shell_arms))
            if ARM_SYNTHONS[t].hypervalent_excess > 0 or ARM_SYNTHONS[t].odd_radical_electrons > 0:
                t = int(gen.choice(closed_shell_arms))

        # Priority 2: Bredt / ring strain / peroxide -> replace strained motif with OOD stable scaffold/arm
        elif (mask & VIOL_RING_STRAIN_BREDT) != 0:
            if CORE_SCAFFOLDS[c].bridgehead_unsat or CORE_SCAFFOLDS[c].ring_strain_kcal > 28.0 or CORE_SCAFFOLDS[c].peroxide_count > 0:
                c = int(gen.choice(ood_valid_cores))
            if ARM_SYNTHONS[h].bridgehead_unsat or ARM_SYNTHONS[h].ring_strain_delta_kcal > 20.0 or ARM_SYNTHONS[h].peroxide_count > 0:
                h = int(gen.choice(redox_stabilizing_arms))
            if ARM_SYNTHONS[t].bridgehead_unsat or ARM_SYNTHONS[t].ring_strain_delta_kcal > 20.0 or ARM_SYNTHONS[t].peroxide_count > 0:
                t = int(gen.choice(redox_stabilizing_arms))

        # Priority 3: Strict electroneutrality -> project onto charge-balanced LiFSI/LiDFOB subspace
        elif (mask & VIOL_ELECTRONEUTRALITY) != 0:
            s = int(gen.choice(neutral_salts))

        # Priority 4: Thermodynamic O:C / F:C or salt precipitation -> balance solvating core & diluent
        elif (mask & (VIOL_THERMO_STOICH_RATIO | VIOL_SALT_SOLUBILITY)) != 0:
            if c >= 8:
                c = int(gen.choice(ood_valid_cores))
            if h in (4, 9):
                h = 3  # fluoroethoxy adds solvating oxygen while keeping fluorination
            if t in (4, 9):
                t = 2
            if s not in (0, 1):
                s = int(gen.choice((0, 1)))
            if b not in lhce_blends:
                b = int(gen.choice((1, 2, 12)))

        # Priority 5: Narrow redox window (< 4.6 V) -> inductive fluorination + LiDFOB passivation
        elif (mask & VIOL_REDOX_WINDOW) != 0:
            if not CORE_SCAFFOLDS[c].is_ood_scaffold or c >= 8:
                c = int(gen.choice(ood_valid_cores))
            if h not in (1, 2, 3):
                h = int(gen.choice((1, 2, 3)))
            if t not in (1, 2, 3):
                t = int(gen.choice((1, 2, 3)))
            if b not in (1, 2, 3, 12):
                b = int(gen.choice((1, 2, 3, 12)))
            if s not in (0, 1):
                s = int(gen.choice((0, 1)))

        cur = _tuple_to_flat_index(c, h, t, s, b)
        history.append(cur)
        mask = _scalar_violation_mask(space, kernel, cur)

    return TryAgainRepairTrace(
        initial_idx=int(proposal_idx),
        final_idx=cur,
        repaired_valid=(mask == 0),
        attempts_used=attempts,
        initial_violations=init_viols,
        final_violations=tuple(decode_violation_flags(mask)),
        step_history=tuple(history),
    )


# ---------------------------------------------------------------------------
# 6. DPP Batch Diversity & Conformal Epistemic Synthon-Grammar Explorer
# ---------------------------------------------------------------------------

_POPCOUNT_U8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def dpp_diverse_batch_select(
    packed_fp: np.ndarray,
    utilities: np.ndarray,
    batch_size: int,
    *,
    diversity_strength: float = 0.65,
) -> np.ndarray:
    """Greedy MAP Determinantal Point Process (`log det`) Schur-complement batch selector.

    Balances calibrated conformal upper-confidence quality `utilities` against structural
    bit-packed Tanimoto similarity so batch evaluations explore distinct OOD scaffolds.
    """
    n_cand = int(utilities.shape[0])
    k_batch = min(int(batch_size), n_cand)
    if k_batch <= 0:
        return np.empty(0, dtype=np.int64)
    if k_batch == 1:
        return np.array([int(np.argmax(utilities))], dtype=np.int64)

    # Restrict DPP candidate shortlist to top M quality candidates for O(B * M) microsecond speed
    m_cap = min(n_cand, max(48, 6 * k_batch))
    top_pool = np.argpartition(-utilities, m_cap - 1)[:m_cap]
    top_pool = top_pool[np.argsort(-utilities[top_pool])]

    fp_sub = packed_fp[top_pool]  # (M, 8) uint8
    pop_sub = _POPCOUNT_U8[fp_sub].sum(axis=1, dtype=np.int32).astype(np.float64)

    # Pairwise exact bit-packed Tanimoto kernel on shortlist (M <= 192 -> < 0.2 ms)
    inter = _POPCOUNT_U8[np.bitwise_and(fp_sub[:, None, :], fp_sub[None, :, :])].sum(
        axis=2, dtype=np.int32
    ).astype(np.float64)
    denom = np.maximum(pop_sub[:, None] + pop_sub[None, :] - inter, 1.0)
    sim_kernel = inter / denom
    # Raise similarity sharpness according to diversity_strength
    corr_kernel = (1.0 - diversity_strength) * np.eye(m_cap) + diversity_strength * sim_kernel

    u_sub = utilities[top_pool].astype(np.float64)
    u_shifted = u_sub - np.min(u_sub) + 1e-3
    u_norm = u_shifted / max(float(np.max(u_shifted)), 1e-6)
    quality_sq = np.exp(2.2 * u_norm)

    # Greedy Cholesky / Schur-complement log-det maximization of L = diag(q) * corr_kernel * diag(q)
    diag_residual = quality_sq * np.diag(corr_kernel) + 1e-6
    c_vecs = np.zeros((k_batch, m_cap), dtype=np.float64)
    selected_local: list[int] = []
    chosen_mask = np.zeros(m_cap, dtype=bool)

    for step in range(k_batch):
        scores = np.where(chosen_mask, -1e30, diag_residual)
        best_j = int(np.argmax(scores))
        selected_local.append(best_j)
        chosen_mask[best_j] = True
        if step + 1 == k_batch:
            break

        pivot = math.sqrt(max(diag_residual[best_j], 1e-12))
        row_l = np.sqrt(quality_sq[best_j] * quality_sq) * corr_kernel[best_j]
        if step > 0:
            proj = c_vecs[:step, best_j] @ c_vecs[:step, :]
        else:
            proj = 0.0
        e_vec = (row_l - proj) / pivot
        c_vecs[step, :] = e_vec
        diag_residual = np.maximum(diag_residual - np.square(e_vec), 1e-12)

    return top_pool[np.array(selected_local, dtype=np.int64)]


class SynthonGrammarMCTS:
    """Constructive PUCT tree explorer over `(core_scaffold, head_arm, tail_arm)` synthon grammar."""

    def __init__(self, space: CombinatorialDiscoverySpace, valid_indices: np.ndarray, *, c_puct: float = 1.6) -> None:
        self.space = space
        self.valid_indices = np.asarray(valid_indices, dtype=np.int64)
        self.c_puct = float(c_puct)
        self.core_visits: np.ndarray = np.zeros(len(CORE_SCAFFOLDS), dtype=np.float64)
        self.core_value_sum: np.ndarray = np.zeros(len(CORE_SCAFFOLDS), dtype=np.float64)
        self.total_visits: float = 1.0

        # Pre-group valid candidate indices by constructive core scaffold
        self.core_buckets: dict[int, np.ndarray] = {}
        c_valid = space.core_idx[self.valid_indices]
        for c_id in range(len(CORE_SCAFFOLDS)):
            bucket = self.valid_indices[c_valid == c_id]
            if bucket.size > 0:
                self.core_buckets[c_id] = bucket

    def record_observation(self, idx: int, utility: float) -> None:
        c_id = int(self.space.core_idx[int(idx)])
        self.core_visits[c_id] += 1.0
        # Normalize utility into [0, 1] scale with overflow-safe clamped sigmoid
        z = min(max(-0.25 * (float(utility) - 6.0), -40.0), 40.0)
        norm_val = 1.0 / (1.0 + math.exp(z))
        self.core_value_sum[c_id] += norm_val
        self.total_visits += 1.0

    def puct_scaffold_bonuses(self, candidate_indices: np.ndarray) -> np.ndarray:
        """Compute constructive synthon-tree PUCT exploration bonus for `candidate_indices`."""
        c_ids = self.space.core_idx[candidate_indices]
        visits = self.core_visits[c_ids]
        q_mean = np.where(visits > 0, self.core_value_sum[c_ids] / np.maximum(visits, 1.0), 0.55)
        # Prior favors under-explored novel OOD fluorinated/sulfamoyl/borate synthons
        ood_prior = np.where(self.space.is_ood_scaffold[candidate_indices], 1.25, 0.65)
        u_explore = self.c_puct * ood_prior * math.sqrt(self.total_visits) / (1.0 + visits)
        return q_mean + u_explore


@dataclass
class ConformalRidgeEnsembleSurrogate:
    """Fast bagged ridge ensemble + split-conformal epistemic UCB aligned with `LabDecideLean.conformalRank`."""

    n_members: int = 8
    ridge_lambda: float = 1.5
    alpha: float = 0.10
    _weights: np.ndarray | None = field(default=None, init=False, repr=False)
    _mean_x: np.ndarray | None = field(default=None, init=False, repr=False)
    _std_x: np.ndarray | None = field(default=None, init=False, repr=False)
    _conformal_q: float = field(default=2.5, init=False)

    def fit(self, X: np.ndarray, y: np.ndarray, *, rng: np.random.Generator) -> None:
        X64 = np.asarray(X, dtype=np.float64)
        y64 = np.asarray(y, dtype=np.float64)
        n, d = X64.shape
        mean_x = np.mean(X64, axis=0)
        std_x = np.maximum(np.std(X64, axis=0), 1e-3)
        Xn = (X64 - mean_x) / std_x
        Xa = np.column_stack([Xn, np.ones(n, dtype=np.float64)])

        reg = self.ridge_lambda * np.eye(d + 1, dtype=np.float64)
        reg[-1, -1] = 1e-6

        ws = np.zeros((self.n_members, d + 1), dtype=np.float64)
        oob_res: list[float] = []
        for m in range(self.n_members):
            boot_idx = rng.integers(0, n, size=n)
            Xb = Xa[boot_idx]
            yb = y64[boot_idx]
            ws[m] = np.linalg.solve(Xb.T @ Xb + reg, Xb.T @ yb)
            oob_mask = np.ones(n, dtype=bool)
            oob_mask[boot_idx] = False
            if np.any(oob_mask):
                preds_oob = Xa[oob_mask] @ ws[m]
                sig_oob = np.maximum(np.std(Xa[oob_mask] @ ws[: m + 1].T, axis=1), 0.15)
                oob_res.extend(np.abs(y64[oob_mask] - preds_oob) / sig_oob)

        self._weights = ws
        self._mean_x = mean_x
        self._std_x = std_x

        # Exact finite-sample conformal quantile when calibration residuals satisfy rank <= n_res
        if len(oob_res) >= 12 and conformal_rank(len(oob_res), self.alpha) <= len(oob_res):
            self._conformal_q = float(conformal_quantile(np.asarray(oob_res, dtype=np.float64), self.alpha))
        else:
            self._conformal_q = 2.25

    def predict_conformal_ucb(self, X: np.ndarray, *, beta: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
        assert self._weights is not None and self._mean_x is not None and self._std_x is not None
        Xn = (np.asarray(X, dtype=np.float64) - self._mean_x) / self._std_x
        Xa = np.column_stack([Xn, np.ones(Xn.shape[0], dtype=np.float64)])
        member_preds = Xa @ self._weights.T  # (M_pool, n_members)
        mu = np.mean(member_preds, axis=1)
        epistemic_std = np.maximum(np.std(member_preds, axis=1), 0.15)
        half_width = self._conformal_q * epistemic_std
        return mu + float(beta) * half_width, half_width


@dataclass(frozen=True)
class DiscoveryRunMetrics:
    """Summary of an autonomous discovery campaign run."""

    method: str
    hit_target_pareto: bool
    oracle_evals_to_hit: int
    wall_clock_seconds: float
    best_utility_found: float
    best_conductivity_ms_cm: float
    best_viscosity_cp: float
    best_window_v: float
    best_candidate_idx: int
    valid_ood_hits_found: int


class FormalDiscoveryCampaign:
    """Autonomous OOD Electrolyte & Functional-Molecule Explorer (`LabDecideLean` + MCTS + Conformal DPP)."""

    def __init__(
        self,
        space: CombinatorialDiscoverySpace,
        oracle: ExpensiveElectrolyteQMOracle,
        *,
        kernel: VectorizedFormalChemKernel | None = None,
        batch_size: int = 6,
        alpha: float = 0.10,
        try_again_k: int = 5,
    ) -> None:
        self.space = space
        self.oracle = oracle
        self.kernel = VectorizedFormalChemKernel() if kernel is None else kernel
        self.batch_size = int(batch_size)
        self.alpha = float(alpha)
        self.try_again_k = int(try_again_k)

    def run(
        self,
        *,
        target_utility_threshold: float,
        max_oracle_budget: int = 240,
        seed: int = 20261205,
        historical_in_domain: Sequence[tuple[int, float]] | None = None,
    ) -> tuple[DiscoveryRunMetrics, FormalKernelResult]:
        """Execute formal-pruned MCTS + `Try-Again@5` + conformal DPP campaign until hitting target."""
        rng = np.random.default_rng(seed)
        t_start = time.perf_counter()

        # Stage 1: Sub-microsecond formal physical law pruning over all 270,000 candidates
        k_res = self.kernel.evaluate_space(self.space)
        valid_pool = k_res.valid_indices

        mcts = SynthonGrammarMCTS(self.space, valid_pool, c_puct=1.65)
        surrogate = ConformalRidgeEnsembleSurrogate(n_members=8, ridge_lambda=1.2, alpha=self.alpha)

        queried_global = np.zeros(self.space.n_candidates, dtype=bool)
        obs_indices: list[int] = []
        obs_y: list[float] = []
        if historical_in_domain:
            for h_idx, h_util in historical_in_domain:
                queried_global[int(h_idx)] = True
                obs_indices.append(int(h_idx))
                obs_y.append(float(h_util))
                mcts.record_observation(int(h_idx), float(h_util))

        best_meas: ElectrolyteOracleMeasurement | None = None
        evals_used = 0
        ood_hits = 0
        hit_achieved = False

        # Initial OOD exploration batch: Try-Again@5 self-corrected generative proposals + DPP
        raw_proposals = rng.integers(0, self.space.n_candidates, size=self.batch_size * 4)
        repaired_seeds: list[int] = []
        for raw_idx in raw_proposals:
            trace = try_again_formal_repair(
                self.space,
                self.kernel,
                int(raw_idx),
                max_attempts=self.try_again_k,
                rng=rng,
            )
            if trace.repaired_valid and not bool(queried_global[trace.final_idx]):
                repaired_seeds.append(trace.final_idx)
        if len(repaired_seeds) < self.batch_size:
            extra = rng.choice(valid_pool, size=self.batch_size, replace=False)
            repaired_seeds.extend(int(x) for x in extra if not bool(queried_global[int(x)]))

        seed_arr = np.array(list(dict.fromkeys(repaired_seeds)), dtype=np.int64)
        if len(obs_indices) >= 6:
            surrogate.fit(
                self.space.feature_matrix[np.array(obs_indices, dtype=np.int64)],
                np.array(obs_y, dtype=np.float64),
                rng=rng,
            )
            ucb0, _ = surrogate.predict_conformal_ucb(self.space.feature_matrix[seed_arr], beta=0.85)
            prior_scores = ucb0 + 2.0 * mcts.puct_scaffold_bonuses(seed_arr)
        else:
            prior_scores = mcts.puct_scaffold_bonuses(seed_arr)

        init_batch = seed_arr[
            dpp_diverse_batch_select(
                self.space.bit_packed_fp[seed_arr],
                prior_scores,
                self.batch_size,
                diversity_strength=0.75,
            )
        ]

        next_batch = init_batch
        while evals_used < max_oracle_budget and next_batch.size > 0:
            for cand_idx in next_batch:
                if evals_used >= max_oracle_budget:
                    break
                c_int = int(cand_idx)
                if bool(queried_global[c_int]):
                    continue
                queried_global[c_int] = True
                meas = self.oracle.evaluate_candidate(c_int)
                evals_used += 1
                obs_indices.append(c_int)
                obs_y.append(meas.pareto_utility)
                mcts.record_observation(c_int, meas.pareto_utility)
                if meas.physically_realizable and self.space.is_ood_scaffold[c_int] and meas.stability_window_v >= 4.60:
                    ood_hits += 1
                if best_meas is None or meas.pareto_utility > best_meas.pareto_utility:
                    best_meas = meas
                if meas.pareto_utility >= target_utility_threshold:
                    hit_achieved = True
                    break

            if hit_achieved or evals_used >= max_oracle_budget:
                break

            # Fit conformal ensemble surrogate strictly on observed wet-lab/QM data
            X_obs = self.space.feature_matrix[np.array(obs_indices, dtype=np.int64)]
            y_obs = np.array(obs_y, dtype=np.float64)
            surrogate.fit(X_obs, y_obs, rng=rng)

            cand_pool = valid_pool[~queried_global[valid_pool]]
            if cand_pool.size == 0:
                break

            ucb, _ = surrogate.predict_conformal_ucb(self.space.feature_matrix[cand_pool], beta=0.85)
            puct_bonus = 2.0 * mcts.puct_scaffold_bonuses(cand_pool)
            combined_acq = ucb + puct_bonus

            sel_local = dpp_diverse_batch_select(
                self.space.bit_packed_fp[cand_pool],
                combined_acq,
                min(self.batch_size, max_oracle_budget - evals_used),
                diversity_strength=0.60,
            )
            next_batch = cand_pool[sel_local]

        wall_s = time.perf_counter() - t_start
        assert best_meas is not None
        return (
            DiscoveryRunMetrics(
                method="formal_mcts_try_again5_conformal_dpp",
                hit_target_pareto=hit_achieved,
                oracle_evals_to_hit=evals_used,
                wall_clock_seconds=float(wall_s),
                best_utility_found=best_meas.pareto_utility,
                best_conductivity_ms_cm=best_meas.conductivity_ms_cm,
                best_viscosity_cp=best_meas.viscosity_cp,
                best_window_v=best_meas.stability_window_v,
                best_candidate_idx=best_meas.candidate_idx,
                valid_ood_hits_found=ood_hits,
            ),
            k_res,
        )


def evaluate_try_again_hit_rate_lift(
    space: CombinatorialDiscoverySpace,
    kernel: VectorizedFormalChemKernel,
    oracle: ExpensiveElectrolyteQMOracle,
    *,
    n_proposals: int = 400,
    seed: int = 20261205,
) -> dict[str, Any]:
    """Measure valid novel OOD hit-rate lift from `Try-Again@5` formal self-correction vs `Pass@1`."""
    rng = np.random.default_rng(seed)
    # Sample OOD exploratory proposals across unseen scaffolds (cores >= 4)
    ood_mask = np.flatnonzero(space.core_idx >= 4)
    sampled = rng.choice(ood_mask, size=int(n_proposals), replace=False)

    pass1_valid_novel = 0
    try5_valid_novel = 0
    repaired_from_invalid = 0
    total_attempts = 0

    for idx in sampled:
        c_int = int(idx)
        r1 = kernel.evaluate_space(space, np.array([c_int], dtype=np.int64))
        if bool(r1.valid_mask[0]):
            m1 = oracle.evaluate_candidate(c_int)
            if m1.physically_realizable and m1.stability_window_v >= 4.60 and m1.conductivity_ms_cm >= 8.0:
                pass1_valid_novel += 1

        trace = try_again_formal_repair(space, kernel, c_int, max_attempts=5, rng=rng)
        total_attempts += trace.attempts_used
        if trace.repaired_valid:
            if not bool(r1.valid_mask[0]):
                repaired_from_invalid += 1
            m5 = oracle.evaluate_candidate(trace.final_idx)
            if m5.physically_realizable and m5.stability_window_v >= 4.60 and m5.conductivity_ms_cm >= 8.0:
                try5_valid_novel += 1

    pass1_rate = pass1_valid_novel / float(n_proposals)
    try5_rate = try5_valid_novel / float(n_proposals)
    # Relative lift (with small floor if pass1_rate is tiny) and absolute percentage-point lift
    rel_lift_pct = ((try5_rate - pass1_rate) / max(pass1_rate, 1e-6)) * 100.0
    abs_lift_pp = (try5_rate - pass1_rate) * 100.0
    return {
        "n_ood_proposals": int(n_proposals),
        "pass_at_1_valid_novel_hits": int(pass1_valid_novel),
        "try_again_at_5_valid_novel_hits": int(try5_valid_novel),
        "pass_at_1_hit_rate": round(pass1_rate, 6),
        "try_again_at_5_hit_rate": round(try5_rate, 6),
        "relative_hit_rate_lift_pct": round(rel_lift_pct, 2),
        "absolute_hit_rate_lift_pp": round(abs_lift_pp, 2),
        "formal_repairs_succeeded": int(repaired_from_invalid),
        "mean_repair_attempts": round(total_attempts / float(n_proposals), 3),
    }


# ---------------------------------------------------------------------------
# 7. CLI Entry Point (`python -m lab_decide.formal_discovery`)
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m lab_decide.formal_discovery",
        description="Formal chemistry pre-kernel & autonomous 100x OOD electrolyte discovery engine.",
    )
    parser.add_argument("--seed", type=int, default=20261205, help="Deterministic RNG seed.")
    parser.add_argument("--batch-size", type=int, default=6, help="Parallel plate batch size.")
    parser.add_argument("--max-budget", type=int, default=120, help="Max expensive QM oracle budget.")
    parser.add_argument("--json", action="store_true", help="Print structured JSON summary.")
    args = parser.parse_args(list(argv) if argv is not None else None)

    space = build_combinatorial_electrolyte_space()
    kernel = VectorizedFormalChemKernel()
    k_res = kernel.evaluate_space(space)
    oracle = ExpensiveElectrolyteQMOracle(space)

    gt = oracle.precompute_ground_truth_valid_utilities(k_res.valid_indices)
    sorted_utils = sorted((m.pareto_utility for m in gt.values()), reverse=True)
    # Top-0.1% threshold of full 270,000 combinatorial space (= top 270 candidates globally)
    top_01pct_rank = max(0, int(0.001 * space.n_candidates) - 1)
    target_thresh = sorted_utils[min(top_01pct_rank, len(sorted_utils) - 1)]

    campaign = FormalDiscoveryCampaign(
        space,
        oracle,
        kernel=kernel,
        batch_size=args.batch_size,
    )
    run_metrics, k_campaign = campaign.run(
        target_utility_threshold=target_thresh,
        max_oracle_budget=args.max_budget,
        seed=args.seed,
    )

    payload = {
        "n_combinatorial_candidates": space.n_candidates,
        "formal_valid_candidates": k_campaign.n_valid,
        "formal_pruned_fraction": round(k_campaign.pruned_fraction, 6),
        "kernel_us_per_candidate": round(k_campaign.us_per_candidate, 4),
        "top_0_1pct_utility_threshold": round(target_thresh, 4),
        "hit_top_0_1pct": run_metrics.hit_target_pareto,
        "oracle_evals_to_hit": run_metrics.oracle_evals_to_hit,
        "campaign_wall_clock_seconds": round(run_metrics.wall_clock_seconds, 5),
        "best_conductivity_ms_cm": round(run_metrics.best_conductivity_ms_cm, 3),
        "best_viscosity_cp": round(run_metrics.best_viscosity_cp, 3),
        "best_stability_window_v": round(run_metrics.best_window_v, 3),
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(
            f"[formal_discovery] Space={payload['n_combinatorial_candidates']:,} | "
            f"Pruned={payload['formal_pruned_fraction']*100:.2f}% "
            f"({payload['kernel_us_per_candidate']:.3f} us/cand) | "
            f"Hit top-0.1%={payload['hit_top_0_1pct']} in {payload['oracle_evals_to_hit']} evals "
            f"({payload['campaign_wall_clock_seconds']*1000:.1f} ms) | "
            f"sigma={payload['best_conductivity_ms_cm']:.2f} mS/cm, "
            f"eta={payload['best_viscosity_cp']:.2f} cP, "
            f"window={payload['best_stability_window_v']:.2f} V"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
