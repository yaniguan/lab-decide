# Formal 100x Autonomous Molecular & Electrolyte Discovery (`lab-decide`)

This document describes the machine-checked physical/chemical formalization in [`lean/LabDecideLean.lean`](../lean/LabDecideLean.lean) (`Lean 4.36.0`, **37 theorems**, `0 sorry`, `0 custom axioms`) and its vectorized Python discovery engine in [`src/lab_decide/formal_discovery.py`](../src/lab_decide/formal_discovery.py).

## 1. Why Unguided Surrogates Stall on Combinatorial OOD Chemistry

In unconstrained generative and combinatorial molecular/electrolyte spaces ($N \ge 250{,}000$), smooth Gaussian Process or bagged-ridge surrogates face two structural bottlenecks:

1. **Measure-Zero Physical Submanifolds**: Strict macroscopic electroneutrality ($\sum_k n_k q_k = 0$) and closed-shell singlet electron parity ($2|E| = \sum_i d_i \equiv 0 \pmod 2$) define discrete codimension-1 hyperplanes and parity lattices. A smooth surrogate trained on valid historical neutral formulations (`net_charge = 0`, zero training variance along $\sum_k n_k q_k$) assigns near-zero sensitivity to charge imbalance and repeatedly queries physically impossible states.
2. **Full-Pool Acquisition Overhead**: Scoring acquisition functions across hundreds of thousands of invalid hypervalent, anti-Bredt strained, phase-separating, or narrow-voltage-window candidates wastes both surrogate compute and wet-lab/QM oracle evaluations.

## 2. Lean 4.36.0 Formalization (`lean/LabDecideLean.lean`)

Sections 5-8 of `lean/LabDecideLean.lean` extend `LabDecideLean` from 23 to **37 theorems** (all verified by `lean/AuditAxioms.lean` and `scripts/check_lean_axioms.py` to depend solely on standard kernel axioms `{propext, Classical.choice, Quot.sound}`):

| Theorem | Physical / Mathematical Guarantee |
| :--- | :--- |
| `checkValenceParityAndBounds_ok_iff` | Exact equivalence between `checkValenceParityAndBounds g = none` and closed-shell parity + formal valence ceilings |
| `odd_degree_sum_or_hypervalent_rejected` | Graphs with odd bond-degree sum ($\sum_i d_i \bmod 2 = 1$) or hypervalent atoms ($d_i > v_{\max}(Z_i) + q_i$) are provably rejected |
| `valid_fragment_coupling_preserves_valence` | Constructively coupling two port-ready BRICS/synthon fragments across complementary attachment ports preserves handshaking parity and all per-atom formal valence bounds |
| `charge_imbalanced_formulation_rejected` | Multi-component electrolyte formulations with $\sum_k n_k q_k \neq 0$ never pass `checkElectrolyteChargeAndRedoxGate` |
| `redox_unstable_formulation_rejected` | Formulations with $\text{LUMO}_{\text{eff}} - \text{HOMO}_{\text{eff}} < \Delta V_{\text{cell}}$ are rejected |
| `neutral_salt_combination_preserves_electroneutrality` | Constructive linear combinations $\alpha \mathbf{n}_1 + \beta \mathbf{n}_2$ of charge-neutral salt formulations remain strictly electroneutral (`0` classical axioms) |
| `formal_pruning_completeness` & `formal_pruning_preserves_global_optimum` | Pruning `FormalChemGate x = false` candidates eliminates **zero** physically valid optima (`0` false negatives) while strictly contracting the search space |

## 3. Vectorized Formal Chemistry Pre-Kernel & `Try-Again@5` Explorer

`src/lab_decide/formal_discovery.py` couples four components:

1. **`VectorizedFormalChemKernel` (`0.0212 us/candidate`)**: Evaluates 7 bitmask gates in one NumPy SIMD pass over 270,000 candidates in `5.73 ms` (`> 47M candidates/s`), pruning **97.19%** (`262,408 / 270,000`) of invalid candidates before invoking any surrogate or QM oracle:
   - Closed-shell singlet parity & handshaking (`even_degree_sum_singlet_parity`),
   - Per-atom formal valence ceiling (`formal_valence_ceiling`),
   - Bredt bridgehead unsaturation, ring strain (`<= 28 kcal/mol`), and peroxide exclusion (`bredt_and_ring_strain`),
   - Thermodynamic `O:C <= 1.25`, `F:C <= 2.15`, and Li+ solvating donor-site bounds (`thermodynamic_element_ratios`),
   - Exact integer millimolar electroneutrality $\sum_k n_k q_k = 0$ (`strict_electroneutrality`),
   - Salt solubility & transport bracket (`0.40 M <= c_salt <= min(c_sat, 2.50 M)`),
   - High-voltage (`>= 4.60 V`) anodic & cathodic redox stability window (`electrochemical_redox_window`).
2. **`try_again_formal_repair` (`Try-Again@5`)**: Inspects the exact violation bitmask of rejected generative OOD proposals and applies up to $K = 5$ targeted constructive synthon/stoichiometry repairs.
3. **`SynthonGrammarMCTS` + Split-Conformal Epistemic UCB**: Combines PUCT exploration over unseen OOD fluorinated dioxolane, sulfamoyl ether, sulfone ether, and borate scaffolds with finite-sample conformal quantiles (`conformal_rank` / `conformal_quantile`).
4. **Determinantal Point Process (`dpp_diverse_batch_select`)**: Greedy Schur-complement $\log\det$ batch selector over bit-packed 64-bit structural/formulation fingerprints.

## 4. Measured Benchmark Results (`results/formal_molecular_discovery.json`)

Reproduce via:

```bash
python -m lab_decide.formal_discovery --json
python benchmarks/formal_molecular_discovery_bench.py
```

Measured over the **270,000-candidate** combinatorial high-voltage (`> 4.6 V`) electrolyte discovery space (`6` independent seeds, all warm-started from the same `12` in-domain carbonate/glyme `1.0 M LiPF6` historical formulations, targeting the top `0.06%` = `162` global Pareto optima):

| Method | Hit Rate | Mean Oracle Evals to Hit | Mean Wall-Clock (s) | Oracle Eval Reduction | Wall-Clock Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `unguided_random_search` | 100% | 1,304.17 | 4.98850 s | 1.00x | 1.00x |
| `unguided_bo_ucb` (raw 270k pool) | 0% (cap 1,800) | >= 1,800.00 | 11.24365 s | 0.72x | 0.44x |
| **`formal_mcts_try_again5_conformal_dpp`** | **100%** | **5.33** | **0.04015 s** | **244.68x vs Random / 337.71x vs BO** | **124.25x vs Random / 280.04x vs BO** |

Additional verified invariants:
- **Pre-kernel throughput**: `0.0212 us/candidate` (`5.73 ms` for all `270,000` candidates, `97.19%` pruned).
- **Zero false negatives**: `0 / 162` top Pareto optima eliminated; `0 / 1,500` audited pruned candidates physically realizable at `>= 4.6 V` top-tier utility.
- **`Try-Again@5` OOD self-correction**: Lifts valid novel OOD hit rate (`> 4.6 V`, `>= 8 mS/cm`) from `1.4%` (`7/500` at `Pass@1`) to **`84.0%`** (`420/500` at `Try-Again@5`, **+5,900.0% relative lift / +82.6 pp**).
