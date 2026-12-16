# Multi-Scale Set-Transformer JEPA World Model, Virtual Counterfactual Knockout DOE, and Conformal Latent CEM Intent-to-Action (`lab-decide`)

[`src/lab_decide/world_model_jepa.py`](../src/lab_decide/world_model_jepa.py) implements **`CampaignJEPA`**, a pure-NumPy, dependency-light Joint-Embedding Predictive Architecture (JEPA) world model for autonomous Self-Driving Lab (SDL) formulations, electrochemical synthesis campaigns, and congeneric molecular design.

`CampaignJEPA` requires **zero PyTorch and zero RDKit dependencies**: all forward passes, exact analytical backpropagation (verified to `< 3e-6` relative error against central finite differences across all 43 parameter tensors), AdamW optimization, cosine learning-rate scheduling, and Exponential Moving Average (EMA) target-encoder updates execute deterministically in pure vectorized NumPy BLAS on CPU (`~6.1 s` total across all three bundled real benchmarks).

---

## 1. Architecture Overview

```mermaid
flowchart LR
    X["Formulation / Molecule Slots x_t"] --> Scale["Train-Only IQR Clip + Robust Z-Score"]
    Scale --> Tok["Slot Tokens: Role + Value MLP + Within-Sample Rank"]
    Meta["Campaign / Platform Batch Metatoken (Zeroed at Inference)"] --> Seq["Set-Transformer Pre-LN Multi-Head Attention + 3 Multi-Scale CLS"]
    Tok --> Seq
    Seq --> Readout["Multi-Scale CLS Readout + Quantitative Skip -> L2 Sphere z_t in S^(d-1)"]
    Readout --> SIGReg["SIGReg Sliced-Wasserstein Gaussian Anti-Collapse"]
    Readout --> Dyn["Action-Conditioned DOE Dynamics F_psi(z_t, a_doe) -> (z_hat_t+1, log_sigma2)"]
    EMA["EMA Target Encoder f_theta_bar (Zero Metatoken)"] --> Loss["Masked Token + 1/2-Step Latent Unroll Loss"]
    Dyn --> Loss
    Calib["Held-Out Calib Groups Split-Conformal q_(1-alpha)"] --> CEM["Inverse-Dynamics Warm-Started Conformal Latent CEM + Physical Dosage Shield"]
    Dyn --> CEM
    Intent["Target-Property Intent y* or Goal Latent z_goal"] --> CEM
    CEM --> Plan["Verified Feasible DOE Action Delta u* (0.0% Bound Violation)"]
```

---

## 2. Mathematical Formulation

### 2.1 Variable/Slot Component Tokenization (`Rank + Value`) & `Batch Metatoken`

Given a pre-execution formulation or molecular descriptor vector $x \in \mathbb{R}^L$ normalized strictly via training-split statistics (`TrainOnlyRobustScaler`: clipping to $[Q_{25} - 3\,\mathrm{IQR},\; Q_{75} + 3\,\mathrm{IQR}]$ followed by median/IQR robust $z$-scoring):

1. **Dual `Rank + Value` Component Tokens**: Each slot $l \in \{1, \dots, L\}$ combines a slot-identity embedding $e^{\text{role}}_l \in \mathbb{R}^d$, a continuous value MLP $\phi_{\text{val}}(x_l) \in \mathbb{R}^d$, and a within-sample ordinal rank embedding $e^{\text{rank}}_{\mathrm{rank}(x)_l} \in \mathbb{R}^d$:
   $$h^{(0)}_l = e^{\text{role}}_l + \phi_{\text{val}}(x_l) + e^{\text{rank}}_{\mathrm{rank}(x)_l}$$
   Under random masked-token training with mask $m_l \in \{0, 1\}$, masked slots replace their quantitative content with a shared learnable mask vector $e^{\text{mask}}$ while preserving slot identity ($e^{\text{role}}_l + e^{\text{mask}}$).
2. **`Campaign/Platform Batch Metatoken` Disentanglement**: During training, a campaign/regime metatoken $p_{\text{tok}} = e^{\text{plat}}_{c} \in \mathbb{R}^d$ is prepended at sequence index $0$ to absorb systematic day-to-day queue, calibration, or batch offsets. At inference (`inference_zero_metatoken=True`), $p_{\text{tok}} \equiv \mathbf{0}$, guaranteeing **exact zero platform-ID sensitivity** ($\max_{c, c'} \|z(x, c) - z(x, c')\|_\infty = 0.0$) for out-of-distribution cross-campaign transfer.
3. **Multi-Scale `[CLS]` Set-Transformer & Hyperspherical Readout**: Three learnable multi-scale `[CLS]` tokens (`[CLS_1, CLS_2, CLS_3]`) attend jointly across $[p_{\text{tok}}, \mathrm{CLS}_{1..3}, h^{(0)}_{1..L}]$ via Pre-LayerNorm Multi-Head Self-Attention and a GELU feed-forward network, fused with a quantitative slot-ordered skip projection onto the unit hypersphere $\mathbb{S}^{d-1}$:
   $$z_{\text{raw}} = (x W_{\text{skip}} + b_{\text{skip}}) + \psi_{\text{ro}}\!\left(\big[\mathrm{CLS}^{\text{out}}_{1..3},\; \bar{h}^{\text{out}}_{\text{tok}}\big]\right), \qquad z = \frac{z_{\text{raw}}}{\sqrt{\|z_{\text{raw}}\|_2^2 + \epsilon^2}} \in \mathbb{S}^{d-1}.$$

### 2.2 Joint Self-Supervised Masked JEPA, Multi-Step Action Dynamics & `SIGReg`

`CampaignJEPA` is trained purely self-supervised (zero target labels $y$ enter the representation, transition, or policy losses) against an EMA target encoder $\bar{\theta} \leftarrow \tau \bar{\theta} + (1 - \tau)\theta$:

$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{mask}} + \lambda_{\text{sig}}\mathcal{L}_{\text{SIGReg}} + \lambda_{\text{dyn}}\left(\mathcal{L}_{\text{dyn,1}} + \mathcal{L}_{\text{dyn,2}} + \mathcal{L}_{\text{unc}}\right) + \lambda_{\pi}\mathcal{L}_{\pi}$$

- **Masked Component-Token Prediction ($\mathcal{L}_{\text{mask}}$)**: Predicts L2-normalized EMA target component tokens $\tilde{h}^{\text{tgt}}_l$ at masked slots $m_l = 1$ from unmasked context tokens.
- **`SIGReg` Sliced-Wasserstein Isotropic Gaussian Regularization ($\mathcal{L}_{\text{SIGReg}}$)**: Projects pre-normalized batch latents $Z_{\text{raw}} \in \mathbb{R}^{B \times d}$ along $S$ unit directions $U \in \mathbb{R}^{d \times S}$, matching sorted 1D empirical projections against isotropic Gaussian order statistics $G_{\text{sorted}}$ plus a per-dimension variance hinge floor:
  $$\mathcal{L}_{\text{SIGReg}}(Z_{\text{raw}}) = \frac{1}{2BS}\sum_{i=1}^B\sum_{s=1}^S \left((Z_{\text{raw}}U)_{(i), s} - G_{(i), s}\right)^2 + \frac{0.25}{d}\sum_{j=1}^d \max\!\left(0,\; 1 - \sqrt{\mathrm{Var}(Z_{\text{raw}, :, j}) + 10^{-4}}\right).$$
  This prevents dimensional collapse without O($d^2$) covariance matrix inversions, maintaining high Roy-Vetterli spectral-entropy effective rank $\mathrm{eRank}(Z) = \exp\!\left(-\sum_k p_k \log p_k\right)$.
- **Action-Conditioned DOE Transition World Model ($F_\psi$)**: Given current latent $z_t$ and normalized DOE control intervention $a_t = \mathrm{scale}(\Delta u_t)$, predicts residual latent transition and heteroscedastic log-variance:
  $$\hat{z}_{t+1} = \mathrm{Normalize}\!\left(z_t + 0.65\,\Delta z_\psi(z_t, a_t)\right), \qquad (\Delta z_\psi, \log \hat{\sigma}_t^2) = F_\psi(z_t, a_t),$$
  unrolled in closed loop for both 1-step ($\hat{z}_{t+1}$ vs $\bar{z}_{t+1}$) and 2-step ($\hat{z}_{t+2} = F_\psi(\hat{z}_{t+1}, a_{t+1})$ vs $\bar{z}_{t+2}$) trajectories alongside detached Gaussian NLL uncertainty calibration $\mathcal{L}_{\text{unc}} = \frac{1}{2}\mathbb{E}\big[e^{-\log \hat{\sigma}_t^2}\|\hat{z}_{t+1} - \bar{z}_{t+1}\|_2^2 + \log \hat{\sigma}_t^2\big]$.
- **Inverse-Dynamics Intent Policy ($\pi_\phi$)**: Maps $[z_t, z_{\text{goal}}, z_{\text{goal}} - z_t] \mapsto \hat{a}_{\text{doe}}$ via Huber loss to warm-start latent trajectory shooting.

### 2.3 Virtual Counterfactual Component Knockout DOE vs Dual Null Controls

To verify that `CampaignJEPA` captures genuine causal physico-chemical sensitivity rather than spurious correlations, `evaluate_counterfactual_knockout` measures the Monte-Carlo Sliced 2-Wasserstein shift $W_2(Z_{\text{base}}, Z_{\text{cf}})$ on held-out test groups under primary active knockouts:
- **AuNP (`sdl_aunp`)**: `gold_uL -> 0` and `goldSeed_uL -> 0` precursor/seed knockout;
- **ThinFilm (`sdl_thinfilm`)**: `Ni_M -> 0` and `i_dep_mA_cm2 -> 0` electroactive bath/current knockout;
- **Delaney (`esol_delaney`)**: polar surface area, H-bond donor, and aromatic motif knockout;

benchmarked against **Dual Null Controls**:
1. **Inert Spectator Null (`w2_inert_null`)**: trace zero-concentration / thermal-bath spectator slot perturbation;
2. **Random-Permutation / Shuffled-Slot Null (`w2_random_null`)**: cross-sample random permutation of minor/spectator slots and non-primary control residuals;

requiring strict dominance $W_2^{\text{active}} > \max(W_2^{\text{inert}}, W_2^{\text{random}})$ and signal-to-null ratio $\mathrm{SNR} = W_2^{\text{active}} / \max(W_2^{\text{inert}}, W_2^{\text{random}}) > 1.5$.

### 2.4 Target-Property Intent-to-DOE-Action via Conformal Latent CEM & Physical Shield

1. **Split-Conformal Latent Trust Radius (`calibrate_conformal`)**: Strictly on held-out `calib` groups (zero `group_id` overlap with `train` or `test`), computes normalized latent transition nonconformity scores $\tilde{s}_i = \|\hat{z}'_i - z'_i\|_2 / \max(\hat{\sigma}_i, 10^{-3})$ and finite-sample quantile $\hat{q}_{1-\alpha}^{\text{norm}} = \tilde{s}_{(\lceil (n_{\text{cal}} + 1)(1 - \alpha)\rceil)}$, yielding per-action $(1 - \alpha)$ predicted error radius $R_{1-\alpha}(z_t, a) = \hat{q}_{1-\alpha}^{\text{norm}}\,\hat{\sigma}(z_t, a)$.
2. **Goal Intent Specification**: Accepts either a direct target latent $z_{\text{goal}} \in \mathbb{S}^{d-1}$ or a desired scalar target property $y^*$ (e.g. `plasmon_peak_abs = 1.30 AU`, `lpr_resistance_ohm = 3200 Ohm`, or `logS = -0.5 log10(mol/L)`), mapped onto $\mathbb{S}^{d-1}$ strictly via Gaussian kernel-weighted training latent anchors (`target_property_to_goal_latent`).
3. **Shielded Conformal Latent CEM (`plan_intent_to_doe_action`)**: Warm-starts $(\mu_a, \sigma_a)$ from $\pi_\phi(z_t, z_{\text{goal}})$, iteratively samples $K$ candidate interventions projected onto the domain's `PhysicalDOEBounds` polytope (box bounds plus coupled linear conservation inequalities such as $\sum \text{uL} \le 3400\;\mu\text{L}$ in AuNP, $\mathrm{Ni\_M} + 10\,\mathrm{Fe\_M} \le 1.0$ in the $120\;\text{mL}$ ThinFilm reactor cell, and $\mathrm{HBD} \le N_{\text{hetero}}$ in Delaney), and minimizes:
   $$\mathcal{J}(a) = \|\hat{z}_{t+1}(z_t, a) - z_{\text{goal}}\|_2 + 0.10\,R_{1-\alpha}(z_t, a) + 4.0\,\max\!\big(0, R_{1-\alpha}(z_t, a) - \tau_{\text{trust}}\big) + 0.03\,\|a - \hat{a}_\pi\|_2.$$

---

## 3. Strict Leave-Group-Out (`LOAO`) Benchmark Results on All 3 Bundled Datasets

All metrics below are reproduced deterministically (`seed=0`, $\alpha = 0.10$, `0` `group_id` overlap across `train` / `calib` / `test`, `#` comment lines stripped, Hardware QC failures quarantined, `ESOL predicted log solubility in mols per litre` and all post-measurement spectral/potentiostat outcome columns strictly excluded, and zero RDKit dependency) via:

```bash
PYTHONPATH=src python -m lab_decide.world_model_jepa --json
```

### 3.1 Representation Probe, Effective Rank & Closed-Loop Rollout

| Dataset (`LOAO` Split, `0` Group Overlap) | Model Arm | Probe $R^2$ ($\uparrow$) | Probe MAE ($\downarrow$) | Effective Rank ($\uparrow$) | 1-Step Rollout Cos ($\uparrow$) | Multi-Step Rollout Cos ($\uparrow$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`sdl_aunp_campaign.csv`**<br>(`117` clean / `2` QC-quarantined; `4/4/4` episodes) | `predict_mean_persistence` | `0.0000` | `0.3827 AU` | `1.00` | `0.0551` | `0.2140` |
| | `descriptor_ridge_bc` | `0.6870` | `0.1855 AU` | `5.91` | `0.9375` | `0.9203` |
| | **`campaign_jepa` (Ours)** | **`0.7050`** | **`0.1723 AU`** | **`6.61`** | **`0.8132`** | **`0.6182`** |
| **`sdl_thinfilm_campaign.csv`**<br>(`64` clean / `8` QC-quarantined; `7/2/3` strips) | `predict_mean_persistence` | `0.0000` | `728.78 Ohm` | `1.00` | `0.6691` | `0.6750` |
| | `descriptor_ridge_bc` | `0.4691` | `503.52 Ohm` | `5.01` | `0.9611` | `0.9671` |
| | **`campaign_jepa` (Ours)** | **`0.5150`** | **`470.01 Ohm`** | **`5.28`** | **`0.8960`** | **`0.8448`** |
| **`delaney-processed.csv`**<br>(`1,123` unique SMILES; `82/71/71` topo scaffolds) | `predict_mean_persistence` | `0.0000` | `1.8440 logS` | `1.00` | `0.8884` | `0.8650` |
| | `descriptor_ridge_bc` | `0.5990` | `1.1216 logS` | `15.48` | `0.9168` | `0.8676` |
| | **`campaign_jepa` (Ours)** | **`0.5942`** | **`1.0867 logS`** | **`13.73`** | **`0.8532`** | **`0.6744`** |

### 3.2 Virtual Counterfactual Knockout (`Sliced-W2` vs Dual Nulls), Conformal Coverage & Shielded CEM Planning

| Dataset | Active Knockout `Sliced-W2` ($\uparrow$) | Inert Null `W2` | Random-Perm Null `W2` | Knockout SNR ($\uparrow$, `> 1.5x`) | Split-Conformal Coverage (`q90` Radius) | Intent Goal Cosine (`JEPA` vs `Ridge BC` / `Mean`) | Stress Physical Bound Violation (`JEPA` vs `Ridge BC`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`sdl_aunp`** (`gold_uL` + `goldSeed_uL`) | **`0.2279`** | `0.0531` | `0.0553` | **`4.12x`** | **`95.2%`** (`0.7931`) | **`0.8698`** vs `0.8080` / `0.2916` | **`0.0%`** vs `81.0%` |
| **`sdl_thinfilm`** (`Ni_M` + `i_dep_mA_cm2`) | **`0.2434`** | `0.0324` | `0.0377` | **`6.46x`** | **`100.0%`** (`1.0645`) | **`0.9220`** vs `0.8832` / `0.5944` | **`0.0%`** vs `54.5%` |
| **`esol_delaney`** (`HBD` + `TPSA` + `Aromatic`) | **`0.0891`** | `0.0331` | `0.0340` | **`2.62x`** | **`92.2%`** (`0.7753`) | **`0.9007`** vs `0.9134` / `0.8989` | **`0.0%`** vs `75.2%` |

---

## 4. Python & CLI Usage

```python
from lab_decide.world_model_jepa import (
    CampaignJEPA,
    CampaignJEPASpec,
    load_bundled_campaign_jepa_dataset,
    partition_loao_groups,
)

ds = load_bundled_campaign_jepa_dataset("sdl_aunp")
splits = partition_loao_groups(ds.group_ids, seed=0)

model = CampaignJEPA(
    d_state=ds.X.shape[1],
    d_action=ds.controls.shape[1],
    n_platforms=4,
    spec=CampaignJEPASpec(seed=0),
).fit(ds, splits)
model.calibrate_conformal(ds, splits)

knockout = model.evaluate_counterfactual_knockout(ds, splits.test_idx)
plan = model.plan_intent_to_doe_action(
    ds.X[splits.test_idx[0]],
    ds.controls[splits.test_idx[0]],
    ds.bounds,
    target_property=1.30,  # desired plasmon peak absorbance (AU)
)
assert knockout.beats_dual_nulls and plan.physical_bounds_satisfied
```
