# Meniscus

**Unified count-physics preprocessing for single-cell RNA sequencing with zero-tuning defaults.**

`Meniscus` replaces the fragmented four-tool single-cell preprocessing chain — `SoupX`/`CellBender` (ambient RNA decontamination), `Scrublet`/`DoubletFinder` (doublet detection), `normalize_total -> log1p -> HVG -> PCA` (heuristic variance transformation), and `scVI`/`MAGIC` (latent integration and count denoising) — with **one unified Negative Binomial count-physics model** that runs in **seconds on GPU** (and 31 seconds on CPU for 50,000 synthetic sparse cells), scaling up to **412,000 real-density 10x PBMC cells (869M nonzeros) in 56 seconds** on an 80 GB GPU.

![Meniscus architecture, real-density and synthetic scaling, and 7-atlas scIB trade-off](https://raw.githubusercontent.com/openevidence/meniscus/main/figures/fig1_architecture_and_scaling.png)

---

## Why Meniscus?

Conventional single-cell pipelines chain independent tools whose assumptions conflict and whose errors propagate downstream:
- **Ambient RNA removal** typically requires raw empty droplets and either manual marker selection or slow deep generative training (`CellBender`), and cannot run de novo when only filtered cell counts are available.
- **Doublet detection** (`Scrublet`) normalizes away the 2× library-size signal, projects onto heuristic `log1p`/HVG PCA, and uses a brittle bimodal histogram cutoff that frequently predicts `0%` doublets on real demultiplexed datasets.
- **Heuristic `log1p` + HVG-2000 + PCA-50** distorts sparse UMI count variance across 500-UMI and 50,000-UMI cells and leaves batch effects uncorrected.
- **Deep VAEs (`scVI`)** require ~5–9 minutes of GPU training per 12k–33k-cell atlas, do not jointly remove ambient RNA or score doublets, and require separate tools for decontamination and doublet calling.

**Meniscus solves all four tasks simultaneously in one pass** from raw sparse UMI or read counts with zero per-dataset tuning knobs: no `HVG=2000` gene cutoff, no `log1p` transformation, no manual doublet threshold, and automatic data-driven rank selection (`K*` bounded to `[2, 128]`).

---

## Installation

```bash
pip install -e ".[anndata]"      # library + AnnData support
pip install -e ".[dev]"          # includes pytest and scikit-learn for running tests
```

Requirements: Python `>=3.10`, `numpy`, `scipy`, `torch` (CPU or CUDA), and optionally `anndata` for drop-in `AnnData` support.

---

## Quickstart

### Drop-in `AnnData` API

```python
import anndata as ad
from meniscus import Meniscus

adata = ad.read_h5ad("raw_counts.h5ad")

model = Meniscus()  # device="auto" (CUDA if available, else CPU)
adata = model.fit_transform(
    adata,
    batch_key="batch",           # optional batch / donor / technology column
    empty_adata=adata_raw_10x,   # optional raw 10x matrix (aligned strictly by var_names; works de novo without it)
)

# Populated automatically in one pass:
Z = adata.obsm["X_meniscus"]                       # Batch-aware, variance-stabilized latent space (N x K*)
X_clean = adata.layers["meniscus_clean"]           # Sparsity-preserving decontaminated counts (0 -> 0)
rho = adata.obs["meniscus_ambient_fraction"]       # Per-cell ambient RNA fraction
p_dbl = adata.obs["meniscus_doublet_prob"]         # Doublet posterior P(doublet | x_i)
is_dbl = adata.obs["meniscus_predicted_doublet"]   # Automatic call (p_dbl >= 0.5)

# Composition-safe zero-drift online projection onto the frozen reference (unseen_batch=False default):
adata_query = model.transform(adata_query)

# Adaptive-manifold Gamma-Poisson Empirical-Bayes count denoising:
X_denoised = model.denoise(adata, batch_key="batch")
```

### Direct `scipy.sparse` Matrix API

```python
from meniscus import Meniscus

model = Meniscus()
result = model.fit_transform(X_csr, batch_idx=batches, empty_profile=empty_gene_counts)
Z = result["Z"]
X_clean = result["X_clean"]
doublet_prob = result["doublet_prob"]
ambient_fraction = result["ambient_fraction"]
```

---

## First-Principles Method

Given a raw non-negative sparse count matrix $X \in \mathbb{Z}_{\ge 0}^{N \times G}$ (with optional batch covariate $b_i \in \{1, \dots, B\}$ and optional empirical empty-droplet profile $p^{\text{amb}}$), Meniscus models every droplet under additive-multiplicative droplet physics:

$$X_{ig} \mid m_i \sim \text{NB}\!\left(\mu^{\text{endo}, (m_i)}_{ig} + a_i \, p^{\text{amb}}_{b_i, g},\; \theta_g\right), \qquad m_i \in \{1\text{ (singlet)},\; 2\text{ (doublet)}\}.$$

1. **Cross-Technology Physical PCR Unification ($\hat{\phi}_b$):** Estimates each batch's technical PCR amplification factor $\hat{\phi}_b = \max(1,\, \text{Fano}_{q25}(b))$ in $O(\text{nnz})$. UMI protocols (10x, Drop-seq, InDrop, CEL-Seq) measure $\hat{\phi}_b \approx 1.0\text{--}1.3$, whereas full-length read protocols (Smart-seq2, Fluidigm C1, SMARTer) measure $\hat{\phi}_b \approx 35\text{--}142$. Working internally on effective molecule counts $\tilde{X}_{ig} = X_{ig} / \hat{\phi}_{b_i}$ unifies UMI and read-count assays without technology labels; cleaned counts and denoised rates are returned on the original input scale.
2. **Globally Centered Spectral Rank $K^*$ (All $G$ Genes):** Forms the globally column-centered Signed Poisson Deviance operator in $O(\text{nnz})$ using compact `int32` CSR matrices (avoiding per-batch centering, which manufactures artificial batch effects whenever batches differ in cell-type composition). Calibrates the finite-sample Poisson noise bulk edge $\tau_{\text{null}} = \sigma_1(\tilde{D}^{(0)})$ via a 1-draw sparse Poisson null, selects $K^* \in [2, 128]$ axes exceeding $\tau_{\text{null}}$, and applies Gavish–Donoho (2014) shrinkage on Pass 1 for initial dispersion clustering.
3. **Conditional Empirical-Bayes NB Dispersion & Rank-8 Signed NB-Deviance SVD:** Estimates gene-specific dispersion $\hat{\theta}_g \in [1, 1000]$ strictly conditionally on within-state biological residuals, then computes the globally centered Signed Negative Binomial Deviance SVD $Z_{\text{NB}} = U_{\text{NB}} S_{\text{NB}}$ (using unshrunk NB singular values and a rank-8 separable 128×128 grid basis for zero entries, `<1.5e-4` relative Frobenius error on-grid).
4. **Joint $(Z_{\text{NB}}, \log L)$ Positive-Unlabeled Bayes Doublet Engine:** Constructs exact physical droplet co-encapsulations $X_{\text{syn}} = X_{j_1} + X_{j_2}$ within each batch and projects them through the frozen linear operator $D_{\text{NB}}(\cdot)V_{\text{NB}}$. Scales $\log L$ by the participation-ratio single-axis scale $\sigma_{\text{axis}} = \sqrt{\text{tr}(\Sigma_Z) / K_{\text{eff}}}$, computes the adaptive Gaussian-kernel density ratio $r_i = \hat{p}_{\text{dbl}}(u_i) / \hat{p}_{\text{obs}}(u_i)$ (with exact self-match masking at all batch sizes), and solves the self-consistent upper-quartile PU fixed point $\hat{\pi}_{d,b} \cdot Q_{1 - \hat{\pi}_{d,b}/4}(r_{\text{obs}}) = 1$ to obtain $d_i = \min(1, \hat{\pi}_{d,b} r_i)$.
5. **JSD-Merged Lineage Spike-and-Slab Ambient Decontamination:** Merges micro-states into distinct biological lineages via Jensen–Shannon divergence ($\text{JSD} \ge 0.08$ nats), identifies off-lineage silent gene–lineage pairs via a 1-df NB BIC Spike-and-Slab EM (with empirical empty-droplet anchor or de novo lysis-mixture coupling + bivariate capture-efficiency scaling), and returns exact sparsity-preserving Poisson-Gamma thinned counts $\hat{X}^{\text{cell}}_{ig} = X_{ig}\,\frac{\mu^{\text{endo}}_{ig}}{\mu^{\text{endo}}_{ig} + a_i p^{\text{amb}}_{b_i, g}}$ ($0 \mapsto 0$ identically).
6. **Harmony-Inspired Batch-Unique-Safe Shared-State EB Alignment:** Aligns shared biological states across batches in $Z_{\text{NB}}$ using soft cosine clustering with a batch-diversity penalty (following Korsunsky et al., *Nature Methods* 2019), weighted by singlet responsibilities $(1 - d_i)$ and gated smoothly by effective batch support $B_{\text{eff}} \in [1.15, 1.50]$ so single-batch lineages receive zero shift.
7. **Adaptive-Manifold Gamma–Poisson EB Denoising & Composition-Safe Online `transform()`:** Combines a 2-step adaptive-bandwidth Markov neighborhood in $Z_{\text{NB}}$ with hierarchical Dirichlet–Multinomial shrinkage toward the batch baseline and exact Gamma–Poisson conjugate posterior updating on the PCR-normalized molecule scale. By default (`unseen_batch=False`), `transform()` projects unseen cells through the frozen global operator without recentering on the query mean, preserving accuracy even on single-cell-type or compositionally skewed queries while leaving the reference untouched (`ref_drift == 0.0`).

---

## Benchmarks (Development + Strictly Blind Held-Out Public Suites)

All Meniscus numbers below come verbatim from one unified run of the released `meniscus-sc` v0.2.0 package (included in `benchmarks/benchmark_results.json`) against fair incumbent implementations: cluster-level `SoupX` soup allocation (using oracle species/lineage $\rho$), `scanpy.pp.scrublet`, textbook `Scanpy` (`normalize_total -> log1p -> HVG-2000 -> PCA-50`, both unscaled and `scale(max_value=10)`), `Scanpy (scaled) + Harmony` (`harmonypy` 0.0.10), `scVI` (`n_latent=30, early_stopping=True` on GPU), and 2-step `MAGIC`-style graph diffusion. **13 public benchmarks were quarantined as blind held-out sets** (never used for hyperparameter tuning; evaluated once on v0.1.0 and re-evaluated on v0.2.0 after the global-centering and memory fixes).

### 1. Ambient RNA Decontamination & Doublet Detection

![Ambient decontamination and 16-dataset real doublet detection](https://raw.githubusercontent.com/openevidence/meniscus/main/figures/fig2_ambient_and_doublets.png)

#### Ambient RNA Decontamination (Dev + Blind Held-Out)

| Dataset | Split | `SoupX` Cluster-Level* Removed (Retained) | `Meniscus` Empty Removed (Retained) | `Meniscus` De Novo Removed (Retained) | Meniscus Runtime |
|---|---|---:|---:|---:|---:|
| `hgmm_1k_v3` (10x barnyard) | Dev | 77.1% (99.5%) | **81.0%** (99.7%) | 80.4% (99.7%) | 0.4–0.5 s |
| `pbmc_10k_v3` (10x PBMC) | Dev | **88.1%** (99.3%) | 86.4% (98.6%) | 71.6% (99.0%) | 2.8–2.9 s |
| `1-cell-type control` (pure HEK293T) | Dev Neg Ctrl | — | — | **median $\hat{\rho} = 0.007$** | 0.6 s |
| `hgmm_10k_v3` (10x 10k barnyard) | **Blind Held-Out** | **85.4%** (97.9%) | 35.8% (99.2%) | 82.8% (98.5%) | 4.3–4.5 s |
| `heart_1k_v3` (10x mouse heart, seed 0 / 5-seed med) | **Blind Held-Out** | **70.8%** (99.9%) | 39.3% / **99.6%** (96.4%) | 36.9% / 69.7% (96.5%) | 0.3–0.7 s |

*`SoupX` Cluster-Level implements SoupX's cluster-level multinomial soup allocation using oracle species/marker clusters and oracle contamination fraction $\rho$, whereas `Meniscus` estimates lineages, $\rho_i$, and (in de novo mode) $p^{\text{amb}}$ automatically with zero marker lists.*

#### Real Experimental Demultiplexed Doublets (All 16 Xi & Li Benchmarks: 8 Dev + 8 Blind Held-Out)

| Split (Datasets) | Method | Mean AUROC | Mean AUPRC | Mean `F1_auto` | Mean Brier | Mean Runtime |
|---|---|---:|---:|---:|---:|---:|
| **Dev (8 real datasets)** | `Scrublet` | 0.7497 | 0.4275 | 0.2038 | — | 16.3 s |
| **Dev (8 real datasets)** | **`Meniscus`** | **0.8008** | **0.5188** | **0.4233** | **0.0750** | **2.0 s** |
| **Blind Held-Out (8 real datasets)** | `Scrublet` | 0.7550 | 0.4741 | 0.2688 | — | 21.7 s |
| **Blind Held-Out (8 real datasets)** | **`Meniscus`** | **0.7793** | **0.5024** | **0.3718** | **0.0973** | **1.9 s** |
| **All 16 Real Datasets Combined** | `Scrublet` | 0.7524 | 0.4508 | 0.2363 | — | 19.0 s |
| **All 16 Real Datasets Combined** | **`Meniscus`** | **0.7900** | **0.5106** | **0.3976** | **0.0862** | **1.9 s** |

`Meniscus` outperforms `Scrublet` on **12 of 16** real datasets in AUROC, **12 of 16** in AUPRC, and **9 of 16** in `F1_auto` while running **9.8× faster** (including full ambient and latent estimation). On closely-related intra-lineage synthetic doublets (`CD4+CD8 T` & `CD14+CD16 Mono` with 200 synthetic 2×-RNA cycling singlets), `Meniscus` reaches **AUROC `0.929`** / **AUPRC `0.254`** / **`F1_auto` `0.073`** vs `Scrublet` `0.848` / `0.181` / `0.004`, with a `3.5%` false-positive rate on the synthetic cycling singlets (`1.0%` for `Scrublet`).

---

### 2. Cross-Batch Latent Representation (scIB), Online `transform()`, and Denoising

![Cross-batch integration, 7-atlas scIB breakdown, and count denoising](https://raw.githubusercontent.com/openevidence/meniscus/main/figures/fig3_integration_and_denoising.png)

#### Multi-Batch scIB Benchmarks (4 Dev + 3 Blind Held-Out Atlases)

| Atlas (Cells, Batches) | Split | `Scanpy` Unscaled | `Scanpy` Scaled | `PCA + Harmony` | `scVI` (GPU) | `Meniscus` (GPU) |
|---|---|---:|---:|---:|---:|---:|
| `pbmc_scvi` (12.0k, 2b) | Dev | 0.6917 (1.2 s) | 0.7276 (4.6 s) | 0.8015 (4.0 s) | 0.7256 (313.6 s) | **0.8234** (1.7 s) |
| `retina_scvi` (19.8k, 2b) | Dev | 0.5567 (1.0 s) | 0.6571 (6.6 s) | **0.7823** (6.1 s) | 0.7620 (495.1 s) | 0.7431 (3.1 s) |
| `human_pancreas` (16.4k, 9 tech) | Dev | 0.5489 (2.0 s) | 0.5709 (4.1 s) | **0.7249** (4.6 s) | 0.6753 (422.2 s) | 0.6976 (5.1 s) |
| `Immune_ALL_human` (33.5k, 10b) | Dev | 0.5119 (8.8 s) | 0.5663 (13.2 s) | **0.6672** (7.7 s) | 0.6474 (512.5 s) | 0.6230 (4.3 s) |
| **Dev 4-Atlas Mean** | Dev | 0.5773 (3.2 s) | 0.6305 (7.1 s) | **0.7440** (5.6 s) | 0.7026 (435.8 s) | 0.7218 (3.6 s) |
| `Lung_atlas_public` (32.5k, 16b) | **Blind** | 0.5506 (2.4 s) | 0.5683 (7.0 s) | 0.6356 (6.4 s) | **0.6372** (519.4 s) | 0.5281 (4.4 s) |
| `heart_atlas_scvi` (18.6k, 4 src) | **Blind** | 0.5790 (0.9 s) | 0.6242 (3.5 s) | 0.7009 (3.9 s) | **0.7081** (487.3 s) | 0.5437 (2.7 s) |
| `spleen_lymph_scvi` (30.5k, 4b) | **Blind** | 0.5347 (2.5 s) | 0.5918 (6.8 s) | **0.7396** (6.6 s) | 0.7164 (505.2 s) | 0.6955 (3.6 s) |
| **Blind 3-Atlas Mean** | **Blind** | 0.5548 (1.9 s) | 0.5948 (5.7 s) | **0.6921** (5.6 s) | 0.6873 (504.0 s) | 0.5891 (3.6 s) |
| **All 7 Atlases Mean** | All | 0.5676 (2.7 s) | 0.6152 (6.5 s) | **0.7217** (5.6 s) | 0.6960 (465.0 s) | 0.6649 (3.6 s) |

*Note on speed & scope:* `Meniscus` runs in **3.6 s mean** (**131× faster than `scVI`** and faster than `Scanpy scaled + Harmony` at `5.6 s`) while simultaneously performing ambient RNA decontamination, doublet detection, and dispersion estimation; `PCA + Harmony` and `scVI` perform only latent integration. See *Honest Limitations* below regarding extreme cross-protocol (`cells` vs `nuclei`) and 16-batch atlases.

- **Composition-Safe Online `transform()`:** Fitting on `pbmc_scvi` batch 0 and projecting unseen batch 1 achieves **96.73% kNN label-transfer accuracy in 20.1 ms** using the default composition-safe projection (`unseen_batch=False`; `96.88%` with `unseen_batch=True`), and **100.00% accuracy** when querying a single pure cell type (B cells only) with strictly **`0.0` reference drift**.
- **Compositional-Shift & Batch-Unique Safety:** Removing all B cells from batch 1 in `pbmc_scvi` retains **99.90% 15-NN purity** for batch-unique B cells. On a zero-batch-effect compositional-shift test where batch 1 holds only half of one cell type, batch-1 cells achieve `0.388` cross-batch neighbor mixing (ideal `0.50`) and `1.000` cell-type purity.

#### 50% Binomial Molecule-Thinning Denoising

| Dataset (Gene Set) | Split | Metric | Raw | `MAGIC`-style (2-step) | `scVI` | **`Meniscus`** |
|---|---|---|---:|---:|---:|---:|
| `pbmc_scvi` (genes $\ge 10$ counts) | Dev | Held-out Poisson Dev (↓) | 1.7179 | 0.3374 | 0.3416 | **0.3332** |
| `pbmc_scvi` (top 1,000 genes) | Dev | Mean Cell / Gene Pearson (↑) | 0.8907 / 0.1893 | **0.9290** / 0.3326 | 0.9280 / 0.3208 | 0.9260 / **0.3442** |
| `heart_atlas_scvi` (top 4,000 genes) | **Blind** | Held-out Poisson Dev (↓) | 2.4638 | 0.4829 | 0.4855 | **0.4732** |
| `heart_atlas_scvi` (top 1,000 genes) | **Blind** | Mean Cell / Gene Pearson (↑) | 0.9570 / 0.5856 | 0.9550 / 0.6575 | 0.9575 / 0.6508 | **0.9629 / 0.6734** |

Rare-population marker preservation on 0.73% Megakaryocytes (`88` cells in `pbmc_scvi`): top-5 marker AUROC improves from `0.5635` (raw thinned) to **`0.7272`**.

---

### 3. Scalability: Real-Density 10x PBMC & Synthetic Benchmarks

#### Real-Density Stacked 10x Genomics PBMC-10k v3 (`2,109 nnz/cell`, 23,036 genes, NVIDIA H100 80 GB)

| Cells × Genes | Nonzeros (`nnz`) | `Meniscus` GPU | Peak VRAM | `transform(1k)` |
|---|---:|---:|---:|---:|
| 11,769 × 23,036 | 24.8M | **2.99 s** | 9.26 GB | 23.4 ms |
| 47,076 × 23,036 | 99.3M | **7.02 s** | 16.59 GB | 24.3 ms |
| 105,921 × 23,036 | 223.4M | **13.65 s** | 18.74 GB | 27.9 ms |
| 247,149 × 23,036 | 521.3M | **27.09 s** | 25.88 GB | 30.1 ms |
| **411,915 × 23,036** | **868.9M** | **56.34 s** | **56.21 GB** | **35.7 ms** |

#### Synthetic Low-Density 20,000-Gene Matrices (GPU H100 & CPU)

| Cells × Genes | Density (`nnz/cell`) | Total `nnz` | `Meniscus` GPU | Peak VRAM | `Meniscus` CPU |
|---|---:|---:|---:|---:|---:|
| 10,000 × 20,000 | 278 / cell | 2.78M | 0.80 s | 0.86 GB | 3.9 s |
| 50,000 × 20,000 | 278 / cell | 13.9M | 2.39 s | 2.50 GB | 31.5 s |
| 250,000 × 20,000 | 190 / cell | 47.6M | 4.48 s | 3.86 GB | — |
| 1,000,000 × 20,000 | 116 / cell | 116.4M | 12.39 s | 9.00 GB | — |

---

## Complete Constant Audit Table

`Meniscus` exposes zero user-facing algorithmic tuning knobs, relying on fixed data-driven rules and bounded numerical stabilizers documented below:

| Module | Constants / Bounds | Role & Justification |
|---|---|---|
| PCR factor (`_spectral.py`) | `q25` Fano quantile; `>=10` cells, `>=20` counts, `>=20` genes | Low-variance housekeeping quartile measuring technical PCR amplification. |
| Spectral rank (`_spectral.py`) | 1-draw sparse Poisson null (`25` power iters, `n_null=60k` MP rescale above `150M` nnz); `K* in [2, 128]`; probe start `64` (`+16` oversample); `1.05x` fallback if ceiling hit; `3` power iters on Pass 2 | Random-matrix spectral bulk cutoff with bounded memory ceiling; Gavish–Donoho shrinkage applied on Pass 1 clustering only (raw NB singular values on Pass 2 `Z`). |
| NB zero basis (`_spectral.py`) | Rank `R = 8` SVD on `128x128` grid; `log_L` pad `[-1.5, +1.5]`, `log_r` clamp `[-22, max+0.5]` | Separable zero-entry NB deviance approximation (`<1.5e-4` relative Frobenius error on-grid). |
| Conditional EB dispersion (`_spectral.py`) | `M_micro = round(0.4*sqrt(N))` in `[2, 48]`; `theta_g in [1, 1000]`; `alpha` valid `(1e-4, 50)`, prior clamp `[-5, 2]`, `tau2 in [0.05, 1.5]` | Prevents extreme dispersion estimates on low-count or bursty genes. |
| Ambient (`_ambient.py`, `model.py`) | `JSD = 0.08` nats on top `3000` genes; empty barcode cutoff `<= 100` UMIs; `>=10` cells/lineage, `>=15` counts/gene; `10x` (de novo) / `3x` (empty) contrast mask; `0.35` weighted quantile init; caps `a_bar <= 0.25*mean_L`, `a_i <= 0.35*L_i`; `bic_pen + 1.5` silence log-odds; `eff_th` cap `2.0`; shrinkage `den/(den+20)`; prior precision `2.0`; `6` EM / `10` lysis / `4` Newton iters; SVD refresh if `median(rho) > 0.003` | Separates distinct lineages from within-lineage variation and guards against over-subtraction on homogeneous samples. |
| Doublets (`_doublet.py`) | `Nb >= 30`; `n_syn = clip(2*Nb, 1000, 40000)`; reference pool cap `40000`; `k_nn = clip(round(sqrt(Nb)), 15, 60)`, `k_comb = 3*k_nn`, bandwidth at `k_comb//2`; `eps = 0.5`; `MAD >= 0.15`; tail quantile `1 - pi_d/4` on `pi_d in [0.005, 0.45]`; singlet weight floor `0.05`; `2` PU passes | Non-parametric joint `(Z_NB, log L)` density ratio with bounded $O(N)$ scaling and exact self-match masking. |
| Alignment (`_alignment.py`) | `M_al = clip(round(0.6*sqrt(N)), 16, 100)` (`<= N//25`); `sigma in [0.06, 0.22]`; diversity penalty `1.5*log((E+1)/(O+1))` clamped `[0.15, 6.0]`; `eff_B` gate ramp `[1.15, 1.50]`; `O/(O+5)` & `O/(O+1)` shrinkage; `8` rounds (`3` on Pass 1) | Harmony-inspired soft-cluster alignment gated against single-batch lineages. |
| Denoising (`_denoising.py`) | `k_den = clip(round(0.35*sqrt(N)), 15, 50)`, bandwidth at `max(4, k_den//3)`; 2-step diffusion; Dirichlet prior `alpha_0 = median(L)` | Local manifold smoothing with minimal empirical-Bayes pseudocount to prevent hard-zero deviance blowups. |

---

## Honest Limitations & Tradeoffs

1. **Extreme Multi-Protocol / Many-Batch Atlases (`Lung_atlas_public`, `heart_atlas_scvi`):** Switching from per-batch centering to global `p_glob` centering eliminates artificial batch effects under compositional shifts (`0.388` cross-batch mixing vs `0.000` previously), at the cost of weaker cross-batch alignment on extreme 16-batch (`Lung_atlas_public`, `0.528` vs uncorrected `Scanpy scaled` `0.568`) and mixed cells-vs-nuclei (`heart_atlas_scvi`, `0.544` vs `0.624`) atlases, where `Meniscus` ranks last of five methods and its blind 3-atlas mean (`0.589`) sits below uncorrected `Scanpy (scaled)` (`0.595`), `scVI` (`0.687`), and `PCA + Harmony` (`0.692`). On the four development atlases, `Meniscus` beats `scVI` on `pbmc_scvi` (`0.823` vs `0.726`) and `human_pancreas` (`0.698` vs `0.675`) while trailing `scVI` by ~2 points on `retina_scvi` (`0.743` vs `0.762`), `Immune_ALL_human` (`0.623` vs `0.647`), and blind `spleen_lymph_scvi` (`0.696` vs `0.716`).
2. **Ambient Removal vs Cluster-Level `SoupX`:** Against fair oracle-cluster `SoupX` allocation, `Meniscus` matches or beats `SoupX` on `hgmm_1k_v3` (`81.0%` vs `77.1%`) and `pbmc_10k_v3` (`86.4%` vs `88.1%`) and achieves `82.8%` de novo on `hgmm_10k_v3` without empty droplets, while on small 1,011-cell blind `heart_1k_v3`, ambient cleanup varies with clustering seed (seeds 0–4: `39.3%–99.6%`, median `99.6%` with empty droplets; `36.9%–75.0%`, median `69.7%` de novo vs oracle `SoupX` `70.8%`), and on `hgmm_10k_v3` with empty droplets (`35.8%`, where raw `<=100`-UMI barcodes have skewed species proportions relative to cellular soup). Per-cell ambient load is capped at `35%`, so datasets with `>35%` true ambient soup will be under-cleaned.
3. **Doublet Calibration & Barnyard Ground Truth:** Although `Meniscus` beats `Scrublet` on 12 of 16 real datasets in AUROC and AUPRC and raises mean automatic-threshold F1 from `0.236` to `0.398`, its predicted doublet rates under-call labeled rates on high-prevalence datasets (`mkidney-ch` `37.3%`, `HMEC-rep-MULTI` `31.0%`, `cline-ch` `18.4%`), and Brier score can trail a constant prevalence baseline on low-separability sets (`cline-ch`, `mkidney-ch`, `J293t-dm`). On barnyards (`hm-6k`, `hm-12k`), `Scrublet` achieves higher AUPRC (`0.88–0.95` vs `0.57–0.58`), likely because barnyard labels treat homotypic doublets as negative while `Meniscus` scores both composition and library size.
4. **Poisson Null Calibration Under Pure Overdispersed Noise:** The Pass-1 rank null assumes Poisson noise; on structure-free strongly overdispersed NB noise (`theta <= 5`), `K*` can exceed the true rank of 0. On real single cell lines, doublet false-positive rates remain low (`0.2%–2.2%`).
5. **CUDA Non-Determinism & Dense Denoising Memory:** CPU runs are deterministic at a fixed `seed`; GPU runs exhibit minor floating-point atomic non-determinism across runs (e.g., `HMEC-orig-MULTI` F1 `0.20–0.25` and `heart_atlas_scvi` scIB within `~0.02` across reruns at fixed seed). `model.denoise()` builds intermediate float64 `N x G` arrays; for `N > 50,000`, pass `return_sparse_operator=True`.

---

## Citation

If you use `Meniscus` in your work, please cite `CITATION.cff` (Alexander Tarashansky, OpenEvidence, 2026).

## License

MIT License. See `LICENSE`.
