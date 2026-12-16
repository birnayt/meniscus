# Meniscus

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](https://github.com/openevidence/meniscus/blob/main/paper/MENISCUS.pdf)

**Unified count-physics preprocessing for single-cell RNA sequencing with zero-tuning defaults.**

https://github.com/user-attachments/assets/2ae559bc-5c40-446b-aaaa-2be35377599a

*Meniscus v0.2.0 — Two droplets (4:50 explainer; [full 1080p60 master MP4](https://github.com/openevidence/meniscus/releases/download/v0.3.0/MENISCUS_explainer_1080p60.mp4)).*


`Meniscus` replaces the fragmented four-tool single-cell preprocessing chain — `SoupX`/`CellBender` (ambient RNA decontamination), `Scrublet`/`DoubletFinder` (doublet detection), `normalize_total -> log1p -> HVG -> PCA` (heuristic variance transformation), and `scVI`/`PCA + Harmony`/`MAGIC` (batch integration and count denoising) — with **one unified Negative Binomial count-physics model** that runs in **~3.4 seconds per atlas on GPU** (42 seconds on CPU for 50,000 synthetic sparse cells), scales to **412,000 stacked real-density 10x PBMC cells (869M nonzeros) in 57 seconds** (and 1,000,000 synthetic sparse cells in 16 seconds / 6.2 GB VRAM), and leads the 7-atlas scIB benchmark mean (**`0.735` vs `0.722` for `PCA + Harmony` and `0.696` for `scVI`**) while jointly removing ambient RNA, calling doublets (**`2.0×` higher `F1_auto` and `+7.6 pp` higher threshold-free AUPRC than `Scrublet`** across 16 real datasets), and providing Empirical-Bayes count denoising.

![Meniscus architecture, real-density and synthetic scaling, and 7-atlas scIB frontier](figures/fig1_architecture_and_scaling.png)

---

## Why Meniscus?

Conventional single-cell pipelines chain independent tools whose statistical assumptions conflict and whose errors propagate downstream:
- **Ambient RNA removal** typically needs raw empty droplets and either manual marker selection or slow deep generative training (`CellBender`), and degrades when low-UMI empty barcodes are compositionally skewed relative to cellular soup.
- **Doublet detection** (`Scrublet`) discards library-size physics, relies on heuristic `log1p`/HVG PCA, and uses a brittle bimodal histogram cutoff that frequently calls `0%` doublets on real demultiplexed datasets.
- **Heuristic `log1p` + `HVG-2000` + `PCA-50`** distorts low-count Poisson variance, hard-cuts gene counts at 2,000 regardless of tissue complexity, and leaves technical batch effects uncorrected.
- **Dedicated integrators (`scVI`, `Harmony`)** solve only latent alignment (`scVI` takes 5–9 minutes per atlas on GPU) and do not remove ambient RNA, score doublets, or denoise counts.

**Meniscus solves ambient decontamination, doublet calling, dispersion estimation, and batch-aware latent embedding in one pass** (with post-fit `denoise()` on the fitted model) from raw sparse UMI or read counts with zero per-dataset tuning knobs: no `log1p` transform, no `HVG=2000` cutoff, no manual doublet threshold, and automatic Negative-Binomial-null rank selection (`K*`).

---

## Installation

```bash
pip install meniscus-sc               # PyPI release
pip install -e ".[anndata]"           # editable install with AnnData support
pip install -e ".[dev]"               # includes pytest and scikit-learn for tests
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
p_dbl = adata.obs["meniscus_doublet_prob"]         # Doublet score-calibrated probability P(doublet | x_i)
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

Given a raw non-negative sparse count matrix $X \in \mathbb{Z}_{\ge 0}^{N \times G}$ (canonicalized via `sum_duplicates()`, with optional batch covariate $b_i \in \{1, \dots, B\}$ and optional empirical empty-droplet profile $p^{\text{amb}}$), Meniscus models every droplet under additive-multiplicative droplet physics:

$$X_{ig} \mid m_i \sim \text{NB}\!\left(\mu^{\text{endo}, (m_i)}_{ig} + a_i \, p^{\text{amb}}_{b_i, g},\; \theta_g\right), \qquad m_i \in \{1\text{ (singlet)},\; 2\text{ (doublet)}\}.$$

1. **Cross-Technology Physical PCR Unification ($\hat{\phi}_b$):** Estimates each batch's technical PCR amplification factor $\hat{\phi}_b = \max(1,\, \text{Fano}_{q25}(b))$ in $O(\text{nnz})$. On real atlases, UMI protocols (10x, Drop-seq, InDrop, CEL-Seq) measure $\hat{\phi}_b \approx 1.0\text{--}1.3$, whereas full-length read protocols (Smart-seq2, Fluidigm C1, SMARTer) measure $\hat{\phi}_b \approx 35\text{--}142$. Operating internally on effective molecule counts $\tilde{X}_{ig} = X_{ig} / \hat{\phi}_{b_i}$ unifies UMI and read-count assays without technology labels; cleaned counts and denoised rates are returned on the original input scale.
2. **Anscombe–Bartlett NB Variance-Stabilizing Rate Transform:** Applies the Negative Binomial variance-stabilizing integral (Bartlett 1947; Anscombe 1948) scaled to the dataset's median effective depth $\bar{L}$ and conditional median dispersion $\bar{\theta}$:
   $$T_{\text{NB}}(\tilde{X}_{ig}, L_i; \bar{\theta}) = 2\sqrt{\bar{\theta}}\;\operatorname{arsinh}\!\left(\sqrt{\frac{\bar{L}\,(\tilde{X}_{ig} / L_i)}{\bar{\theta}}}\right).$$
   This transform is strictly sparsity-preserving ($0 \mapsto 0$ identically, $O(\text{nnz})$ with zero zero-entry approximation error), recovers the Poisson square-root stabilizer $2\sqrt{y}$ at low positive counts, smoothly transitions to $\sqrt{\bar{\theta}}\log y$ at high counts, and substantially reduces library-size radial distortion on mixed cells-vs-nuclei atlases compared to raw NB deviance (note that on sparse 0/1 entries, $\mathbb{E}[T_{\text{NB}}]$ still scales with $\sqrt{L_i}$ under wide library-size variation; see Limitations).
3. **Within-Batch Excess Dispersion & Post-Selection Negative Binomial Null ($K^*$):** Computes globally centered gene means alongside pooled within-batch variances $v_{\text{win}, g}$ (suppressing pure batch-only technical genes without per-batch centering, which would manufacture artificial batch effects under compositional shifts). Retains genes exceeding $+1$ MAD above the smooth quadratic within-batch mean-variance trend or exceeding $1.5\times$ their 1-draw NB null variance, standardized by $1/\sqrt{v_{\text{tot}, g}}$. Calibrates the finite-sample noise bulk edge $\tau_{\text{null}}$ via a **post-selection 1-draw sparse Negative Binomial (Gamma–Poisson) null** passed through the identical gene-selection operator with exact Marchenko–Pastur rescaling $(\sqrt{N} + \sqrt{n_{\text{sel}}}) / (\sqrt{n_{\text{null}}} + \sqrt{n_{\text{sel,null}}})$, yielding $K_{\text{raw}} = 0$ on constant-depth structure-free NB noise from $N = 2{,}000$ through $N = 60{,}000$ ($\theta \in \{1, 5\}$) while selecting tissue-appropriate ranks ($K^* \in [2, 50]$) on real atlases via compact `int32` CSR + CSC-transpose SpMM (`8 bytes/nnz` each).
4. **Geometric-Mean Bayes PU Doublet Engine:** Constructs physical droplet sums $X_{\text{syn}} = X_{j_1} + X_{j_2}$ within each batch and projects them through the frozen linear Anscombe–NB operator ($O(\text{nnz}\cdot K^*)$). Combines the pure compositional density ratio $r_{\text{comp}}(z_i)$ and the joint $(z_i, \log L_i)$ density ratio $r_{\text{joint}}(u_i)$ via their geometric mean $\log r_i = \frac{1}{2}(\log r_{\text{comp}, i} + \log r_{\text{joint}, i})$ (rewarding heterotypic bridges sharply while retaining closely-related intra-lineage sensitivity, with exact self-match masking at all batch sizes). Solves the downward-crossing PU fixed point $\hat{\pi}_{d,b} \cdot Q_{1 - \hat{\pi}_{d,b}/2}(r_{\text{obs}}) = 1$ to obtain $d_i = \min(1, \hat{\pi}_{d,b} r_i)$.
5. **Outlier-Proof JSD-Merged Lineage Spike-and-Slab Ambient Decontamination:** Uses 98th-percentile norm-clipped `k-means++` micro-states merged by Jensen–Shannon divergence ($\text{JSD} \ge 0.08$ nats), identifies silent gene–lineage pairs via a 1-df NB BIC Spike-and-Slab EM, updates $p^{\text{amb}}_b$ by blending any supplied empty-droplet profile (fixed 200-UMI pseudo-count weight) with the observed off-lineage lysis mixture (automatically correcting skewed low-UMI empty barcodes), and returns exact sparsity-preserving Poisson-Gamma thinned counts ($0 \mapsto 0$ identically).
6. **GPU Block-Coordinate `Z_orig` Ridge-Intercept Alignment:** Aligns shared biological states across batches using block-coordinate soft cosine clustering (20 mini-blocks, eliminating synchronous oscillation; following Korsunsky et al., *Nature Methods* 2019), weighted by singlet responsibilities $(1 - d_i)$, with exact closed-form Ridge-Intercept linear correction evaluated strictly on `Z_orig` (zero drift accumulation, self-stopping at relative change `< 1e-3`). Because the ridge penalty applies only to batch offsets and never to the cluster intercept, any single-batch unique lineage automatically receives $\beta_{b,m} \equiv 0$ identically without ad-hoc diversity gates.
7. **Adaptive-Manifold Gamma–Poisson EB Denoising & Composition-Safe Online `transform()`:** Combines a 2-step adaptive-bandwidth Markov neighborhood in $Z$ with Dirichlet–Multinomial shrinkage and exact Gamma–Poisson conjugate posterior updating using each batch's persisted fitted amplification factor $\hat{\phi}_b$. By default (`unseen_batch=False`), `transform()` projects unseen cells through the frozen global operator without recentering on the query mean, preserving accuracy even on single-cell-type queries (`99.8%`) with strictly `0.0` reference drift.

---

## Benchmarks (Development + Held-Out Public Suites)

All Meniscus v0.3.0 numbers below come verbatim from **one unified run of the released `meniscus-sc` v0.3.0 package** (included in `benchmarks/benchmark_results.json`) against fair incumbent implementations: cluster-level `SoupX` soup allocation (using oracle species/lineage $\rho$), `scanpy.pp.scrublet`, textbook `Scanpy` (`normalize_total -> log1p -> HVG-2000 -> PCA-50`, both unscaled and `scale(max_value=10)`), `Scanpy (scaled) + Harmony` (`harmonypy` 0.0.10), `scVI` (`n_latent=30, early_stopping=True` on GPU), and 2-step `MAGIC`-style graph diffusion (incumbent rows are carried over from the identical dataset/protocol runs recorded in v0.2.0). **13 public benchmarks were held out from hyperparameter tuning** (never grid-searched; evaluated once on v0.1.0, re-evaluated on v0.2.0, and re-evaluated on v0.3.0 after v0.3.0's architectural upgrades targeted failure modes observed in v0.2.0).

### 1. Ambient RNA Decontamination & Doublet Detection

![Ambient decontamination and 16-dataset real doublet detection](figures/fig2_ambient_and_doublets.png)

#### Ambient RNA Decontamination (Dev + Held-Out)

| Dataset | Split | `SoupX` Cluster-Level* Removed (Retained) | `Meniscus` Empty Removed (Retained) | `Meniscus` De Novo Removed (Retained) | Meniscus Runtime |
|---|---|---:|---:|---:|---:|
| `hgmm_1k_v3` (10x barnyard) | Dev | 77.1% (99.5%) | **81.6%** (99.7%) | 81.1% (99.7%) | 0.4 s |
| `pbmc_10k_v3` (10x PBMC) | Dev | **88.1%** (99.3%) | 75.1% (98.8%) | 72.4% (98.9%) | 2.1–2.2 s |
| `1-cell-type control` (pure HEK293T) | Dev Neg Ctrl | — | — | **median $\hat{\rho} = 0.017$** | 0.3 s |
| `hgmm_10k_v3` (10x 10k barnyard) | **Held-Out** | 85.4% (97.9%) | 85.0% (98.5%) | **86.2%** (98.5%) | 4.2 s |
| `heart_1k_v3` (10x heart, 5-seed med / range) | **Held-Out** | **70.8%** (99.9%) | 32.2% (29.3–70.5%; 99.3% ret) | 35.3% (29.9–72.8%; 99.3% ret) | 0.2–0.3 s |

*`SoupX` Cluster-Level uses oracle species/marker clusters and oracle contamination fraction $\rho$, whereas `Meniscus` estimates lineages, $\rho_i$, and ambient profiles automatically with zero marker lists. Lysis-mixture blending raised held-out `hgmm_10k_v3` empty-droplet removal from `35.8%` (v0.2.0) to `85.0%` (v0.3.0), with `86.2%` de novo.*

#### Real Experimental Demultiplexed Doublets (All 16 Xi & Li Benchmarks: 8 Dev + 8 Held-Out)

| Split (Datasets) | Method | Mean AUROC | Mean AUPRC | Mean `F1_auto` | Mean Brier | Mean Runtime |
|---|---|---:|---:|---:|---:|---:|
| **Dev (8 real datasets)** | `Scrublet` | 0.7497 | 0.4275 | 0.2038 | — | 16.3 s |
| **Dev (8 real datasets)** | **`Meniscus`** | **0.8052** | **0.5253** | **0.4699** | **0.0737** | **1.7 s** |
| **Held-Out (8 real datasets)** | `Scrublet` | 0.7550 | 0.4741 | 0.2688 | — | 21.7 s |
| **Held-Out (8 real datasets)** | **`Meniscus`** | **0.7913** | **0.5277** | **0.4801** | **0.1042** | **1.5 s** |
| **All 16 Real Datasets Combined** | `Scrublet` | 0.7524 | 0.4508 | 0.2363 | — | 19.0 s |
| **All 16 Real Datasets Combined** | **`Meniscus`** | **0.7983** | **0.5265** | **0.4750** | **0.0890** | **1.6 s** |

`Meniscus` outperforms `Scrublet` on **14 of 16** real datasets in AUROC, **13 of 16** in threshold-free AUPRC (`0.5265` vs `0.4508`), and **12 of 16** in `F1_auto` (`0.4750` vs `0.2363`, where `Scrublet`'s automatic threshold calls 0% doublets on 3 datasets and `F1 = 0.0006` on a fourth) while running **11.8× faster** (including ambient, dispersion, and latent estimation). Barnyard AUPRC improved sharply from v0.2.0 (`hm-6k`: `0.578 -> 0.816`, AUROC `0.9959` vs Scrublet `0.9958`; held-out `hm-12k`: `0.573 -> 0.676`), and high-prevalence F1 jumped across `HMEC-orig-MULTI` (`0.208 -> 0.546`), held-out `HMEC-rep-MULTI` (`0.398 -> 0.517`), and held-out `HEK-HMEC-MULTI` (`0.067 -> 0.482`). On closely-related intra-lineage synthetic doublets (`CD4+CD8 T` & `CD14+CD16 Mono` with 200 synthetic 2×-RNA cycling singlets), `Meniscus` achieves **AUROC `0.919`** / **AUPRC `0.237`** / **`F1_auto` `0.057`** vs `Scrublet` `0.848` / `0.181` / `0.004`, with a `4.0%` false-positive rate on the synthetic cycling singlets (`1.0%` for `Scrublet`).

---

### 2. Cross-Batch Latent Representation (scIB), Online `transform()`, and Denoising

![Cross-batch integration, 7-atlas scIB breakdown, and count denoising](figures/fig3_integration_and_denoising.png)

#### Multi-Batch scIB Benchmarks (4 Dev + 3 Held-Out Atlases)

| Atlas (Cells, Batches) | Split | `Scanpy` Unscaled | `Scanpy` Scaled | `PCA + Harmony` | `scVI` (GPU) | **`Meniscus`** (GPU) |
|---|---|---:|---:|---:|---:|---:|
| `pbmc_scvi` (12.0k, 2b) | Dev | 0.6917 (1.2 s) | 0.7276 (4.6 s) | 0.8015 (4.0 s) | 0.7256 (313.6 s) | **0.8422** (1.3 s) |
| `retina_scvi` (19.8k, 2b) | Dev | 0.5567 (1.0 s) | 0.6571 (6.6 s) | 0.7823 (6.1 s) | 0.7620 (495.1 s) | **0.8058** (2.0 s) |
| `human_pancreas` (16.4k, 9 tech) | Dev | 0.5489 (2.0 s) | 0.5709 (4.1 s) | 0.7249 (4.6 s) | 0.6753 (422.2 s) | **0.7566** (4.8 s) |
| `Immune_ALL_human` (33.5k, 10b) | Dev | 0.5119 (8.8 s) | 0.5663 (13.2 s) | 0.6672 (7.7 s) | 0.6474 (512.5 s) | **0.6745** (4.5 s) |
| **Dev 4-Atlas Mean** | Dev | 0.5773 (3.2 s) | 0.6305 (7.1 s) | 0.7440 (5.6 s) | 0.7026 (435.8 s) | **0.7698** (3.1 s) |
| `Lung_atlas_public` (32.5k, 16b) | **Held-Out** | 0.5506 (2.4 s) | 0.5683 (7.0 s) | 0.6356 (6.3 s) | **0.6372** (519.4 s) | 0.5905 (4.8 s) |
| `heart_atlas_scvi` (18.6k, 4 src) | **Held-Out** | 0.5790 (0.9 s) | 0.6242 (3.5 s) | 0.7009 (3.9 s) | 0.7081 (487.3 s) | **0.7517** (2.5 s) |
| `spleen_lymph_scvi` (30.5k, 4b) | **Held-Out** | 0.5347 (2.5 s) | 0.5918 (6.8 s) | **0.7396** (6.6 s) | 0.7164 (505.2 s) | 0.7220 (3.8 s) |
| **Held-Out 3-Atlas Mean** | **Held-Out** | 0.5548 (1.9 s) | 0.5948 (5.7 s) | **0.6921** (5.6 s) | 0.6873 (504.0 s) | 0.6881 (3.7 s) |
| **All 7 Atlases Mean** | All | 0.5676 (2.7 s) | 0.6152 (6.5 s) | 0.7217 (5.6 s) | 0.6960 (465.0 s) | **0.7348** (3.4 s) |

*`Meniscus` leads the 7-atlas overall mean (**`0.7348`**, Bio `0.7370`, Batch `0.7315`) in **3.4 s mean** (**137× faster than `scVI`** and faster than `PCA + Harmony` at `5.6 s`), beating both `PCA + Harmony` and `scVI` on 5 of 7 atlases (all 4 Dev atlases plus held-out `heart_atlas_scvi` at `0.7517` with Bio `0.8397`) while simultaneously running ambient decontamination, doublet calling, and dispersion estimation.*

- **Composition-Safe Online `transform()`:** Fitting on `pbmc_scvi` batch 0 and projecting unseen batch 1 achieves **97.13% kNN label-transfer accuracy in 88.6 ms** using the default composition-safe projection (`unseen_batch=False`; `97.03%` with `unseen_batch=True`), and **99.82% accuracy** when querying a single pure cell type (B cells only) with strictly **`0.0` reference drift**.
- **Compositional-Shift, Batch-Unique & Constant-Depth Null Safety:** Removing all B cells from batch 1 in `pbmc_scvi` retains **99.19% 15-NN purity** for batch-unique B cells. On the zero-batch-effect compositional-shift test where batch 1 holds only half of one cell type, batch-1 cells achieve **`0.525` cross-batch neighbor mixing** (ideal `0.50`) and **`1.000` cell-type purity**. On constant-depth pure structure-free NB noise (`L = 1,000` at `N = 2,000`, `theta in {1, 5}` and `L = 300` at `N = 60,000`, `theta = 5`), the post-selection NB null returns **`K_raw = 0`** and **`0.0%` false doublet calls**.

#### 50% Binomial Molecule-Thinning Denoising

| Dataset (Gene Set) | Split | Metric | Raw | `MAGIC`-style (2-step) | `scVI` | **`Meniscus`** |
|---|---|---|---:|---:|---:|---:|
| `pbmc_scvi` (genes $\ge 10$ counts) | Dev | Held-out Poisson Dev (↓) | 1.7179 | 0.3374 | 0.3416 | **0.3323** |
| `pbmc_scvi` (top 1,000 genes) | Dev | Mean Cell / Gene Pearson (↑) | 0.8907 / 0.1893 | **0.9290** / 0.3326 | 0.9280 / 0.3208 | 0.9284 / **0.3432** |
| `heart_atlas_scvi` (top 4,000 genes) | **Held-Out** | Held-out Poisson Dev (↓) | 2.4638 | 0.4829 | 0.4855 | **0.4750** |
| `heart_atlas_scvi` (top 1,000 genes) | **Held-Out** | Mean Cell / Gene Pearson (↑) | 0.9570 / 0.5856 | 0.9550 / 0.6575 | 0.9575 / 0.6508 | **0.9644 / 0.6716** |

Rare-population marker preservation on 0.73% Megakaryocytes (`88` cells in `pbmc_scvi`): top-5 marker AUROC improves from `0.5635` (raw thinned) to **`0.7807`**.

---

### 3. Scalability: Real-Density Stacked 10x PBMC & Synthetic Benchmarks

#### Real-Density Stacked 10x Genomics PBMC-10k v3 (`2,109 nnz/cell`, 23,036 genes, 1×–35× stacked copies, NVIDIA Hopper 80 GB+ GPU)

| Cells × Genes | Nonzeros (`nnz`) | `Meniscus` GPU | Peak VRAM | `transform(1k)` |
|---|---:|---:|---:|---:|
| 11,769 × 23,036 | 24.8M | **2.28 s** | 9.05 GB | 63.6 ms |
| 47,076 × 23,036 | 99.3M | **7.67 s** | 16.37 GB | 55.2 ms |
| 105,921 × 23,036 | 223.4M | **15.18 s** | 18.33 GB | 57.1 ms |
| 247,149 × 23,036 | 521.3M | **33.88 s** | 35.64 GB | 62.3 ms |
| **411,915 × 23,036** | **868.9M** | **57.38 s** | **59.34 GB** | **64.7 ms** |

#### Synthetic Low-Density 20,000-Gene Matrices (NVIDIA Hopper GPU & CPU)

| Cells × Genes | Density (`nnz/cell`) | Total `nnz` | `Meniscus` GPU | Peak VRAM | `Meniscus` CPU |
|---|---:|---:|---:|---:|---:|
| 10,000 × 20,000 | 278 / cell | 2.78M | 0.83 s | 0.84 GB | 5.5 s |
| 50,000 × 20,000 | 278 / cell | 13.9M | 1.90 s | 2.40 GB | 41.6 s |
| 250,000 × 20,000 | 190 / cell | 47.6M | 5.26 s | 2.59 GB | — |
| 1,000,000 × 20,000 | 116 / cell | 116.4M | 15.86 s | **6.19 GB** | — |

---

## Constant Audit Table

`Meniscus` exposes zero user-facing algorithmic tuning knobs, relying on fixed count-physics rules and bounded numerical stabilizers documented below:

| Module | Constants / Bounds | Role & Justification |
|---|---|---|
| PCR factor (`_spectral.py`) | `q25` Fano quantile; `>=10` cells, `>=20` counts, `>=20` genes | Low-variance housekeeping quartile measuring technical PCR amplification. |
| Anscombe-NB & Gene Selection (`_spectral.py`) | Pass-1 `theta=10.0`, `K_fixed=30`; Pass-2 `theta_med in [2, 50]`; quadratic within-batch mean-variance trend (`z_disp > 1.0`, MAD floor `0.1`, fallback `z_disp > 0.0` if `<30` genes) OR `v_win > 1.5 * v_null`; `min_nz = 10` (fallback `3`, `<20` active fallback `nz > 0`) | NB variance stabilization with data-driven biological gene selection (zero `HVG=2000` cutoff, zero Chebyshev zero-entry approximation). |
| Post-Selection NB Null & Rank (`_spectral.py`) | 1-draw sparse Gamma-Poisson NB null (`n_null <= 30k`, `mr >= 0.04` dense-chunk threshold, null subspace rank `4`, `12` power iters, 2nd singular value bulk edge, exact MP rescaling `(sqrt(N)+sqrt(n_sel))/(sqrt(n_null)+sqrt(n_sel_n))`); `1.05x` threshold; `K* in [2, 50]`; `3` power iters (`+14` oversample) | True Negative Binomial spectral bulk cutoff (`K_raw = 0` on constant-depth NB noise from `N=2k` through `N=60k`). |
| Conditional EB Dispersion (`_spectral.py`) | `M_micro = round(0.4*sqrt(N))` in `[2, 48]`; `theta_g in [1, 1000]`; `alpha` valid `(1e-4, 50)`, prior clamp `[-5, 2]`, `tau2 in [0.05, 1.5]`, default log-alpha `-2.3` | Prevents extreme dispersion estimates on low-count or bursty genes. |
| Ambient (`_ambient.py`, `model.py`) | Q98 norm-clipped `k-means++` (`M_micro <= N//30`, 10 Lloyd iters); `JSD = 0.08` nats on top `3000` genes; empty barcode cutoff `<= 100` UMIs; `>=10` cells/lineage, `>=15` counts/gene; `10x` (de novo) / `3x` + `p_amb >= 2e-5` (empty) contrast mask (`>=3` genes, `p_amb > 1e-5`); `0.35` quantile init; caps `a_bar <= 0.25*mean_L`, `a_i <= 0.35*L_i`; `bic_pen + 1.5` silence log-odds; `eff_th` cap `2.0`; shrinkage `den/(den+20)`; empty-vs-lysis blend weight `tot/(tot+200)`; silent threshold `>0.3` (`>=5` genes, `tot_amb > 10`); capture regression `>=20` cells (`beta in [0,1]`, default `0.5`), prior precision `2.0`; `6` EM / `10` lysis / `4` Newton iters; single-batch SVD refresh if `median(rho) > 0.003` | Separates distinct lineages cleanly, corrects skewed empty droplets, and prevents over-subtraction on homogeneous samples. |
| Doublets (`_doublet.py`) | `Nb >= 30`; `n_syn = clip(2*Nb, 1000, 40000)`; reference pool cap `40000`; `k_nn = clip(round(sqrt(Nb)), 15, 60)`, `k_comb = 3*k_nn`, bandwidth at `k_comb//2`; `size_weight = 0.5`; `eps = 0.5`; `MAD >= 0.15`; `Q_{0.995} <= 1.0` null gate; downward-crossing `Q_{1 - pi/2}` (fallback `Q_{1 - pi/4}`) on `pi_d in [0.005, 0.45]`; singlet weight floor `0.05`; `2` PU passes | Geometric-mean Bayes density ratio combining compositional and joint `(Z, log L)` channels with exact self-match masking. |
| Alignment (`_alignment.py`) | `M_al = clip(round(N/30), 20, 100)` (`<= N//25`); `20` mini-blocks × `4` sweeps; `sigma = 0.1`; `theta = 2.0`; dynamic ridge `lam_b = max(1.0, 0.2*N_b/M_al)`; max `10` rounds (`3` on Pass 1), self-stopping at `rel_chg < 1e-3` | Block-coordinate Harmony-style `Z_orig` Ridge-Intercept alignment (`beta == 0` identically on single-batch lineages, zero ad-hoc `eff_B` threshold). |
| Denoising (`_denoising.py`) | `k_den = clip(round(0.35*sqrt(N)), 15, 50)`, bandwidth at `max(4, k_den//3)`; 2-step diffusion; Dirichlet prior `alpha_0 = median(L)` | Local manifold smoothing with minimal empirical-Bayes pseudocount on PCR-normalized molecule scale. |

---

## Honest Limitations & Tradeoffs

1. **Sparse Library-Size Sensitivity on Homogeneous Populations:** Although `Anscombe-NB` stabilizes NB rate variance on positive counts, for sparse 0/1 entries $\mathbb{E}[T_{\text{NB}}] \propto \sqrt{L_i}$. Consequently, on structure-free homogeneous single-type populations with wide lognormal depth variation ($\sigma_{\log L} \ge 0.4$), PC1 correlates strongly with library size and the size-aware doublet channel can flag `5%–36%` false doublets (whereas structured multi-type datasets stay at `0%` and real homogeneous cell lines flag `1.3%–6.1%`; the `0.0%` null control above holds at constant depth).
2. **16-Batch Lung Atlas (`Lung_atlas_public`):** While v0.3.0 raised held-out `Lung_atlas_public` from `0.528` to `0.5905` (beating `Scanpy unscaled` `0.551` and `Scanpy scaled` `0.568`) and lifted the held-out 3-atlas mean to `0.6881` (beating `scVI` `0.6873` and nearly matching `PCA + Harmony` `0.6921`), `Meniscus` still trails `PCA + Harmony` (`0.6356`) and `scVI` (`0.6372`) on `Lung_atlas_public` specifically, where its biological conservation (`0.596`) sits below unintegrated `Scanpy` (`0.663`).
3. **Ambient Removal Tradeoffs & v0.2.0 -> v0.3.0 Regressions (`pbmc_10k_v3`, `heart_1k_v3`, empty-profile weighting):** Blending supplied empty profiles with a fixed 200-UMI pseudo-count weight against the observed lysis mixture fixed skewed empty droplets on held-out `hgmm_10k_v3` (`35.8% -> 85.0%`, `86.2%` de novo), but (a) on large datasets the fixed 200-UMI weight lets the lysis mixture dominate the empirical empty profile, making `pbmc_10k_v3` with empties more conservative than v0.2.0 (`86.4% -> 75.1%` vs oracle-cluster `SoupX` `88.1%`), (b) on small 1,011-cell `heart_1k_v3`, Q98 `k-means++` seed variance leaves 3 of 5 seeds at `29.3%–32.2%` (5-seed median `32.2%` empty / `35.3%` de novo vs `99.6%` median in v0.2.0; 2 of 5 seeds reach `66.8%–70.5%`), (c) 1-type control median $\hat{\rho}$ rose from `0.007` to `0.017`, and (d) per-cell ambient load is capped at `35%`.
4. **High-Prevalence, Barnyard & Near-Chance Doublets:** While `Meniscus` v0.3.0 beats `Scrublet` on 14/16 AUROC, 13/16 AUPRC, and 12/16 `F1_auto` (`0.475` vs `0.236`) and narrowed the barnyard gap (`hm-6k` AUPRC `0.816`, `hm-12k` `0.676`), `Scrublet` still leads barnyard AUPRC (`0.952` / `0.884`) where ground-truth labels exclude homotypic doublets. `Meniscus` under-calls high-prevalence sets (`mkidney-ch`: `7.0%` vs `37.3%`; `cline-ch`: `3.0%` vs `18.4%`; `pdx-MULTI`: `5.1%` vs `12.8%`), has Brier score worse than a constant-prevalence guess on `mkidney-ch` and `pbmc-1B-dm`, is near chance on `J293t-dm` (`0.498` AUROC), and trades lower `F1_auto` on `pbmc-1A-dm` (`0.598 -> 0.319`) and `pbmc-1C-dm` (`0.625 -> 0.434`) relative to v0.2.0.
5. **Multi-Batch `transform()`, Rank Cap, CPU Speed & CUDA Variation:** `transform()` projects queries onto the frozen pre-alignment Anscombe–NB basis (exact for single-batch references without ambient refresh; when single-batch ambient refresh triggers, re-projected training cells have ~9% coordinate offset, and on multi-batch aligned references such as `heart_atlas_scvi`, ~40% coordinate offset while retaining `98.1%` kNN label accuracy). The `K* <= 50` ceiling binds on complex multi-protocol atlases (`human_pancreas`, `mkidney-ch`). CPU 50k synthetic fit time increased from `31.4 s` (v0.2.0) to `41.6 s` (v0.3.0) due to the two-channel geometric-mean doublet kNN. CPU runs are bit-deterministic at a fixed `seed`; on CUDA, repeated runs vary by `<= 0.01` F1 (`HMEC-orig-MULTI`: `0.5455–0.5500` across 3 runs). `model.denoise()` allocates intermediate float64 `N x G` arrays; for `N > 50,000`, pass `return_sparse_operator=True`.

---

## Citation

If you use `Meniscus` in your work, please cite `CITATION.cff` (Alexander Tarashansky, OpenEvidence, 2026).

## License

MIT License. See `LICENSE`.
