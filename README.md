# Meniscus

[![Paper PDF (v0.2.0 preprint)](https://img.shields.io/badge/Paper-PDF%20(v0.2.0)-b31b1b.svg)](https://github.com/openevidence/meniscus/blob/main/paper/MENISCUS.pdf)

**Unified count-physics preprocessing for single-cell RNA sequencing with zero tuning knobs.**

https://github.com/user-attachments/assets/2ae559bc-5c40-446b-aaaa-2be35377599a

*Meniscus — Two droplets (4:50 explainer; [full 1080p60 master MP4](https://github.com/openevidence/meniscus/releases/download/v0.4.0/MENISCUS_explainer_1080p60.mp4)).*

`Meniscus` replaces the fragmented four-tool single-cell preprocessing chain — `SoupX`/`CellBender` (ambient RNA decontamination), `Scrublet`/`DoubletFinder` (doublet detection), `normalize_total -> log1p -> HVG -> PCA` (heuristic variance transformation), and `scVI`/`Harmony`/`MAGIC` (latent integration and count denoising) — with **one unified Negative Binomial count-physics model** that runs in seconds on CPU or GPU and scales to **412,000 real-density 10x cells (`869M` nonzeros, 23,036 active genes) in 59 seconds (`45.40 GB VRAM`)** and **1,000,000 synthetic sparse cells in 20 seconds (`6.48 GB VRAM`)** on a single NVIDIA H100 80 GB GPU.

<p align="center">
  <img src="figures/fig1_architecture_and_scaling.png" alt="Meniscus Architecture and Scaling" width="100%">
</p>

## Why Meniscus

1. **Zero tuning knobs (fixed dimensionless constants documented openly below):** Every dataset-dependent choice — effective molecule scaling (`phi_b`), gene weighting, intrinsic spectral dimension (`K* in [2, 50]`), doublet prevalence and posterior probabilities (`P(doublet)`), lineage granularity, ambient soup rates (`rho_i`), batch-alignment ridge penalties, and denoising shrinkage — is inferred directly from raw count physics rather than tuned per dataset. No `n_top_genes = 2000`, `n_pcs = 50`, manual doublet threshold, or hand-supplied cluster labels.
2. **Exact sparse count physics (`O(nnz)`):** Uses the Anscombe–Bartlett Negative Binomial variance-stabilizing rate transform (`0 -> 0` identically, zero dense materialization), a physical concave noise-variance baseline `v_noise(cm) = cm / (a + b * cm)` with smooth logistic excess-dispersion weights `sigmoid(2.5 * (z_disp - 1.5))`, and a 3-draw exact Gamma–Poisson Negative Binomial parallel-analysis null (`Sn[0]` for axis 0, `Sn[1]` for axes `k >= 1`).
3. **One protocol-agnostic representation:** Automatically estimates per-batch PCR amplification (`phi_b = max(1, Fano_q25(b))`, smoothly shrunk toward `1.0` for small batches), unifying 10x/Drop-seq/inDrop UMI protocols (`phi_b ~ 1.0–1.5`) and full-length Smart-seq2/CEL-Seq2 read-count protocols (`phi_b ~ 5–50`) on one common molecule scale.
4. **Concave fixed-point PU doublet detection (no `K_raw` skip, no multi-tier fallback):** Combines local neighborhood library-size excess, coupon-collector gene-detection richness (`log(n_genes) - quad(log L)`), and a positive Wilks 2-lineage Poisson mixture log-likelihood ratio (`log1p(max(0, LL2 - LL1) / sqrt(L))`) inside a single Knaster–Tarski concave fixed-point calibrator (`pi = mean(min(1, pi * r))`) gated smoothly by scale-invariant unit-sphere separation `sep_sp` (which removes first-order radial variance contraction on homogeneous NB noise across `L = 1,000` through `L = 5,000` UMIs/cell; see Honest Limitations #2 for rare wide-depth outliers).
5. **Outlier-proof Hurdle-NB ambient decontamination:** Merges micro-states via equal-weight JSD excess above a finite-sample chi-squared null plus a `0.025` nats floor, pairs the exact raw-count Poisson–Jensen binary-detection likelihood (`1 - exp(-phi_b * lam_amb)`) smoothly with the saturated NB count likelihood (`q_amb^2 * ll_cnt`) so stray outlier droplets cannot hijack small tissue clusters, averages empty-droplet and de novo lysis profiles via Quasi-Poisson BIC when empty droplets are provided, and applies exact Law-of-Total-Expectation thinning (`0 -> 0` identically, `X_clean <= X`).
6. **Batch-entropy-normalized alignment & strictly local denoising:** Scales the cross-batch KL diversity penalty inversely with batch entropy (`theta_eff(B) = 2 / max(log2(B), 1)`), preserving biological fidelity on 16-batch atlases without over-mixing, and denoises counts with a strictly local two-step adaptive-manifold prior (`X_nbr / L_nbr`) that never bleeds global batch bulk across lineages or species.
7. **Zero-drift inductive `transform()`:** Projects new batches or single-cell-type queries onto the frozen count-physics basis in milliseconds with `0.0` reference drift and no batch-composition shift.

---

## Installation

```bash
pip install meniscus-sc
```

Or install from source:

```bash
git clone https://github.com/openevidence/meniscus.git
cd meniscus
pip install -e .
```

**Requirements:** Python `>= 3.10`, `numpy`, `scipy`, `torch` (CPU or CUDA). Optional: `anndata` for `AnnData` drop-in support.

---

## Quick Start

### 1. Drop-in `AnnData` API

```python
import scanpy as sc
from meniscus import Meniscus

adata = sc.read_h5ad("my_counts.h5ad")
raw_adata = sc.read_10x_h5("raw_feature_bc_matrix.h5")  # optional, for empty droplets
adata.var_names_make_unique()
raw_adata.var_names_make_unique()

model = Meniscus(device="auto", seed=0)
model.fit_transform(
    adata,
    batch_key="batch",           # optional: omit for single-batch datasets
    empty_adata=raw_adata,       # optional: omit for fully de novo decontamination
    copy=False,
)

# Outputs written directly to adata:
#   adata.obsm["X_meniscus"]                 -> (N, K*) integrated latent space (ready for UMAP/Leiden)
#   adata.layers["meniscus_clean"]           -> sparse CSR ambient-decontaminated counts (0 -> 0)
#   adata.obs["meniscus_doublet_prob"]       -> calibrated doublet probability in [0, 1]
#   adata.obs["meniscus_predicted_doublet"]  -> boolean doublet call (prob >= 0.5)
#   adata.obs["meniscus_ambient_fraction"]   -> per-cell ambient RNA fraction
```

### 2. Zero-Drift Query Projection & Count Denoising

```python
# Project unseen query cells (single cell type or new batch) onto the frozen reference:
# writes query_adata.obsm["X_meniscus"] and query_adata.obs["meniscus_ood_distance"]
model.transform(query_adata, copy=False)

# Empirical-Bayes manifold-denoised expression rates (batch-aware, dense N x G):
X_denoised = model.denoise(adata.layers["meniscus_clean"], batch_idx=adata.obs["batch"])
```

### 3. Direct SciPy Sparse Matrix API

```python
from meniscus import Meniscus

model = Meniscus(device="auto", seed=0)
out = model.fit_transform(X_csr, batch_idx=batch_labels, empty_profile=empty_gene_counts)
Z = out["Z"]
X_clean = out["X_clean"]
doublet_prob = out["doublet_prob"]
rho = out["ambient_fraction"]
```

---

## Benchmarks

All `Meniscus` v0.5.0 numbers below were produced in a single end-to-end benchmark pass of the installed `meniscus-sc` v0.5.0 package on an NVIDIA H100 80 GB GPU (`benchmarks/benchmark_results.json`); incumbent baselines (`SoupX`, `Scrublet`, `Scanpy`, `PCA + Harmony`, `scVI`, `MAGIC-style`) are fixed reference measurements carried across releases on the identical datasets and preprocessing definitions. Every UMAP panel in Figures 2–3 plots **100% of cells** with zero subsampling using `umap-learn` (`init="pca"`). Datasets are partitioned into **Development** (used during method design) and **Held-Out** (separate evaluation benchmarks across releases).

### 1. Ambient RNA Decontamination (4 Real 10x Datasets + 1-Type Control)

`SoupX` is run in its strongest cluster-level configuration using Leiden clusters and oracle marker-set contamination estimation (`autoEstCont` / `calculateContaminationFraction`); `Meniscus` uses zero manual markers or clustering parameters and runs identically with or without empty droplets.

| Dataset | Split | `SoupX` (cluster-level, oracle `rho`) | `Meniscus` (with empty) | `Meniscus` (de novo) | `Meniscus` GPU Time |
|---|---|---:|---:|---:|---:|
| `hgmm_1k_v3` (1,046 cells, human/mouse) | Dev | 77.1% (99.5% ret) | **85.1%** (99.6% ret) | **85.0%** (99.6% ret) | 1.06 / 0.77 s |
| `pbmc_10k_v3` (11,769 cells, PBMC) | Dev | 88.1% (99.3% ret) | **92.7%** (98.0% ret) | 82.2% (98.4% ret) | 6.03 / 6.29 s |
| `hgmm_10k_v3` (11,456 cells, human/mouse) | Held-Out | 85.4% (97.9% ret) | **86.6%** (98.3% ret) | **87.5%** (98.4% ret) | 16.27 / 14.93 s |
| `heart_1k_v3` (1,011 cells, 5-seed median) | Held-Out | **70.8%** (99.9% ret) | 63.2% `[61.7–67.3%]` (99.8% ret) | 64.3% `[63.0–70.0%]` (99.8% ret) | 0.30–0.36 s |
| `HEK293T` 1-type negative control (496 cells) | Control | — | — | `med rho = 0.0187` | 0.29 s |

### 2. Doublet Detection (All 16 Experimental Xi & Li Datasets + Stress Test)

Evaluated across all 16 real experimental ground-truth doublet datasets (demuxlet, Cell Hashing, MULTI-seq, and barnyard) against `Scrublet`.

| Split | Method | Mean AUROC | Mean AUPRC | Mean `F1_auto` | Mean Brier | Mean Runtime |
|---|---|---:|---:|---:|---:|---:|
| **Development (8)** | `Scrublet` | 0.7497 | 0.4275 | 0.2038 | — | 16.27 s |
| **Development (8)** | **`Meniscus`** | **0.8049** | **0.5115** | **0.4986** | **0.0759** | **4.16 s** |
| **Held-Out (8)** | `Scrublet` | 0.7550 | 0.4741 | 0.2688 | 0.1128 | 21.72 s |
| **Held-Out (8)** | **`Meniscus`** | **0.8048** | **0.5670** | **0.5105** | **0.0942** | **4.04 s** |
| **All 16 Datasets** | `Scrublet` | 0.7524 | 0.4508 | 0.2363 | — | 19.00 s |
| **All 16 Datasets** | **`Meniscus`** | **0.8048** (`14/16` wins) | **0.5392** (`15/16` wins) | **0.5045** (`14/16` wins, **`2.14x`**) | **0.0850** | **4.10 s (`4.6x` faster)** |

Per-dataset breakdown (`AUROC / AUPRC / F1_auto`):
- **Development:** `HMEC-orig-MULTI` `0.794 / 0.508 / 0.513`, `cline-ch` `0.608 / 0.416 / 0.298`, `hm-6k` `0.993 / 0.757 / 0.676`, `nuc-MULTI` `0.795 / 0.447 / 0.407`, `pbmc-1A-dm` `0.850 / 0.463 / 0.507`, `pbmc-1C-dm` `0.830 / 0.481 / 0.552`, `pbmc-ch` `0.838 / 0.606 / 0.584`, `pdx-MULTI` `0.731 / 0.414 / 0.453`.
- **Held-Out:** `HEK-HMEC-MULTI` `0.815 / 0.510 / 0.533`, `HMEC-rep-MULTI` `0.726 / 0.585 / 0.326`, `J293t-dm` `0.519 / 0.219 / 0.218`, `hm-12k` `0.993 / 0.918 / 0.756`, `mkidney-ch` `0.726 / 0.612 / 0.447`, `pbmc-1B-dm` `0.809 / 0.383 / 0.421`, `pbmc-2ctrl-dm` `0.924 / 0.666 / 0.688`, `pbmc-2stim-dm` `0.926 / 0.642 / 0.695`.
- **Closely-related doublets & `2x`-RNA cycling-singlet stress test:** `Meniscus` AUROC **0.890** / AUPRC **0.195** / `F1_auto` **0.125** / `2x`-RNA cycling-singlet FPR **5.0%** (vs `Scrublet` `0.848 / 0.181 / 0.004 / 1.0%`).

<p align="center">
  <img src="figures/fig2_ambient_and_doublets.png" alt="Meniscus Ambient Decontamination and Doublet Detection" width="100%">
</p>

### 3. Multi-Batch Latent Integration (7 Multi-Batch scIB Atlases)

Benchmarked with `scib-metrics` (60% Bio conservation + 40% Batch correction) against textbook `Scanpy` (`normalize_total(1e4) -> log1p -> HVG(2000) -> PCA(50)`, both unscaled and scaled `max_value=10`), `PCA + Harmony`, and `scVI` (`n_latent=30`, GPU).

| Atlas | Split | `Scanpy` (unscaled) | `Scanpy` (scaled) | `PCA + Harmony` | `scVI` (GPU) | **`Meniscus` (GPU)** |
|---|---|---:|---:|---:|---:|---:|
| `pbmc_scvi` (12.0k, 2 batches) | Dev | 0.6917 (1.2 s) | 0.7276 (4.6 s) | 0.8015 (4.0 s) | 0.7256 (314 s) | **0.8192** (2.9 s) |
| `retina_scvi` (19.8k, 2 batches) | Dev | 0.5567 (1.0 s) | 0.6571 (6.5 s) | 0.7823 (6.1 s) | 0.7620 (495 s) | **0.8209** (7.3 s) |
| `human_pancreas` (16.4k, 9 batches, UMI+SS2) | Dev | 0.5489 (2.0 s) | 0.5709 (4.1 s) | 0.7249 (4.6 s) | 0.6753 (422 s) | **0.7528** (8.7 s) |
| `Immune_ALL_human` (33.5k, 10 batches) | Dev | 0.5119 (8.8 s) | 0.5663 (13.2 s) | 0.6672 (7.7 s) | 0.6474 (513 s) | **0.7146** (9.4 s) |
| **Development Mean (4 Atlases)** | **Dev** | **0.5773** (3.2 s) | **0.6305** (7.1 s) | **0.7440** (5.6 s) | **0.7026** (436 s) | **0.7769** (7.1 s) |
| `Lung_atlas_public` (32.5k, 16 batches) | Held-Out | 0.5506 (2.4 s) | 0.5683 (7.0 s) | 0.6356 (6.3 s) | **0.6372** (519 s) | 0.6343 (`#1` Bio **0.6849**, 11.6 s) |
| `heart_atlas_scvi` (18.6k, 4 batches) | Held-Out | 0.5790 (0.9 s) | 0.6242 (3.5 s) | 0.7009 (3.9 s) | 0.7081 (487 s) | **0.7517** (8.0 s) |
| `spleen_lymph_scvi` (30.5k, 4 batches) | Held-Out | 0.5347 (2.5 s) | 0.5918 (6.8 s) | 0.7396 (6.6 s) | 0.7164 (505 s) | **0.7438** (9.1 s) |
| **Held-Out Mean (3 Atlases)** | **Held-Out** | **0.5548** (1.9 s) | **0.5948** (5.7 s) | **0.6921** (5.6 s) | **0.6873** (504 s) | **0.7099** (9.6 s) |
| **All 7 Atlases Mean** | **All 7** | **0.5676** (2.7 s) | **0.6152** (6.5 s) | **0.7217** (5.6 s) | **0.6960** (465 s) | **0.7482** (8.1 s, **`57x` faster than `scVI`**) |

### 4. Count Denoising (50% Binomial Molecule Thinning + Cross-Species Safety)

| Dataset | Method | Held-Out Poisson Deviance (lower = better) | Cell-wise Pearson `r` | Gene-wise Pearson `r` |
|---|---|---:|---:|---:|
| `pbmc_scvi` (Dev) | Raw thinned | 1.7179 | 0.8907 | 0.1893 |
| `pbmc_scvi` (Dev) | `MAGIC`-style (2-step) | 0.3374 | 0.9290 | 0.3326 |
| `pbmc_scvi` (Dev) | `scVI` | 0.3415 | 0.9280 | 0.3208 |
| `pbmc_scvi` (Dev) | **`Meniscus`** | **0.3346** | **0.9323** | **0.3399** |
| `heart_atlas_scvi` (Held-Out) | Raw thinned | 2.4638 | 0.9570 | 0.5856 |
| `heart_atlas_scvi` (Held-Out) | `MAGIC`-style (2-step) | 0.4829 | 0.9550 | 0.6575 |
| `heart_atlas_scvi` (Held-Out) | `scVI` | 0.4855 | 0.9575 | 0.6508 |
| `heart_atlas_scvi` (Held-Out) | **`Meniscus`** | **0.4798** | **0.9627** | **0.6726** |

- **Rare population preservation:** On `pbmc_scvi` rare Megakaryocytes (`88` cells, `0.73%`), top-5 marker AUROC improves from `0.5635` (raw thinned) to **`0.7932`** after `Meniscus` denoising.
- **Cross-species soup safety (`hgmm_1k_v3` barnyard):** Human cells' mouse-transcript fraction is `0.203%` raw, **`0.196%`** after `denoise(X_raw)` (never inflates above raw), and **`0.021%`** after `denoise(X_clean)` (strictly local manifold prior eliminates global bulk bleed-through).

### 5. Safety Invariants, Multi-Depth NB Noise Controls (130 Seeds) & Scaling

- **Inductive `transform()`:** `96.8%` unseen-batch accuracy (`25.3 ms` per 4k cells), **`99.6%`** single-cell-type (B-cell-only) query accuracy, `ref_drift = 0.0`, and **`0.45%`** single-batch self-reprojection relative error.
- **Batch-unique & compositional-shift safety:** **`99.0%`** 15-NN purity on a batch-unique B-cell lineage; **`0.525`** cross-batch mixing under a `95:5 -> 5:95` compositional shift with **`1.00`** Type-0 purity.
- **130-Seed Multi-Depth NB Noise Benchmark Suite (`100` benchmark seeds at `N = 1,500, G = 800, L = 1,000` + `30` high-depth benchmark seeds at `L = 2,000–5,000`, `G = 1,000–2,000`; see Honest Limitations #2 for independent unseen-seed rates):**

| Noise Regime | Depth / Genes | Seeds | `K_raw == 0` | Max `K_raw` | Seeds `> 2%` False Doublets | Max False Doublet Rate |
|---|---|---:|---:|---:|---:|---:|
| `theta = 1`, constant depth | `L = 1,000, G = 800` | 20 | 100% (20/20) | 0 | 0% (0/20) | 0.00% |
| `theta = 5`, constant depth | `L = 1,000, G = 800` | 20 | 95% (19/20) | 1 | 0% (0/20) | 0.00% |
| `theta = 5, sigma_logL = 0.4` | `L = 1,000, G = 800` | 20 | 95% (19/20) | 2 | 0% (0/20) | 0.00% |
| `theta = 5, sigma_logL = 0.7` | `L = 1,000, G = 800` | 20 | 90% (18/20) | 1 | 0% (0/20) | 0.67% |
| `theta = 5, sigma_logL = 0.8` | `L = 1,000, G = 800` | 20 | 80% (16/20) | 1 | 5% (1/20) | 39.53% (mean 2.01%) |
| `theta = 5, sigma_logL = 0.7` (high depth) | `L = 2,000, G = 1,000` | 10 | 90% (9/10) | 1 | 0% (0/10) | 0.60% |
| `theta = 5, sigma_logL = 0.7` (high depth) | `L = 3,000, G = 1,500` | 10 | 90% (9/10) | 2 | 10% (1/10) | 2.20% (mean 0.49%) |
| `theta = 5, sigma_logL = 0.7` (high depth) | `L = 5,000, G = 2,000` | 10 | 90% (9/10) | 1 | 0% (0/10) | 0.13% |
| **Combined 130 Seeds** | **`L = 1,000–5,000`** | **130** | **91.5% (119/130)** | **2** | **1.5% (2/130)** | — |

- **Large-scale Poisson noise (`N = 60,000, G = 3,000`):** `K_raw = 0`, `0.0%` false doublets.
- **Real-Density 10x Scaling (Stacked `pbmc_10k_v3`, `2,109 nnz/cell`, 23,036 active genes, NVIDIA H100 80 GB):**

| Cells | Nonzeros | End-to-End `fit_transform` | Peak VRAM | `transform(1k)` |
|---:|---:|---:|---:|---:|
| 11,769 | 24.8M | 5.8 s | 8.96 GB | 52.6 ms |
| 47,076 | 99.3M | 11.6 s | 16.57 GB | 72.2 ms |
| 105,921 | 223.4M | 19.3 s | 19.41 GB | 54.7 ms |
| 247,149 | 521.3M | 36.6 s | 27.26 GB | 54.2 ms |
| **411,915** | **868.9M** | **59.1 s** | **45.40 GB** | **57.5 ms** |

- **Synthetic Sparse 20k-Gene Scaling (`278 -> 116 nnz/cell`):** GPU `10k -> 1,000,000` cells in **`2.9 s -> 20.0 s`** (`2.30 -> 6.48 GB VRAM`, `transform(1k) = 42.5 ms`); CPU `10k -> 50k` cells in `16.9 s -> 103.1 s`.

<p align="center">
  <img src="figures/fig3_integration_and_denoising.png" alt="Meniscus Integration, Denoising, and Safety Invariants" width="100%">
</p>

---

## Fixed Constants Audit

`Meniscus` exposes zero per-dataset tuning knobs, while retaining fixed dimensionless mathematical, statistical, and computational-scaling constants. Every fixed constant in `src/meniscus/` is documented openly here:

| Module | Constant(s) | Purpose |
|---|---|---|
| `_spectral.py` | `K* in [2, 50]`; `1.08x` parallel-analysis edge (`Sn[0]` axis 0, `Sn[1]` axes `k >= 1`); `n_draws = 3`; `n_null <= 15,000`; pass-1 `theta = 10`, `th_med in [2, 50]`, `theta_g in [1, 1000]`, null `theta in [1, 500]`; `+14` randomized SVD oversampling; `3` data / `10` null power iterations; `nz >= 3`; `rmad >= 0.1`; `sigmoid(2.5 * (z_disp - 1.5))`; median split + `q65` of `cm / v_win` & `35th`-pct left-tail MAD; EB prior shrinkage `n / (n + 10)` toward `(-2.3, 0.5)` with `mu in [-5, 2]`, `tau2 in [0.05, 1.5]`, `alpha in [1e-4, 50]`; `phi_b` Fano `q25` with `s_x >= 20` & shrinkage `(n_b / (n_b + 10)) * (n_val / (n_val + 10))`; null sketch rank `4` | Spectral rank bounds, 3-draw exact Gamma–Poisson NB parallel null, smooth continuous excess-dispersion weights, conditional EB dispersion, and PCR-factor stability. |
| `_doublet.py` | `n_passes = 2`; `n_syn = min(2N, 40k)` (unchanged for `N >= 500`); `N_ref <= 40,000`; `n_s_eval <= 4,000`; `k_nn = clamp(round(sqrt(N)), 15, 60)` for `N >= 16` else `max(3, N - 1)`; `k_comb_sp = min(3 * k_nn, max(3, (N_ref + n_syn) // 2))` (unchanged for `N >= 30`); Gaussian bandwidth `d_{k/2}`; Laplace pseudo-count `0.5`; `dL_mad >= 0.15`, `r_mad >= 0.05`; joint scaling `0.5 * sigma_1axis` (local depth) & `0.35 * sigma_1axis` (gene richness); Wilks LLR guard `Nb >= 25`, `M_raw = clamp(round(0.5 * sqrt(Nb)), 2, 32)`, pseudo-count `10.0 * p_bulk`, clamp `[0, 15]`; support floor `c_sup in [0.25, 1.0]`; 50/50 composition/joint ratio average; concave fixed-point `pi in [0, 0.45]` (`60` iters, `1e-6` tol); `0.5` call threshold; `w_sep = sep_sp^4 / (sep_sp^4 + 0.26^4)`; `singlet_w >= 0.05` | Synthetic droplet sampling, local-depth + richness joint k-NN, positive Wilks 2-lineage LLR, scale-invariant unit-sphere separation gate, and Knaster–Tarski concave fixed-point calibration. |
| `_ambient.py` | Equal-weight JSD merge (`g_tot >= 5`, `df + 3*sqrt(2*df)` null + `0.025` nats floor); `n_em = 6`; `w_gene = g / (g + 15)`; `w_lin = N / (N + 10)`; `pi_sil = (r_dep / (r_dep + 1.5))^2`; `q_sil` depletion factor `r_dep / (r_dep + 0.5)`; `eff_th = N * min(theta, 2)` (`>= 2`); `+1.5` log-odds prior + `0.5 * log(N + 1)` BIC; `a_bar` init `+0.05`; `a_mle = num / (den + 1.0)`; `w_sh = den / (den + 5.0)`; `0.85 * L` physical cap; `10` lysis-EM steps; `sigmoid(0.5 * dBIC)` empty/lysis averaging; `beta_e` ridge `5.0` toward `0.5` (`in [0, 1]`) with weights `obs/(obs+1) * mass/(mass+1e-3)`; `4` Newton steps with log-normal precision `2.0` | Micro-state lineage merging, Poisson–Jensen Hurdle-NB silent-gene posterior, Gamma–Poisson cluster shrinkage, Quasi-Poisson BIC profile averaging, and per-cell MAP ambient estimation. |
| `_alignment.py` | `Q98` norm clip; `n_restarts = 3`, `10` Lloyd steps; `M_al = clamp(round(N/30), 2, 100)`; `sigma = 0.1`; `theta_eff = 2 / max(log2(B), 1)`; `lam_b = max(1.0, 0.2 * n_b / M_al)`; `20` blocks x `4` sweeps; `n_rounds = 10` (`3` for pre-ambient alignment), early stop `rel_chg < 1e-3` after round `2` | Outlier-proof k-means++ micro-states and entropy-normalized block-coordinate ridge cross-batch alignment. |
| `_denoising.py` | `k_den = max(min(15, N), min(50, round(0.35 * sqrt(N))))`; `2`-step adaptive Gaussian kernel with bandwidth `d_{k_den // 3}` (`>= 4`) | Strictly local two-step adaptive-manifold Empirical-Bayes count denoising. |
| `model.py` | Pass-1 `K_fixed = 30`, `M_micro = clamp(round(0.5 * sqrt(N)), 2, 48)` (capped at `N // 25` in k-means); OOD `k = 15`; empty-droplet range `1 <= sum <= 100` (falls back to all rows if none fall in `1..100`) | Two-pass initialization, inductive OOD distance, and raw-matrix empty-droplet extraction. |

---

## Honest Limitations

1. **Small-N ambient heterogeneity, total UMI removal & 1-type control (`heart_1k_v3`, `pbmc_10k_v3`, `HEK293T`):** On `heart_1k_v3` (1,011 cells), `Meniscus` reaches a 5-seed median of `63.2%` empty / `64.3%` de novo off-lineage cardiomyocyte marker removal (`99.8%` median marker retention on seeds `0–4`; `~65.7% / 66.6%` removal at `~99.3%` marker retention across 10 seeds), remaining below oracle-parameter cluster-level `SoupX` (`70.8%`). Total dataset-wide UMI removal is `6.7–7.9%` on GPU (`7.1–9.4%` on CPU) for `pbmc_10k_v3` and `~10%` on `heart_1k_v3` (vs `SoupX` oracle `rho` of `1.8%` and `0.6%`), reflecting broader genome-wide soup shrinkage beyond the marker panels. On the homogeneous 496-cell `HEK293T` 1-type negative control, removing hard negative-control abstention vetoes yields residual `med rho = 0.0187` and `10.9%` doublet calls driven by biological sub-state variation in the cell line.
2. **Wide-depth NB noise tail on unseen seeds (`sigma_logL = 0.7–0.8`):** On the 130-seed benchmark suite above, `128 / 130` (`98.5%`) stay at `<= 2%` false doublets (`1/20` at `L = 1,000, sigma = 0.8` hits `39.5%`, and `1/10` at `L = 3,000, sigma = 0.7` hits `2.2%`; the single-seed `sigma = 0.8` control also flags `36.0%`). On independent unseen GPU noise seeds: `theta = 1`, `theta = 5` constant-depth, and `sigma = 0.4` remain `0 / 60 > 2%`, and high-depth `L = 2,000–5,000, sigma = 0.7` stays strongly controlled (`3 / 90 > 2%`, max `4.7%`, mean `0.4–0.5%`, vs `18 / 30` up to `23.7%` in v0.4.0); however, at lower depth (`L = 1,000, G = 800`), wide lognormal dispersion can still produce occasional outlier seeds above `w_sep` (`5 / 60 > 2%` up to `36.3%` at `sigma = 0.7`; `3 / 20 > 2%` up to `43.6%`, mean `5.2%` at `sigma = 0.8`). Across all regimes `K_raw` stays bounded (`0` on `80–100%` of seeds, max `2`).
3. **Homotypic / barnyard doublets & `HMEC-rep-MULTI` run sensitivity:** Homotypic doublets (`J293t-dm` AUROC `0.519`, `cline-ch` `0.608`) remain harder than heterotypic doublets (`pbmc-2stim-dm` `0.926`, `hm-12k` `0.993`), and `Scrublet` still leads on `hm-6k` (AUPRC `0.952` vs `0.757`, `F1_auto` `0.896` vs `0.676`) and `hm-12k` `F1_auto` (`0.796` vs `0.756`). On `HMEC-orig-MULTI`, 5-seed `F1_auto` is highly stable (`0.512–0.527`, range `0.0148`); on the high-prevalence (`31.0%`) weakly separated `HMEC-rep-MULTI` dataset (`sep_sp` near the `0.26` half-point), `F1_auto` varies across both seeds (`0.168–0.395`, range `0.227`, zero `0.000` collapses) and same-seed GPU reruns (`0.21–0.33`, shifting all-16 mean `F1_auto` between `~0.500` and `0.505`). Because doublets are scored before ambient decontamination, very high ambient soup (`10–55%`) in a zero-doublet multi-species dataset can cause a few percent of singlets to be flagged as doublets. Only `1` of `16` real datasets (`mkidney-ch`, `37.3%` true rate) has a Brier score above a constant-prevalence baseline.
4. **Dense `denoise()` output:** While `fit_transform()` and `X_clean` are strictly sparse `O(nnz)`, `model.denoise(X)` returns a dense `(N, G)` float32 rate matrix; for very large datasets, slice cells in batches before calling `denoise()`.
5. **16-batch `Lung_atlas_public` tradeoff:** `Meniscus` achieves the highest Bio conservation (`0.6849`) on 16-batch `Lung_atlas_public`, while its overall score (`0.6343`) sits `0.001–0.003` behind `PCA + Harmony` (`0.6356`) and `scVI` (`0.6372`) due to conservative batch-entropy regularization preserving donor/site specificity.

---

## Citation

If you use `Meniscus` in your research, please cite:

```bibtex
@software{tarashansky2026meniscus,
  author  = {Tarashansky, Alexander},
  title   = {Meniscus: Unified Count-Physics Preprocessing for Single-Cell RNA Sequencing},
  year    = {2026},
  version = {0.5.2},
  url     = {https://github.com/openevidence/meniscus},
  license = {MIT}
}
```

## License

MIT License — Copyright (c) 2026 Alexander Tarashansky, OpenEvidence.
