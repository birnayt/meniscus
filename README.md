# Meniscus

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](https://github.com/openevidence/meniscus/blob/main/paper/MENISCUS.pdf)

**Unified count-physics preprocessing for single-cell RNA sequencing with zero tuning knobs.**

https://github.com/user-attachments/assets/2ae559bc-5c40-446b-aaaa-2be35377599a

*Meniscus v0.2.0 — Two droplets (4:50 explainer; [full 1080p60 master MP4](https://github.com/openevidence/meniscus/releases/download/v0.4.0/MENISCUS_explainer_1080p60.mp4)).*


`Meniscus` replaces the fragmented four-tool single-cell preprocessing chain — `SoupX`/`CellBender` (ambient RNA decontamination), `Scrublet`/`DoubletFinder` (doublet detection), `normalize_total -> log1p -> HVG -> PCA` (heuristic variance transformation), and `scVI`/`Harmony`/`MAGIC` (latent integration and count denoising) — with **one unified Negative Binomial count-physics model** that runs in **seconds on GPU** (and 69 seconds on CPU for 50,000 synthetic sparse cells), scaling up to **411,915 stacked real-density 10x PBMC cells (868.9M nonzeros, 23,036 active genes) in 53.6 seconds (45.4 GB VRAM)** and **1,000,000 synthetic sparse cells in 18.0 seconds (6.1 GB VRAM)** on an NVIDIA H100 80 GB GPU.

![Meniscus architecture, real-density and synthetic scaling, and 7-atlas scIB trade-off](figures/fig1_architecture_and_scaling.png)

---

## Why Meniscus?

Conventional single-cell pipelines chain independent tools whose assumptions conflict and whose errors propagate downstream:
- **Ambient RNA removal** typically requires raw empty droplets and either manual marker selection or slow deep generative training (`CellBender`), and cannot run de novo when only filtered cell counts are available.
- **Doublet detection** (`Scrublet`) normalizes away the 2× library-size signal, projects onto heuristic `log1p`/HVG PCA, and relies on a bimodal histogram threshold that frequently calls zero doublets on real droplet data.
- **Standard embeddings** (`normalize_total -> log1p -> HVG(2000) -> PCA(50)`) rely on arbitrary `1e4` scale factors, fixed 2,000-gene cutoffs, and heuristic 50-PC truncation without modeling UMI vs. read-count PCR amplification or Negative Binomial overdispersion.
- **Deep integration models** (`scVI`) require 5–9 minutes of GPU training per atlas and cannot project a single-cell-type query without refitting or composition drift.

**`Meniscus` v0.4.0 solves all four problems inside one continuous, single-recipe count-physics framework:**
1. **Protocol-Agnostic PCR Amplification Unification:** Estimates the per-batch technical amplification factor $\hat{\phi}_b \ge 1$ from the lower-quartile per-gene residual Fano factor (with smooth small-sample shrinkage toward $1$), automatically unifying 10x UMI counts ($\hat{\phi}_b \approx 1.0\text{--}1.3$) and full-length read-count protocols (e.g., Smart-seq2 / Fluidigm C1, $\hat{\phi}_b \approx 35\text{--}142$ on protocol-unification validation) onto a common effective molecule scale with zero protocol metadata.
2. **Concave Anscombe–NB Spectral Core & 3-Draw Exact NB Parallel Null:** Transforms effective counts via the sparse Anscombe–Bartlett Negative Binomial variance-stabilizing rate transform ($0 \mapsto 0$ identically, strictly $O(\text{nnz})$), assigns every gene expressed in $\ge 3$ cells a smooth logistic excess-dispersion weight above the physical concave NB noise-variance curve $v_{\text{noise}}(\bar{T}) = \bar{T} / (a + b\bar{T})$ (suppressing both pure noise and batch-only technical genes without any fixed HVG cutoff or relaxation ladder), and selects intrinsic biological rank $K^* \in [2, 50]$ via a 3-draw exact Gamma–Poisson Negative Binomial parallel-analysis null with Marchenko–Pastur rescaling (**92 of 100 fresh seeds at $L = 1{,}000, G = 800$ give `K_raw = 0` and max `K_raw = 2`** across constant-depth and wide-depth $\sigma \in [0.4, 0.8]$ NB noise).
3. **Depth-Matched Compositional + Joint PU Doublet Detection (Single-Equation BMA-EM):** Simulates physical droplet sums $X_{j_1} + X_{j_2}$ on device, builds an exact Poisson-thinned ($L_{j_3} / (L_{j_1} + L_{j_2})$), depth-orthogonalized compositional channel paired smoothly with the joint $(Z, \log L)$ channel, and calibrates posteriors via a single continuous Bayesian Model-Averaged 1-D PU Mixture EM weighted by a BIC-penalized log-likelihood factor and a smooth compositional separation factor $\text{sep}^4 / (\text{sep}^4 + 0.20^4)$ (zero hard `K_raw == 0` skip, zero multi-tier fallback) — producing **0 of 100** fresh NB noise seeds above 2% false doublets on the benchmark GPU pass (**1–2 of 100** on independent GPU reruns up to `6.0%`, **3 of 100** on bit-deterministic CPU up to `8.2%`) at $N = 1{,}500, L = 1{,}000, G = 800$ (see Honest Limitations for higher-depth behavior).
4. **Unified Continuous Spike-and-Slab Ambient Decontamination:** Merges Q98-clipped micro-states via sampling-noise-scaled multinomial BIC on JSD, and runs one identical continuous Bayes log-odds Spike-and-Slab EM estimator in both empty-droplet and de novo modes (depletion measured directly against $p_{\text{amb}}$: $r_{\text{dep}} = (p_{\text{amb}} / P_{\text{raw}} - 1)_+$), combining empirical empty profiles with the inferred cellular lysis mixture via Quasi-Poisson BIC posterior model averaging and exact sparsity-preserving Poisson thinning ($0 \mapsto 0$). Recovers ambient fractions monotonically up to $55\%$ soup with empty droplets (on both `hgmm_1k_v3` and `hgmm_10k_v3`) and up to $55\%$ de novo on larger `hgmm_10k_v3` and two-species mixtures, and accurately recovers homogeneous single-type soup when an empty-droplet profile is provided.
5. **Batch-Entropy-Normalized GPU Block-Coordinate Ridge Alignment:** Aligns batches directly on the original spectral embedding $Z_{\text{orig}}$ using cluster-proportional empirical-Bayes ridge penalties and batch-entropy-normalized KL diversity weighting $\theta_{\text{eff}}(B) = 2 / \log_2(B)$, guaranteeing $\beta_{b,m} \equiv 0$ identically on single-batch unique lineages while scaling cleanly from $B = 2$ to $B = 16+$ atlases.
6. **Local-Manifold Conjugate EB Denoising & Composition-Safe `transform()`:** Reconstructs denoised expression rates via strictly local adaptive two-step manifold Gamma–Poisson conjugate shrinkage (never shrinking toward the mixed global batch bulk, preventing cross-species or cross-lineage soup inflation), preserves fitted PCR factors consistently across batch subsets, and projects new queries in milliseconds onto the frozen basis with zero reference drift (`ref_drift == 0.0`, `0.45%` single-batch self-reprojection error).

---

## Installation

```bash
pip install meniscus-sc
```

Or install from source (requires Python `>=3.10`, `numpy`, `scipy`, `torch`):

```bash
git clone https://github.com/openevidence/meniscus.git
cd meniscus
pip install -e ".[dev]"
```

Optional `AnnData` integration works automatically whenever `anndata` is installed.

---

## Quickstart

### Drop-in `AnnData` API

```python
import scanpy as sc
from meniscus import Meniscus

adata = sc.read_h5ad("my_atlas.h5ad")  # raw counts in adata.X or adata.layers["counts"]

model = Meniscus(device="auto", seed=0)
model.fit_transform(
    adata,
    layer="counts",          # optional; uses adata.X if omitted
    batch_key="batch",       # optional; single-batch mode if omitted
    empty_adata=raw_adata,   # optional; de novo ambient removal if omitted
)

# Written directly to adata:
#   adata.obsm["X_meniscus"]                  -> batch-aware latent embedding (N x K*)
#   adata.layers["meniscus_clean"]            -> ambient-decontaminated sparse CSR matrix (0 -> 0)
#   adata.obs["meniscus_ambient_fraction"]    -> per-cell ambient fraction rho_i
#   adata.obs["meniscus_doublet_prob"]        -> per-cell doublet posterior P(doublet)
#   adata.obs["meniscus_predicted_doublet"]   -> boolean doublet call (P >= 0.5)
#   adata.var["meniscus_theta"]               -> gene-wise conditional EB dispersion theta_g

# Optional: Local-manifold Gamma-Poisson Empirical-Bayes count denoising (explicit batch_key required for multi-batch fits)
mu_denoised = model.denoise(adata, layer="counts", batch_key="batch")

# Zero-drift online projection onto the frozen reference basis (composition-safe default)
model.transform(adata_query, layer="counts")  # writes adata_query.obsm["X_meniscus"]
# For a full multi-type cohort from an unseen batch, pass unseen_batch=True to center query coordinates:
# model.transform(adata_unseen_batch, layer="counts", unseen_batch=True)
```

### Pure `scipy.sparse` API

```python
out = model.fit_transform(X_csr, batch_idx=batches, empty_profile=empty_gene_counts)
Z = out["Z"]
X_clean = out["X_clean"]
doublet_prob = out["doublet_prob"]
```

---

## Benchmark Summary (v0.4.0)

All `Meniscus` v0.4.0 numbers in the benchmark tables below come verbatim from one uninterrupted pass of the released `meniscus-sc` v0.4.0 package on an NVIDIA H100 80 GB GPU (recorded in `benchmarks/benchmark_results.json`; supplementary multi-run variance, soup-titration, and higher-depth sensitivity ranges reported in Honest Limitations come from separate stress runs on the same commit). Incumbent baseline metrics (`SoupX` cluster-level oracle-`rho`, `Scrublet`, full textbook `Scanpy` `normalize_total(1e4) -> log1p -> HVG(2000) -> PCA(50)` unscaled and scaled, `PCA + Harmony` via `harmonypy` 0.0.10 on scaled PCA-50, `scVI` `n_latent=30` on GPU, and `MAGIC-style` adaptive diffusion denoising) are carried over verbatim on the exact same datasets and splits from our unified benchmark suite (`v0.2.0` baseline run). **13 public benchmarks were originally quarantined as held-out evaluation sets** (never tuned per dataset; evaluated across v0.1.0–v0.4.0 as architectural simplifications and fixes were verified).

### 1. Ambient RNA Decontamination & Doublet Detection

![Ambient RNA decontamination and 16-dataset real doublet benchmarks](figures/fig2_ambient_and_doublets.png)

#### Ambient RNA Decontamination (Off-Lineage Removal & On-Lineage Retention)

| Dataset | Split | `SoupX` Cluster-Level* | `Meniscus` (With Empty) | `Meniscus` (De Novo) | Runtime (GPU) |
|---|---|---:|---:|---:|---:|
| `hgmm_1k_v3` (10x barnyard) | Development | 77.1% (99.5% ret) | **83.7%** (99.7% ret) | **83.8%** (99.7% ret) | 0.5–0.8 s |
| `pbmc_10k_v3` (10x PBMC) | Development | 88.1% (99.3% ret) | **91.2%** (98.2% ret) | 80.4% (98.7% ret) | 5.9–7.1 s |
| `1-cell-type control` (HEK293T) | Neg. Control | — | — | **med $\hat{\rho} = 0.00000$** | 0.30 s |
| `hgmm_10k_v3` (10x 10k barnyard) | Held-Out | 85.4% (97.9% ret) | **86.8%** (98.2% ret) | **87.4%** (98.3% ret) | 13.5–13.8 s |
| `heart_1k_v3` (10x mouse heart, 5-seed med) | Held-Out | **70.8%** (99.9% ret) | 17.9% [14.3–33.5%] (99.3% ret) | 17.1% [14.3–19.6%] (99.3% ret) | 0.35–0.37 s |

*\*Cluster-level `SoupX` receives oracle species/lineage clusters and oracle global contamination `rho`; `Meniscus` infers lineages, cell-level `rho_i`, and (in de novo mode) `p_amb` automatically using identical continuous Spike-and-Slab equations in both modes.*

#### Real Experimental Doublet Detection (All 16 Xi & Li Demultiplexed Benchmarks)

| Split | Method | Mean AUROC | Mean AUPRC | Mean `F1_auto` | Mean Brier | Mean Runtime |
|---|---|---:|---:|---:|---:|---:|
| Development (8 datasets) | `Scrublet` | 0.7497 | 0.4275 | 0.2038 | — | 16.3 s |
| Development (8 datasets) | **`Meniscus`** | **0.7841** | **0.4734** | **0.3994** | **0.0901** | **3.6 s** |
| Held-Out (8 datasets) | `Scrublet` | 0.7550 | 0.4741 | 0.2688 | **0.1128** | 21.7 s |
| Held-Out (8 datasets) | **`Meniscus`** | **0.7791** | **0.5089** | **0.4201** | 0.1213 | **3.7 s** |
| **All 16 Datasets** | `Scrublet` | 0.7524 | 0.4508 | 0.2363 | — | 19.0 s |
| **All 16 Datasets** | **`Meniscus`** | **0.7816** | **0.4912** | **0.4097** | 0.1057 | **3.7 s** |

- `Meniscus` outperforms `Scrublet` on **11 of 16 datasets in AUROC**, **12 of 16 in AUPRC**, and **12 of 16 in automatic-threshold `F1_auto`**, delivering **`1.73×` higher mean `F1_auto`** (`0.410` vs `0.236`, while `Scrublet` scores `0.000` on 3 datasets and `0.0006` on a 4th) and **`5.2×` faster** mean runtime.
- Standout results include held-out `pbmc-2stim-dm` (`0.906` AUROC / `0.636` AUPRC / `0.658` F1 vs `Scrublet` `0.855 / 0.528 / 0.000`), `pbmc-2ctrl-dm` (`0.903 / 0.643 / 0.642` vs `0.869 / 0.559 / 0.533`), `hm-12k` (`0.979 / 0.649 / 0.716`), `pbmc-ch` (`0.496` F1 vs `0.000`), and `HEK-HMEC-MULTI` (`0.811 / 0.512 / 0.436`).
- **Closely-related intra-lineage doublets (`CD4+CD8 T`, `CD14+CD16 Mono`):** `Meniscus` reaches `0.843` AUROC / `0.171` AUPRC / `0.315` F1 vs `Scrublet` `0.848 / 0.181` (synthetic 2×-RNA cycling-singlet FPR `20.5%` vs `Scrublet` `1.0%`).

---

### 2. Multi-Batch Latent Integration, Denoising & Safety Invariants

![Seven-atlas scIB integration, binomial-thinning denoising, and safety invariants](figures/fig3_integration_and_denoising.png)

#### Multi-Batch scIB Integration Across 7 Public Atlases (4 Development + 3 Held-Out)

| Atlas (Cells, Batches) | Split | `Scanpy` Unscaled | `Scanpy` Scaled | `PCA + Harmony` | `scVI` (GPU) | `Meniscus` (GPU) |
|---|---|---:|---:|---:|---:|---:|
| `pbmc_scvi` (12.0k, 2 batches) | Dev | 0.6917 (1.2 s) | 0.7276 (4.6 s) | 0.8015 (4.0 s) | 0.7256 (314 s) | **0.8179** (1.6 s) |
| `retina_scvi` (19.8k, 2 batches) | Dev | 0.5567 (1.0 s) | 0.6571 (6.5 s) | 0.7823 (6.1 s) | 0.7620 (495 s) | **0.8213** (4.0 s) |
| `human_pancreas` (16.4k, 9 techs) | Dev | 0.5489 (2.0 s) | 0.5709 (4.1 s) | 0.7249 (4.6 s) | 0.6753 (422 s) | **0.7539** (7.6 s) |
| `Immune_ALL_human` (33.5k, 10 batches) | Dev | 0.5119 (8.8 s) | 0.5663 (13.2 s) | 0.6672 (7.7 s) | 0.6474 (513 s) | **0.6878** (6.8 s) |
| **Development 4-Atlas Mean** | — | 0.5773 (3.2 s) | 0.6305 (7.1 s) | 0.7440 (5.6 s) | 0.7026 (436 s) | **0.7702** (5.0 s) |
| `Lung_atlas_public` (32.5k, 16 batches) | Held-Out | 0.5506 (2.4 s) | 0.5683 (7.0 s) | 0.6356 (6.3 s) | **0.6372** (519 s) | 0.6319 (8.3 s) |
| `heart_atlas_scvi` (18.6k, 4 sources) | Held-Out | 0.5790 (0.9 s) | 0.6242 (3.5 s) | 0.7009 (3.9 s) | 0.7081 (487 s) | **0.7507** (6.9 s) |
| `spleen_lymph_scvi` (30.5k, 4 batches) | Held-Out | 0.5347 (2.5 s) | 0.5918 (6.8 s) | 0.7396 (6.6 s) | 0.7164 (505 s) | **0.7437** (6.0 s) |
| **Held-Out 3-Atlas Mean** | — | 0.5548 (1.9 s) | 0.5948 (5.7 s) | 0.6921 (5.6 s) | 0.6873 (504 s) | **0.7088** (7.0 s) |
| **All 7 Atlases Mean** | — | 0.5676 (2.7 s) | 0.6152 (6.5 s) | 0.7217 (5.6 s) | 0.6960 (465 s) | **0.7439** (5.9 s) |

*`Meniscus` leads **#1 on 6 of 7 atlases**, **#1 on Development mean (`0.7702`)**, **#1 on Held-Out mean (`0.7088`)**, and **#1 on All-7 mean (`0.7439`, Bio `0.7520`, Batch `0.7317`)** — running **`79×` faster than `scVI`** while performing ambient removal, doublet calling, dispersion estimation, and integration in one pass (`model.denoise()` is a separate post-fit call). On 16-batch `Lung_atlas_public`, `Meniscus` achieves the highest Bio conservation of all five methods (`0.6803` vs Harmony `0.658` / scVI `0.641`) while trailing slightly on total score (`0.6319` vs `0.6356`/`0.6372`) due to lower Batch correction (`0.5592`).*

#### 50% Binomial Molecule-Thinning Denoising & Cross-Species Safety

- **Development `pbmc_scvi` (all genes $\ge 10$ counts; correlations on top 1,000 genes):** `Meniscus` beats Raw, `MAGIC-style`, and `scVI` on all three metrics: Poisson deviance **`0.3346`** (Raw `1.7179`, `MAGIC-style` `0.3374`, `scVI` `0.3415`), per-cell Pearson **`0.9323`** (`MAGIC-style` `0.9290`, `scVI` `0.9280`), per-gene Pearson **`0.3400`** (`MAGIC-style` `0.3326`, `scVI` `0.3208`), and boosts rare Megakaryocyte (`0.73%` of cells) top-5 marker AUROC from **`0.5635 -> 0.7991`**.
- **Held-Out `heart_atlas_scvi` (top 4,000 genes; correlations on top 1,000 genes):** `Meniscus` beats Raw, `MAGIC-style`, and `scVI` on all three metrics: Poisson deviance **`0.4824`** (Raw `2.4638`, `MAGIC-style` `0.4829`, `scVI` `0.4855`), per-cell Pearson **`0.9622`** (`scVI` `0.9575`), and per-gene Pearson **`0.6713`** (`MAGIC-style` `0.6575`, `scVI` `0.6508`).
- **Barnyard Cross-Species Denoising Safety (`hgmm_1k_v3`):** Strictly local manifold shrinkage never inflates cross-species soup onto non-expressed genes: human cells' mouse-transcript fraction is **`0.203%` raw -> `0.196%` after `denoise(X_raw)` -> `0.025%` after `denoise(X_clean)`**.

#### Safety Invariants & 100-Seed Multi-Seed NB Noise Null Controls

- **Composition-Safe Online `transform()` & Batch-Unique Safety:** `96.83%` unseen-batch k-NN accuracy (`21.3 ms`), **`99.64%`** single-cell-type B-cell-only query accuracy, **`ref_drift == 0.0`**, **`0.45%`** single-batch self-reprojection relative error, **`98.92%`** batch-unique B-cell 15-NN purity, and **`0.525`** cross-batch mixing (`1.000` Type-0 purity) under pure compositional shift.
- **100-Seed Pure NB Noise Null Suite ($N = 1{,}500, G = 800, L = 1{,}000$; 20 fresh seeds each across 5 recipes, zero hard `K_raw == 0` doublet skip):**

| NB Noise Recipe ($N=1{,}500, G=800, L=1{,}000$; 20 fresh seeds each) | `K_raw == 0` Rate | Max `K_raw` | Seeds `> 2%` False Doublets | Max False-Doublet Rate |
|---|---:|---:|---:|---:|
| $\theta = 1$, constant depth | **20 / 20 (100%)** | 0 | **0 / 20** | **0.00%** |
| $\theta = 5$, constant depth | **19 / 20 (95%)** | 1 | **0 / 20** | **0.00%** |
| $\theta = 5$, lognormal depth $\sigma = 0.4$ | **19 / 20 (95%)** | 2 | **0 / 20** | **0.00%** |
| $\theta = 5$, lognormal depth $\sigma = 0.7$ | **18 / 20 (90%)** | 1 | **0 / 20** | **0.07%** |
| $\theta = 5$, lognormal depth $\sigma = 0.8$ | **16 / 20 (80%)** | 1 | **0 / 20** | **0.00%** |

- Across independent reruns of the exact same 100-seed suite (`seeds 500–519`), GPU reruns flag `1–2 / 100` seeds above `2%` false doublets (up to `2.27%` at $\sigma = 0.4$ and `6.00%` at $\sigma = 0.7$; `K_raw == 0` stays `92 / 100`, max `2`), while bit-deterministic CPU runs flag `3 / 100` seeds above `2%` (`2.87%` at $\sigma = 0.4$, `3.8%` and `8.2%` at $\sigma = 0.7$; `K_raw == 0` on `95 / 100`, reaching max `K_raw = 6` on one $\theta = 5$ constant-depth seed). All 6 distinct single-seed benchmark controls (`8` JSON keys including `theta_5`/`theta_1` aliases, plus `N = 60,000 x 3,000` Poisson noise) return `K_raw = 0` and `0.00%` false doublets on the benchmark GPU pass.

---

### 3. Real-Density & Synthetic Scaling (H100 80 GB GPU & CPU)

#### Real-Density Stacked 10x PBMC-10k (`2,109 nnz/cell`, 23,036 active genes, GPU)

| Stacked Copies | Cells ($N$) | Nonzeros (`nnz`) | Wall Time (GPU) | Peak VRAM | `transform(1k)` |
|---:|---:|---:|---:|---:|---:|
| 1× | 11,769 | 24.8M | **5.1 s** | 9.96 GB | 46.9 ms |
| 4× | 47,076 | 99.3M | **10.4 s** | 18.34 GB | 48.9 ms |
| 9× | 105,921 | 223.4M | **17.5 s** | 21.33 GB | 51.0 ms |
| 21× | 247,149 | 521.3M | **33.9 s** | 28.15 GB | 52.5 ms |
| 35× | **411,915** | **868.9M** | **53.6 s** | **45.40 GB** | **58.4 ms** |

#### Synthetic Low-Density 20,000-Gene Benchmarks (`278 -> 116 nnz/cell`)

| Cells ($N$) | `nnz/cell` | `Meniscus` (GPU) | Peak VRAM | `Meniscus` (CPU) |
|---:|---:|---:|---:|---:|
| 10,000 | 278 | **2.04 s** | 2.34 GB | **16.5 s** |
| 50,000 | 278 | **2.90 s** | 2.80 GB | **69.2 s** |
| 250,000 | 190 | **7.04 s** | 3.89 GB | — |
| **1,000,000** | 116 | **18.04 s** | **6.14 GB** | — |

---

## Constant Audit Table

`Meniscus` exposes **zero dataset-specific tuning knobs**; fixed algorithm constants across `src/meniscus/` are documented below:

| Module | Constant / Bound | Value | Role |
|---|---|---|---|
| `_spectral.py` | PCR Fano quantile / gene min / shrinkage | `q = 0.25`, `s_x >= 20`, `n/(n+10)` | Lower-quartile Fano factor with small-sample shrinkage |
| `_spectral.py` | Concave noise anchor & logistic weight | `nz >= 3`, `q_inv = 0.65`, `q_res = 0.35`, `rmad >= 0.1`, `sigmoid(2.5*(z - 1.5))` | Strictly-positive smooth excess-dispersion gene weighting |
| `_spectral.py` | Exact 3-draw NB null & SVD bounds | `n_null <= 15,000`, `n_draws = 3`, `theta_null in [1, 500]`, `1.08x` edge, `K* in [2, 50]`, `+14` oversampling | Memory-bounded exact Gamma–Poisson parallel null & output rank bounds |
| `_spectral.py` | Conditional EB dispersion | pass-1 `theta = 10`, `theta in [1, 1000]`, `th_med in [2, 50]`, `alpha in (1e-4, 50)`, `mu in [-5, 2]`, `tau2 in [0.05, 1.5]`, `w_hp = n/(n+10)`, prior `(-2.3, 0.5)` | Bessel-corrected physical NB dispersion bounds & smooth hyperprior shrinkage |
| `_doublet.py` | Synthetic pool / thinning / k-NN / size | `n_passes = 2`, `n_syn in [1k, 40k]`, `N_ref <= 40k`, `n_s_eval <= 4k`, `p_thin in [0.05, 1]`, `k in [15, 60]`, `k_comb = 3k`, `sig = d_{k_comb/2}`, `0.5*sig_1/max(mad,0.15)`, `eps=0.5`, `singlet_w >= 0.05` | Memory cap, Poisson-thinning depth match, adaptive k-NN density ratio |
| `_doublet.py` | Compositional gate & BMA-EM calibration | `0.5*sigmoid(2*sc_comp)` blend, 256-pt KDE `h_scale >= 0.10`, EM init `pi = 0.08`, `mu_0 <= med + 0.5*sd`, `var_0 >= 0.25*sd^2`, `pi in [1e-4, 0.45]`, `20` EM steps, `1.0*log(N)` BIC, `sep_bf^4/(sep_bf^4+0.20^4)`, `P>=0.5` | Single-equation continuous BMA-EM doublet posterior |
| `_ambient.py` | BIC-JSD floor / EM / silence prior | `+0.03 nats`, `g_tot >= 5`, `n_em = 6`, `N/(N+10)`, `(r/(r+1.5))^2`, `r/(r+0.5)`, `g/(g+15)`, `min(th,2)`, `0.5*log(N+1) + 1.5`, `+0.05/+1.0` init/MLE stabilizers, `rho <= 0.85` | Depth-scaled lineage merging & continuous Spike-and-Slab EM |
| `_ambient.py` | Silent evidence & cell-level Newton prior | `w_ev = den^2/(den^2+8^2)`, `w_sh = den/(den+20)`, `10` lysis steps, `beta_e` ridge `5.0 @ 0.5`, `4` Newton steps, log-`a` precision `2.0` | Smooth zero-evidence shrinkage & empirical-Bayes cell ambient rates |
| `_alignment.py` | Micro-states & ridge alignment | `M_micro = 0.5*sqrt(N) in [2,48]` (`<= N/25`), `n_restarts = 3`, `10` Lloyd steps, `M_al = N/30 in [2,100]` (`<= N`), `10` rounds (`3` intermediate), `20x4` blocks/sweeps, stop `<1e-3`, `sigma=0.1`, `theta=2/log2(B)`, `lam_b = max(1, 0.2*n_b/M)` | Q98 k-means++ & batch-entropy-normalized ridge alignment |
| `_denoising.py` | Local manifold k-NN & conjugate prior | `k in [15, 50]` (`0.35*sqrt(N)`), `sig = d_{k/3}`, `P_2 = P_1^2`, `theta >= 1` | Strictly local two-step manifold Gamma–Poisson conjugate shrinkage |
| `model.py` | Pass-1 rank, OOD k-NN & empty cutoff | `K_fixed = 30`, OOD `k = 15`, `0 < total_counts <= 100` | Pass-1 dispersion rank, query OOD k-NN, and default empty-droplet cutoff |

---

## Honest Limitations

1. **Ambient cleanup on small tissues (`heart_1k_v3`) & extreme high-soup regimes:** On 1,011-cell `heart_1k_v3`, depth-scaled BIC-JSD merging keeps cleanup conservative (5-seed median `17.9%` empty / `17.1%` de novo vs oracle `SoupX` `70.8%`). On `hgmm_1k_v3` (`1,046` cells) with injected soup, recovery is strictly monotone up to `55%` with empty droplets (collapsing to `0` at `70%`), whereas de novo mode plateaus near `19%` at `30–40%` soup and collapses to `0` at `>= 50%` due to stacked smooth evidence weights (de novo recovery on larger `hgmm_10k_v3` and two-species synthetic data remains monotone through `55–70%`).
2. **Doublet trade-offs, high-depth overdispersed noise, and high-soup interactions:** On the 16 real datasets, `Scrublet` still leads barnyard AUPRC (`hm-6k` `0.952` vs `0.704`, `hm-12k` `0.884` vs `0.649`) and held-out mean Brier (`0.1128` vs `0.1213`); Brier exceeds a constant-prevalence baseline on 8 of 16 datasets (`hm-6k`, `pbmc-1A-dm`, `pbmc-1C-dm`, `HEK-HMEC-MULTI`, `HMEC-rep-MULTI`, `J293t-dm`, `mkidney-ch`, `pbmc-1B-dm`), `J293t-dm` is near chance (`0.505`), synthetic 2×-RNA cycling-singlet FPR is `20.5%`, real HEK293T flags `3.8%`, and because doublets are scored before ambient removal, a zero-doublet two-species mixture at `10–55%` soup can flag `2.6–8.4%` false doublets. On pure NB noise, while the spectral null stays clean (`K_raw = 0` on `80–100%` of seeds per recipe (`92 / 100` overall at `L=1,000`)), the benchmark pass's `0 / 100` (`L=1,000, G=800`) becomes `1–2 / 100` on GPU reruns (up to `6.0%`) and `3 / 100` on CPU (up to `8.2%`), and at higher sequencing depths ($L_{\text{med}} = 2{,}000\text{--}5{,}000, G = 1{,}000\text{--}2{,}000$) with strong overdispersion and wide depth spread ($\theta = 5, \sigma = 0.7$), summing two NB cells reduces overdispersion variance relative to singlets and the smooth `0.5 * sigmoid(2*sc_comp)` blend passes `25%` of the library-size channel at `sc_comp = 0`, flagging `5–21%` of the high-depth singlet tail (e.g., `0–47%` of seeds at `L=2,000/G=1,000` depending on seed set, and `70–90%` of seeds at `L=3,000–5,000`).
3. **16-batch `Lung_atlas_public` batch correction, `transform()`, and dense `denoise()`:** On `Lung_atlas_public`, `Meniscus` achieves the highest Bio conservation (`0.6803`) of all five methods, though lower Batch correction (`0.5592`) leaves total score `0.6319` marginally below `PCA + Harmony` (`0.6356`) and `scVI` (`0.6372`). Online `transform()` projects onto the unaligned frozen basis (`0.45%` self-reprojection error on single-batch references, larger offset on heavily batch-aligned multi-batch references, while k-NN label transfer remains `96.8%–99.6%`). `denoise()` returns a dense `N x G` `float32` array (`return_sparse_operator=True` is available for large atlases).
4. **Rank cap and doublet threshold sensitivity across GPU runs / seeds:** Complex atlases can hit the `K* <= 50` computational cap. CPU runs are bit-deterministic for a fixed seed, while GPU runs vary slightly via CUDA `scatter_add_` floating-point order. Doublet ranking (`AUROC`) is relatively stable (`0.777–0.792` on `HMEC-orig-MULTI`), and across 5-run GPU checks 9 of 16 doublet datasets stay within `0.013` F1 and 14 of 16 within `0.023` F1 (e.g. `pbmc-2ctrl-dm` `0.6388–0.6454`), but on bimodal-saddle datasets the automatic threshold (`F1_auto`) is sensitive to parent resampling and seed (`HMEC-orig-MULTI`: `0.097–0.426` across 11 GPU runs at `seed=0` and `0.127–0.418` across CPU seeds `0–4`, benchmark draw `0.339`; `HMEC-rep-MULTI`: `0.000–0.363` across 11 GPU runs at `seed=0`, with 2 of 11 runs scoring `0.000`, benchmark draw `0.230`, which can shift `F1_auto` wins from 12/16 to 11/16).

---

## Citation & License

Released under the [MIT License](LICENSE) (`Copyright (c) 2026 Alexander Tarashansky, OpenEvidence`). See [`CITATION.cff`](CITATION.cff) for citation metadata.
