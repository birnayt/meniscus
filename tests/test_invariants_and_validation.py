"""Compositional-shift invariance, composition-safe online transform, PCR-aware denoising, and strict validation tests."""
import numpy as np
import pytest
import scipy.sparse as sp
import torch
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors

from meniscus import Meniscus


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_compositional_shift_without_batch_effect_preserves_mixing(device):
    """A batch holding only half of one cell type (zero batch effect) must mix with its own type."""
    rng = np.random.default_rng(50)
    N, G = 1500, 500
    types = rng.integers(0, 5, size=N)
    p = np.full((5, G), 0.05)
    for t in range(5):
        p[t, t * 50 : (t + 1) * 50] = 6.0
    p /= p.sum(axis=1, keepdims=True)
    X = sp.csr_matrix(rng.poisson(1000.0 * p[types]).astype(np.float32))

    batches = np.zeros(N, dtype=np.int64)
    t0_idx = np.where(types == 0)[0]
    batches[t0_idx[: len(t0_idx) // 2]] = 1  # Batch 1 contains ONLY half of Type 0!

    out = Meniscus(device=device, seed=0).fit_transform(X, batch_idx=batches)
    Z = out["Z"]
    nbrs = NearestNeighbors(n_neighbors=16).fit(Z).kneighbors(Z, return_distance=False)[:, 1:]
    cross_b1 = float((batches[nbrs[batches == 1]] != 1).mean())
    t0_purity = float((types[nbrs[types == 0]] == 0).mean())
    assert cross_b1 >= 0.35, f"Compositional shift manufactured artificial separation (cross_batch={cross_b1:.3f})"
    assert t0_purity >= 0.98


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_transform_single_type_query_no_size_cliff(device):
    """Default transform(X_new) must accurately place single-cell-type queries at both N=49 and N=150."""
    rng = np.random.default_rng(51)
    N, G = 1200, 400
    types = rng.integers(0, 5, size=N)
    p = np.full((5, G), 0.05)
    for t in range(5):
        p[t, t * 50 : (t + 1) * 50] = 6.0
    p /= p.sum(axis=1, keepdims=True)
    X_ref = sp.csr_matrix(rng.poisson(1000.0 * p[types]).astype(np.float32))

    mdl = Meniscus(device=device, seed=0)
    out = mdl.fit_transform(X_ref)
    knn = KNeighborsClassifier(n_neighbors=15).fit(out["Z"], types)

    for n_q in (49, 150):
        X_q = sp.csr_matrix(rng.poisson(1000.0 * p[np.zeros(n_q, dtype=int)]).astype(np.float32))
        q_out = mdl.transform(X_q)
        acc = float((knn.predict(q_out["Z"]) == 0).mean())
        assert acc >= 0.95, f"Single-type transform accuracy dropped to {acc:.3f} at N={n_q}"


def test_denoise_pcr_scale_consistency():
    """Denoising 40x PCR-scaled counts must match UMI-scale denoising up to the 40x factor."""
    rng = np.random.default_rng(52)
    N, G = 400, 250
    types = rng.integers(0, 3, size=N)
    p = np.full((3, G), 0.05)
    for t in range(3):
        p[t, t * 50 : (t + 1) * 50] = 5.0
    p /= p.sum(axis=1, keepdims=True)
    X_umi = sp.csr_matrix(rng.poisson(600.0 * p[types]).astype(np.float32))
    X_pcr = X_umi * 40.0

    m1 = Meniscus(device="cpu", seed=0)
    o1 = m1.fit_transform(X_umi)
    d1 = m1.denoise(X_umi, Z=o1["Z"])

    m2 = Meniscus(device="cpu", seed=0)
    o2 = m2.fit_transform(X_pcr)
    d2 = m2.denoise(X_pcr, Z=o2["Z"])

    # Correlation between denoised and raw should match closely (neither under-smoothed at 40x!)
    r1 = float(np.corrcoef(d1.ravel(), X_umi.toarray().ravel())[0, 1])
    r2 = float(np.corrcoef(d2.ravel(), X_pcr.toarray().ravel())[0, 1])
    assert abs(r1 - r2) < 0.03, f"PCR denoising divergence: r_umi={r1:.4f} vs r_pcr={r2:.4f}"


def test_strict_input_validation():
    rng = np.random.default_rng(53)
    X = sp.csr_matrix(rng.poisson(1.5, size=(100, 60)).astype(np.float32))

    # NaN / Inf / negative X must raise ValueError
    X_nan = X.toarray(); X_nan[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        Meniscus(device="cpu").fit_transform(sp.csr_matrix(X_nan))

    X_inf = X.toarray(); X_inf[0, 0] = np.inf
    with pytest.raises(ValueError, match="infinite|NaN"):
        Meniscus(device="cpu").fit_transform(sp.csr_matrix(X_inf))

    X_neg = X.toarray(); X_neg[0, 0] = -1.0
    with pytest.raises(ValueError, match="negative"):
        Meniscus(device="cpu").fit_transform(sp.csr_matrix(X_neg))

    # Negative / float batch_idx must raise ValueError; non-contiguous & string batch_idx must work!
    with pytest.raises(ValueError, match="negative"):
        Meniscus(device="cpu").fit_transform(X, batch_idx=np.array([-1] + [0] * 99))

    with pytest.raises(ValueError, match="floats"):
        Meniscus(device="cpu").fit_transform(X, batch_idx=np.linspace(0.0, 1.0, 100))

    # Non-contiguous integer batch_idx [10, 50] and string batch_idx ["donorA", "donorB"] must succeed cleanly
    out_nc = Meniscus(device="cpu", seed=0).fit_transform(X, batch_idx=np.array([10] * 50 + [50] * 50))
    assert len(out_nc["phi_b"]) == 2
    out_str = Meniscus(device="cpu", seed=0).fit_transform(X, batch_idx=np.array(["A"] * 50 + ["B"] * 50))
    assert len(out_str["phi_b"]) == 2

    # NaN or wrong-row 2D empty_profile must raise ValueError
    ep_nan = np.ones(60); ep_nan[0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        Meniscus(device="cpu").fit_transform(X, empty_profile=ep_nan)
    with pytest.raises(ValueError, match="shape"):
        Meniscus(device="cpu").fit_transform(X, batch_idx=np.zeros(100, dtype=int), empty_profile=np.ones((3, 60)))


def test_anndata_reordered_genes_rejected():
    anndata = pytest.importorskip("anndata")
    rng = np.random.default_rng(54)
    X = sp.csr_matrix(rng.poisson(1.5, size=(120, 60)).astype(np.float32))
    ad_ref = anndata.AnnData(X=X)
    ad_ref.var_names = [f"G{i}" for i in range(60)]
    mdl = Meniscus(device="cpu", seed=0)
    mdl.fit_transform(ad_ref)

    ad_rev = ad_ref[:, ::-1].copy()
    with pytest.raises(ValueError, match="var_names"):
        mdl.transform(ad_rev)
    with pytest.raises(ValueError, match="var_names"):
        mdl.denoise(ad_rev)
