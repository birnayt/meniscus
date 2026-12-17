"""Calibrated doublet detection invariants: heterotypic accuracy, calibration, and 0%-doublet control."""
import numpy as np
import scipy.sparse as sp
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score

from meniscus import Meniscus


def test_heterotypic_doublet_accuracy_and_calibration():
    rng = np.random.default_rng(20)
    N, G = 900, 350
    n_types = 4
    types = rng.integers(0, n_types, size=N)
    p = np.full((n_types, G), 0.05)
    for t in range(n_types):
        p[t, t * 50 : (t + 1) * 50] = 6.0
    p /= p.sum(axis=1, keepdims=True)
    L = rng.lognormal(np.log(1000.0), 0.2, size=N)
    rates = L[:, None] * p[types]

    n_dbl = 72  # 8% true mass-action heterotypic doublets
    t1 = rng.integers(0, n_types, size=n_dbl)
    t2 = (t1 + rng.integers(1, n_types, size=n_dbl)) % n_types
    rates[:n_dbl] = L[:n_dbl, None] * (p[t1] + p[t2])
    y_true = np.zeros(N, dtype=int)
    y_true[:n_dbl] = 1

    X = sp.csr_matrix(rng.poisson(rates).astype(np.float32))
    out = Meniscus(device="cpu", seed=0).fit_transform(X)
    lbf = out["doublet_log_bf"]
    prob = out["doublet_prob"]

    auroc = roc_auc_score(y_true, lbf)
    auprc = average_precision_score(y_true, lbf)
    f1 = f1_score(y_true, prob >= 0.5)
    assert auroc >= 0.95, f"Expected AUROC >= 0.95, got {auroc:.4f}"
    assert auprc >= 0.85, f"Expected AUPRC >= 0.85, got {auprc:.4f}"
    assert f1 >= 0.70, f"Expected calibrated F1 >= 0.70, got {f1:.4f}"


def test_zero_doublet_negative_control():
    rng = np.random.default_rng(21)
    N, G = 600, 300
    types = rng.integers(0, 3, size=N)
    p = np.full((3, G), 0.05)
    for t in range(3):
        p[t, t * 60 : (t + 1) * 60] = 6.0
    p /= p.sum(axis=1, keepdims=True)
    L = rng.lognormal(np.log(900.0), 0.2, size=N)
    X = sp.csr_matrix(rng.poisson(L[:, None] * p[types]).astype(np.float32))

    out = Meniscus(device="cpu", seed=0).fit_transform(X)
    # On a clean 0%-doublet dataset, false-positive call rate must remain low
    assert float((out["doublet_prob"] >= 0.5).mean()) <= 0.03


def test_orth_unit_sphere_rank_deficient_depths_preserves_signal_and_row_equivariance():
    """Rank-deficient depth covariates (<=2 distinct depths) must not project out arbitrary directions."""
    import torch
    from meniscus._doublet import _orth_unit_sphere

    # Unit vectors already orthogonal to constant depth groups (zero mean per depth group).
    Z = torch.tensor([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]] * 2, dtype=torch.float32)
    perm = torch.arange(Z.shape[0] - 1, -1, -1)
    for L in (
        torch.tensor([100.0] * 8, dtype=torch.float32),
        torch.tensor([100.0] * 4 + [200.0] * 4, dtype=torch.float32),
    ):
        out = _orth_unit_sphere(Z, L)
        out_perm = _orth_unit_sphere(Z[perm], L[perm])[perm]
        assert torch.allclose(out, Z, atol=1e-5)
        assert torch.allclose(out, out_perm, atol=1e-5)


def test_small_batch_nb_null_no_density_ratio_explosion():
    """Small batches (Nb < 500) must keep <=2:1 synthetic-to-observed ratio and not saturate on pure NB noise."""
    for Nb in (25, 50, 100):
        rates = []
        pis = []
        for seed in range(10):
            rng = np.random.default_rng(3000 + Nb * 10 + seed)
            G = 600
            p_g = rng.lognormal(0.0, 1.0, size=G)
            p_g /= p_g.sum()
            L_i = 1000.0 * np.exp(rng.normal(0.0, 0.4, size=Nb))
            mu = L_i[:, None] * p_g[None, :]
            X = sp.csr_matrix(rng.poisson(rng.gamma(5.0, mu / 5.0)).astype(np.float32))
            out = Meniscus(device="cpu", seed=0).fit_transform(X)
            rates.append(float(out["predicted_doublet"].mean()))
            pis.append(float(out["pi_d_batch"][0]))
        assert float(np.median(rates)) <= 0.05, f"Nb={Nb}: median false doublet rate {np.median(rates):.3f} > 0.05"
        assert float(np.mean(rates)) <= 0.10, f"Nb={Nb}: mean false doublet rate {np.mean(rates):.3f} > 0.10"
        assert float(np.mean(pis)) <= 0.12, f"Nb={Nb}: mean pi_d {np.mean(pis):.3f} > 0.12"

    # Very small Nb=10 has higher finite-sample variance in sep_sp, so check across 20 seeds
    # (main saturated at ~0.93 mean / 1.00 median).
    rates_10 = []
    for seed in list(range(3000, 3010)) + list(range(4000, 4010)):
        rng = np.random.default_rng(seed)
        G = 600
        p_g = rng.lognormal(0.0, 1.0, size=G)
        p_g /= p_g.sum()
        L_i = 1000.0 * np.exp(rng.normal(0.0, 0.4, size=10))
        mu = L_i[:, None] * p_g[None, :]
        X = sp.csr_matrix(rng.poisson(rng.gamma(5.0, mu / 5.0)).astype(np.float32))
        out = Meniscus(device="cpu", seed=0).fit_transform(X)
        rates_10.append(float(out["predicted_doublet"].mean()))
    assert float(np.median(rates_10)) <= 0.05, f"Nb=10: median false doublet rate {np.median(rates_10):.3f} > 0.05"
    assert float(np.mean(rates_10)) <= 0.30, f"Nb=10: mean false doublet rate {np.mean(rates_10):.3f} > 0.30"


def test_small_batch_multibatch_per_sample_zero_doublet_control():
    """Multi-batch input with small per-channel batches (Nb = 15..80) must not saturate pi_d under 0% doublets."""
    rng = np.random.default_rng(2026)
    batch_sizes = [15, 20, 28, 35, 42, 50, 60, 75]
    N = sum(batch_sizes)
    G = 350
    p = np.full((3, G), 0.05)
    for t in range(3):
        p[t, t * 60 : (t + 1) * 60] = 6.0
    p /= p.sum(axis=1, keepdims=True)
    types = rng.integers(0, 3, size=N)
    L = rng.lognormal(np.log(900.0), 0.2, size=N)
    X = sp.csr_matrix(rng.poisson(L[:, None] * p[types]).astype(np.float32))
    batch_idx = np.concatenate([np.full(sz, i, dtype=np.int64) for i, sz in enumerate(batch_sizes)])

    out = Meniscus(device="cpu", seed=0).fit_transform(X, batch_idx=batch_idx)
    assert float(out["predicted_doublet"].mean()) <= 0.05
    assert float(np.median(out["pi_d_batch"])) <= 0.08


def test_small_batch_heterotypic_doublet_accuracy():
    """Small batch (Nb = 150) with 8% heterotypic doublets preserves high detection accuracy and calibration."""
    rng = np.random.default_rng(22)
    N, G = 150, 350
    n_types = 4
    types = rng.integers(0, n_types, size=N)
    p = np.full((n_types, G), 0.05)
    for t in range(n_types):
        p[t, t * 50 : (t + 1) * 50] = 6.0
    p /= p.sum(axis=1, keepdims=True)
    L = rng.lognormal(np.log(1000.0), 0.2, size=N)
    rates = L[:, None] * p[types]

    n_dbl = 12  # 8% true mass-action heterotypic doublets
    t1 = rng.integers(0, n_types, size=n_dbl)
    t2 = (t1 + rng.integers(1, n_types, size=n_dbl)) % n_types
    rates[:n_dbl] = L[:n_dbl, None] * (p[t1] + p[t2])
    y_true = np.zeros(N, dtype=int)
    y_true[:n_dbl] = 1

    X = sp.csr_matrix(rng.poisson(rates).astype(np.float32))
    out = Meniscus(device="cpu", seed=0).fit_transform(X)
    auroc = roc_auc_score(y_true, out["doublet_log_bf"])
    auprc = average_precision_score(y_true, out["doublet_log_bf"])
    assert auroc >= 0.90, f"Expected small-batch AUROC >= 0.90, got {auroc:.4f}"
    assert auprc >= 0.70, f"Expected small-batch AUPRC >= 0.70, got {auprc:.4f}"


def test_small_batch_boundary_sizes_finite_and_valid():
    """Boundary batch sizes across all regime transitions produce finite outputs in [0, 1] without crashing."""
    for Nb in (3, 4, 5, 15, 16, 29, 30, 499, 500):
        rng = np.random.default_rng(7000 + Nb)
        G = 250
        p_g = rng.lognormal(0.0, 0.8, size=G)
        p_g /= p_g.sum()
        L_i = rng.lognormal(np.log(800.0), 0.25, size=Nb)
        X = sp.csr_matrix(rng.poisson(L_i[:, None] * p_g[None, :]).astype(np.float32))
        out = Meniscus(device="cpu", seed=0).fit_transform(X)
        assert np.all(np.isfinite(out["doublet_prob"])), f"Non-finite doublet_prob at Nb={Nb}"
        assert np.all(np.isfinite(out["doublet_log_bf"])), f"Non-finite doublet_log_bf at Nb={Nb}"
        assert np.all(np.isfinite(out["pi_d_batch"])), f"Non-finite pi_d_batch at Nb={Nb}"
        assert np.all((out["doublet_prob"] >= 0.0) & (out["doublet_prob"] <= 1.0))
        assert np.all((out["pi_d_batch"] >= 0.0) & (out["pi_d_batch"] <= 1.0))


def test_large_batch_rng_isolation_with_tiny_batches():
    """Per-batch generator seeding guarantees Nb >= 500 doublet outputs are bit-identical when tiny batches precede them."""
    import torch
    from meniscus._doublet import score_doublets_nb_pu
    from meniscus._spectral import anscombe_nb_svd

    rng = np.random.default_rng(91)
    G = 240
    p = np.full((3, G), 0.05)
    for t in range(3):
        p[t, t * 50 : (t + 1) * 50] = 6.0
    p /= p.sum(axis=1, keepdims=True)

    N_big = 500
    N_tiny = 12
    types = rng.integers(0, 3, size=2 * N_big)
    L = rng.lognormal(np.log(900.0), 0.2, size=2 * N_big)
    X_two_big = sp.csr_matrix(rng.poisson(L[:, None] * p[types]).astype(np.float32))
    X_target = X_two_big[N_big:].tocsr()
    X_tiny_plus_target = sp.vstack([X_two_big[:N_tiny], X_target], format="csr")

    def _to_coo(X_csr):
        coo = X_csr.tocoo()
        return (
            torch.as_tensor(coo.row, dtype=torch.long),
            torch.as_tensor(coo.col, dtype=torch.long),
            torch.as_tensor(coo.data, dtype=torch.float32),
        )

    r_t, c_t, v_t = _to_coo(X_target)
    th = torch.full((G,), 10.0, dtype=torch.float32)
    spec_target = anscombe_nb_svd(
        r_t, c_t, v_t, torch.zeros(N_big, dtype=torch.long), 1, N_big, G, th, compute_null=False, K_fixed=10, seed=0
    )

    # Same spectral embedding for target batch b=1; only batch b=0 size changes (500 vs 12).
    r_bb, c_bb, v_bb = _to_coo(X_two_big)
    spec_bb = dict(
        spec_target,
        Z=torch.cat([spec_target["Z"], spec_target["Z"]], dim=0),
        L=torch.cat([spec_target["L"], spec_target["L"]], dim=0),
    )
    batch_bb = torch.cat([torch.zeros(N_big, dtype=torch.long), torch.ones(N_big, dtype=torch.long)])

    r_tb, c_tb, v_tb = _to_coo(X_tiny_plus_target)
    spec_tb = dict(
        spec_target,
        Z=torch.cat([spec_target["Z"][:N_tiny], spec_target["Z"]], dim=0),
        L=torch.cat([spec_target["L"][:N_tiny], spec_target["L"]], dim=0),
    )
    batch_tb = torch.cat([torch.zeros(N_tiny, dtype=torch.long), torch.ones(N_big, dtype=torch.long)])

    out_bb = score_doublets_nb_pu(r_bb, c_bb, v_bb, spec_bb, batch_bb, 2, G, seed=0)
    out_tb = score_doublets_nb_pu(r_tb, c_tb, v_tb, spec_tb, batch_tb, 2, G, seed=0)

    assert torch.equal(out_bb["doublet_prob"][N_big:], out_tb["doublet_prob"][N_tiny:])
    assert torch.equal(out_bb["log_bf"][N_big:], out_tb["log_bf"][N_tiny:])
    assert torch.equal(out_bb["pi_d_batch"][1], out_tb["pi_d_batch"][1])
