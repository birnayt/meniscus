"""Adaptive-manifold Gamma-Poisson conjugate Empirical-Bayes count denoiser."""
from __future__ import annotations

import math
import numpy as np
import scipy.sparse as sp
import torch

from ._doublet import gpu_batched_knn


def denoise_adaptive_manifold_eb(
    X_csr: sp.csr_matrix,
    Z_emb: np.ndarray,
    theta_g: np.ndarray,
    batch_idx: np.ndarray,
    device: torch.device,
    phi_b: np.ndarray | None = None,
    return_sparse_operator: bool = False,
) -> np.ndarray | tuple[sp.csr_matrix, np.ndarray]:
    """Compute local-manifold Gamma-Poisson conjugate Empirical-Bayes denoised expression rates.

    Uses strictly the cell's adaptive two-step manifold neighborhood X_nbr / L_nbr as the
    empirical-Bayes prior rate (never shrinking toward the mixed global batch bulk, which
    prevents leaking cross-lineage or cross-species expression onto non-expressed genes).
    """
    N, G = X_csr.shape
    if Z_emb.shape[0] != N:
        raise ValueError(f"Z length ({Z_emb.shape[0]}) does not match X n_obs ({N})")
    Z_t = torch.as_tensor(Z_emb, dtype=torch.float32, device=device)
    k_den = max(min(15, N), min(50, int(round(math.sqrt(N) * 0.35))))
    dists, nbrs = gpu_batched_knn(Z_t, Z_t, k=k_den)
    sig_col = min(k_den - 1, max(4, k_den // 3))
    sig = dists[:, sig_col : sig_col + 1].clamp(min=1e-4)
    W = torch.exp(-0.5 * (dists / sig) ** 2)
    W = W / W.sum(dim=1, keepdim=True)

    rows_k = np.repeat(np.arange(N, dtype=np.int32), k_den)
    cols_k = nbrs.detach().cpu().numpy().astype(np.int32).ravel()
    vals_k = W.detach().cpu().numpy().astype(np.float32).ravel()
    P_1 = sp.csr_matrix((vals_k, (rows_k, cols_k)), shape=(N, N), dtype=np.float32)
    P_2 = P_1 @ P_1

    if return_sparse_operator:
        return P_2, np.asarray(X_csr.sum(axis=1)).ravel()

    if phi_b is not None:
        phi_cell = np.maximum(phi_b[batch_idx].astype(np.float64), 1.0)
        X_eff_csr = sp.diags(1.0 / phi_cell) @ X_csr
    else:
        phi_cell = np.ones(N, dtype=np.float64)
        X_eff_csr = X_csr

    L = np.asarray(X_eff_csr.sum(axis=1)).ravel().astype(np.float64)
    L_safe = np.maximum(L, 1.0)
    L_nbr = np.maximum(P_2 @ L_safe, 1.0)
    X_nbr = (P_2 @ X_eff_csr).toarray().astype(np.float64)

    # Strictly local manifold prior rate (zero global batch-bulk shrinkage!)
    p_prior = X_nbr / L_nbr[:, None]
    mu_prior = p_prior * L_safe[:, None]

    th = np.maximum(theta_g.astype(np.float64), 1.0)[None, :]
    X_arr = X_eff_csr.toarray().astype(np.float64)
    mu_eb = (mu_prior * (th + X_arr) / (th + mu_prior)) * phi_cell[:, None]
    return mu_eb.astype(np.float32)
