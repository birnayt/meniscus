"""Harmony-inspired batch-unique-safe shared-state EB cross-batch alignment."""
from __future__ import annotations

import math
import torch


def fast_kmeans_anchors(Z: torch.Tensor, M_target: int, seed: int = 0) -> torch.Tensor:
    """Memory-bounded farthest-point initialization and Lloyd refinement for micro-states."""
    device = Z.device
    N = Z.shape[0]
    M = max(1, min(M_target, max(1, N // 40)))
    if M == 1:
        return torch.zeros(N, dtype=torch.long, device=device)
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    c_idx = torch.empty(M, dtype=torch.long, device=device)
    c_idx[0] = torch.randint(0, N, (1,), device=device, generator=gen).item()
    min_d = torch.full((N,), 1e18, device=device)
    for m in range(1, M):
        d_new = ((Z - Z[c_idx[m - 1]]) ** 2).sum(dim=1)
        min_d = torch.minimum(min_d, d_new)
        c_idx[m] = torch.argmax(min_d)
    C = Z[c_idx].clone()
    for _ in range(8):
        assign = torch.empty(N, dtype=torch.long, device=device)
        c_norm2 = (C**2).sum(dim=1)[None, :]
        for s0 in range(0, N, 65536):
            e0 = min(N, s0 + 65536)
            d2 = ((Z[s0:e0] ** 2).sum(dim=1, keepdim=True) + c_norm2 - 2.0 * (Z[s0:e0] @ C.T)).clamp(min=0.0)
            assign[s0:e0] = torch.argmin(d2, dim=1)
        new_C = torch.zeros_like(C)
        cnts = torch.bincount(assign, minlength=M).float()
        new_C.index_add_(0, assign, Z)
        ne = cnts > 0
        C[ne] = new_C[ne] / cnts[ne, None]
    return assign


def batch_unique_safe_align(
    Z: torch.Tensor,
    batch_idx: torch.Tensor,
    singlet_w: torch.Tensor,
    B: int,
    n_rounds: int = 8,
    seed: int = 0,
) -> torch.Tensor:
    """Align shared biological states across batches while strictly protecting batch-unique lineages."""
    device = Z.device
    N, K = Z.shape
    if B <= 1 or N < 50:
        return Z

    Z_cur = Z.clone()
    M_al = max(min(16, max(2, N // 40)), min(100, int(round(math.sqrt(N) * 0.6))))
    M_al = min(M_al, max(2, N // 25))

    gen = torch.Generator(device=device)
    gen.manual_seed(seed + 41)
    batch_counts = torch.bincount(batch_idx, minlength=B).float().clamp(min=1.0)
    batch_priors = batch_counts / batch_counts.sum()

    R = None
    for rd in range(n_rounds):
        Z_unit = Z_cur / Z_cur.norm(dim=1, keepdim=True).clamp(min=1e-6)
        if rd == 0:
            c_idx = torch.empty(M_al, dtype=torch.long, device=device)
            c_idx[0] = torch.randint(0, N, (1,), device=device, generator=gen).item()
            min_d = torch.full((N,), 1e18, device=device)
            for m in range(1, M_al):
                d_new = 1.0 - (Z_unit @ Z_unit[c_idx[m - 1]])
                min_d = torch.minimum(min_d, d_new)
                c_idx[m] = torch.argmax(min_d)
            Y = Z_unit[c_idx].clone()
        else:
            Y = R.T @ (Z_unit * singlet_w[:, None])
            Y = Y / Y.norm(dim=1, keepdim=True).clamp(min=1e-6)

        sim = Z_unit @ Y.T
        sigma = float(torch.median((1.0 - sim.max(dim=1).values).clamp(min=0.02)).clamp(min=0.06, max=0.22).item())
        R = torch.softmax(-2.0 * (1.0 - sim) / sigma, dim=1)

        for _ in range(6):
            Y = R.T @ (Z_unit * singlet_w[:, None])
            Y = Y / Y.norm(dim=1, keepdim=True).clamp(min=1e-6)
            sim = Z_unit @ Y.T
            O_bm = torch.zeros((B, M_al), dtype=torch.float32, device=device)
            O_bm.index_add_(0, batch_idx, R * singlet_w[:, None])
            N_m = O_bm.sum(dim=0).clamp(min=1e-4)
            E_bm = batch_priors[:, None] * N_m[None, :]
            div_pen = 1.5 * torch.log(((E_bm + 1.0) / (O_bm + 1.0)).clamp(0.15, 6.0))
            R = torch.softmax(-2.0 * (1.0 - sim) / sigma + div_pen[batch_idx], dim=1)

        Rw = R * singlet_w[:, None]
        O_bm = torch.zeros((B, M_al), dtype=torch.float32, device=device)
        O_bm.index_add_(0, batch_idx, Rw)
        N_m = O_bm.sum(dim=0).clamp(min=1e-4)
        frac_bm = O_bm / N_m[None, :]
        eff_B_m = 1.0 / (frac_bm**2).sum(dim=0).clamp(min=1e-6)
        gate_m = ((eff_B_m - 1.15) / 0.35).clamp(0.0, 1.0)

        Z_sum_bm = torch.zeros((B, M_al, K), dtype=torch.float32, device=device)
        for b in range(B):
            mb = (batch_idx == b)
            if mb.any():
                Z_sum_bm[b] = Rw[mb].T @ Z_cur[mb]

        mu_bm = Z_sum_bm / O_bm.clamp(min=1e-4)[:, :, None]
        w_pres = O_bm / (O_bm + 5.0)
        Z_cons = (w_pres[:, :, None] * mu_bm).sum(dim=0) / w_pres.sum(dim=0).clamp(min=1e-6)[:, None]
        eb_shrink = (O_bm / (O_bm + 1.0)) * gate_m[None, :]
        delta_bm = (mu_bm - Z_cons[None, :, :]) * eb_shrink[:, :, None]

        shift = torch.empty_like(Z_cur)
        for b in range(B):
            mb = (batch_idx == b)
            if mb.any():
                shift[mb] = R[mb] @ delta_bm[b]
        Z_cur = Z_cur - shift

    return Z_cur
