"""Positive-Unlabeled Bayes doublet detection in joint (Z_NB, log L) space."""
from __future__ import annotations

import math
import numpy as np
import torch

from ._spectral import project_nb_deviance_frozen


def _build_synthetic_doublet_coo(
    row_i32: torch.Tensor,
    col_i32: torch.Tensor,
    val_eff: torch.Tensor,
    idx_b: torch.Tensor,
    singlet_w_b: torch.Tensor,
    n_syn: int,
    N: int,
    G: int,
    seed: int,
):
    device = val_eff.device
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    probs = singlet_w_b.clamp(min=1e-4)
    probs = probs / probs.sum()
    j1 = idx_b[torch.multinomial(probs, n_syn, replacement=True, generator=gen)]
    j2 = idx_b[torch.multinomial(probs, n_syn, replacement=True, generator=gen)]

    counts = torch.bincount(row_i32.long(), minlength=N)
    indptr = torch.zeros(N + 1, dtype=torch.long, device=device)
    indptr[1:] = torch.cumsum(counts, dim=0)

    def gather_cells(c_ids):
        starts = indptr[c_ids]
        lens = indptr[c_ids + 1] - starts
        tot = int(lens.sum().item())
        if tot == 0:
            return (
                torch.empty(0, dtype=torch.long, device=device),
                torch.empty(0, dtype=torch.long, device=device),
                torch.empty(0, dtype=torch.float32, device=device),
            )
        m_id = torch.repeat_interleave(torch.arange(c_ids.numel(), device=device), lens)
        off = torch.arange(tot, device=device) - torch.repeat_interleave(torch.cumsum(lens, dim=0) - lens, lens)
        pos = torch.repeat_interleave(starts, lens) + off
        return m_id, col_i32[pos].long(), val_eff[pos]

    r1, c1, v1 = gather_cells(j1)
    r2, c2, v2 = gather_cells(j2)
    r_all = torch.cat([r1, r2])
    c_all = torch.cat([c1, c2])
    v_all = torch.cat([v1, v2])

    keys = r_all * G + c_all
    order = torch.argsort(keys)
    uniq_keys, inv = torch.unique_consecutive(keys[order], return_inverse=True)
    v_sum = torch.zeros(uniq_keys.numel(), dtype=torch.float32, device=device)
    v_sum.scatter_add_(0, inv, v_all[order])
    r_syn = torch.div(uniq_keys, G, rounding_mode="floor").to(torch.int32)
    c_syn = (uniq_keys % G).to(torch.int32)
    return r_syn, c_syn, v_sum


def gpu_batched_knn(
    Q: torch.Tensor,
    R: torch.Tensor,
    k: int,
    self_ref_pos: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Memory-bounded exact Euclidean kNN on GPU or CPU, with optional exact self-match masking."""
    device = Q.device
    Nq = Q.shape[0]
    Nr = R.shape[0]
    k = min(k, Nr)
    q_norm2 = (Q**2).sum(dim=1, keepdim=True)
    r_norm2 = (R**2).sum(dim=1)[None, :]
    d_out = torch.empty((Nq, k), dtype=torch.float32, device=device)
    i_out = torch.empty((Nq, k), dtype=torch.long, device=device)
    chunk = max(256, min(4096, int(64_000_000 // max(Nr, 1))))
    for s in range(0, Nq, chunk):
        e = min(Nq, s + chunk)
        dist2 = (q_norm2[s:e] + r_norm2 - 2.0 * (Q[s:e] @ R.T)).clamp(min=0.0)
        if self_ref_pos is not None:
            sp_s = self_ref_pos[s:e]
            has_self = sp_s >= 0
            if has_self.any():
                local_rows = torch.nonzero(has_self, as_tuple=False).squeeze(-1)
                dist2[local_rows, sp_s[has_self]] = float("inf")
        vals, idx = torch.topk(dist2, k=k, dim=1, largest=False)
        d_out[s:e] = torch.sqrt(vals.clamp(min=0.0))
        i_out[s:e] = idx
    return d_out, i_out


def _calibrate_pu_bayes(s_obs: np.ndarray) -> tuple[np.ndarray, float]:
    """Self-consistent PU fixed point on density ratio r_i = p_dbl(u_i) / p_obs(u_i)."""
    r_obs = np.exp(np.clip(s_obs.astype(np.float64), -20.0, 20.0))
    if len(r_obs) == 0 or float(np.quantile(r_obs, 0.995)) <= 1.0:
        return np.zeros(len(s_obs), dtype=np.float32), 1e-4

    grid = np.linspace(0.005, 0.45, 180)
    q_vals = np.quantile(r_obs, 1.0 - 0.25 * grid)
    prod = grid * q_vals
    above = np.where(prod >= 1.0)[0]
    if len(above) > 0:
        idx = int(above[0])
        if idx > 0:
            p0, p1 = grid[idx - 1], grid[idx]
            v0, v1 = prod[idx - 1], prod[idx]
            pi_d_hat = float(p0 + (1.0 - v0) / max(v1 - v0, 1e-12) * (p1 - p0))
        else:
            pi_d_hat = float(grid[0])
    else:
        idx = int(np.argmax(prod))
        pi_d_hat = float(grid[idx] * prod[idx])

    pi_d_hat = float(np.clip(pi_d_hat, 1e-4, 0.45))
    p_dbl = np.clip(pi_d_hat * r_obs, 0.0, 1.0)
    return p_dbl.astype(np.float32), pi_d_hat


def score_doublets_nb_pu(
    row: torch.Tensor,
    col: torch.Tensor,
    val_eff: torch.Tensor,
    nb_state: dict,
    batch_idx: torch.Tensor,
    B: int,
    G: int,
    seed: int = 0,
) -> dict:
    """Estimate per-cell doublet posteriors and batch doublet prevalence."""
    device = val_eff.device
    N = nb_state["Z"].shape[0]
    doublet_prob = torch.zeros(N, dtype=torch.float32, device=device)
    log_bf = torch.full((N,), -5.0, dtype=torch.float32, device=device)
    pi_d_batch = torch.zeros(B, dtype=torch.float32, device=device)

    if row.numel() > 1 and not bool(torch.all(row[:-1] <= row[1:]).item()):
        perm = torch.argsort(row, stable=True)
        row = row[perm]
        col = col[perm]
        val_eff = val_eff[perm]

    Z_full = nb_state["Z"]
    L_full = nb_state["L"]

    for b in range(B):
        idx_b = torch.nonzero(batch_idx == b, as_tuple=False).squeeze(-1)
        Nb = idx_b.numel()
        if Nb < 30:
            continue

        Z_obs = Z_full[idx_b]
        L_obs = L_full[idx_b]
        ls_obs = torch.log(L_obs.clamp(min=1.0))

        n_syn = min(max(Nb * 2, 1000), 40000)
        k_nn = max(15, min(60, int(round(math.sqrt(Nb)))))
        sw_b = torch.ones(Nb, dtype=torch.float32, device=device)

        Z_cent = Z_obs - Z_obs.mean(dim=0, keepdim=True)
        axis_vars = (Z_cent**2).mean(dim=0).clamp(min=1e-8)
        tot_var = float(axis_vars.sum().item())
        K_eff = max(1.0, (tot_var**2) / float((axis_vars**2).sum().clamp(min=1e-12).item()))
        sigma_1axis = math.sqrt(tot_var / K_eff)
        ls_med = float(torch.median(ls_obs).item())
        ls_mad = float((torch.median(torch.abs(ls_obs - ls_med)) * 1.4826).clamp(min=0.15).item())
        size_scale = sigma_1axis / ls_mad

        for pu_outer in range(2):
            r_syn, c_syn, v_syn = _build_synthetic_doublet_coo(
                row, col, val_eff, idx_b, sw_b, n_syn, N, G, seed=seed + 101 * b + 19 * pu_outer
            )
            Z_syn, L_syn = project_nb_deviance_frozen(r_syn, c_syn, v_syn, n_syn, nb_state, recenter_cohort=False)
            ls_syn = torch.log(L_syn.clamp(min=1.0))

            U_obs = torch.cat([Z_obs, ((ls_obs - ls_med) * size_scale)[:, None]], dim=1)
            U_syn = torch.cat([Z_syn, ((ls_syn - ls_med) * size_scale)[:, None]], dim=1)
            if Nb > 40000:
                gen_ref = torch.Generator(device=device)
                gen_ref.manual_seed(seed + 303 * b + pu_outer)
                ref_idx = torch.randperm(Nb, device=device, generator=gen_ref)[:40000]
                U_ref_obs = U_obs[ref_idx]
                n_ref_obs = 40000
                U_all = torch.cat([U_ref_obs, U_syn], dim=0)
                # Map each cell in 0..Nb-1 to its position in ref_idx (or -1 if not in ref_idx)
                # so exact self-matches are consistently excluded for ALL cells!
                self_pos = torch.full((Nb,), -1, dtype=torch.long, device=device)
                self_pos[ref_idx] = torch.arange(n_ref_obs, dtype=torch.long, device=device)
                k_comb = min(k_nn * 3, n_ref_obs + n_syn - 1)
                dists_obs, nbrs_obs = gpu_batched_knn(U_obs, U_all, k=k_comb, self_ref_pos=self_pos)
            else:
                n_ref_obs = Nb
                U_all = torch.cat([U_obs, U_syn], dim=0)
                self_pos = torch.arange(Nb, dtype=torch.long, device=device)
                k_comb = min(k_nn * 3, Nb + n_syn - 1)
                dists_obs, nbrs_obs = gpu_batched_knn(U_obs, U_all, k=k_comb, self_ref_pos=self_pos)

            sig_obs = dists_obs[:, k_comb // 2 : k_comb // 2 + 1].clamp(min=1e-4)
            kw_obs = torch.exp(-0.5 * (dists_obs / sig_obs) ** 2)
            is_syn_nb = (nbrs_obs >= n_ref_obs).float()
            is_obs_nb = 1.0 - is_syn_nb

            w_syn = (kw_obs * is_syn_nb).sum(dim=1)
            w_obs = (kw_obs * is_obs_nb).sum(dim=1)
            eps_syn = 0.5
            eps_obs = 0.5 * (float(n_ref_obs) / float(n_syn))
            p_dbl = (w_syn + eps_syn) / (float(n_syn) + eps_syn)
            p_obs = (w_obs + eps_obs) / (float(n_ref_obs) + eps_obs)
            score_obs = torch.log((p_dbl / p_obs).clamp(min=1e-6, max=1e6))

            p_dbl_np, pi_hat = _calibrate_pu_bayes(score_obs.detach().cpu().numpy())
            d_cur = torch.as_tensor(p_dbl_np, dtype=torch.float32, device=device)
            sw_b = (1.0 - d_cur).clamp(min=0.05)

        log_bf[idx_b] = score_obs
        doublet_prob[idx_b] = d_cur
        pi_d_batch[b] = float(pi_hat)

    return {
        "doublet_prob": doublet_prob,
        "log_bf": log_bf,
        "pi_d_batch": pi_d_batch,
    }
