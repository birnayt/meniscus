"""Poisson-thinned depth-matched compositional + joint PU doublet detector (single-equation Bayes KDE)."""
from __future__ import annotations

import math
import numpy as np
import torch

from ._spectral import project_anscombe_nb_frozen


def gpu_batched_knn(
    X_query: torch.Tensor,
    X_ref: torch.Tensor,
    k: int,
    self_ref_pos: torch.Tensor | None = None,
    batch_size: int = 2048,
):
    """Exact batched L2 k-NN with optional exact self-match masking at arbitrary reference positions."""
    device = X_query.device
    Nq = X_query.shape[0]
    Nr = X_ref.shape[0]
    k_eff = min(k, Nr)
    dists_out = torch.empty((Nq, k_eff), dtype=torch.float32, device=device)
    idx_out = torch.empty((Nq, k_eff), dtype=torch.long, device=device)
    ref_norm2 = (X_ref**2).sum(dim=1)[None, :]
    ref_T = X_ref.T

    for s0 in range(0, Nq, batch_size):
        e0 = min(Nq, s0 + batch_size)
        q = X_query[s0:e0]
        q_norm2 = (q**2).sum(dim=1, keepdim=True)
        d2 = (q_norm2 + ref_norm2 - 2.0 * (q @ ref_T)).clamp(min=0.0)
        if self_ref_pos is not None:
            pos = self_ref_pos[s0:e0]
            valid = (pos >= 0) & (pos < Nr)
            if valid.any():
                local_rows = torch.nonzero(valid, as_tuple=False).squeeze(-1)
                d2[local_rows, pos[valid]] = float("inf")
        vals, inds = torch.topk(d2, k=k_eff, dim=1, largest=False, sorted=True)
        dists_out[s0:e0] = torch.sqrt(vals.clamp(min=0.0))
        idx_out[s0:e0] = inds
    return dists_out, idx_out


def _build_synthetic_doublet_coo(
    row: torch.Tensor,
    col: torch.Tensor,
    val: torch.Tensor,
    p1: torch.Tensor,
    p2: torch.Tensor,
    n_syn: int,
    N_total: int,
    G: int,
):
    """Form exact physical droplet sums X_{p1} + X_{p2} in vectorized sparse COO on device."""
    device = val.device
    if row.numel() > 1 and not bool(torch.all(row[:-1] <= row[1:]).item()):
        order = torch.argsort(row.long(), stable=True)
        row_s = row[order].long()
        col_s = col[order]
        val_s = val[order]
    else:
        row_s = row.long()
        col_s = col
        val_s = val
    counts = torch.bincount(row_s, minlength=N_total)
    starts = torch.zeros(N_total + 1, dtype=torch.long, device=device)
    starts[1:] = torch.cumsum(counts, dim=0)

    def gather_parents(parents: torch.Tensor):
        c_p = counts[parents]
        tot = int(c_p.sum().item())
        if tot == 0:
            return (
                torch.empty(0, dtype=torch.int32, device=device),
                torch.empty(0, dtype=torch.int32, device=device),
                torch.empty(0, dtype=torch.float32, device=device),
            )
        p_starts = starts[parents]
        syn_id = torch.repeat_interleave(torch.arange(n_syn, dtype=torch.int32, device=device), c_p)
        cum_c = torch.cumsum(c_p, dim=0)
        group_offsets = torch.repeat_interleave(cum_c - c_p, c_p)
        within = torch.arange(tot, dtype=torch.long, device=device) - group_offsets
        src_pos = torch.repeat_interleave(p_starts, c_p) + within
        return syn_id, col_s[src_pos], val_s[src_pos]

    r1, c1, v1 = gather_parents(p1)
    r2, c2, v2 = gather_parents(p2)
    r_all = torch.cat([r1, r2])
    c_all = torch.cat([c1, c2])
    v_all = torch.cat([v1, v2])
    if r_all.numel() == 0:
        return r_all, c_all, v_all

    keys = r_all.long() * int(G) + c_all.long()
    ord_k = torch.argsort(keys, stable=True)
    keys_s = keys[ord_k]
    v_ord = v_all[ord_k]
    uniq_keys, inv = torch.unique_consecutive(keys_s, return_inverse=True)
    v_sum = torch.zeros(uniq_keys.numel(), dtype=torch.float32, device=device)
    v_sum.scatter_add_(0, inv, v_ord)
    r_out = (uniq_keys // int(G)).to(torch.int32)
    c_out = (uniq_keys % int(G)).to(torch.int32)
    return r_out, c_out, v_sum


def _orth_depth(Z: torch.Tensor, L: torch.Tensor) -> torch.Tensor:
    """Orthogonalize Z against span{1, sqrt(L), log(L)} for the compositional doublet channel."""
    N = Z.shape[0]
    ones = torch.ones((N, 1), dtype=Z.dtype, device=Z.device)
    sL = torch.sqrt(L.clamp(min=1.0))[:, None]
    lL = torch.log(L.clamp(min=1.0))[:, None]
    B = torch.cat(
        [
            ones,
            (sL - sL.mean()) / sL.std().clamp(min=1e-4),
            (lL - lL.mean()) / lL.std().clamp(min=1e-4),
        ],
        dim=1,
    )
    Q, _ = torch.linalg.qr(B, mode="reduced")
    return Z - Q @ (Q.T @ Z)


def _knn_log_density_ratio(
    U_query: torch.Tensor,
    U_obs_ref: torch.Tensor,
    U_syn: torch.Tensor,
    k_comb: int,
    self_ref_pos: torch.Tensor | None,
) -> torch.Tensor:
    """Adaptive-bandwidth Gaussian k-NN log density ratio log(p_syn(u) / p_obs(u))."""
    n_ref_obs = U_obs_ref.shape[0]
    n_syn = U_syn.shape[0]
    U_all = torch.cat([U_obs_ref, U_syn], dim=0)
    dists, nbrs = gpu_batched_knn(U_query, U_all, k=k_comb, self_ref_pos=self_ref_pos)
    sig = dists[:, k_comb // 2 : k_comb // 2 + 1].clamp(min=1e-4)
    kw = torch.exp(-0.5 * (dists / sig) ** 2)
    is_syn = (nbrs >= n_ref_obs).float()
    eps_obs = 0.5 * (float(n_ref_obs) / float(n_syn))
    p_d = ((kw * is_syn).sum(dim=1) + 0.5) / (kw.sum(dim=1) + 0.5 + eps_obs)
    r = (p_d / (1.0 - p_d).clamp(min=1e-6)) * (float(n_ref_obs) / float(n_syn))
    return torch.log(r.clamp(min=1e-6, max=1e6))


def _calibrate_pu_bma_em(s_obs: np.ndarray, s_syn: np.ndarray, sep_comp: float):
    """Single-equation Bayesian Model-Averaged 1-D PU Mixture EM.

    Models observed doublet scores s_obs as a two-component mixture of a Gaussian singlet
    distribution N(mu_0, sigma_0^2) and the empirical synthetic-doublet density f_syn(s)
    estimated via Silverman (1986) KDE on s_syn (uniform 1e-12 numerical floor). Weights
    the posterior by the product of a BIC-penalized log-likelihood weight
    sigmoid(LL_mix - LL_null - 1.0 * log(N)) against the single-Gaussian null H_0 (pi = 0)
    and a smooth compositional separation factor sep_bf^4 / (sep_bf^4 + 0.20^4) — zero
    hard K_raw skip and zero multi-tier fallback.
    """
    n_o = len(s_obs)
    n_s = len(s_syn)
    if n_o < 3 or n_s < 3:
        return np.zeros(n_o, dtype=np.float32), 0.0

    x_o = s_obs.astype(np.float64)
    x_s = s_syn.astype(np.float64)

    # Empirical density f_syn(x_o) via Silverman (1986) robust KDE on synthetic doublet scores
    iqr_s = float(np.subtract(*np.percentile(x_s, [75, 25]))) / 1.349
    sd_s = float(np.std(x_s))
    h_s = 0.9 * max(min(sd_s, iqr_s) if iqr_s > 1e-4 else sd_s, 0.10) * (n_s ** (-0.2))
    lo = float(min(x_o.min(), x_s.min())) - 3.0 * h_s
    hi = float(max(x_o.max(), x_s.max())) + 3.0 * h_s
    grid = np.linspace(lo, hi, 256)
    es = np.exp(-0.5 * ((grid[:, None] - x_s[None, :]) / h_s) ** 2).mean(axis=1) / (math.sqrt(2.0 * math.pi) * h_s)
    f_syn = np.maximum(np.interp(x_o, grid, es), 1e-12)
    s_med_o = float(np.median(x_o))
    iqr_o = float(np.subtract(*np.percentile(x_o, [75, 25]))) / 1.349
    sd_o = max(float(np.std(x_o)), 0.10)
    scale_o = max(min(sd_o, iqr_o) if iqr_o > 1e-4 else sd_o, 0.10)

    # Null model H_0 (pi = 0): single Gaussian N(mu_null, sd_null^2)
    mu_null = float(np.mean(x_o))
    var_null = max(float(np.var(x_o)), 1e-4)
    ll_null = float(np.sum(-0.5 * (math.log(2.0 * math.pi * var_null) + ((x_o - mu_null) ** 2) / var_null)))

    # 2-component PU EM for H_1: (1 - pi) * N(mu_0, var_0) + pi * f_syn(x)
    # Initialize singlet parameters robustly from lower half of x_o
    lo_half = x_o <= s_med_o
    mu_0 = float(np.mean(x_o[lo_half])) if np.any(lo_half) else mu_null
    var_0 = max(scale_o ** 2, 1e-4)
    pi = 0.08
    p_post = np.zeros(n_o, dtype=np.float64)
    for _ in range(20):
        f_sng = np.exp(-0.5 * ((x_o - mu_0) ** 2) / var_0) / math.sqrt(2.0 * math.pi * var_0)
        num = pi * f_syn
        den = np.maximum((1.0 - pi) * f_sng + num, 1e-30)
        p_post = num / den
        pi = float(np.clip(np.mean(p_post), 1e-4, 0.45))
        w0 = np.maximum(1.0 - p_post, 1e-6)
        w0_sum = float(np.sum(w0))
        mu_0 = float(np.sum(w0 * x_o) / w0_sum)
        # Prevent singlet mode from drifting above the observed median plus 0.5 robust SD
        mu_0 = min(mu_0, s_med_o + 0.5 * scale_o)
        var_0 = max(float(np.sum(w0 * ((x_o - mu_0) ** 2)) / w0_sum), 0.25 * (scale_o ** 2), 1e-4)

    f_sng = np.exp(-0.5 * ((x_o - mu_0) ** 2) / var_0) / math.sqrt(2.0 * math.pi * var_0)
    mix_d = np.maximum((1.0 - pi) * f_sng + pi * f_syn, 1e-30)
    ll_mix = float(np.sum(np.log(mix_d)))
    # Penalized BIC-like model weight (1.0 * log(N)) paired with smooth compositional separation
    # Dimensionless log-Bayes-factor separation of synthetic doublets above 0 (p_syn > p_obs):
    # avoids blowing up small noise wobbles when singlet variance var_0 is tiny.
    sep_bf = max(0.0, float(sep_comp))
    delta_bic = (ll_mix - ll_null) - 1.0 * math.log(float(n_o))
    w_bic = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, delta_bic))))
    w_sep = (sep_bf ** 4) / (sep_bf ** 4 + 0.20 ** 4)
    w_h1 = w_bic * w_sep

    prob = np.clip(w_h1 * p_post, 0.0, 1.0).astype(np.float32)
    return prob, float(w_h1 * pi)


def score_doublets_nb_pu(
    row: torch.Tensor,
    col: torch.Tensor,
    val_eff: torch.Tensor,
    spec_state: dict,
    batch_idx: torch.Tensor,
    n_batches: int,
    G: int,
    n_passes: int = 2,
    seed: int = 0,
):
    """Per-batch Poisson-thinned compositional + joint (Z, log L) PU doublet scoring."""
    device = val_eff.device
    Z_obs_all = spec_state["Z"]
    L_obs_all = spec_state["L"]
    N = Z_obs_all.shape[0]

    dbl_prob_all = torch.zeros(N, dtype=torch.float32, device=device)
    log_bf_all = torch.zeros(N, dtype=torch.float32, device=device)
    pi_d_batch = torch.zeros(n_batches, dtype=torch.float32, device=device)

    for b in range(n_batches):
        idx_b = torch.nonzero(batch_idx == b, as_tuple=False).squeeze(-1)
        Nb = int(idx_b.numel())
        if Nb < 3:
            continue

        Z_b = Z_obs_all[idx_b]
        L_b = L_obs_all[idx_b]
        n_syn = min(max(Nb * 2, 1000), 40_000)
        k_nn = max(15, min(60, int(round(math.sqrt(Nb)))))
        gen = torch.Generator(device=device)
        gen.manual_seed(seed + 19 + 37 * b)

        Z_c = Z_b - Z_b.mean(dim=0, keepdim=True)
        var_d = (Z_c**2).mean(dim=0)
        tot_v = float(var_d.sum().item())
        pr = (tot_v * tot_v) / max(float((var_d**2).sum().item()), 1e-8)
        sigma_1axis = math.sqrt(max(tot_v / max(pr, 1.0), 1e-6))

        ls_obs = torch.log(L_b.clamp(min=1.0))
        ls_med = torch.median(ls_obs)
        ls_mad = float((torch.median(torch.abs(ls_obs - ls_med)) * 1.4826).clamp(min=0.15).item())
        size_scale = 0.5 * sigma_1axis / ls_mad

        singlet_w_b = torch.ones(Nb, dtype=torch.float32, device=device)
        score_obs = torch.zeros(Nb, dtype=torch.float32, device=device)
        prob_b = np.zeros(Nb, dtype=np.float32)
        pi_hat = 0.0

        for pu_outer in range(n_passes):
            p_w = singlet_w_b / singlet_w_b.sum().clamp(min=1e-8)
            p1_loc = torch.multinomial(p_w, n_syn, replacement=True, generator=gen)
            p2_loc = torch.multinomial(p_w, n_syn, replacement=True, generator=gen)
            p2_loc = torch.where(p2_loc == p1_loc, (p2_loc + 1) % Nb, p2_loc)
            p3_loc = torch.multinomial(p_w, n_syn, replacement=True, generator=gen)

            r_syn, c_syn, v_syn = _build_synthetic_doublet_coo(
                row, col, val_eff, idx_b[p1_loc], idx_b[p2_loc], n_syn, N, G
            )
            # 1. Exact Poisson-thinning depth-matched compositional synthetic doublets:
            #    Binomial(X_1 + X_2, min(1, L_{p3} / (L_1 + L_2))) matches singlet depth and Poisson variance on homogeneous data
            p_thin_cell = (L_b[p3_loc] / (L_b[p1_loc] + L_b[p2_loc]).clamp(min=1.0)).clamp(min=0.05, max=1.0)
            p_thin_nz = p_thin_cell[r_syn.long()]
            v_int = v_syn.round().clamp(min=0.0)
            # Deterministic isolated RNG state for Binomial thinning
            cpu_rng = torch.get_rng_state()
            cuda_rng = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
            torch.manual_seed(seed + 101 + 37 * b + pu_outer)
            v_thin = torch.distributions.Binomial(total_count=v_int, probs=p_thin_nz).sample()
            torch.set_rng_state(cpu_rng)
            if cuda_rng is not None:
                torch.cuda.set_rng_state(cuda_rng, device)

            nz_t = v_thin > 0
            Z_syn_thin, L_syn_thin = project_anscombe_nb_frozen(
                r_syn[nz_t], c_syn[nz_t], v_thin[nz_t], n_syn, spec_state
            )
            Z_both_orth = _orth_depth(torch.cat([Z_b, Z_syn_thin], dim=0), torch.cat([L_b, L_syn_thin], dim=0))
            Zo_comp = Z_both_orth[:Nb]
            Zs_comp = Z_both_orth[Nb:]

            # 2. Full unthinned synthetic doublets X_1 + X_2 for joint (composition + 2x library-size) channel:
            Z_syn_full, L_syn_full = project_anscombe_nb_frozen(r_syn, c_syn, v_syn, n_syn, spec_state)
            U_obs_j = torch.cat([Z_b, ((ls_obs - ls_med) * size_scale)[:, None]], dim=1)
            U_syn_j = torch.cat(
                [Z_syn_full, ((torch.log(L_syn_full.clamp(min=1.0)) - ls_med) * size_scale)[:, None]],
                dim=1,
            )

            # GPU memory cap: subsample observed reference to 40,000 when Nb > 40,000
            if Nb > 40_000:
                ref_sub = torch.randperm(Nb, device=device, generator=gen)[:40_000]
                Zo_ref = Zo_comp[ref_sub]
                Uo_ref_j = U_obs_j[ref_sub]
                self_pos = torch.full((Nb,), -1, dtype=torch.long, device=device)
                self_pos[ref_sub] = torch.arange(ref_sub.numel(), dtype=torch.long, device=device)
            else:
                Zo_ref = Zo_comp
                Uo_ref_j = U_obs_j
                self_pos = torch.arange(Nb, dtype=torch.long, device=device)

            n_ref = Zo_ref.shape[0]
            k_comb = min(k_nn * 3, n_ref + n_syn - 1)
            sc_comp_o = _knn_log_density_ratio(Zo_comp, Zo_ref, Zs_comp, k_comb, self_pos)
            sc_joint_o = _knn_log_density_ratio(U_obs_j, Uo_ref_j, U_syn_j, k_comb, self_pos)
            g_comp_o = torch.sigmoid(2.0 * sc_comp_o)
            score_obs = sc_comp_o + 0.5 * g_comp_o * (sc_joint_o - sc_comp_o)

            # Evaluate synthetic doublets through the identical scorer for single-equation PU KDE calibration
            n_s_eval = min(n_syn, 4000)
            syn_self = torch.arange(n_ref, n_ref + n_s_eval, dtype=torch.long, device=device)
            sc_comp_s = _knn_log_density_ratio(Zs_comp[:n_s_eval], Zo_ref, Zs_comp, k_comb, syn_self)
            sc_joint_s = _knn_log_density_ratio(U_syn_j[:n_s_eval], Uo_ref_j, U_syn_j, k_comb, syn_self)
            g_comp_s = torch.sigmoid(2.0 * sc_comp_s)
            score_syn = sc_comp_s + 0.5 * g_comp_s * (sc_joint_s - sc_comp_s)

            sep_comp = float((torch.median(sc_comp_s) - torch.median(sc_comp_o)).item())
            prob_b, pi_hat = _calibrate_pu_bma_em(
                score_obs.detach().cpu().numpy(), score_syn.detach().cpu().numpy(), sep_comp
            )
            singlet_w_b = torch.as_tensor(1.0 - prob_b, dtype=torch.float32, device=device).clamp(min=0.05)

        dbl_prob_all[idx_b] = torch.as_tensor(prob_b, dtype=torch.float32, device=device)
        log_bf_all[idx_b] = score_obs.detach()
        pi_d_batch[b] = float(pi_hat)

    return {
        "doublet_prob": dbl_prob_all,
        "log_bf": log_bf_all,
        "pi_d_batch": pi_d_batch,
    }
