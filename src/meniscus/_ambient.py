"""Spike-and-Slab sparse ambient RNA decontamination.

Supports both empirical empty-droplet background profiles and de novo estimation
from filtered counts alone via JSD-merged transcriptional lineages, lysis-mixture
coupling, bivariate capture-efficiency scaling, and sparsity-preserving
Poisson-Gamma thinning (0 -> 0 identically in O(nnz)).
"""
from __future__ import annotations

import numpy as np
import torch


def merge_states_by_jsd(
    row: torch.Tensor,
    col: torch.Tensor,
    val_eff: torch.Tensor,
    state_idx: torch.Tensor,
    singlet_w: torch.Tensor,
    M: int,
    G: int,
    jsd_threshold: float = 0.08,
) -> tuple[torch.Tensor, int]:
    """Merge micro-states into distinct biological lineages via Jensen-Shannon divergence."""
    device = val_eff.device
    if M <= 1:
        return torch.zeros_like(state_idx), 1

    Y = torch.zeros((M, G), dtype=torch.float32, device=device)
    nnz = row.numel()
    chunk = 16_000_000
    for s0 in range(0, nnz, chunk):
        e0 = min(nnz, s0 + chunk)
        rs = row[s0:e0].long()
        cs = col[s0:e0].long()
        Y.view(-1).scatter_add_(0, state_idx[rs] * G + cs, val_eff[s0:e0] * singlet_w[rs])

    top_k = min(3000, G)
    top_g = torch.topk(Y.sum(dim=0), k=top_k).indices
    Y_sub = Y[:, top_g].cpu().numpy().astype(np.float64)

    active = list(range(M))
    parent = list(range(M))
    counts = Y_sub.copy()

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    while len(active) > 1:
        mat = counts[active]
        P = mat / np.maximum(mat.sum(axis=1, keepdims=True), 1.0)
        k_act = len(active)
        best_jsd = 1e9
        best_pair = (-1, -1)
        for i in range(k_act - 1):
            pi = P[i]
            Pj = P[i + 1 :]
            mid = 0.5 * (pi[None, :] + Pj)
            kl1 = np.sum(
                np.where(pi[None, :] > 1e-12, pi[None, :] * np.log((pi[None, :] + 1e-12) / (mid + 1e-12)), 0.0),
                axis=1,
            )
            kl2 = np.sum(
                np.where(Pj > 1e-12, Pj * np.log((Pj + 1e-12) / (mid + 1e-12)), 0.0),
                axis=1,
            )
            jsds = 0.5 * (kl1 + kl2)
            j_rel = int(np.argmin(jsds))
            if jsds[j_rel] < best_jsd:
                best_jsd = float(jsds[j_rel])
                best_pair = (i, i + 1 + j_rel)
        if best_jsd >= jsd_threshold:
            break
        ai, aj = active[best_pair[0]], active[best_pair[1]]
        counts[ai] += counts[aj]
        parent[aj] = ai
        active.pop(best_pair[1])

    roots = sorted(set(find(i) for i in range(M)))
    remap = {r: idx for idx, r in enumerate(roots)}
    lut = torch.tensor([remap[find(i)] for i in range(M)], dtype=torch.long, device=device)
    return lut[state_idx], len(roots)


def _weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    order = np.argsort(values)
    v = values[order]
    w = weights[order]
    cw = np.cumsum(w)
    if cw[-1] <= 0:
        return 0.0
    idx = int(np.searchsorted(cw, q * cw[-1]))
    return float(v[min(idx, len(v) - 1)])


def decontaminate_ambient_spike_slab(
    row: torch.Tensor,
    col: torch.Tensor,
    val_eff: torch.Tensor,
    state_idx: torch.Tensor,
    singlet_w: torch.Tensor,
    batch_idx: torch.Tensor,
    L_eff: torch.Tensor,
    theta_g: torch.Tensor,
    M: int,
    B: int,
    G: int,
    empty_profile: np.ndarray | None = None,
    n_em: int = 6,
) -> dict:
    """Jointly estimate ambient profiles, per-cell ambient loads, and thinned endogenous counts."""
    device = val_eff.device
    N = L_eff.shape[0]
    nnz = row.numel()
    chunk = 16_000_000
    has_empty = empty_profile is not None

    p_bulk = torch.zeros((B, G), dtype=torch.float32, device=device)
    for s0 in range(0, nnz, chunk):
        e0 = min(nnz, s0 + chunk)
        rs = row[s0:e0].long()
        cs = col[s0:e0].long()
        p_bulk.view(-1).scatter_add_(0, batch_idx[rs] * G + cs, val_eff[s0:e0])
    p_bulk = p_bulk / p_bulk.sum(dim=1, keepdim=True).clamp(min=1.0)

    if has_empty:
        ep = np.asarray(empty_profile, dtype=np.float64)
        if ep.ndim == 1:
            ep = np.broadcast_to(ep[None, :], (B, G)).copy()
        ep = np.maximum(ep, 0.0)
        p_emp = ep / np.maximum(ep.sum(axis=1, keepdims=True), 1e-12)
        p_emp_all = torch.as_tensor(p_emp, dtype=torch.float32, device=device)
        p_emp_all = (p_emp_all + 1e-10)
        p_emp_all = p_emp_all / p_emp_all.sum(dim=1, keepdim=True)
        p_amb = p_emp_all.clone()
    else:
        p_emp_all = None
        p_amb = (p_bulk + 1e-10)
        p_amb = p_amb / p_amb.sum(dim=1, keepdim=True)

    lin_idx, M_lin = merge_states_by_jsd(row, col, val_eff, state_idx, singlet_w, M, G, jsd_threshold=0.08)

    a = torch.zeros(N, dtype=torch.float32, device=device)
    s = L_eff.clone().clamp(min=1.0)
    x_cell_nz = val_eff.clone()

    for b in range(B):
        idx_b = torch.nonzero(batch_idx == b, as_tuple=False).squeeze(-1)
        if idx_b.numel() == 0:
            continue

        cb = lin_idx[idx_b]
        wb = singlet_w[idx_b].clamp(min=1e-4)
        Lb = L_eff[idx_b]

        N_bc = torch.zeros(M_lin, dtype=torch.float32, device=device)
        N_bc.scatter_add_(0, cb, wb)
        L_bc = torch.zeros(M_lin, dtype=torch.float32, device=device)
        L_bc.scatter_add_(0, cb, wb * Lb)
        active_c = N_bc >= 10.0
        n_active = int(active_c.sum().item())

        if (not has_empty) and n_active <= 1:
            continue

        Y_cg = torch.zeros((M_lin, G), dtype=torch.float32, device=device)
        for s0 in range(0, nnz, chunk):
            e0 = min(nnz, s0 + chunk)
            rs = row[s0:e0].long()
            mb = (batch_idx[rs] == b)
            if not mb.any():
                continue
            rb = rs[mb]
            cb_nz = col[s0:e0][mb].long()
            vb = val_eff[s0:e0][mb] * singlet_w[rb]
            Y_cg.view(-1).scatter_add_(0, lin_idx[rb] * G + cb_nz, vb)

        P_raw = Y_cg / L_bc.clamp(min=1.0)[:, None]
        P_act_max = P_raw[active_c].max(dim=0).values if n_active > 0 else P_raw.max(dim=0).values
        sig_gene = Y_cg.sum(dim=0) >= 15.0
        p_amb_b = p_amb[b].clone()
        mean_L_c = L_bc / N_bc.clamp(min=1.0)

        contrast_mask = (P_act_max[None, :] >= 10.0 * P_raw.clamp(min=1e-10)) & sig_gene[None, :]
        if has_empty:
            contrast_mask = contrast_mask | ((p_amb_b[None, :] >= 3.0 * P_raw.clamp(min=1e-10)) & (p_amb_b[None, :] >= 2e-5))

        n_con = contrast_mask.sum(dim=1)
        if (not has_empty) and int((n_con >= 5).sum().item()) == 0:
            continue

        p_amb_np = p_amb_b.cpu().numpy()
        Y_np = Y_cg.cpu().numpy()
        N_np = N_bc.cpu().numpy()
        cm_np = contrast_mask.cpu().numpy()
        mL_np = mean_L_c.cpu().numpy()

        a_bar_np = np.zeros(M_lin, dtype=np.float64)
        for c in range(M_lin):
            if (not active_c[c]) or n_con[c] < 3:
                continue
            m_c = cm_np[c] & (p_amb_np > 1e-5)
            if m_c.sum() < 3:
                continue
            imp_a = Y_np[c, m_c] / np.maximum(N_np[c] * p_amb_np[m_c], 1e-8)
            a_est = _weighted_quantile(imp_a, p_amb_np[m_c], 0.35)
            a_bar_np[c] = min(max(a_est, 0.0), 0.25 * mL_np[c])

        a_bar_c = torch.as_tensor(a_bar_np, dtype=torch.float32, device=device)
        valid_a = active_c & (a_bar_c > 0)
        if not valid_a.any():
            continue
        a_shared = float(torch.median(a_bar_c[valid_a]).item())
        a_bar_c = torch.where(valid_a, a_bar_c, torch.full_like(a_bar_c, a_shared))

        bic_pen = 0.5 * torch.log(N_bc.clamp(min=2.0) + 1.0)[:, None]
        q_sil = torch.zeros((M_lin, G), dtype=torch.float32, device=device)
        th_row = theta_g[None, :].clamp(min=1.0)

        for _ in range(n_em):
            mu_amb_cg = (N_bc[:, None] * a_bar_c[:, None] * p_amb_b[None, :]).clamp(min=1e-8)
            eff_th = (N_bc[:, None] * torch.minimum(th_row, torch.full_like(th_row, 2.0))).clamp(min=2.0)
            pos_ex = Y_cg > mu_amb_cg
            ll_gain = torch.where(
                pos_ex,
                Y_cg * torch.log((Y_cg / mu_amb_cg).clamp(min=1.0))
                - (Y_cg + eff_th) * torch.log(((Y_cg + eff_th) / (mu_amb_cg + eff_th)).clamp(min=1.0)),
                torch.zeros_like(Y_cg),
            )
            q_sil = torch.where(
                contrast_mask,
                torch.sigmoid((bic_pen + 1.5 - ll_gain).clamp(-20.0, 20.0)),
                torch.zeros_like(Y_cg),
            )

            num_c = (q_sil * Y_cg).sum(dim=1)
            den_c = (N_bc[:, None] * q_sil * p_amb_b[None, :]).sum(dim=1)
            has_den = (den_c > 1e-4) & active_c
            a_mle = torch.where(has_den, num_c / den_c.clamp(min=1e-6), torch.full_like(a_bar_c, a_shared))
            a_shared = float(torch.median(a_mle[has_den]).item()) if has_den.any() else a_shared
            w_sh = den_c / (den_c + 20.0)
            a_bar_c = torch.minimum((w_sh * a_mle + (1.0 - w_sh) * a_shared).clamp(min=0.0), 0.25 * mean_L_c)

            # Conjugate Dirichlet-Multinomial Empirical-Bayes ambient profile update:
            # Uses off-lineage silent counts in both de novo and empty-droplet modes so skewed
            # low-UMI empty barcodes automatically adapt toward the observed cellular soup.
            y_amb_g = (q_sil * Y_cg).sum(dim=0)
            tot_amb_obs = float(y_amb_g.sum().item())
            if tot_amb_obs > 10.0:
                Y_endo_cg = (Y_cg - N_bc[:, None] * a_bar_c[:, None] * p_amb_b[None, :]).clamp(min=0.0) * (1.0 - q_sil)
                P_endo = Y_endo_cg / Y_endo_cg.sum(dim=1, keepdim=True).clamp(min=1.0)
                silent_any = (q_sil.max(dim=0).values > 0.3) & sig_gene
                if int(silent_any.sum().item()) >= 5:
                    P_sub = P_endo[:, silent_any]
                    E_sub = ((N_bc * a_bar_c)[:, None] * q_sil[:, silent_any]).sum(dim=0).clamp(min=1e-6)
                    y_sub = y_amb_g[silent_any]
                    omega = N_bc / N_bc.sum().clamp(min=1.0)
                    for _ in range(10):
                        mix = (omega @ P_sub).clamp(min=1e-12)
                        omega = omega * ((P_sub @ (y_sub / mix)) / (P_sub @ E_sub).clamp(min=1e-8))
                        omega = omega / omega.sum().clamp(min=1e-12)
                    p_lysis = (omega @ P_endo).clamp(min=1e-10)
                    p_lysis = p_lysis / p_lysis.sum()
                    if has_empty:
                        w_data = tot_amb_obs / (tot_amb_obs + 200.0)
                        p_amb_b = (1.0 - w_data) * p_emp_all[b] + w_data * p_lysis
                        p_amb_b = p_amb_b / p_amb_b.sum().clamp(min=1e-12)
                    else:
                        p_amb_b = p_lysis

        p_amb[b] = p_amb_b

        obs_sil_glob = torch.zeros(N, dtype=torch.float32, device=device)
        for s0 in range(0, nnz, chunk):
            e0 = min(nnz, s0 + chunk)
            rs = row[s0:e0].long()
            mb = (batch_idx[rs] == b)
            if not mb.any():
                continue
            rb = rs[mb]
            cb_nz = col[s0:e0][mb].long()
            obs_sil_glob.scatter_add_(0, rb, val_eff[s0:e0][mb] * q_sil[lin_idx[rb], cb_nz])
        obs_sil_b = obs_sil_glob[idx_b]
        mass_sil_i = (q_sil * p_amb_b[None, :]).sum(dim=1)[cb]

        log_L_b = torch.log(Lb.clamp(min=1.0))
        mu_logL_c = torch.zeros(M_lin, dtype=torch.float32, device=device)
        mu_logL_c.scatter_add_(0, cb, wb * log_L_b)
        mu_logL_c = mu_logL_c / N_bc.clamp(min=1.0)
        d_logL = log_L_b - mu_logL_c[cb]

        pos_sil = (obs_sil_b > 0.5) & (mass_sil_i > 1e-4)
        if int(pos_sil.sum().item()) >= 20:
            log_a_emp = torch.log((obs_sil_b[pos_sil] / mass_sil_i[pos_sil]).clamp(min=0.5))
            ds_p = d_logL[pos_sil]
            var_ds = ((ds_p - ds_p.mean()) ** 2).mean().clamp(min=0.05)
            cov_ds = ((ds_p - ds_p.mean()) * (log_a_emp - log_a_emp.mean())).mean()
            beta_e = float((cov_ds / var_ds).clamp(0.0, 1.0).item())
        else:
            beta_e = 0.5

        prior_log_a = torch.log(a_bar_c[cb].clamp(min=0.1)) + beta_e * d_logL
        inv_s2 = 2.0
        u = prior_log_a.clone()
        u_max = torch.log((0.35 * Lb).clamp(min=1.0))
        for _ in range(4):
            eu = torch.exp(u).clamp(max=1e7)
            grad = obs_sil_b - eu * mass_sil_i - (u - prior_log_a) * inv_s2
            hess = -(eu * mass_sil_i + inv_s2)
            u = torch.minimum((u - grad / hess).clamp(min=-6.0), u_max)

        a_b = torch.where(a_bar_c[cb] > 1e-3, torch.exp(u), torch.zeros_like(u))
        a[idx_b] = a_b
        s[idx_b] = (Lb - a_b).clamp(min=1.0)

        Y_endo_cg = (Y_cg - N_bc[:, None] * a_bar_c[:, None] * p_amb_b[None, :]).clamp(min=0.0) * (1.0 - q_sil)
        P_endo_cg = Y_endo_cg / Y_endo_cg.sum(dim=1, keepdim=True).clamp(min=1.0)
        for s0 in range(0, nnz, chunk):
            e0 = min(nnz, s0 + chunk)
            rs = row[s0:e0].long()
            mb = (batch_idx[rs] == b)
            if not mb.any():
                continue
            rb = rs[mb]
            cb_nz = col[s0:e0][mb].long()
            mu_endo_s = s[rb] * P_endo_cg[lin_idx[rb], cb_nz]
            mu_amb_s = a[rb] * p_amb_b[cb_nz]
            cell_frac = (mu_endo_s / (mu_endo_s + mu_amb_s).clamp(min=1e-12)).clamp(0.0, 1.0)
            sl = x_cell_nz[s0:e0]
            sl[mb] = val_eff[s0:e0][mb] * cell_frac

    return {
        "x_cell_nz": x_cell_nz,
        "a": a,
        "s": s,
        "p_amb": p_amb,
        "M_lin": M_lin,
    }
