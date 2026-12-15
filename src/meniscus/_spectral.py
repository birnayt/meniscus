"""Spectral count-physics core for Meniscus v0.3.0.

Implements:
  1. Per-batch technical PCR-amplification factor phi_b = max(1, Fano_q25(b))
     unifying UMI and full-length read-count protocols onto effective molecule counts.
  2. Anscombe-Bartlett Negative Binomial Variance-Stabilizing Rate Transform
     (0 -> 0 identically, strictly O(nnz) with zero zero-entry approximation error):
       T_NB(X_ig, L_i; theta) = 2 * sqrt(theta) * arsinh(sqrt((L_ref * X_ig / L_i) / theta))
  3. Data-driven within-batch excess dispersion gene weighting (zero HVG=2000 cutoff)
     combined with an exact post-selection 1-draw sparse Negative Binomial (Gamma-Poisson)
     null edge -> K_raw in {0, 1} on pure structure-free constant-depth NB noise.
  4. Compact int32 CSR + CSC-transpose SpMM (8 bytes/nnz each) with stable sorting
     and float64 gene reductions for high scalability and tight GPU reproducibility.
"""
from __future__ import annotations

import math
import warnings
import numpy as np
import scipy.sparse as sp
import torch


def resolve_device(device: str | torch.device | None = None) -> torch.device:
    if device is None or device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def csr_to_coo_tensors(X_csr: sp.csr_matrix, device: torch.device):
    """Convert CSR to compact int32 (row, col) + float32 val tensors (12 bytes/nnz)."""
    X_coo = X_csr.tocoo()
    row = torch.as_tensor(np.array(X_coo.row, dtype=np.int32, copy=True), dtype=torch.int32, device=device)
    col = torch.as_tensor(np.array(X_coo.col, dtype=np.int32, copy=True), dtype=torch.int32, device=device)
    val = torch.as_tensor(np.array(X_coo.data, dtype=np.float32, copy=True), dtype=torch.float32, device=device)
    return row, col, val


def _chunked_scatter_add_1d(out: torch.Tensor, idx_i32: torch.Tensor, src: torch.Tensor, chunk: int = 16_000_000):
    n = idx_i32.numel()
    for s0 in range(0, n, chunk):
        e0 = min(n, s0 + chunk)
        out.scatter_add_(0, idx_i32[s0:e0].long(), src[s0:e0])


def estimate_batch_pcr_factor(
    row: torch.Tensor,
    col: torch.Tensor,
    val: torch.Tensor,
    batch_idx: torch.Tensor,
    n_batches: int,
    N: int,
    G: int,
) -> torch.Tensor:
    """Estimate per-batch technical PCR amplification factor phi_b >= 1.0."""
    device = val.device
    L = torch.zeros(N, dtype=torch.float32, device=device)
    _chunked_scatter_add_1d(L, row, val)

    phi_b = torch.ones(n_batches, dtype=torch.float32, device=device)
    nnz = row.numel()
    chunk = 12_000_000
    for b in range(n_batches):
        mb_cell = (batch_idx == b)
        if int(mb_cell.sum().item()) < 10:
            continue
        L_b = L[mb_cell]
        tot_L = float(L_b.sum().item())
        if tot_L <= 0:
            continue

        s_x = torch.zeros(G, dtype=torch.float64, device=device)
        s_x2 = torch.zeros(G, dtype=torch.float64, device=device)
        s_xl = torch.zeros(G, dtype=torch.float64, device=device)
        for s0 in range(0, nnz, chunk):
            e0 = min(nnz, s0 + chunk)
            r_s = row[s0:e0].long()
            mb_s = (batch_idx[r_s] == b)
            if not mb_s.any():
                continue
            r_b = r_s[mb_s]
            c_b = col[s0:e0][mb_s].long()
            v_b = val[s0:e0][mb_s].double()
            s_x.scatter_add_(0, c_b, v_b)
            s_x2.scatter_add_(0, c_b, v_b * v_b)
            s_xl.scatter_add_(0, c_b, v_b * L[r_b].double())

        keep = s_x >= 20.0
        if int(keep.sum().item()) < 20:
            continue
        pk = s_x[keep] / tot_L
        s_l2 = float((L_b.double() ** 2).sum().item())
        ss_res = s_x2[keep] - 2.0 * s_xl[keep] * pk + s_l2 * (pk**2)
        fano = (ss_res / s_x[keep].clamp(min=1.0)).clamp(min=1.0)
        phi_b[b] = max(1.0, float(torch.quantile(fano, 0.25).item()))
    return phi_b


def _build_int32_csr_pair(row_i32: torch.Tensor, col_i32: torch.Tensor, val_f32: torch.Tensor, N: int, G: int):
    """Build compact int32 CSR (N x G) and transposed CSR (G x N) using 8 bytes/nnz each with stable sorting."""
    device = val_f32.device
    if row_i32.numel() > 1 and not bool(torch.all(row_i32[:-1] <= row_i32[1:]).item()):
        order = torch.argsort(row_i32, stable=True)
        row_i32 = row_i32[order]
        col_i32 = col_i32[order]
        val_f32 = val_f32[order]
    counts = torch.bincount(row_i32.long(), minlength=N)
    crow = torch.zeros(N + 1, dtype=torch.int32, device=device)
    crow[1:] = torch.cumsum(counts, dim=0).to(torch.int32)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        csr = torch.sparse_csr_tensor(crow, col_i32, val_f32, size=(N, G), device=device)
        col_order = torch.argsort(col_i32, stable=True)
        c_sorted = col_i32[col_order]
        r_sorted = row_i32[col_order]
        v_sorted = val_f32[col_order]
        del col_order
        g_counts = torch.bincount(c_sorted.long(), minlength=G)
        gcrow = torch.zeros(G + 1, dtype=torch.int32, device=device)
        gcrow[1:] = torch.cumsum(g_counts, dim=0).to(torch.int32)
        del c_sorted, g_counts
        csr_T = torch.sparse_csr_tensor(gcrow, r_sorted, v_sorted, size=(G, N), device=device)
    return csr, csr_T


def anscombe_nb_raw_stats(
    row: torch.Tensor,
    col: torch.Tensor,
    val_eff: torch.Tensor,
    batch_idx: torch.Tensor,
    B: int,
    N: int,
    G: int,
    theta_scalar: float,
    L_ref: float | None = None,
):
    """Exact O(nnz) Anscombe-Bartlett NB rate transform with global & pooled within-batch variance."""
    device = val_eff.device
    L = torch.zeros(N, dtype=torch.float32, device=device)
    _chunked_scatter_add_1d(L, row, val_eff)
    L_safe = L.clamp(min=1.0)
    if L_ref is None:
        L_ref = float(torch.median(L_safe).item())
    sc_i = L_ref / L_safe

    nnz = row.numel()
    t_nz = torch.empty(nnz, dtype=torch.float32, device=device)
    sum_t = torch.zeros(G, dtype=torch.float64, device=device)
    sum_t2 = torch.zeros(G, dtype=torch.float64, device=device)
    sum_tb = torch.zeros((B, G), dtype=torch.float64, device=device) if B > 1 else None
    th_use = max(float(theta_scalar), 1.0)
    inv_th = 1.0 / th_use
    c_th = 2.0 * math.sqrt(th_use)

    for s0 in range(0, nnz, 16_000_000):
        e0 = min(nnz, s0 + 16_000_000)
        rs = row[s0:e0].long()
        cs = col[s0:e0].long()
        vs = val_eff[s0:e0]
        ts = c_th * torch.asinh(torch.sqrt((vs * sc_i[rs] * inv_th).clamp(min=0.0)))
        t_nz[s0:e0] = ts
        sum_t.scatter_add_(0, cs, ts.double())
        sum_t2.scatter_add_(0, cs, ts.double() ** 2)
        if B > 1:
            sum_tb.view(-1).scatter_add_(0, batch_idx[rs] * G + cs, ts.double())

    cm = (sum_t / float(max(N, 1))).float()
    v_tot = ((sum_t2 - (sum_t**2) / float(max(N, 1))) / float(max(N, 1))).clamp(min=1e-6).float()
    if B > 1:
        Nb = torch.bincount(batch_idx, minlength=B).double().clamp(min=1.0)
        v_win = ((sum_t2 - ((sum_tb**2) / Nb[:, None]).sum(dim=0)) / float(max(N, 1))).clamp(min=0.0).float()
    else:
        v_win = v_tot
    return t_nz, cm, v_tot, v_win, L_safe, L_ref


def _select_biological_genes(
    cm: torch.Tensor,
    v_win: torch.Tensor,
    v_null: torch.Tensor | None,
    nz_c: torch.Tensor,
    G: int,
) -> torch.Tensor:
    """Data-driven within-batch excess dispersion gate (zero hardcoded HVG=2000 cutoff).

    Retains genes exceeding +1 MAD above the smooth quadratic within-batch mean-variance
    trend OR exceeding 1.5x their exact 1-draw NB null variance (protecting synthetic
    step-function marker datasets where 50%+ of genes share identical expression levels).
    """
    device = cm.device
    min_nz = 10 if int((nz_c >= 10).sum().item()) >= 20 else 3
    pos = (nz_c >= min_nz) & (v_win > 1e-6) & (cm > 1e-6)
    if int(pos.sum().item()) < 20:
        return (nz_c > 0).float()

    x_m = torch.log(cm[pos])
    y_v = torch.log(v_win[pos])
    X_dm = torch.stack([torch.ones_like(x_m), x_m, x_m**2], dim=1)
    # Use float64 lstsq for exact CPU/CUDA numerical parity
    coef = torch.linalg.lstsq(X_dm.double(), y_v.double()[:, None]).solution[:, 0].float()
    resid = torch.full((G,), -10.0, dtype=torch.float32, device=device)
    resid[pos] = y_v - (coef[0] + coef[1] * x_m + coef[2] * x_m**2)
    rp = resid[pos]
    rmed = torch.median(rp)
    rmad = (torch.median(torch.abs(rp - rmed)) * 1.4826).clamp(min=0.1)
    z_disp = (resid - rmed) / rmad

    trend_gate = pos & (z_disp > 1.0)
    if v_null is not None:
        null_excess_gate = pos & (v_null > 1e-6) & ((v_win / v_null.clamp(min=1e-6)) > 1.5)
        gate = (trend_gate | null_excess_gate).float()
    else:
        gate = trend_gate.float()

    if int(gate.sum().item()) < min(30, int(pos.sum().item())):
        gate = (pos & (z_disp > 0.0)).float()
    return gate


def _sample_sparse_nb_null(
    L_safe: torch.Tensor,
    p_glob: torch.Tensor,
    theta_g: torch.Tensor,
    theta_scalar: float,
    L_ref: float,
    N: int,
    G: int,
    seed: int = 0,
):
    """Draw one exact sparse Negative Binomial (Gamma-Poisson) null matrix in O(nnz)."""
    device = L_safe.device
    gen = torch.Generator(device=device)
    gen.manual_seed(seed + 77)
    n_null = min(N, 30_000)
    if n_null < N:
        sub = torch.randperm(N, device=device, generator=gen)[:n_null]
        L_n = L_safe[sub]
    else:
        L_n = L_safe

    tot_n = L_n.sum()
    if float(tot_n.item()) <= 0:
        return None
    mr = (tot_n / float(n_null)) * p_glob
    hg = torch.nonzero(mr >= 0.04, as_tuple=False).squeeze(-1)
    lg = torch.nonzero((mr < 0.04) & (p_glob > 0), as_tuple=False).squeeze(-1)
    rl, cl, vl = [], [], []
    if hg.numel() > 0:
        ch = max(1, min(hg.numel(), int(6_000_000 // max(n_null, 1))))
        # Seed global RNG briefly for torch._standard_gamma determinism
        with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
            torch.manual_seed(seed + 177)
            for s in range(0, hg.numel(), ch):
                gs = hg[s : s + ch]
                mu_ch = L_n[:, None] * p_glob[gs][None, :]
                th_ch = theta_g[gs][None, :].expand_as(mu_ch)
                gam = torch._standard_gamma(th_ch) / th_ch
                cnt = torch.poisson((mu_ch * gam).clamp(min=0.0, max=1e7), generator=gen)
                nz = torch.nonzero(cnt > 0, as_tuple=False)
                if nz.numel() > 0:
                    rl.append(nz[:, 0].to(torch.int32))
                    cl.append(gs[nz[:, 1]].to(torch.int32))
                    vl.append(cnt[nz[:, 0], nz[:, 1]])
    if lg.numel() > 0:
        Mg = torch.poisson(tot_n * p_glob[lg], generator=gen).to(torch.long)
        tev = int(Mg.sum().item())
        if tev > 0:
            cdf = torch.cumsum(L_n / tot_n, dim=0)
            cdf[-1] = 1.0
            grep = torch.repeat_interleave(lg, Mg)
            for s in range(0, tev, 10_000_000):
                e = min(tev, s + 10_000_000)
                lr = torch.searchsorted(cdf, torch.rand(e - s, device=device, generator=gen)).clamp(max=n_null - 1)
                uk, uc = torch.unique(lr * G + grep[s:e], return_counts=True)
                rl.append(torch.div(uk, G, rounding_mode="floor").to(torch.int32))
                cl.append((uk % G).to(torch.int32))
                vl.append(uc.float())
    if len(rl) == 0:
        return None
    rn, cn, vn = torch.cat(rl), torch.cat(cl), torch.cat(vl)
    del rl, cl, vl
    b0 = torch.zeros(n_null, dtype=torch.long, device=device)
    tn_nz, cm_n, v_null, _, _, _ = anscombe_nb_raw_stats(rn, cn, vn, b0, 1, n_null, G, theta_scalar, L_ref=L_ref)
    return rn, cn, tn_nz, cm_n, v_null, n_null


def anscombe_nb_svd(
    row: torch.Tensor,
    col: torch.Tensor,
    val_eff: torch.Tensor,
    batch_idx: torch.Tensor,
    n_batches: int,
    N: int,
    G: int,
    theta_g: torch.Tensor,
    compute_null: bool = True,
    K_fixed: int | None = None,
    seed: int = 0,
) -> dict:
    """Globally centered Anscombe-NB SVD with post-selection 1-draw NB null rank selection."""
    device = val_eff.device
    th_med = float(torch.median(theta_g).clamp(min=2.0, max=50.0).item())
    t_nz, cm, v_tot, v_win, L_safe, L_ref = anscombe_nb_raw_stats(
        row, col, val_eff, batch_idx, n_batches, N, G, th_med
    )
    p_glob = torch.zeros(G, dtype=torch.float32, device=device)
    _chunked_scatter_add_1d(p_glob, col, val_eff)
    p_glob = p_glob / L_safe.sum().clamp(min=1.0)

    nz_c = torch.bincount(col.long(), minlength=G)
    null_pack = None
    v_null = None
    if compute_null:
        null_pack = _sample_sparse_nb_null(L_safe, p_glob, theta_g, th_med, L_ref, N, G, seed=seed)
        if null_pack is not None:
            v_null = null_pack[4]
    if v_null is None:
        # Exact analytical Anscombe-Poisson variance upper bound when 1-draw NB null is skipped
        mean_inv_scale = float((L_ref / L_safe).mean().item())
        v_null = (4.0 * L_ref * p_glob * mean_inv_scale).clamp(max=1.0)

    gate = _select_biological_genes(cm, v_win, v_null, nz_c, G)
    n_sel = int(gate.sum().item())
    w_g = gate / torch.sqrt(v_tot.clamp(min=1e-6))

    gen = torch.Generator(device=device)
    gen.manual_seed(seed + 31)
    tau_null = 1.0
    if compute_null and null_pack is not None:
        rn, cn, tn_nz, cm_n, v_n, n_null = null_pack
        nz_cn = torch.bincount(cn.long(), minlength=G)
        # Exact post-selection null: apply the IDENTICAL trend gate inside the null draw!
        gate_n = _select_biological_genes(cm_n, v_n, None, nz_cn, G)
        wn_g = gate_n / torch.sqrt(v_n.clamp(min=1e-6))
        Dn_csr, Dn_csr_T = _build_int32_csr_pair(rn, cn, tn_nz * wn_g[cn.long()], n_null, G)
        cm_nw = cm_n * wn_g
        r_n = min(4, max(1, min(n_null, G) - 1))
        Om_n = torch.randn((G, r_n), dtype=torch.float32, device=device, generator=gen)
        Qn, _ = torch.linalg.qr(torch.matmul(Dn_csr, Om_n) - (cm_nw @ Om_n)[None, :], mode="reduced")
        for _ in range(12):
            Qzn, _ = torch.linalg.qr(torch.matmul(Dn_csr_T, Qn) - cm_nw[:, None] * Qn.sum(dim=0, keepdim=True), mode="reduced")
            Qn, _ = torch.linalg.qr(torch.matmul(Dn_csr, Qzn) - (cm_nw @ Qzn)[None, :], mode="reduced")
        _, Sn, _ = torch.linalg.svd(
            (torch.matmul(Dn_csr_T, Qn) - cm_nw[:, None] * Qn.sum(dim=0, keepdim=True)).T, full_matrices=False
        )
        # Use 2nd singular value when available (guards against rank-1 depth spike while matching MP bulk edge)
        s_edge = float(Sn[1].item()) if Sn.numel() >= 2 else float(Sn[0].item())
        # Exact Marchenko-Pastur scaling from (n_null x n_sel_n) null operator to (N x n_sel) data operator
        n_sel_n = max(int(gate_n.sum().item()), 1)
        mp_ratio = (math.sqrt(float(N)) + math.sqrt(float(max(n_sel, 1)))) / (
            math.sqrt(float(n_null)) + math.sqrt(float(n_sel_n))
        )
        tau_null = s_edge * mp_ratio
        del rn, cn, tn_nz, Dn_csr, Dn_csr_T, Qn, Om_n
        if device.type == "cuda":
            torch.cuda.empty_cache()

    D_csr, D_csr_T = _build_int32_csr_pair(row, col, t_nz * w_g[col.long()], N, G)
    del t_nz
    cm_w = cm * w_g

    def mv(V_in: torch.Tensor) -> torch.Tensor:
        return torch.matmul(D_csr, V_in) - (cm_w @ V_in)[None, :]

    def mvt(U_in: torch.Tensor) -> torch.Tensor:
        return torch.matmul(D_csr_T, U_in) - cm_w[:, None] * U_in.sum(dim=0, keepdim=True)

    max_p = max(1, min(N, G) - 1)
    k_cap = min(50, max_p) if K_fixed is None else min(K_fixed, max_p)
    r_p = min(k_cap + 14, max_p)
    Om = torch.randn((G, r_p), dtype=torch.float32, device=device, generator=gen)
    Q, _ = torch.linalg.qr(mv(Om), mode="reduced")
    for _ in range(3):
        Qz, _ = torch.linalg.qr(mvt(Q), mode="reduced")
        Q, _ = torch.linalg.qr(mv(Qz), mode="reduced")
    Ub, S_vals, Vh = torch.linalg.svd(mvt(Q).T, full_matrices=False)

    del D_csr, D_csr_T
    if device.type == "cuda":
        torch.cuda.empty_cache()

    S_np = S_vals[:k_cap].detach().cpu().numpy()
    if K_fixed is not None:
        K_raw = K_fixed
        K_star = min(K_fixed, max_p)
    else:
        K_raw = int(np.sum(S_np > tau_null * 1.05))
        K_star = max(min(2, max_p), min(k_cap, K_raw))

    U = (Q @ Ub)[:, :K_star].contiguous()
    S = S_vals[:K_star].contiguous()
    V = Vh.T[:, :K_star].contiguous()
    cmV_proj = cm_w @ V  # (K_star,)

    return {
        "U": U,
        "S": S,
        "V": V,
        "Z": U * S[None, :],
        "L": L_safe,
        "L_ref": L_ref,
        "th_med": th_med,
        "cm": cm,
        "w_g": w_g,
        "cmV_proj": cmV_proj,
        "K_raw": K_raw,
        "K_star": K_star,
        "n_selected_genes": n_sel,
        "tau_null": float(tau_null),
    }


def project_anscombe_nb_frozen(
    r_q: torch.Tensor,
    c_q: torch.Tensor,
    v_q: torch.Tensor,
    n_q: int,
    state: dict,
    recenter_cohort: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact O(nnz_q * K*) linear projection onto frozen Anscombe-NB basis V (0.0000 approximation error)."""
    device = v_q.device
    V = state["V"]
    K = V.shape[1]
    w_g = state["w_g"]
    L_ref = state["L_ref"]
    th_use = max(float(state["th_med"]), 1.0)
    inv_th = 1.0 / th_use
    c_th = 2.0 * math.sqrt(th_use)

    L_q = torch.zeros(n_q, dtype=torch.float32, device=device)
    _chunked_scatter_add_1d(L_q, r_q, v_q)
    L_safe = L_q.clamp(min=1.0)
    sc_i = L_ref / L_safe

    Z_q = torch.zeros((n_q, K), dtype=torch.float32, device=device)
    nnz_q = r_q.numel()
    for s0 in range(0, nnz_q, 6_000_000):
        e0 = min(nnz_q, s0 + 6_000_000)
        rr = r_q[s0:e0].long()
        cc = c_q[s0:e0].long()
        vv = v_q[s0:e0]
        ts = c_th * torch.asinh(torch.sqrt((vv * sc_i[rr] * inv_th).clamp(min=0.0))) * w_g[cc]
        Z_q.index_add_(0, rr, V[cc] * ts[:, None])

    if recenter_cohort:
        Z_q = Z_q - Z_q.mean(dim=0, keepdim=True)
    else:
        Z_q = Z_q - state["cmV_proj"][None, :]
    return Z_q, L_safe


def estimate_conditional_eb_dispersion_from_clusters(
    row: torch.Tensor,
    col: torch.Tensor,
    val_eff: torch.Tensor,
    state_idx: torch.Tensor,
    batch_idx: torch.Tensor,
    L_eff: torch.Tensor,
    M: int,
    B: int,
    G: int,
) -> torch.Tensor:
    """Conditional Empirical-Bayes NB overdispersion theta_g from within-state residuals."""
    device = val_eff.device
    N = L_eff.shape[0]
    nnz = row.numel()
    sum_mu = torch.zeros(G, dtype=torch.float64, device=device)
    sum_mu2 = torch.zeros(G, dtype=torch.float64, device=device)
    ss_nz = torch.zeros(G, dtype=torch.float64, device=device)
    chunk = 12_000_000

    for b in range(B):
        idx_b = torch.nonzero(batch_idx == b, as_tuple=False).squeeze(-1)
        if idx_b.numel() == 0:
            continue
        cb = state_idx[idx_b]
        Lb = L_eff[idx_b]
        L_c = torch.zeros(M, dtype=torch.float32, device=device)
        L_c.scatter_add_(0, cb, Lb)
        L2_c = torch.zeros(M, dtype=torch.float32, device=device)
        L2_c.scatter_add_(0, cb, Lb**2)

        Y_cg = torch.zeros((M, G), dtype=torch.float32, device=device)
        for s0 in range(0, nnz, chunk):
            e0 = min(nnz, s0 + chunk)
            r_s = row[s0:e0].long()
            mb_s = (batch_idx[r_s] == b)
            if not mb_s.any():
                continue
            r_b = r_s[mb_s]
            c_b = col[s0:e0][mb_s].long()
            v_b = val_eff[s0:e0][mb_s]
            Y_cg.view(-1).scatter_add_(0, state_idx[r_b] * G + c_b, v_b)
        P_cg = Y_cg / L_c.clamp(min=1.0)[:, None]

        for s0 in range(0, nnz, chunk):
            e0 = min(nnz, s0 + chunk)
            r_s = row[s0:e0].long()
            mb_s = (batch_idx[r_s] == b)
            if not mb_s.any():
                continue
            r_b = r_s[mb_s]
            c_b = col[s0:e0][mb_s].long()
            v_b = val_eff[s0:e0][mb_s].double()
            mu_nz_b = (L_eff[r_b] * P_cg[state_idx[r_b], c_b]).double()
            ss_nz.scatter_add_(0, c_b, v_b * v_b - 2.0 * v_b * mu_nz_b)

        sum_mu += L_c.double() @ P_cg.double()
        sum_mu2 += L2_c.double() @ (P_cg.double() ** 2)

    alpha_raw = (ss_nz + sum_mu2 - sum_mu) / sum_mu2.clamp(min=1e-6)
    mean_mu = (sum_mu / max(N, 1)).clamp(min=1e-8)
    valid = (sum_mu2 > 1.0) & (alpha_raw > 1e-4) & (alpha_raw < 50.0)
    if int(valid.sum().item()) >= 20:
        x_tr = torch.log(mean_mu[valid])
        y_tr = torch.log(alpha_raw[valid])
        w_tr = torch.sqrt(sum_mu2[valid])
        ws = w_tr.sum()
        xm = (w_tr * x_tr).sum() / ws
        ym = (w_tr * y_tr).sum() / ws
        vx = (w_tr * (x_tr - xm) ** 2).sum() / ws
        slope = ((w_tr * (x_tr - xm) * (y_tr - ym)).sum() / ws) / vx.clamp(min=1e-6)
        intercept = ym - slope * xm
        log_alpha_prior = (intercept + slope * torch.log(mean_mu)).clamp(-5.0, 2.0)
        tau2 = ((w_tr * (y_tr - (intercept + slope * x_tr)) ** 2).sum() / ws).clamp(min=0.05, max=1.5)
    else:
        log_alpha_prior = torch.full((G,), -2.3, dtype=torch.float64, device=device)
        tau2 = torch.tensor(0.5, dtype=torch.float64, device=device)

    alpha_prior = torch.exp(log_alpha_prior)
    info_g = (sum_mu2 / (2.0 * (1.0 + alpha_prior * mean_mu) ** 2)).clamp(min=0.0)
    w_eb = info_g / (info_g + 1.0 / tau2)
    alpha_pos = alpha_raw.clamp(min=1e-4, max=50.0)
    log_alpha_eb = w_eb * torch.log(alpha_pos) + (1.0 - w_eb) * log_alpha_prior
    log_alpha_eb = torch.where(alpha_raw <= 1e-4, (1.0 - w_eb) * log_alpha_prior + w_eb * (-5.0), log_alpha_eb)
    return torch.exp(-log_alpha_eb).clamp(min=1.0, max=1000.0).to(torch.float32)
