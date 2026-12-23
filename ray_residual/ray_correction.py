"""Camera-free correction of decoded per-pixel segments (o, dir, d) from point matches.

Fixed design (validated in reproj_train/check_ray_joint.py, --k-mode focal --depth-w proj --self-w 0.5, mode "all"):

  residual   : per match (pixel i of frame a -> frame b at continuous u) the common perpendicular of A's ray and B's ray
               (B bilinear at u):  feet P_A = o_A + t_A â, P_B = o_B + t_B b̂,  g = P_B − P_A,  n = g/‖g‖   (depth-free)
  frame solve: unknowns per frame (δc_f, δω_f) + ONE shared relative focal δφ (principal point fixed); one scalar equation per match
                   n·(δP_B − δP_A) = −‖g‖,   δP = δc_f + δω_f × (P − c̄_f) + t B_φ δφ,   B_φ = −x_n f e_u − y_n f e_v
               unweighted least squares, scaled pseudo-inverse; gauge as penalty rows, default DVLT's convention
               (frame 0 fixed: δc₀ = 0, δω₀ = 0; scale Σ_f (c̄_f − c̄_0)·δc_f = 0); gauge="mean" reproduces check_ray_joint
  apply      : to ALL rays of each frame   o' = o + δc_f + δω_f × (o − c̄_f),   dir' = dir + δω_f × dir + B_φ δφ
  depth      : matched pixels only (Jacobi, last-iteration depths, NEW rays for everyone)
                   t_m = dir_i'·(X_Bm' − o_i')/‖dir_i'‖²,  X_Bm' = o_B' + d_B dir_B' (bilinear at u)
                   d_i' = w d_i + (1 − w) (1/M_i) Σ_m t_m,   w = self_w = 0.5

Per matched pixel i of frame f the corrections are therefore
    δo_i   = δc_f + δω_f × (o_i − c̄_f)
    δdir_i = δω_f × dir_i + B_φ,i δφ
    δd_i   = (1 − w)((1/M_i) Σ_m t_m − d_i)
(unmatched pixels: same δo, δdir; δd = 0).

Conventions: rays (S,H,W,6) = [dir(3), origin(3)] as DVLT's decode; d (S,H,W) with X = o + d·dir; matches dict with
  src (m,) flat index s·H·W + y·W + x of the source pixel, tgt (m,) target frame, u (m,2) target position in pixel-corner convention
  (pixel centre of column x is x + 0.5), exactly as reproj_train.vc / dense_gt_matches produce.

Usage:
    from ray_residual.ray_correction import correction_step, correct
    d1, rays1, info = correction_step(d, rays, matches)          # one step; info has the frame parameters + per-pixel deltas
    c = pixel_correction(info)                                   # (S,H,W,8) = [δo(3), δdir(3), δd(1), has_match(1)]
    cp = patchify(c)                                             # (S,H/14,W/14,14·14·8 = 1568) per DVLT patch
    d10, rays10, hist = correct(d, rays, matches, iters=10)     # iterate
"""
import torch

nrm = torch.nn.functional.normalize
SIN_MIN = 1e-4


# ----------------------------------------------------------------------------- helpers
def interp(flat, H, W, tgt, u):
    """bilinear sample of frame tgt's per-pixel features flat (S·H·W, C) at corner-convention position u (m,2) -> (m,C)"""
    N = H * W
    x, y = u[:, 0] - 0.5, u[:, 1] - 0.5
    fx, fy = torch.floor(x), torch.floor(y)
    wx, wy = (x - fx)[:, None], (y - fy)[:, None]
    ix0, ix1 = fx.long().clamp(0, W - 1), (fx.long() + 1).clamp(0, W - 1)
    iy0, iy1 = fy.long().clamp(0, H - 1), (fy.long() + 1).clamp(0, H - 1)
    g = lambda iy, ix: flat[tgt * N + iy * W + ix]
    return (1 - wy) * ((1 - wx) * g(iy0, ix0) + wx * g(iy0, ix1)) + wy * ((1 - wx) * g(iy1, ix0) + wx * g(iy1, ix1))


def focal_field(rays):
    """effect of a shared relative focal change δφ (f' = f(1+δφ), principal point fixed) on each direction -> B_φ (S,H,W,3)
    e_u = ∂dir/∂u, e_v = ∂dir/∂v (central differences); per-frame axes r̂₁, r̂₂ = mean e_u, e_v normalised, r̂₃ = r̂₁ × r̂₂;
    x_n = (dir·r̂₁)/(dir·r̂₃), y_n likewise; f_x = 1/‖mean e_u‖, f_y = 1/‖mean e_v‖;  B_φ = −x_n f_x e_u − y_n f_y e_v"""
    dirs = rays[..., :3]
    S = dirs.shape[0]
    e_u = torch.gradient(dirs, dim=2)[0]
    e_v = torch.gradient(dirs, dim=1)[0]
    r1 = nrm(e_u.mean((1, 2)), dim=-1)
    r2 = nrm(e_v.mean((1, 2)), dim=-1)
    r3 = nrm(torch.cross(r1, r2, dim=-1), dim=-1)
    dz = (dirs * r3.view(S, 1, 1, 3)).sum(-1, keepdim=True)
    xn = (dirs * r1.view(S, 1, 1, 3)).sum(-1, keepdim=True) / dz
    yn = (dirs * r2.view(S, 1, 1, 3)).sum(-1, keepdim=True) / dz
    fx = 1.0 / e_u.mean((1, 2)).norm(dim=-1)
    fy = 1.0 / e_v.mean((1, 2)).norm(dim=-1)
    return -xn * e_u * fx.view(S, 1, 1, 1) - yn * e_v * fy.view(S, 1, 1, 1)


def common_perp(oa, da, ob, db):
    """common perpendicular of lines (oa, da), (ob, db) -> P_A, P_B, t_A, t_B (in units of ‖da‖, ‖db‖), valid mask, sin²θ
    c = â·b̂, p = â·w₀, q = b̂·w₀, w₀ = o_A − o_B:  s = (cq − p)/(1 − c²), t = (q − cp)/(1 − c²)
    valid: sinθ > 1e-4 and both feet in front of their origins"""
    na, nb = da.norm(dim=-1), db.norm(dim=-1)
    ah, bh = da / na[:, None], db / nb[:, None]
    w0 = oa - ob
    c = (ah * bh).sum(-1)
    den = 1 - c ** 2
    p, q = (ah * w0).sum(-1), (bh * w0).sum(-1)
    s = (c * q - p) / den.clamp_min(1e-12)
    t = (q - c * p) / den.clamp_min(1e-12)
    ok = (den > SIN_MIN ** 2) & (s > 0) & (t > 0) & torch.isfinite(s) & torch.isfinite(t)
    return oa + s[:, None] * ah, ob + t[:, None] * bh, s / na, t / nb, ok, den


# ----------------------------------------------------------------------------- 1. frame solve
def solve_frames(rays, matches, gauge="frame0", chunk=200_000):
    """gauge "frame0" (default, DVLT's convention: frame 0 = reference, δc₀ = δω₀ = 0) or "mean" (as check_ray_joint)
    -> dict(dc (S,3), dw (S,3), dphi (), B_phi (S,H,W,3), cbar (S,3), gap_deg_med, used, diverged)"""
    S, H, W, _ = rays.shape
    N, dev = H * W, rays.device
    Bp = focal_field(rays)
    feat = torch.cat([rays, Bp], -1).reshape(S * N, 9)
    cbar = rays[..., 3:].reshape(S, N, 3).mean(1)
    nU = 6 * S + 1
    JtJ = torch.zeros(nU, nU, device=dev, dtype=torch.float64)
    Jtr = torch.zeros(nU, device=dev, dtype=torch.float64)
    gaps, n_ok, n_all = [], 0, 0
    cols6 = torch.arange(6, device=dev)
    for j in range(0, len(matches["src"]), chunk):
        src, tgt, u = matches["src"][j:j + chunk], matches["tgt"][j:j + chunk], matches["u"][j:j + chunk]
        n_all += len(src)
        fa = feat[src]
        fb = interp(feat, H, W, tgt, u)
        PA, PB, tA, tB, ok, _ = common_perp(fa[:, 3:6], fa[:, :3], fb[:, 3:6], fb[:, :3])
        g = PB - PA
        gn = g.norm(dim=-1)
        ok &= gn > 1e-12
        src, tgt, PA, PB, tA, tB, g, gn, fa, fb = (z[ok] for z in (src, tgt, PA, PB, tA, tB, g, gn, fa, fb))
        n_ok += len(src)
        n = g / gn[:, None]
        a = src // N
        J = torch.zeros(len(src), nU, device=dev, dtype=torch.float64)
        ca = torch.cat([-n, -torch.cross(PA - cbar[a], n, dim=-1)], -1)          # ∂/∂(δc_a, δω_a)
        cb = torch.cat([n, torch.cross(PB - cbar[tgt], n, dim=-1)], -1)          # ∂/∂(δc_b, δω_b)
        ck = (n * (tB[:, None] * fb[:, 6:9] - tA[:, None] * fa[:, 6:9])).sum(-1)  # ∂/∂δφ
        J.scatter_(1, 6 * a[:, None] + cols6, ca.double())
        J.scatter_add_(1, 6 * tgt[:, None] + cols6, cb.double())
        J[:, 6 * S] = ck.double()
        JtJ += J.T @ J
        Jtr += J.T @ (-gn.double())
        gaps.append(gn / (PA - fa[:, 3:6]).norm(dim=-1))                         # angular gap ≈ ‖g‖ / distance
    G = torch.zeros(7, nU, device=dev, dtype=torch.float64)
    eye = torch.eye(3, dtype=torch.float64, device=dev)
    if gauge == "frame0":                                                         # DVLT convention: frame 0 fixed EXACTLY (its 6 unknowns
        for f in range(1, S):                                                     # are removed below); scale: Σ_f (c̄_f − c̄_0)·δc_f = 0 (penalty)
            G[6, 6 * f:6 * f + 3] = (cbar[f] - cbar[0]).double()
    else:                                                                         # "mean": Σδc = 0, Σδω = 0, Σ(c̄_f − C)·δc_f = 0
        C = cbar.mean(0)
        for f in range(S):
            G[0:3, 6 * f:6 * f + 3] = eye
            G[3:6, 6 * f + 3:6 * f + 6] = eye
            G[6, 6 * f:6 * f + 3] = (cbar[f] - C).double()
    A = JtJ + JtJ.diagonal().mean() * (G.T @ G)
    keep = torch.arange(6 if gauge == "frame0" else 0, nU, device=dev)           # frame0: solve without frame 0's (δc₀, δω₀)
    A, b = A[keep][:, keep], Jtr[keep]
    xi = torch.zeros(nU, device=dev, dtype=torch.float64)
    finite = bool(torch.isfinite(A).all() and torch.isfinite(b).all())
    if finite:
        Dg = A.diagonal().clamp_min(1e-30).sqrt()
        An, bn = A / Dg[:, None] / Dg[None, :], b / Dg
        try:
            xk = (torch.linalg.pinv(An, rtol=1e-12, hermitian=True) @ bn) / Dg
        except torch._C._LinAlgError:                                             # GPU eigh failed: SVD pseudo-inverse on CPU
            xk = (torch.linalg.pinv(An.cpu(), rtol=1e-12) @ bn.cpu()).to(dev) / Dg
        finite = bool(torch.isfinite(xk).all())
        if finite:
            xi[keep] = xk                                                         # degenerate state: stays zero (no update), flagged
    xi = xi.to(rays.dtype)
    th = xi[:6 * S].reshape(S, 6)
    gaps = torch.cat(gaps) if gaps else torch.full((1,), float("nan"), device=dev)
    return dict(dc=th[:, :3], dw=th[:, 3:], dphi=xi[6 * S], B_phi=Bp, cbar=cbar,
                gap_deg_med=float(torch.rad2deg(gaps.median())), used=n_ok / max(n_all, 1), diverged=not finite)


# ----------------------------------------------------------------------------- 2. apply to all rays of each frame
def apply_frames(rays, fr):
    """o' = o + δc_f + δω_f × (o − c̄_f),  dir' = dir + δω_f × dir + B_φ δφ  -> new rays, δo, δdir (S,H,W,3)"""
    S, H, W, _ = rays.shape
    dirs, org = rays[..., :3], rays[..., 3:]
    dc, dw, cb = (z.view(S, 1, 1, 3) for z in (fr["dc"], fr["dw"], fr["cbar"]))
    d_o = dc + torch.cross(dw.expand_as(org), org - cb, dim=-1)
    d_dir = torch.cross(dw.expand_as(dirs), dirs, dim=-1) + fr["B_phi"] * fr["dphi"]
    return torch.cat([dirs + d_dir, org + d_o], -1), d_o, d_dir


# ----------------------------------------------------------------------------- 3. depth: partners' current points on the new ray
def depth_update(d, rays, matches, self_w=0.5, chunk=1_000_000):
    """d_i' = w d_i + (1 − w)(1/M_i) Σ_m dir_i·(X_Bm − o_i)/‖dir_i‖²,  X_B = o_B + d_B dir_B bilinear at u (rays = NEW rays,
    d = last-iteration depth, Jacobi).  Pixels without a match keep d.  -> d', δd, has_match (S,H,W)"""
    S, H, W = d.shape
    rf = rays.reshape(-1, 6)
    dd = d.reshape(-1)
    pts = rf[:, 3:] + dd[:, None] * rf[:, :3]
    tsum = torch.zeros_like(dd)
    cnt = torch.zeros_like(dd)
    for j in range(0, len(matches["src"]), chunk):
        src, tgt, u = matches["src"][j:j + chunk], matches["tgt"][j:j + chunk], matches["u"][j:j + chunk]
        Xb = interp(pts, H, W, tgt, u)
        di, oi = rf[src, :3], rf[src, 3:]
        tsum.index_add_(0, src, ((Xb - oi) * di).sum(-1) / (di * di).sum(-1))
        cnt.index_add_(0, src, torch.ones_like(tsum[src]))
    has = cnt > 0
    d_new = torch.where(has, self_w * dd + (1 - self_w) * tsum / cnt.clamp_min(1), dd)
    return d_new.reshape(S, H, W), (d_new - dd).reshape(S, H, W), has.reshape(S, H, W)


# ----------------------------------------------------------------------------- one step / iterate
def correction_step(d, rays, matches, self_w=0.5, gauge="frame0"):
    """one full step (frame solve -> apply to all rays -> depth).  -> d', rays', info
    info: dc, dw (S,3), dphi, cbar, d_o, d_dir (S,H,W,3), d_d, has_match (S,H,W), gap_deg_med (BEFORE the step), used, diverged"""
    fr = solve_frames(rays, matches, gauge)
    rays_n, d_o, d_dir = apply_frames(rays, fr)
    d_n, d_d, has = depth_update(d, rays_n, matches, self_w)
    info = dict(dc=fr["dc"], dw=fr["dw"], dphi=fr["dphi"], cbar=fr["cbar"], d_o=d_o, d_dir=d_dir, d_d=d_d, has_match=has,
                gap_deg_med=fr["gap_deg_med"], used=fr["used"], diverged=fr["diverged"])
    return d_n, rays_n, info


def correct(d, rays, matches, iters=10, self_w=0.5, gauge="frame0"):
    """iterate correction_step -> d, rays, history (per step: gap before, |δc|, |δω|°, δφ, median |δd/d| of matched, diverged)"""
    hist = []
    for _ in range(iters):
        d_new, rays, info = correction_step(d, rays, matches, self_w, gauge)
        hm = info["has_match"]
        hist.append(dict(gap_deg_med=info["gap_deg_med"], dc_norm_med=float(info["dc"].norm(dim=-1).median()),
                         dw_deg_med=float(torch.rad2deg(info["dw"].norm(dim=-1)).median()), dphi=float(info["dphi"]),
                         dd_rel_med=float((info["d_d"][hm] / d[hm]).abs().median()) if hm.any() else 0.0,
                         diverged=info["diverged"]))
        d = d_new
    return d, rays, hist


# ----------------------------------------------------------------------------- per-pixel / per-patch correction tensor
def pixel_correction(info):
    """-> (S,H,W,8) = [δo(3), δdir(3), δd(1), has_match(1)];  δd = 0 and has_match = 0 where the pixel has no match"""
    return torch.cat([info["d_o"], info["d_dir"], info["d_d"][..., None], info["has_match"][..., None].to(info["d_o"].dtype)], -1)


def patchify(c, p=14):
    """(S,H,W,C) -> (S,H/p,W/p,p·p·C), each patch flattened row-major over (y, x, C) inside the patch"""
    S, H, W, C = c.shape
    return c.reshape(S, H // p, p, W // p, p, C).permute(0, 1, 3, 2, 4, 5).reshape(S, H // p, W // p, p * p * C)
