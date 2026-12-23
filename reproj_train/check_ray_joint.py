#!/usr/bin/env python3
"""Camera-free JOINT correction of DVLT's decoded segments: per frame (δc, δω), SHARED intrinsics δK = (δfx, δfy, δcx, δcy), per-pixel δl.
No DLT fit, no RANSAC.  Start: DVLT@16 decoded segments (o, dir, d).  Each iteration:
 1. From the ray field (central differences): e_u = ∂dir/∂u, e_v = ∂dir/∂v (pinhole: r̂₁/fx, r̂₂/fy); per-frame axes r̂₁, r̂₂ = mean
    e_u, e_v normalised, r̂₃ = r̂₁ × r̂₂; x_n = (dir·r̂₁)/(dir·r̂₃), y_n likewise.  Effect of δK on a direction:
    B_fx = −x_n e_u, B_fy = −y_n e_v, B_cx = −e_u, B_cy = −e_v.
 2. Per match (pixel i of frame a -> frame b at u, B-side quantities bilinear at u): common perpendicular, feet P_A (depth param t_A),
    P_B (t_B), gap g, n = g/‖g‖.  ONE scalar equation per match:
        n·(δP_B − δP_A) = −‖g‖ ,  δP = δc_f + δω_f × (P − c̄_f) + t Σ_k B_k δK_k
    coefficients: δc_a −n, δω_a −(P_A − c̄_a)×n, δc_b +n, δω_b +(P_B − c̄_b)×n, δK_k n·(t_B B_B,k − t_A B_A,k).
    Unweighted least squares over all matches, unknowns 6S + 4, gauge (Σδc = 0, Σδω = 0, Σ(c̄_f − C)·δc_f = 0) as penalty rows.
 3. Pose + K applied:  o' = o + δc + δω × (o − c̄),  dir' = dir + δω × dir + Σ_k B_k δK_k
    mode "matched": only rays with a valid match; mode "all": all rays of the frame (control, as in check_ray_perp)
 4. Depth with the UPDATED rays: feet recomputed, δl_i = Σ_m (t_A,m − d_i) / (d_i · n_i) over pixel i's own matches (equal weights),
    d' = d (1 + δl), matched pixels only.
--depth-w sin2 --lam λ: depth d' = (λ d + Σ_m sin²θ_m t_A,m)/(λ + Σ_m sin²θ_m) (inverse-variance; λ = (σ_angle/ε_DVLT)²).
--depth-w proj (Jacobi, own point included): partners' CURRENT points X_B' = o_B' + d_B dir_B' (new rays after step 3, last-iteration depth,
    bilinear at u) projected onto pixel i's NEW ray: t_m = dir'·(X_Bm' − o')/‖dir'‖²;  d' = (d + Σ_m t_m)/(1 + M), matched pixels only.
--self-w w (proj modes): d' = w d + (1 − w) (1/M) Σ_m t_m  (own last-iteration depth fixed share w; default own = 1/(1+M)).
--depth-w proj_old: same, but X_B = o_B + d_B dir_B with the rays BEFORE this iteration's rigid motion.
--depth-w proj_oldall: own point too is the OLD one: own term dir'·(X_i − o')/‖dir'‖², X_i = o + d dir before the rigid motion.
--k-mode focal: principal point fixed, ONE shared relative focal δφ (f' = f(1+δφ), fx and fy alike): B_φ = −x_n·fx·e_u − y_n·fy·e_v.
Metrics per iteration (it 0 = DVLT@16) as check_ray_perp.  Validity of a match: sinθ > 1e-4, both feet in front.
python reproj_train/check_ray_joint.py [--split val --iters 10]  -> out/reproj_train/check_ray_joint/<split>.json + figure"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from dvlt_probe import Probe  # noqa: E402
from reproj_train.check_ray_delta import metrics  # noqa: E402
from reproj_train.check_ray_perp import interp, reproj_energy  # noqa: E402
from reproj_train.eval_v10 import gt_match_sets  # noqa: E402
from reproj_train.model_v5 import decode, dvlt16  # noqa: E402
from reproj_train.model_v10 import explicit  # noqa: E402
from reproj_train.train import CACHE, load_clip  # noqa: E402

SIN_MIN = 1e-4
MODES = ["matched", "all"]
KMODE = "full"
DEPTH_W, LAM = "equal", 0.0
SELF_W = None                                  # proj modes: None -> own weight 1/(1+M); else d' = w d + (1−w) mean_m t_m
nrm = torch.nn.functional.normalize


@torch.no_grad()
def k_fields(rays):
    """-> B (S,H,W,3,4) effect of (δfx, δfy, δcx, δcy) on dir, fx_est (S,) = 1/‖mean e_u‖"""
    dirs = rays[..., :3]
    e_u = torch.gradient(dirs, dim=2)[0]
    e_v = torch.gradient(dirs, dim=1)[0]
    r1 = nrm(e_u.mean((1, 2)), dim=-1)
    r2 = nrm(e_v.mean((1, 2)), dim=-1)
    r3 = nrm(torch.cross(r1, r2, dim=-1), dim=-1)
    S = dirs.shape[0]
    dz = (dirs * r3.view(S, 1, 1, 3)).sum(-1, keepdim=True)
    xn = (dirs * r1.view(S, 1, 1, 3)).sum(-1, keepdim=True) / dz
    yn = (dirs * r2.view(S, 1, 1, 3)).sum(-1, keepdim=True) / dz
    fx = 1.0 / e_u.mean((1, 2)).norm(dim=-1)
    if KMODE == "focal":                      # principal point fixed; ONE shared relative focal δφ: f' = f(1 + δφ), fx and fy alike
        fy = 1.0 / e_v.mean((1, 2)).norm(dim=-1)
        B = (-xn * e_u * fx.view(S, 1, 1, 1) - yn * e_v * fy.view(S, 1, 1, 1))[..., None]
    else:
        B = torch.stack([-xn * e_u, -yn * e_v, -e_u, -e_v], -1)
    return B, fx


@torch.no_grad()
def perp(oa, da, ob, db):
    na, nb = da.norm(dim=-1), db.norm(dim=-1)
    ah, bh = da / na[:, None], db / nb[:, None]
    w0 = oa - ob
    bb = (ah * bh).sum(-1)
    den = 1 - bb ** 2
    dd_, ee = (ah * w0).sum(-1), (bh * w0).sum(-1)
    s = (bb * ee - dd_) / den.clamp_min(1e-12)
    t = (ee - bb * dd_) / den.clamp_min(1e-12)
    ok = (den > SIN_MIN ** 2) & (s > 0) & (t > 0) & torch.isfinite(s) & torch.isfinite(t)
    return oa + s[:, None] * ah, ob + t[:, None] * bh, s / na, t / nb, ok, s, den


@torch.no_grad()
def solve_pose_k(d, rays, mt, chunk=200_000):
    S, H, W = d.shape
    N = H * W
    B, fx_est = k_fields(rays)
    nk = B.shape[-1]
    feat = torch.cat([rays, B.reshape(S, H, W, 3 * nk)], -1).reshape(S * N, 6 + 3 * nk)
    cbar = rays[..., 3:].reshape(S, N, 3).mean(1)
    nU = 6 * S + nk
    JtJ = torch.zeros(nU, nU, device=d.device, dtype=torch.float64)
    Jtr = torch.zeros(nU, device=d.device, dtype=torch.float64)
    gaps, n_ok, n_all = [], 0, 0
    for j in range(0, len(mt["src"]), chunk):
        src, tgt, u = mt["src"][j:j + chunk], mt["tgt"][j:j + chunk], mt["u"][j:j + chunk]
        n_all += len(src)
        fa_ = feat[src]
        fb_ = interp(feat, H, W, tgt, u)
        PA, PB, tA, tB, ok, sA, _ = perp(fa_[:, 3:6], fa_[:, :3], fb_[:, 3:6], fb_[:, :3])
        g = PB - PA
        gn = g.norm(dim=-1)
        ok &= gn > 1e-12
        src, tgt, PA, PB, tA, tB, g, gn, fa_, fb_, sA = (q[ok] for q in (src, tgt, PA, PB, tA, tB, g, gn, fa_, fb_, sA))
        n_ok += len(src)
        n = g / gn[:, None]
        a = src // N
        m = len(src)
        J = torch.zeros(m, nU, device=d.device, dtype=torch.float64)
        ca = torch.cat([-n, -torch.cross(PA - cbar[a], n, dim=-1)], -1)
        cb = torch.cat([n, torch.cross(PB - cbar[tgt], n, dim=-1)], -1)
        BA, BB = fa_[:, 6:].reshape(m, 3, nk), fb_[:, 6:].reshape(m, 3, nk)
        ck = (n[:, :, None] * (tB[:, None, None] * BB - tA[:, None, None] * BA)).sum(1)
        cols6 = torch.arange(6, device=d.device)
        J.scatter_(1, 6 * a[:, None] + cols6, ca.double())
        J.scatter_add_(1, 6 * tgt[:, None] + cols6, cb.double())
        J[:, 6 * S:] = ck.double()
        JtJ += J.T @ J
        Jtr += J.T @ (-gn.double())
        gaps.append(gn / sA)
    # gauge penalty rows: Σδc = 0, Σδω = 0, Σ (c̄_f − C)·δc_f = 0
    G = torch.zeros(7, nU, device=d.device, dtype=torch.float64)
    C = cbar.mean(0)
    for f in range(S):
        G[0:3, 6 * f:6 * f + 3] = torch.eye(3, dtype=torch.float64, device=d.device)
        G[3:6, 6 * f + 3:6 * f + 6] = torch.eye(3, dtype=torch.float64, device=d.device)
        G[6, 6 * f:6 * f + 3] = (cbar[f] - C).double()
    A = JtJ + JtJ.diagonal().mean() * (G.T @ G)
    gaps = torch.cat(gaps) if gaps else torch.full((1,), float("nan"), device=d.device)
    finite = bool(torch.isfinite(A).all() and torch.isfinite(Jtr).all())
    if finite:
        Dg = A.diagonal().clamp_min(1e-30).sqrt()
        An, bn = A / Dg[:, None] / Dg[None, :], Jtr / Dg
        try:
            xi = (torch.linalg.pinv(An, rtol=1e-12, hermitian=True) @ bn) / Dg
        except torch._C._LinAlgError:                                   # GPU eigh failed: SVD pseudo-inverse on CPU
            xi = (torch.linalg.pinv(An.cpu(), rtol=1e-12) @ bn.cpu()).to(d.device) / Dg
        finite = bool(torch.isfinite(xi).all())
    if not finite:                                                      # diverged state: no update, flagged
        xi = torch.zeros(nU, device=d.device, dtype=torch.float64)
    xi = xi.float()
    return xi[:6 * S].reshape(S, 6), xi[6 * S:], B, cbar, fx_est, dict(
        gap_deg_med=float(torch.rad2deg(gaps.median())), used=n_ok / max(n_all, 1), diverged=not finite)


@torch.no_grad()
def apply_pose_k(rays, th, dK, B, cbar, sel):
    S, H, W, _ = rays.shape
    N = H * W
    rf = rays.reshape(-1, 6)
    dirs, org = rf[:, :3], rf[:, 3:]
    f = torch.arange(S, device=rays.device).repeat_interleave(N)
    o_n = org + th[f, :3] + torch.cross(th[f, 3:], org - cbar[f], dim=-1)
    dir_n = dirs + torch.cross(th[f, 3:], dirs, dim=-1) + B.reshape(-1, 3, B.shape[-1]) @ dK
    o_n = torch.where(sel[:, None], o_n, org)
    dir_n = torch.where(sel[:, None], dir_n, dirs)
    return torch.cat([dir_n, o_n], -1).reshape(S, H, W, 6)


@torch.no_grad()
def depth_step(d, rays, mt, chunk=1_000_000):
    S, H, W = d.shape
    N = H * W
    rf = rays.reshape(-1, 6)
    dd = d.reshape(-1)
    dsum = torch.zeros(S * N, device=d.device)
    cnt = torch.zeros(S * N, device=d.device)
    for j in range(0, len(mt["src"]), chunk):
        src, tgt, u = mt["src"][j:j + chunk], mt["tgt"][j:j + chunk], mt["u"][j:j + chunk]
        rb = interp(rf, H, W, tgt, u)
        _, _, tA, _, ok, _, sin2 = perp(rf[src, 3:], rf[src, :3], rb[:, 3:], rb[:, :3])
        src, tA, sin2 = src[ok], tA[ok], sin2[ok]
        w = sin2 if DEPTH_W == "sin2" else torch.ones_like(tA)
        dsum.index_add_(0, src, w * tA)                              # Σ w t_A
        cnt.index_add_(0, src, w)                                     # Σ w
    has = cnt > 0
    d_new = (LAM * dd + dsum) / (LAM + cnt).clamp_min(1e-30)          # d' = (λ d + Σ w t_A) / (λ + Σ w)
    dl = torch.where(has, d_new / dd - 1, torch.zeros_like(dsum))
    return torch.where(has, d_new, dd).reshape(S, H, W), has, dl


@torch.no_grad()
def depth_proj_step(d, rays, mt, rays_pts=None, own_old=False, chunk=1_000_000):
    """Jacobi: d_i' = (d_i + Σ_m dir_i·(X_Bm − o_i)/‖dir_i‖²)/(1 + M_i), X_Bm = partner point with last-iteration depth on
    its NEW ray (rays_pts=None) or on the rays given in rays_pts (proj_old: rays before this iteration's rigid motion)"""
    S, H, W = d.shape
    rf = rays.reshape(-1, 6)
    dd = d.reshape(-1)
    rp = rf if rays_pts is None else rays_pts.reshape(-1, 6)
    pts = rp[:, 3:] + dd[:, None] * rp[:, :3]                         # partner points (new or old rays, last-iteration depth)
    if own_old:                                                       # own OLD point projected onto own NEW ray
        dsum = ((pts - rf[:, 3:]) * rf[:, :3]).sum(-1) / (rf[:, :3] * rf[:, :3]).sum(-1)
    else:
        dsum = dd.clone()                                             # own point on its new ray projects to d_i itself
    own = dsum.clone()
    cnt = torch.ones_like(dd)
    nm = torch.zeros_like(dd)
    for j in range(0, len(mt["src"]), chunk):
        src, tgt, u = mt["src"][j:j + chunk], mt["tgt"][j:j + chunk], mt["u"][j:j + chunk]
        Xb = interp(pts, H, W, tgt, u)
        di, oi = rf[src, :3], rf[src, 3:]
        t = ((Xb - oi) * di).sum(-1) / (di * di).sum(-1)
        dsum.index_add_(0, src, t)
        cnt.index_add_(0, src, torch.ones_like(t))
        nm.index_add_(0, src, torch.ones_like(t))
    has = nm > 0
    if SELF_W is None:
        d_new = dsum / cnt                                            # own point counted as one more partner: 1/(1+M)
    else:                                                             # own (last-iteration) depth fixed share w, partners share 1−w equally
        d_new = SELF_W * own + (1 - SELF_W) * (dsum - own) / nm.clamp_min(1)
    dl = torch.where(has, d_new / dd - 1, torch.zeros_like(dd))
    return torch.where(has, d_new, dd).reshape(S, H, W), has, dl


@torch.no_grad()
def run(d, rays, gt, mt, mh, cov0, tau, iters, mode):
    traj, prev = [], None
    S, H, W = d.shape
    for it in range(iters + 1):
        th, dK, B, cbar, fx_est, st = solve_pose_k(d, rays, mt)
        E, rmed = reproj_energy(d, rays, mt, tau)
        scale = float((cbar - cbar.mean(0)).norm(dim=-1).mean().clamp_min(1e-9))
        fx = float(fx_est.mean())
        try:
            met = metrics(d, rays, gt, cov0, mh, tau)
        except Exception:                                               # diverged geometry: metrics undefined
            met = {k: float("nan") for k in ["absrel", "ate", "rot", "focal", "absrel_cov", "absrel_unc", "dlt_ate", "dlt_rot", "held"]}
        rec = dict(it=it, **met, E=E, r_med=rmed, **st, fx_est=fx,
                   dc_rel=float(th[:, :3].norm(dim=-1).median() / scale), dw_deg=float(torch.rad2deg(th[:, 3:].norm(dim=-1)).median()),
                   dK_rel=[float(dK[0])] if KMODE == "focal" else [float(v / fx) for v in dK])
        if prev is not None:
            cs = lambda x, y: float(torch.nn.functional.cosine_similarity(x, y, dim=-1).mean())
            rec.update(cos_dc=cs(th[:, :3], prev[0][:, :3]), cos_dw=cs(th[:, 3:], prev[0][:, 3:]),
                       cos_dK=float(torch.nn.functional.cosine_similarity(dK, prev[1], dim=0)))
        traj.append(rec)
        prev = (th, dK)
        if it == iters:
            break
        if mode == "matched":
            sel = torch.zeros(S * H * W, dtype=torch.bool, device=d.device)
            sel[mt["src"]] = True                                   # pixels with ≥ 1 match (as source)
        else:
            sel = torch.ones(S * H * W, dtype=torch.bool, device=d.device)
        rays_old = rays
        rays = apply_pose_k(rays, th, dK, B, cbar, sel)
        if DEPTH_W == "none":                                         # depth untouched: only pose + K move the rays
            has = torch.zeros(S * H * W, dtype=torch.bool, device=d.device); dl = torch.zeros(S * H * W, device=d.device)
        elif DEPTH_W == "proj":                                       # partners' current points projected onto the new ray, Jacobi
            d, has, dl = depth_proj_step(d, rays, mt)
        elif DEPTH_W == "proj_old":                                   # partners' points BEFORE this iteration's rigid motion
            d, has, dl = depth_proj_step(d, rays, mt, rays_pts=rays_old)
        elif DEPTH_W == "proj_oldall":                                # own AND partners' points before this iteration's rigid motion
            d, has, dl = depth_proj_step(d, rays, mt, rays_pts=rays_old, own_old=True)
        else:
            d, has, dl = depth_step(d, rays, mt)
        rec["matched"] = float(has.float().mean())
        rec["neg_depth"] = float((dl[has] <= -1).float().mean())
    return traj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--max-clips", type=int, default=20)
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--noise", type=float, default=0.5)
    ap.add_argument("--max-matches", type=int, default=6_000_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--depth-w", default="equal", choices=["equal", "sin2", "none", "proj", "proj_old", "proj_oldall"], help="per-match weight of the triangulated depth; none = keep DVLT's depth (pose + K only); proj = partners' current points projected onto the new ray (own point included, Jacobi); proj_old = same with partners' points before the rigid motion; proj_oldall = own and partners' points before the rigid motion")
    ap.add_argument("--lam", type=float, default=0.0, help="weight of the current (DVLT) depth: d' = (λ d + Σ w t_A)/(λ + Σ w)")
    ap.add_argument("--self-w", type=float, default=None, help="proj modes: fixed weight of the own last-iteration depth (partners share 1−w equally); default 1/(1+M)")
    ap.add_argument("--k-mode", default="full", choices=["full", "focal"],
                    help="full: shared (δfx, δfy, δcx, δcy); focal: principal point fixed, one shared relative focal δφ")
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    global KMODE
    KMODE = a.k_mode
    global DEPTH_W, LAM
    DEPTH_W, LAM = a.depth_w, a.lam
    global SELF_W
    SELF_W = a.self_w
    tag = "check_ray_joint" + ("" if KMODE == "full" else f"_{KMODE}") + ("" if (DEPTH_W == "equal" and LAM == 0) else "_depthfixed" if DEPTH_W == "none" else "_depthproj" if DEPTH_W == "proj" else "_depthprojold" if DEPTH_W == "proj_old" else "_depthprojoldall" if DEPTH_W == "proj_oldall" else f"_{DEPTH_W}_lam{LAM:g}") + ("" if SELF_W is None else f"_self{SELF_W:g}")
    out_dir = f"{ROOT}/out/reproj_train/{tag}"
    os.makedirs(out_dir, exist_ok=True)
    P = Probe("nvidia/dvlt", max_frames=None)
    m = P.m; m.eval()
    dev = next(m.parameters()).device
    files = sorted(glob.glob(f"{CACHE}/{a.split}/*.npz"))[: a.max_clips]
    clips = {md: {} for md in MODES}
    for i, f in enumerate(files):
        cl = load_clip(f, dev)
        gt = cl["gt"]
        S, H, W = gt["depth"].shape
        mt, mh = gt_match_sets(cl, a, i)
        x, rope, _ = dvlt16(P, cl["image"])
        x = x.float()
        d0, rays0 = decode(m, x, rope, H, W)
        d0, rays0 = d0.float(), rays0.float()
        cov0 = explicit(m, x, rope, H, W, mt, 1, bf16=False)["cov"]
        tau = 0.01 * float(d0.median())
        for md in MODES:
            tr = run(d0.clone(), rays0.clone(), gt, mt, mh, cov0, tau, a.iters, md)
            clips[md][cl["name"]] = tr
            t0, t1, tl = tr[0], tr[1], tr[-1]
            print(f"[{i + 1}/{len(files)}] {cl['name']} {md:>7} | gap° {t0['gap_deg_med']:.3f}→{t1['gap_deg_med']:.3f}→{tl['gap_deg_med']:.3f} | "
                  f"AbsRel {t0['absrel']:.4f}→{t1['absrel']:.4f}→{tl['absrel']:.4f} | ATE {t0['ate']:.4f}→{t1['ate']:.4f}→{tl['ate']:.4f} | "
                  f"rot {t0['rot']:.2f}→{t1['rot']:.2f}→{tl['rot']:.2f} | focal {t0['focal']:.4f}→{tl['focal']:.4f} | held {t0['held']:.2f}→"
                  f"{tl['held']:.2f} | δK/fx it0 {', '.join(f'{v:+.4f}' for v in t0['dK_rel'])}", flush=True)
        del cl, gt, mt, mh, x, rope, d0, rays0, cov0
        torch.cuda.empty_cache()

    names = list(clips[MODES[0]])
    keys = ["gap_deg_med", "E", "absrel", "absrel_cov", "absrel_unc", "ate", "rot", "focal", "dlt_ate", "dlt_rot", "held"]
    summary = {}
    for md in MODES:
        Cc = clips[md]
        print(f"\n=== {a.split} mode={md}: {len(names)} clips; median over clips of ratio to it 0 [#clips better] ===")
        print(" it | " + " | ".join(f"{k:>12}" for k in keys) + " | cos δc  δω  δK | δc/scale δω° |δK|/fx")
        rows = []
        for it in range(a.iters + 1):
            row, cells = {}, []
            for k in keys:
                r = np.array([Cc[n][it][k] / Cc[n][0][k] for n in names])
                row[k] = float(np.nanmedian(r)); row[k + "_nbetter"] = int((r < 1).sum())
                cells.append(f"{np.nanmedian(r):7.3f} [{(r < 1).sum():2d}]")
            osc = (f"{np.nanmean([Cc[n][it]['cos_dc'] for n in names]):+.2f} {np.nanmean([Cc[n][it]['cos_dw'] for n in names]):+.2f} "
                   f"{np.nanmean([Cc[n][it]['cos_dK'] for n in names]):+.2f}") if it > 0 else "  -     -     -  "
            th = (f"{np.median([Cc[n][it]['dc_rel'] for n in names]):.4f} {np.median([Cc[n][it]['dw_deg'] for n in names]):.3f} "
                  f"{np.median([np.linalg.norm(Cc[n][it]['dK_rel']) for n in names]):.4f}")
            ndiv = sum(bool(Cc[n][it].get("diverged")) for n in names)
            print(f"{it:>3} | " + " | ".join(cells) + f" | {osc} | {th} | diverged {ndiv}")
            rows.append(row)
        summary[md] = rows
        print(f"abs means it0 -> it{a.iters}: " + ", ".join(
            f"{k} {np.mean([Cc[n][0][k] for n in names]):.4g}->{np.mean([Cc[n][-1][k] for n in names]):.4g}" for k in ["absrel", "ate", "rot", "focal", "held"]))
    json.dump(dict(split=a.split, args=vars(a), summary=summary, clips=clips), open(f"{out_dir}/{a.split}.json", "w"))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    panels = [("gap_deg_med", "median ray gap (°)"), ("E", "reproj energy (DLT refit)"), ("absrel", "AbsRel"), ("absrel_cov", "AbsRel covered"),
              ("ate", "ATE (official)"), ("rot", "rot err (official)"), ("focal", "focal err (official)"), ("held", "held-out reproj px")]
    fig, ax = plt.subplots(2, 4, figsize=(17, 7.5))
    its = np.arange(a.iters + 1)
    cols = {"matched": "#2e86ab", "all": "#e4572e"}
    lab = {"matched": "pose+K on matched rays only", "all": "pose+K on all rays (control)"}
    for q, (key, name) in zip(ax.flat, panels):
        for md in MODES:
            q.plot(its, [summary[md][it][key] for it in its], color=cols[md], lw=2.2, marker="o", ms=3.5, label=lab[md])
        q.axhline(1, color="k", ls="--", lw=1.2, label="DVLT@16")
        q.set_yscale("log"); q.set_title(f"{name} / DVLT@16 (median over clips)", fontsize=9)
        q.set_xlabel("iteration"); q.grid(alpha=0.25, which="both")
    ax[0, 0].legend(fontsize=7.5)
    fig.suptitle(f"{a.split} ({len(names)} clips): JOINT common-perpendicular solve (per-frame pose + shared K [{KMODE}], one equation per match), "
                 f"per-pixel depth [{'partner points projected onto new ray, own included' + ('' if SELF_W is None else f' w_self={SELF_W:g}') + ', Jacobi' if DEPTH_W == 'proj' else 'OLD partner points (before rigid motion) projected onto new ray, own included, Jacobi' if DEPTH_W == 'proj_old' else 'OLD own + OLD partner points (before rigid motion) projected onto new ray, Jacobi' if DEPTH_W == 'proj_oldall' else f'triangulated, w={DEPTH_W}, λ={LAM:g}'}], {a.iters} iterations", fontsize=11)
    fig.tight_layout()
    path = f"{ROOT}/out/reproj_train/figures/{tag}_{a.split}.png"
    fig.savefig(path, dpi=110)
    print("saved", path, f"{out_dir}/{a.split}.json")


if __name__ == "__main__":
    main()
