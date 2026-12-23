#!/usr/bin/env python3
"""Camera-free correction of DVLT's decoded segments from matches via the COMMON PERPENDICULAR of the two rays (no DLT fit, no LM).
Start: DVLT@16 decoded segments (o, dir, d) per pixel.  Each iteration, for every match (source pixel i of frame a -> frame b at u):
  ray A = (o_i, dir_i);  ray B = bilinear interpolation of frame b's rays at u (pixel centres at +0.5)
  common perpendicular: feet P_A on ray A, P_B on ray B, gap g = P_B − P_A (⟂ both rays; g = 0 iff the rays intersect, independent
  of any depth).  Used only if sinθ > 1e-4 (not parallel) and both feet in front of their origins.
  - pose signal  : ray A should move by +g at P_A, ray B by −g at P_B (η = 1)
  - depth signal : pixel i's depth -> the foot P_A (midpoint-triangulation depth along its own ray): δl = (d(P_A) − d_i)/d_i, mean over
                   pixel i's matches
Per frame f, one correction θ_f = (δc 3, δω 3, δf 1) by unweighted least squares over all its contributions k (A- and B-side):
      Π_k [ δc + δω × (p_k − c̄_f) + δf · t_k (dir_k − (dir_k·â_f) â_f) ] ≈ Π_k Δ_k ,   Π_k = I − r̂_k r̂_kᵀ (only ⟂-to-ray motion moves a line)
  c̄_f = mean origin, â_f = mean unit direction of frame f (no camera fit); gauge: global rigid part of {θ_f} removed.
Update:  o' = o + δc + δω × (o − c̄),  dir' = dir + δω × dir + δf (dir − (dir·â) â),  d' = d (1 + δl)
  mode "matched": rigid / zoom / depth applied ONLY to rays with a valid match (the proposal; propagation left to a later network)
  mode "all"    : rigid / zoom applied to ALL rays of the frame, depth only to matched rays (control: same signal, no partial-bundle effect)
Metrics after every iteration (it 0 = DVLT@16): eval metrics as eval_v11 (official AbsRel / ATE / rot / focal, AbsRel covered /
uncovered, DLT ATE / rot, held-out px), reprojection energy with DLT refit (as check_ray_delta), angular gap of the matches, depth
discrepancy to the triangulated foot, size of θ, and the sign consistency of θ between consecutive iterations (oscillation).
python reproj_train/check_ray_perp.py [--split val --iters 10]  -> out/reproj_train/check_ray_perp/<split>.json + figure"""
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
from reproj_train.eval_v10 import gt_match_sets  # noqa: E402
from reproj_train.model_v4 import rigid_cameras  # noqa: E402
from reproj_train.model_v5 import decode, dvlt16  # noqa: E402
from reproj_train.model_v10 import explicit  # noqa: E402
from reproj_train.train import CACHE, load_clip  # noqa: E402

SIN_MIN = 1e-4
MODES = ["matched", "all"]


def skew_rows(v):
    """(m,3,3) M with M δω = δω × v"""
    z = torch.zeros_like(v[:, 0])
    return torch.stack([torch.stack([z, v[:, 2], -v[:, 1]], -1),
                        torch.stack([-v[:, 2], z, v[:, 0]], -1),
                        torch.stack([v[:, 1], -v[:, 0], z], -1)], -2)          # M δω = δω × v


def interp(rays_flat, H, W, tgt, u):
    """bilinear sample of frame tgt's per-pixel rays at corner-convention position u -> (m,6)"""
    N = H * W
    x, y = u[:, 0] - 0.5, u[:, 1] - 0.5
    fx, fy = torch.floor(x), torch.floor(y)
    wx, wy = (x - fx)[:, None], (y - fy)[:, None]
    ix0, ix1 = fx.long().clamp(0, W - 1), (fx.long() + 1).clamp(0, W - 1)
    iy0, iy1 = fy.long().clamp(0, H - 1), (fy.long() + 1).clamp(0, H - 1)
    g = lambda iy, ix: rays_flat[tgt * N + iy * W + ix]
    return (1 - wy) * ((1 - wx) * g(iy0, ix0) + wx * g(iy0, ix1)) + wy * ((1 - wx) * g(iy1, ix0) + wx * g(iy1, ix1))


@torch.no_grad()
def perp_step(d, rays, mt, chunk=400_000):
    """-> θ (S,7) per frame (gauge removed), δl (S·N,), has_match (S·N,), stats"""
    S, H, W = d.shape
    N = H * W
    rf = rays.reshape(-1, 6)
    dirs, org, dd = rf[:, :3], rf[:, 3:], d.reshape(-1)
    cbar = org.reshape(S, N, 3).mean(1)
    ahat = torch.nn.functional.normalize(torch.nn.functional.normalize(dirs, dim=-1).reshape(S, N, 3).mean(1), dim=-1)
    A7 = torch.zeros(S, 7, 7, device=d.device, dtype=torch.float64)
    b7 = torch.zeros(S, 7, device=d.device, dtype=torch.float64)
    dl_sum = torch.zeros(S * N, device=d.device)
    dl_cnt = torch.zeros(S * N, device=d.device)
    gaps, ddisc, n_ok, n_all = [], [], 0, 0

    def add(f, p, r_hat, dirv, t, Delta):
        M = torch.zeros(len(f), 3, 7, device=d.device)
        M[:, :, :3] = torch.eye(3, device=d.device)
        M[:, :, 3:6] = skew_rows(p - cbar[f])
        a = ahat[f]
        M[:, :, 6] = t[:, None] * (dirv - (dirv * a).sum(-1, keepdim=True) * a)
        Pi = torch.eye(3, device=d.device) - r_hat[:, :, None] * r_hat[:, None, :]
        MtPi = (M.transpose(-1, -2) @ Pi).double()
        A7.index_add_(0, f, MtPi @ M.double())
        b7.index_add_(0, f, (MtPi @ Delta.double()[..., None])[..., 0])

    for j in range(0, len(mt["src"]), chunk):
        src, tgt, u = mt["src"][j:j + chunk], mt["tgt"][j:j + chunk], mt["u"][j:j + chunk]
        n_all += len(src)
        da, oa = dirs[src], org[src]
        rb = interp(rf, H, W, tgt, u)
        db, ob = rb[:, :3], rb[:, 3:]
        na, nb = da.norm(dim=-1), db.norm(dim=-1)
        ah, bh = da / na[:, None], db / nb[:, None]
        w0 = oa - ob
        bb = (ah * bh).sum(-1)
        den = 1 - bb ** 2
        dd_, ee = (ah * w0).sum(-1), (bh * w0).sum(-1)
        s = (bb * ee - dd_) / den.clamp_min(1e-12)
        t = (ee - bb * dd_) / den.clamp_min(1e-12)
        ok = (den > SIN_MIN ** 2) & (s > 0) & (t > 0) & torch.isfinite(s) & torch.isfinite(t)
        src, tgt, ah, bh, da, db, oa, ob, s, t, na, nb = (q[ok] for q in (src, tgt, ah, bh, da, db, oa, ob, s, t, na, nb))
        n_ok += int(ok.sum())
        PA, PB = oa + s[:, None] * ah, ob + t[:, None] * bh
        g = PB - PA
        fa = src // N
        add(fa, PA, ah, da, s / na, g)                       # ray A should move by +g at P_A
        add(tgt, PB, bh, db, t / nb, -g)                     # ray B should move by −g at P_B
        dPA = s / na
        di = dd[src]
        dl_sum.index_add_(0, src, (dPA - di) / di)
        dl_cnt.index_add_(0, src, torch.ones_like(di))
        gaps.append(g.norm(dim=-1) / s)                      # angular gap (rad) seen from A's origin
        ddisc.append(((dPA - di) / di).abs())
    theta = torch.zeros(S, 7, device=d.device, dtype=torch.float64)
    for f in range(S):
        if A7[f].abs().sum() > 0:
            theta[f] = torch.linalg.pinv(A7[f], rtol=1e-10, hermitian=True) @ b7[f]
    theta = theta.float()
    # gauge: remove the global rigid motion of {θ_f}
    C = cbar.mean(0)
    dOm = theta[:, 3:6].mean(0)
    theta[:, 3:6] -= dOm
    theta[:, :3] -= torch.cross(dOm.expand(S, 3), cbar - C, dim=-1)
    theta[:, :3] -= theta[:, :3].mean(0)
    has = dl_cnt > 0
    dl = torch.where(has, dl_sum / dl_cnt.clamp_min(1), torch.zeros_like(dl_sum))
    gaps, ddisc = torch.cat(gaps), torch.cat(ddisc)
    return theta, dl, has, cbar, ahat, dict(gap_deg_med=float(torch.rad2deg(gaps.median())), gap2=float(torch.rad2deg(gaps).pow(2).mean()),
                                            depth_disc_med=float(ddisc.median()), used=n_ok / max(n_all, 1))


@torch.no_grad()
def apply(d, rays, theta, dl, has, cbar, ahat, mode):
    S, H, W = d.shape
    N = H * W
    rf = rays.reshape(-1, 6)
    dirs, org, dd = rf[:, :3], rf[:, 3:], d.reshape(-1)
    f = torch.arange(S, device=d.device).repeat_interleave(N)
    th = theta[f]
    a = ahat[f]
    o_n = org + th[:, :3] + torch.cross(th[:, 3:6], org - cbar[f], dim=-1)
    dir_n = dirs + torch.cross(th[:, 3:6], dirs, dim=-1) + th[:, 6:7] * (dirs - (dirs * a).sum(-1, keepdim=True) * a)
    d_n = dd * (1 + dl)
    sel = has if mode == "matched" else torch.ones_like(has)
    o_n = torch.where(sel[:, None], o_n, org)
    dir_n = torch.where(sel[:, None], dir_n, dirs)
    return torch.where(has, d_n, dd).reshape(S, H, W), torch.cat([dir_n, o_n], -1).reshape(S, H, W, 6)


@torch.no_grad()
def reproj_energy(d, rays, mt, tau, chunk=2_000_000):
    S, H, W = d.shape
    k, R, c = rigid_cameras(rays)
    rf = rays.reshape(-1, 6)
    X = rf[:, 3:] + d.reshape(-1)[:, None] * rf[:, :3]
    r2, mags = 0.0, []
    for j in range(0, len(mt["src"]), chunk):
        src, tgt, u = mt["src"][j:j + chunk], mt["tgt"][j:j + chunk], mt["u"][j:j + chunk]
        q = torch.einsum("mji,mj->mi", R[tgt], X[src] - c[tgt])
        ok = q[:, 2] > tau
        q, u = q[ok], u[ok]
        r = torch.stack([k[0] * q[:, 0] / q[:, 2] + k[2], k[1] * q[:, 1] / q[:, 2] + k[3]], -1) - u
        rn = r.norm(dim=-1)
        r2 += float((rn ** 2).sum()); mags.append(rn)
    mags = torch.cat(mags)
    return r2 / max(len(mags), 1), float(mags.median())


@torch.no_grad()
def run(d, rays, gt, mt, mh, cov0, tau, iters, mode):
    traj, prev = [], None
    for it in range(iters + 1):
        theta, dl, has, cbar, ahat, st = perp_step(d, rays, mt)
        E, rmed = reproj_energy(d, rays, mt, tau)
        scale = float((cbar - cbar.mean(0)).norm(dim=-1).mean().clamp_min(1e-9))
        rec = dict(it=it, **metrics(d, rays, gt, cov0, mh, tau), E=E, r_med=rmed, **st, matched=float(has.float().mean()),
                   dc_rel=float(theta[:, :3].norm(dim=-1).median() / scale), dw_deg=float(torch.rad2deg(theta[:, 3:6].norm(dim=-1)).median()),
                   df=float(theta[:, 6].abs().median()), neg_depth=float((dl[has] <= -1).float().mean()))
        if prev is not None:
            cs = lambda x, y: float(torch.nn.functional.cosine_similarity(x, y, dim=-1).mean())
            rec.update(cos_dc=cs(theta[:, :3], prev[:, :3]), cos_dw=cs(theta[:, 3:6], prev[:, 3:6]),
                       sgn_df=float((torch.sign(theta[:, 6]) == torch.sign(prev[:, 6])).float().mean()))
        traj.append(rec)
        prev = theta
        if it == iters:
            break
        d, rays = apply(d, rays, theta, dl, has, cbar, ahat, mode)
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
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    out_dir = f"{ROOT}/out/reproj_train/check_ray_perp"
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
                  f"E {t0['E']:.1f}→{tl['E']:.1f} | AbsRel {t0['absrel']:.4f}→{t1['absrel']:.4f}→{tl['absrel']:.4f} cov "
                  f"{t0['absrel_cov']:.4f}→{tl['absrel_cov']:.4f} | ATE {t0['ate']:.4f}→{t1['ate']:.4f}→{tl['ate']:.4f} | rot "
                  f"{t0['rot']:.2f}→{tl['rot']:.2f} | focal {t0['focal']:.4f}→{tl['focal']:.4f} | held {t0['held']:.2f}→{tl['held']:.2f}",
                  flush=True)
        del cl, gt, mt, mh, x, rope, d0, rays0, cov0                 # free the clip before the next one (12 GB login GPU)
        torch.cuda.empty_cache()

    names = list(clips[MODES[0]])
    keys = ["gap_deg_med", "E", "r_med", "absrel", "absrel_cov", "absrel_unc", "ate", "rot", "focal", "dlt_ate", "dlt_rot", "held"]
    summary = {}
    for md in MODES:
        C = clips[md]
        print(f"\n=== {a.split} mode={md}: {len(names)} clips; median over clips of ratio to it 0 [#clips better] ===")
        print(" it | " + " | ".join(f"{k:>12}" for k in keys) + " | cos δc  cos δω  |θ|: δc/scale δω° δf")
        rows = []
        for it in range(a.iters + 1):
            row = {}
            cells = []
            for k in keys:
                r = np.array([C[n][it][k] / C[n][0][k] for n in names])
                row[k] = float(np.median(r)); row[k + "_nbetter"] = int((r < 1).sum())
                cells.append(f"{np.median(r):7.3f} [{(r < 1).sum():2d}]")
            osc = (f"{np.mean([C[n][it]['cos_dc'] for n in names]):+.2f}  {np.mean([C[n][it]['cos_dw'] for n in names]):+.2f}"
                   if it > 0 else "   -      -  ")
            th = (f"{np.median([C[n][it]['dc_rel'] for n in names]):.4f} {np.median([C[n][it]['dw_deg'] for n in names]):.3f} "
                  f"{np.median([C[n][it]['df'] for n in names]):.4f}")
            print(f"{it:>3} | " + " | ".join(cells) + f" | {osc} | {th}")
            rows.append(row)
        summary[md] = rows
        print(f"abs means it0 -> it{a.iters}: " + ", ".join(
            f"{k} {np.mean([C[n][0][k] for n in names]):.4g}->{np.mean([C[n][-1][k] for n in names]):.4g}" for k in ["absrel", "ate", "rot", "focal", "held"]))
    json.dump(dict(split=a.split, args=vars(a), summary=summary, clips=clips), open(f"{out_dir}/{a.split}.json", "w"))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    panels = [("gap_deg_med", "median ray gap (°)"), ("E", "reproj energy (DLT refit)"), ("absrel", "AbsRel"), ("absrel_cov", "AbsRel covered"),
              ("ate", "ATE (official)"), ("rot", "rot err (official)"), ("focal", "focal err (official)"), ("held", "held-out reproj px")]
    fig, ax = plt.subplots(2, 4, figsize=(17, 7.5))
    its = np.arange(a.iters + 1)
    cols = {"matched": "#2e86ab", "all": "#e4572e"}
    lab = {"matched": "rigid+zoom+depth on matched rays only", "all": "rigid+zoom on all rays, depth on matched (control)"}
    for q, (key, name) in zip(ax.flat, panels):
        for md in MODES:
            med = [summary[md][it][key] for it in its]
            q.plot(its, med, color=cols[md], lw=2.2, marker="o", ms=3.5, label=lab[md])
        q.axhline(1, color="k", ls="--", lw=1.2, label="DVLT@16")
        q.set_yscale("log"); q.set_title(f"{name} / DVLT@16 (median over clips)", fontsize=9)
        q.set_xlabel("iteration"); q.grid(alpha=0.25, which="both")
    ax[0, 0].legend(fontsize=7.5)
    fig.suptitle(f"{a.split} ({len(names)} clips): common-perpendicular correction of DVLT@16's segments (frame rigid+zoom from the "
                 f"gaps, per-pixel depth from the feet), η = 1, {a.iters} iterations", fontsize=11)
    fig.tight_layout()
    path = f"{ROOT}/out/reproj_train/figures/check_ray_perp_{a.split}.png"
    fig.savefig(path, dpi=110)
    print("saved", path, f"{out_dir}/{a.split}.json")


if __name__ == "__main__":
    main()
