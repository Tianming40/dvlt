#!/usr/bin/env python3
"""Offline RoMa v2 matches for all frame pairs of the 27-frame s10 scene (conda env `romav2`).

Input: the original 1752x1168 images.  Output: dense matches on the DVLT pixel grid (504x336), one npz per unordered pair:
<out>/pair_AAA_BBB.npz, for both directions d in {ab, ba} (source -> target):
  u_d     (H,W,2) f32  target position (x,y) of every source pixel, DVLT pixels
  ov_d    (H,W)   f16  RoMa overlap probability
  prec_d  (H,W,3) f32  precision of u_d: (Pxx, Pxy, Pyy) in 1/DVLT-pixel^2, ASSUMING RoMa reports it in pixels of its
                       output grid (refiner.py: "this is in pixels"); calibration is checked against GT in summary.txt
  ugt_d   (H,W,2) f32  GT position (GT depth + poses), NaN where the GT depth is missing
  vis_d   (H,W)   bool GT-visible in the target (inside, depth-consistent, not at a depth edge)
Coordinates: CORNER convention everywhere, centre of pixel (row i, col j) = (j+0.5, i+0.5).  gt.npz intrinsics come from
cv2 remap maps (centre of pixel 0 at 0), hence +0.5 on cx, cy.
DVLT preprocessing of 1752x1168 is a pure resize to 504x336 (no crop).
  spread_d (H,W) f16  max distance (DVLT px) between the 4 RoMa cells the bilinear read-out of u_d mixes; large at
                       object borders, where the interpolated u_d is not a real match (smooth regions: ~0.5 px)
Lossless RoMa output (--raw DIR): <DIR>/raw_AAA_BBB.npz with warp_d (1280,1280,2) f32 normalised [-1,1], ov_d f16,
prec_d (..,3) f16 in RoMa-grid pixels (f16 is exact to ~1e-3 relative); other read-outs need no RoMa rerun.
meta.npz: names, K in DVLT pixels, c2w; summary.txt / summary.npz: per-pair statistics.

  python reproj_loop/compute_matches.py [--setting precise] [--max-pairs N]
"""
import argparse
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
W, H = 504, 336
DEV = "cuda"


def norm(u):
    """DVLT corner-convention pixels -> grid_sample coordinates (align_corners=False), independent of resolution"""
    return torch.stack([u[..., 0] / W * 2 - 1, u[..., 1] / H * 2 - 1], -1)


def sample(x, u, mode="bilinear"):
    """x (C,h,w) any resolution, u (...,2) DVLT pixels -> (...,C)"""
    g = norm(u).reshape(1, -1, 1, 2)
    return F.grid_sample(x[None], g, mode=mode, align_corners=False, padding_mode="border")[0, :, :, 0].T.reshape(*u.shape[:-1], -1)


def roma_direction(warp, overlap, precision, grid):
    """dense RoMa output (h,w,...) -> values on the DVLT grid"""
    h, w = warp.shape[:2]
    wp = sample(warp.permute(2, 0, 1), grid)
    # the 4 cells used by the bilinear read-out
    gx, gy = grid[..., 0] * w / W - 0.5, grid[..., 1] * h / H - 0.5
    x0, y0 = gx.floor().long().clamp(0, w - 2), gy.floor().long().clamp(0, h - 2)
    c = torch.stack([warp[y0 + dy, x0 + dx] for dy in (0, 1) for dx in (0, 1)], 0)           # (4,H,W,2)
    c = torch.stack([c[..., 0] * W / 2, c[..., 1] * H / 2], -1)
    spread = torch.stack([(c[m] - c[n]).norm(dim=-1) for m in range(4) for n in range(m)], 0).amax(0)
    u = torch.stack([(wp[..., 0] + 1) / 2 * W, (wp[..., 1] + 1) / 2 * H], -1)
    ov = sample(overlap.permute(2, 0, 1), grid)[..., 0]
    P = torch.stack([precision[..., 0, 0], precision[..., 0, 1], precision[..., 1, 1]], 0)
    rx, ry = w / W, h / H                                       # RoMa output pixels per DVLT pixel (anisotropic)
    P = sample(P, grid) * torch.tensor([rx * rx, rx * ry, ry * ry], device=P.device)
    return u, ov, P, spread


def gt_direction(depth_s, edge_s, depth_t, edge_t, K, T_ts, grid):
    """GT target position of every source pixel and its visibility"""
    d = sample(depth_s[None], grid, "nearest")[..., 0]
    es = sample(edge_s[None], grid, "nearest")[..., 0] > 0.5
    ray = torch.stack([(grid[..., 0] - K[0, 2]) / K[0, 0], (grid[..., 1] - K[1, 2]) / K[1, 1], torch.ones_like(d)], -1)
    X = (ray * d[..., None]) @ T_ts[:3, :3].T + T_ts[:3, 3]
    z = X[..., 2].clamp_min(1e-6)
    u = torch.stack([K[0, 0] * X[..., 0] / z + K[0, 2], K[1, 1] * X[..., 1] / z + K[1, 2]], -1)
    ok = d > 0
    inside = (X[..., 2] > 1e-3) & (u[..., 0] > 0) & (u[..., 0] < W) & (u[..., 1] > 0) & (u[..., 1] < H)
    dt = sample(depth_t[None], u, "nearest")[..., 0]
    et = sample(edge_t[None], u, "nearest")[..., 0] > 0.5
    vis = ok & inside & (dt > 0) & ((dt - z).abs() / z < 0.03) & ~es & ~et
    u = torch.where((ok & (X[..., 2] > 1e-3))[..., None], u, torch.full_like(u, float("nan")))
    return u, vis


def depth_edges(d):
    """1 where the 3x3 neighbourhood has missing depth or a relative depth jump > 5 %"""
    mx = F.max_pool2d(d[None, None], 3, 1, 1)[0, 0]
    mn = -F.max_pool2d(-d[None, None], 3, 1, 1)[0, 0]
    return ((mn <= 0) | (mx > 1.05 * mn.clamp_min(1e-6))).float()


def stats(u, ov, P, ugt, vis):
    out = dict(ov_mean=float(ov.mean()), ov_frac=float((ov > 0.5).float().mean()), vis_frac=float(vis.float().mean()))
    m = vis & (ov > 0.5)
    out["n_eval"] = int(m.sum())
    if out["n_eval"] >= 500:
        r = (u - ugt)[m]
        e = r.norm(dim=-1)
        p = P[m]
        chi2 = p[:, 0] * r[:, 0] ** 2 + 2 * p[:, 1] * r[:, 0] * r[:, 1] + p[:, 2] * r[:, 1] ** 2
        out.update(epe_med=float(e.median()), epe_mean=float(e.mean()), in1=float((e < 1).float().mean()),
                   in3=float((e < 3).float().mean()), chi2_med=float(chi2.median()),
                   bias_x=float(r[:, 0].median()), bias_y=float(r[:, 1].median()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default=f"{ROOT}/out/data/gt_00777c41d4_s10")
    ap.add_argument("--out", default=None, help="default <scene>/roma")
    ap.add_argument("--raw", default=None, help="directory for the lossless RoMa outputs (~52 MB per pair)")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--setting", default="precise")
    ap.add_argument("--max-pairs", type=int, default=None)
    a = ap.parse_args()
    out = a.out or f"{a.scene}/roma"
    os.makedirs(out, exist_ok=True)
    if a.raw:
        os.makedirs(a.raw, exist_ok=True)
    from romav2 import RoMaV2
    torch.set_float32_matmul_precision("highest")

    z = np.load(f"{a.scene}/gt.npz")
    names = [str(n) for n in z["names"]]
    files = sorted(f for f in os.listdir(f"{a.scene}/probe_input") if f.lower().endswith((".jpg", ".png")))
    assert files == names, "image order differs from gt.npz"
    imgs = [np.asarray(Image.open(f"{a.scene}/probe_input/{f}").convert("RGB")) for f in files]
    h0, w0 = imgs[0].shape[:2]
    assert abs(w0 / W - h0 / H) < 1e-9, "DVLT preprocessing would not be a pure isotropic resize"
    depth = torch.from_numpy(z["depth"]).to(DEV)
    edges = torch.stack([depth_edges(d) for d in depth])
    c2w = torch.from_numpy(z["c2w"]).double()
    K = torch.from_numpy(z["intrinsics"]).double().clone()
    K[0, 2] += 0.5; K[1, 2] += 0.5                              # cv2 index convention -> corner convention
    K[:2] *= W / w0
    np.savez(f"{out}/meta.npz", names=names, K=K.numpy(), c2w=c2w.numpy(), size=np.array([H, W]), setting=a.setting)
    Kf = K.float().to(DEV)
    yy, xx = torch.meshgrid(torch.arange(H, device=DEV) + 0.5, torch.arange(W, device=DEV) + 0.5, indexing="ij")
    grid = torch.stack([xx, yy], -1)

    model = RoMaV2()
    model.apply_setting(a.setting)
    S = len(names)
    pairs = [(i, j) for i in range(S) for j in range(i + 1, S)][: a.max_pairs]
    t0 = time.time()
    n_clip = 0
    for n, (i, j) in enumerate(pairs):
        f = f"{out}/pair_{i:03d}_{j:03d}.npz"
        if os.path.exists(f) and not a.overwrite:
            continue
        with torch.inference_mode():
            def run(s, t):
                p = model.match(imgs[s], imgs[t])
                return p
            p = run(i, j)
            res = {"ab": (p["warp_AB"], p["overlap_AB"], p["precision_AB"])}
            if p["warp_BA"] is not None:
                res["ba"] = (p["warp_BA"], p["overlap_BA"], p["precision_BA"])
            else:                                               # one-directional settings: match the swapped pair
                q = run(j, i)
                res["ba"] = (q["warp_AB"], q["overlap_AB"], q["precision_AB"])
            save, raw = {}, {}
            for d, (s, t) in (("ab", (i, j)), ("ba", (j, i))):
                wp, ov, P = (v[0].float() for v in res[d])
                u, ovg, Pg, spread = roma_direction(wp, ov, P, grid)
                if a.raw:
                    p3 = torch.stack([P[..., 0, 0], P[..., 0, 1], P[..., 1, 1]], -1)
                    n_clip += int((p3.abs() > 65000).sum())
                    raw.update({f"warp_{d}": wp.cpu().numpy(), f"ov_{d}": ov[..., 0].cpu().numpy().astype(np.float16),
                                f"prec_{d}": p3.clamp(-65000, 65000).cpu().numpy().astype(np.float16)})
                T = (torch.linalg.inv(c2w[t]) @ c2w[s]).float().to(DEV)
                ug, vis = gt_direction(depth[s], edges[s], depth[t], edges[t], Kf, T, grid)
                st = stats(u, ovg, Pg, ug, vis)
                save.update({f"u_{d}": u.cpu().numpy(), f"ov_{d}": ovg.cpu().numpy().astype(np.float16),
                             f"prec_{d}": Pg.cpu().numpy(), f"spread_{d}": spread.clamp(max=1e4).cpu().numpy().astype(np.float16), f"ugt_{d}": ug.cpu().numpy(), f"vis_{d}": vis.cpu().numpy(),
                             **{f"stat_{d}_{k}": v for k, v in st.items()}})
        if a.raw:
            fr = f"{a.raw}/raw_{i:03d}_{j:03d}.npz"
            np.savez(f"{fr}.tmp.npz", **raw); os.replace(f"{fr}.tmp.npz", fr)
        tmp = f"{f}.tmp.npz"
        np.savez(tmp, **save); os.replace(tmp, f)
        if n < 3 or n % 20 == 0:
            print(f"{n + 1}/{len(pairs)} pair {i}-{j} ov>0.5 {save['stat_ab_ov_frac']:.2f} GT-vis {save['stat_ab_vis_frac']:.2f} "
                  f"EPE med {save.get('stat_ab_epe_med', float('nan')):.2f} px | roma grid {tuple(wp.shape[:2])} | "
                  f"peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB | {time.time() - t0:.0f}s", flush=True)

    if a.raw:
        print(f"raw precision entries clipped to the f16 range: {n_clip}", flush=True)
    # summary over all directed pairs
    keys = ["ov_mean", "ov_frac", "vis_frac", "n_eval", "epe_med", "epe_mean", "in1", "in3", "chi2_med", "bias_x", "bias_y"]
    M = {k: np.full((S, S), np.nan) for k in keys}
    for i, j in pairs:
        q = np.load(f"{out}/pair_{i:03d}_{j:03d}.npz")
        for d, (s, t) in (("ab", (i, j)), ("ba", (j, i))):
            for k in keys:
                if f"stat_{d}_{k}" in q.files:
                    M[k][s, t] = float(q[f"stat_{d}_{k}"])
    np.savez(f"{out}/summary.npz", **M)
    lines = [f"RoMa v2 ({a.setting}) on {a.scene}: {len(pairs)} pairs, {2 * len(pairs)} directed; DVLT pixels (504x336)",
             "EPE over pixels that are GT-visible and have overlap > 0.5 (directed pairs with >= 500 such pixels); median over pairs",
             "chi2_med = median r^T P r; a calibrated 2-D Gaussian gives 1.39",
             f"{'GT-visible fraction':>20} {'pairs':>6} {'ov>0.5':>7} {'EPEmed':>7} {'EPEmean':>8} {'<1px':>6} {'<3px':>6} {'chi2':>8} {'bias x':>7} {'bias y':>7}"]
    for lo, hi in [(0, .05), (.05, .2), (.2, .4), (.4, .6), (.6, 1.01), (0, 1.01)]:
        m = (M["vis_frac"] >= lo) & (M["vis_frac"] < hi)
        g = lambda k: np.nanmedian(M[k][m]) if np.isfinite(M[k][m]).any() else float("nan")
        lines.append(f"{f'[{lo:.2f},{hi:.2f})':>20} {int(m.sum()):6d} {g('ov_frac'):7.2f} {g('epe_med'):7.2f} {g('epe_mean'):8.2f} "
                     f"{g('in1'):6.2f} {g('in3'):6.2f} {g('chi2_med'):8.2f} {g('bias_x'):7.3f} {g('bias_y'):7.3f}")
    open(f"{out}/summary.txt", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
