#!/usr/bin/env python3
"""Self-consistency of DVLT's outputs on s10 (stage-1 step_decode dumps, fp16, no model run, CPU):
per-pixel world point X = o_px + d_px · r_px (official point map) re-projected into ITS OWN frame with
  (a) the official camera (rays_to_pose: RANSAC homography on patch-resolution ray directions -> R, K; centre = mean ray origin)
  (b) the camera head (pose_enc)
-> pixel offset from the pixel it came from.  Decomposition for (a): direction part (angle between r_px and the fitted camera's ray
through that pixel, in px = f · tan) and origin part (|o_px − T|, relative to depth).
  python reproj_loop/ray_cam_consistency.py  -> out/reproj_loop/ray_cam_consistency/summary.txt"""
import math
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, f"{ROOT}/src")
from dvlt.common.rays import rays_to_pose  # noqa: E402
from reproj_loop.camhead_vs_rays import quat_to_mat  # noqa: E402

OUT = f"{ROOT}/out/reproj_loop/ray_cam_consistency"


def project(X, R, T, fx, fy, cx, cy):
    """X (S,H,W,3) world, R c2w (S,3,3), T (S,3) -> u, v, z (S,H,W)"""
    Xc = torch.einsum("sji,shwj->shwi", R, X - T[:, None, None])
    z = Xc[..., 2]
    return fx[:, None, None] * Xc[..., 0] / z + cx[:, None, None], fy[:, None, None] * Xc[..., 1] / z + cy[:, None, None], z


def stats(e):
    e = e[torch.isfinite(e)]
    q = torch.quantile(e[torch.randperm(len(e))[:2_000_000]], torch.tensor([0.5, 0.9, 0.99]))
    return dict(mean=float(e.mean()), median=float(q[0]), p90=float(q[1]), p99=float(q[2]))


def run(path):
    z = np.load(path)
    d = torch.from_numpy(z["depth"][..., 0].astype(np.float32))
    rays = torch.from_numpy(z["rays"].astype(np.float32))
    pe = torch.from_numpy(z["pose_enc"].astype(np.float64)).float()
    S, H, W = d.shape
    o, r = rays[..., 3:], rays[..., :3]
    X = o + d[..., None] * r
    ys, xs = torch.meshgrid(torch.arange(H).float() + 0.5, torch.arange(W).float() + 0.5, indexing="ij")
    out = {}
    # (a) official camera
    c2w, K = rays_to_pose(rays[None], torch.ones(1, S, H, W), H, W, 14)
    R, T = c2w[0, :, :3, :3], c2w[0, :, :3, 3]
    fx, fy, cx, cy = K[0, :, 0, 0], K[0, :, 1, 1], K[0, :, 0, 2], K[0, :, 1, 2]
    u, v, zc = project(X, R, T, fx, fy, cx, cy)
    out["official"] = stats(torch.hypot(u - xs, v - ys)[zc > 0])
    out["official_behind"] = float((zc <= 0).float().mean())
    # direction part: fitted camera's ray through the pixel vs r_px (angle -> px)
    dc = torch.stack([(xs - cx[:, None, None]) / fx[:, None, None], (ys - cy[:, None, None]) / fy[:, None, None], torch.ones(S, H, W)], -1)
    dw = torch.einsum("sij,shwj->shwi", R, dc)
    cosang = (torch.nn.functional.normalize(dw, dim=-1) * torch.nn.functional.normalize(r, dim=-1)).sum(-1).clamp(-1, 1)
    out["dir_px"] = stats(torch.tan(torch.acos(cosang)) * fx.mean())
    out["dir_deg"] = stats(torch.rad2deg(torch.acos(cosang)))
    # origin part: |o_px − T| relative to the depth along the ray (≈ px shift / f for a perpendicular offset)
    out["origin_rel_depth"] = stats((o - T[:, None, None]).norm(dim=-1) / (d * r.norm(dim=-1)).clamp_min(1e-6))
    out["origin_px_upper"] = stats((o - T[:, None, None]).norm(dim=-1) / (d * r.norm(dim=-1)).clamp_min(1e-6) * fx.mean())
    # (b) camera head
    Rh, Th = torch.from_numpy(quat_to_mat(pe[:, 3:7].double().numpy())).float(), pe[:, :3]
    fxh, fyh = (W / 2) / torch.tan(pe[:, 8] / 2), (H / 2) / torch.tan(pe[:, 7] / 2)
    u, v, zc = project(X, Rh, Th, fxh, fyh, torch.full((S,), W / 2), torch.full((S,), H / 2))
    out["head"] = stats(torch.hypot(u - xs, v - ys)[zc > 0])
    out["head_behind"] = float((zc <= 0).float().mean())
    # per frame (official, median px)
    u, v, zc = project(X, R, T, fx, fy, cx, cy)
    e = torch.hypot(u - xs, v - ys)
    out["per_frame_median"] = [float(e[f][zc[f] > 0].median()) for f in range(S)]
    out["fx_official"] = float(fx.mean())
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    L = ["s10 (27 frames, 336x504), DVLT step_decode dumps (fp16). Re-projection of the official point map X = o_px + d_px r_px into its",
         "own frame, pixel offset from the source pixel [px]. official = rays_to_pose camera; head = camera head (pose_enc).", ""]
    for K in (16, 32, 64, 128):
        p = f"{ROOT}/out/stage1_2_collapse/stepdecode_s10_K{K}/step_{K - 1:02d}.npz"
        if not os.path.exists(p):
            continue
        o = run(p)
        f = lambda s: f"mean {s['mean']:.2f} median {s['median']:.2f} p90 {s['p90']:.2f} p99 {s['p99']:.2f}"
        L += [f"DVLT K{K} (last step), f_official {o['fx_official']:.1f}px",
              f"  official camera : {f(o['official'])}   (behind camera {o['official_behind']:.4f})",
              f"    direction part [px]  : {f(o['dir_px'])}",
              f"    direction part [deg] : {f(o['dir_deg'])}",
              f"    origin |o−T|/depth   : {f(o['origin_rel_depth'])}  (× f = upper bound in px: median {o['origin_px_upper']['median']:.2f})",
              f"  camera head     : {f(o['head'])}   (behind camera {o['head_behind']:.4f})",
              f"  official per-frame median px: {[round(v, 2) for v in o['per_frame_median']]}", ""]
        print("\n".join(L[-8:]), flush=True)
    open(f"{OUT}/summary.txt", "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
