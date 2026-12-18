#!/usr/bin/env python3
"""Why does one stage-1 call RAISE the residual although L < 1?  Decomposition of a single call (reproj_loop/README.md).
The residual of a match depends only on (a) the source point X_i = o_i + d_i·dir_i of the MATCHED source pixel and (b) the target
camera, refitted (DLT) from ALL rays of the target frame.  Unmatched pixels therefore act only through the camera refit.
Evaluated on the same match set (valid before the call), mean of min(|r|, 50) px:
  before            X0, C0                         C0 = DLT(rays before)
  after (actual)    X1, C1                         C1 = DLT(rays after)
  points only       X1, C0                         -> the realised point change, cameras kept
  cameras only      X0, C1
  aligned part      X0 + ΔX_par, C0                ΔX_par = per-pixel projection of ΔX on the requested ΔX_req
  orthogonal part   X0 + ΔX_perp, C0               ΔX_perp = ΔX − ΔX_par
  requested         X0 + ΔX_req, C0                ideal linear step (what L measures against)
  cams from matched-px rays   X1, DLT(rays: after on matched px, before elsewhere)
  cams from unmatched-px rays X1, DLT(rays: before on matched px, after elsewhere)
python reproj_train/diag_v11s1.py --ckpt out/reproj_train/v11s1/last.pt --clips 6 --n0 0 4"""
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
from reproj_train.model_v4 import rigid_cameras  # noqa: E402
from reproj_train.model_v5 import dvlt16  # noqa: E402
from reproj_train.model_v10 import dense_gt_matches  # noqa: E402
from reproj_train.model_v11 import RMAX, LoopV11, correction_map, dvlt_loss, gt_batch, make_loss  # noqa: E402
from reproj_train.train import CACHE, load_clip  # noqa: E402
from reproj_train.train_v11s1 import basis, dec  # noqa: E402


def res(Xf, cams, mt, keep):
    """Xf (S·N,3) source points, cams (k,R,c) -> (mean min(|r|,50), median) over matches `keep`"""
    k, R, c = cams
    src, tgt, u = mt["src"][keep], mt["tgt"][keep], mt["u"][keep]
    q = torch.einsum("mji,mj->mi", R[tgt], Xf[src] - c[tgt])
    qs = torch.where(q[:, 2] > 1e-6, q[:, 2], torch.full_like(q[:, 2], 1e-6))
    r = (torch.stack([k[0] * q[:, 0] / qs + k[2], k[1] * q[:, 1] / qs + k[3]], -1) - u).norm(dim=-1)
    r = torch.where(q[:, 2] > 1e-6, r, torch.full_like(r, RMAX)).clamp(max=RMAX)
    return float(r.mean()), float(r.median())


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=f"{ROOT}/out/reproj_train/v11s1/last.pt")
    ap.add_argument("--clips", type=int, default=6)
    ap.add_argument("--max-frames", type=int, default=8)
    ap.add_argument("--K", type=int, default=16)
    ap.add_argument("--n0", type=int, nargs="+", default=[0, 4])
    ap.add_argument("--out", default=f"{ROOT}/out/reproj_train/v11s1_diag")
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    os.makedirs(a.out, exist_ok=True)
    P = Probe("nvidia/dvlt", max_frames=None)
    m = P.m; m.eval()
    dev = next(m.parameters()).device
    loop = LoopV11(m.recurrent_blocks[0]).to(dev).eval(); loop.diff = True
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    loop.embed.weight.copy_(ck["params"][0].to(dev))
    sc = ck["args"]["c_scale"]
    LOSS = make_loss().to(dev)
    ps = m.patch_start_idx
    print(f"ckpt {a.ckpt} step {ck['step']} | K {a.K} | n0 {a.n0} | {a.clips} val clips (≤ {a.max_frames} frames)", flush=True)
    rows = []
    for fi, f in enumerate(sorted(glob.glob(f"{CACHE}/val/*.npz"))[: a.clips]):
        cl = load_clip(f, dev)
        if cl["image"].shape[1] > a.max_frames:
            cl["image"] = cl["image"][:, : a.max_frames]
            cl["gt"] = {k: (v[: a.max_frames] if k in ("depth", "c2w") else v) for k, v in cl["gt"].items()}
        gt = cl["gt"]
        S, H, W = gt["depth"].shape
        mt = dense_gt_matches(gt["depth"], gt["K"], gt["c2w"], torch.Generator(device=dev).manual_seed(fi), 2, 0.5, max_total=6_000_000)
        batch = gt_batch(gt, cl["image"])
        x0, rope, _ = dvlt16(P, cl["image"], a.K)
        x0 = x0.float()
        for n0 in a.n0:
            x = x0
            for _ in range(n0):
                d, rays = dec(m, x, rope, H, W, True)
                k, R, c = rigid_cameras(rays)
                Cm, _ = correction_map(d, rays, k, R, c, mt, 0.01 * float(d.median()), scales=sc)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    x = loop.call(x, loop.inject(Cm, ps), rope, S).float()
            d, rays = dec(m, x, rope, H, W, False)
            C0 = rigid_cameras(rays)
            tau = 0.01 * float(d.median())
            Cm, info = correction_map(d, rays, *C0, mt, tau, scales=sc, return_H=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                x2 = loop.call(x, loop.inject(Cm, ps), rope, S).float()
            d2, rays2 = dec(m, x2, rope, H, W, False)
            C1 = rigid_cameras(rays2)
            mk = info["matched"]
            Bs, rho = basis(d, rays, C0[1])
            X0 = rays[..., 3:] + rays[..., :3] * d[..., None]
            X1 = rays2[..., 3:] + rays2[..., :3] * d2[..., None]
            dX = X1 - X0
            dXq = torch.einsum("shwij,shwj->shwi", Bs, info["delta"]) * rho[..., None]
            proj = (dX * dXq).sum(-1, keepdim=True) / (dXq * dXq).sum(-1, keepdim=True).clamp_min(1e-30)
            par = torch.where(mk[..., None], proj * dXq, torch.zeros_like(dX))
            perp = dX - par
            # validity fixed by the state before the call
            k0, R0, c0 = C0
            q = torch.einsum("mji,mj->mi", R0[mt["tgt"]], X0.reshape(-1, 3)[mt["src"]] - c0[mt["tgt"]])
            r0 = (torch.stack([k0[0] * q[:, 0] / q[:, 2] + k0[2], k0[1] * q[:, 1] / q[:, 2] + k0[3]], -1) - mt["u"]).norm(dim=-1)
            keep = (q[:, 2] > tau) & (r0 < RMAX)
            mix_m = torch.where(mk[..., None], rays2, rays)
            mix_u = torch.where(mk[..., None], rays, rays2)
            F = lambda X: X.reshape(-1, 3)
            r = dict(before=res(F(X0), C0, mt, keep), after=res(F(X1), C1, mt, keep), points_only=res(F(X1), C0, mt, keep),
                     cams_only=res(F(X0), C1, mt, keep), aligned=res(F(X0 + par), C0, mt, keep), orthogonal=res(F(X0 + perp), C0, mt, keep),
                     requested=res(F(X0 + dXq), C0, mt, keep), cams_matched_px=res(F(X1), rigid_cameras(mix_m), mt, keep),
                     cams_unmatched_px=res(F(X1), rigid_cameras(mix_u), mt, keep))
            Rr = lambda Ra, Rb: torch.rad2deg(torch.acos(((Ra.transpose(-1, -2) @ Rb).diagonal(dim1=-2, dim2=-1).sum(-1) - 1).div(2).clamp(-1, 1)))
            scene = float(X0[gt["depth"] > 0].norm(dim=-1).mean())
            row = dict(clip=cl["name"], n0=n0, S=S, matched=float(mk.float().mean()),
                       **{kk: v[0] for kk, v in r.items()}, **{f"{kk}_med": v[1] for kk, v in r.items()},
                       cam_rot=float(Rr(C0[1], C1[1]).mean()), cam_c=float((C1[2] - C0[2]).norm(dim=-1).mean()) / scene,
                       cam_f=float((C1[0][:2] / C0[0][:2] - 1).abs().mean()),
                       gt_before=float(dvlt_loss(LOSS, d, rays, batch)[0]), gt_after=float(dvlt_loss(LOSS, d2, rays2, batch)[0]))
            rows.append(row)
            print(f"  {cl['name']} n0 {n0}: " + " ".join(f"{kk} {row[kk]:.2f}" for kk in r) +
                  f" | cam Δrot {row['cam_rot']:.3f}° Δc {row['cam_c']:.1e} Δf {row['cam_f']:.1e} | GT {row['gt_before']:.4f}->{row['gt_after']:.4f}", flush=True)
            json.dump(dict(ckpt=a.ckpt, args=vars(a), rows=rows), open(f"{a.out}/diag.json", "w"))
    ks = ["before", "after", "points_only", "cams_only", "aligned", "orthogonal", "requested", "cams_matched_px", "cams_unmatched_px"]
    for n0 in a.n0:
        R_ = [r for r in rows if r["n0"] == n0]
        print(f"\nmean over {len(R_)} clips, n0 = {n0}  (mean min(|r|,50) px, same matches)")
        for kk in ks:
            print(f"  {kk:<18} {np.mean([r[kk] for r in R_]):6.3f}   (median-of-|r| {np.mean([r[kk + '_med'] for r in R_]):.3f})")
        print(f"  cam change: rot {np.mean([r['cam_rot'] for r in R_]):.3f}°  centre {np.mean([r['cam_c'] for r in R_]):.1e}·scene  "
              f"focal {np.mean([r['cam_f'] for r in R_]):.1e} | GT loss {np.mean([r['gt_before'] for r in R_]):.4f} -> "
              f"{np.mean([r['gt_after'] for r in R_]):.4f}")


if __name__ == "__main__":
    main()
