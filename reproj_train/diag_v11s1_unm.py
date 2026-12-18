#!/usr/bin/env python3
"""Are the changes on UNMATCHED pixels benign?  One stage-1 call (reproj_loop/README.md).
Pixel classes (GT-valid only): M = matched, U1 = unmatched in a patch that holds a match (same token), U2 = unmatched in a patch
without any match (reached only via attention / decoder spread).
1. depth: AbsRel per class before / after (median scale over all valid px, per state); cosine between realised Δl (minus its median)
   and needed Δl = log GT − log(s·d) (s = median scale before)
2. rays: per frame fit one rotation ω to the unit-direction change (Δd̂ ≈ ω × d̂); R² = share of the change it explains, per class
   (fit on that class) and with the frame-wide fit (all valid px); DLT cameras vs GT before / after (ATE, rot, focal)
python reproj_train/diag_v11s1_unm.py --clips 6 --n0 0 4"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from dvlt_probe import Probe  # noqa: E402
from reproj_train.model_v4 import rigid_cameras  # noqa: E402
from reproj_train.model_v5 import dvlt16  # noqa: E402
from reproj_train.model_v10 import cam_metrics, dense_gt_matches  # noqa: E402
from reproj_train.model_v11 import PS, LoopV11, correction_map  # noqa: E402
from reproj_train.train import CACHE, load_clip  # noqa: E402
from reproj_train.train_v11s1 import dec  # noqa: E402


def absrel(d, gd, msk, valid):
    s = (gd[valid] / d[valid]).median()
    return float(((d * s - gd).abs() / gd)[msk].mean()) if msk.any() else float("nan")


def skew_neg(v):
    """A with A ω = ω × v  (= −[v]× ω)"""
    z = torch.zeros_like(v[:, 0])
    return -torch.stack([torch.stack([z, -v[:, 2], v[:, 1]], -1), torch.stack([v[:, 2], z, -v[:, 0]], -1),
                         torch.stack([-v[:, 1], v[:, 0], z], -1)], -2)


def rot_fit(dh, dd):
    """dh (n,3) unit dirs before, dd (n,3) change -> ω (3,), explained share R²"""
    A = skew_neg(dh.double())
    N = torch.einsum("nij,nik->jk", A, A)
    b = torch.einsum("nij,ni->j", A, dd.double())
    w = torch.linalg.solve(N + 1e-12 * torch.eye(3, dtype=N.dtype, device=N.device), b)
    res = dd.double() - torch.einsum("nij,j->ni", A, w)
    return w, float(1 - res.pow(2).sum() / dd.double().pow(2).sum().clamp_min(1e-30))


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
    ps = m.patch_start_idx
    print(f"ckpt {a.ckpt} step {ck['step']} | K {a.K} | n0 {a.n0} | {a.clips} val clips (≤ {a.max_frames} frames)", flush=True)
    rows = []
    for fi, f in enumerate(sorted(glob.glob(f"{CACHE}/val/*.npz"))[: a.clips]):
        cl = load_clip(f, dev)
        if cl["image"].shape[1] > a.max_frames:
            cl["image"] = cl["image"][:, : a.max_frames]
            cl["gt"] = {k: (v[: a.max_frames] if k in ("depth", "c2w") else v) for k, v in cl["gt"].items()}
        gt = cl["gt"]; gd = gt["depth"]
        S, H, W = gd.shape
        mt = dense_gt_matches(gd, gt["K"], gt["c2w"], torch.Generator(device=dev).manual_seed(fi), 2, 0.5, max_total=6_000_000)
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
            Cm, info = correction_map(d, rays, *C0, mt, 0.01 * float(d.median()), scales=sc)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                x2 = loop.call(x, loop.inject(Cm, ps), rope, S).float()
            d2, rays2 = dec(m, x2, rope, H, W, False)
            C1 = rigid_cameras(rays2)
            v = gd > 0
            mk = info["matched"]
            pm = F.max_pool2d(mk.float()[:, None], PS, PS, ceil_mode=True)
            pm = pm.repeat_interleave(PS, 2).repeat_interleave(PS, 3)[:, 0, :H, :W] > 0
            cls = dict(M=mk & v, U1=~mk & pm & v, U2=~mk & ~pm & v)
            row = dict(clip=cl["name"], n0=n0, **{f"frac_{c_}": float(msk.sum() / v.sum()) for c_, msk in cls.items()})
            # ---- depth
            s0 = (gd[v] / d[v]).median()
            need = gd.clamp_min(1e-6).log() - (s0 * d).log()
            real = d2.log() - d.log()
            real = real - real[v].median()
            for c_, msk in cls.items():
                row[f"absrel_{c_}_before"] = absrel(d, gd, msk, v)
                row[f"absrel_{c_}_after"] = absrel(d2, gd, msk, v)
                rr, nn_ = real[msk], need[msk]
                row[f"dl_cos_{c_}"] = float((rr * nn_).sum() / (rr.norm() * nn_.norm()).clamp_min(1e-30)) if msk.any() else float("nan")
                row[f"dl_rms_{c_}"] = float(rr.pow(2).mean().sqrt()) if msk.any() else float("nan")
            # ---- rays
            dh = rays[..., :3] / rays[..., :3].norm(dim=-1, keepdim=True)
            dh2 = rays2[..., :3] / rays2[..., :3].norm(dim=-1, keepdim=True)
            dd = dh2 - dh
            for c_ in ("M", "U1", "U2", "all"):
                r2s, angs = [], []
                for s_ in range(S):
                    msk = (v[s_] if c_ == "all" else cls[c_][s_])
                    if msk.sum() < 50:
                        continue
                    w, r2 = rot_fit(dh[s_][msk], dd[s_][msk])
                    r2s.append(r2)
                    angs.append(float(torch.rad2deg(dd[s_][msk].norm(dim=-1)).pow(2).mean().sqrt()))
                row[f"ray_R2_{c_}"] = float(np.mean(r2s)) if r2s else float("nan")
                row[f"ray_ang_{c_}"] = float(np.mean(angs)) if angs else float("nan")
            # frame-wide rotation explains each class?
            for c_ in ("M", "U1", "U2"):
                r2s = []
                for s_ in range(S):
                    msk = cls[c_][s_]
                    if msk.sum() < 50:
                        continue
                    w, _ = rot_fit(dh[s_][v[s_]], dd[s_][v[s_]])
                    A = skew_neg(dh[s_][msk].double())
                    res = dd[s_][msk].double() - torch.einsum("nij,j->ni", A, w)
                    r2s.append(float(1 - res.pow(2).sum() / dd[s_][msk].double().pow(2).sum().clamp_min(1e-30)))
                row[f"ray_R2frame_{c_}"] = float(np.mean(r2s)) if r2s else float("nan")
            cb, ca = cam_metrics(*C0, gt), cam_metrics(*C1, gt)
            row.update({f"cam_{q}_before": cb[q] for q in cb}, **{f"cam_{q}_after": ca[q] for q in ca})
            rows.append(row)
            print(f"  {cl['name']} n0 {n0}: frac M/U1/U2 {row['frac_M']:.2f}/{row['frac_U1']:.2f}/{row['frac_U2']:.2f} | AbsRel "
                  + " ".join(f"{c_} {row[f'absrel_{c_}_before']:.4f}->{row[f'absrel_{c_}_after']:.4f}" for c_ in cls)
                  + " | Δl cos " + " ".join(f"{c_} {row[f'dl_cos_{c_}']:.2f}" for c_ in cls)
                  + " | ray R² " + " ".join(f"{c_} {row[f'ray_R2_{c_}']:.2f}" for c_ in ("M", "U1", "U2", "all"))
                  + f" | cam rot {cb['rot']:.3f}->{ca['rot']:.3f}° ATE {cb['ate']:.4f}->{ca['ate']:.4f}", flush=True)
            json.dump(dict(ckpt=a.ckpt, args=vars(a), rows=rows), open(f"{a.out}/unmatched.json", "w"))
    for n0 in a.n0:
        R_ = [r for r in rows if r["n0"] == n0]
        g = lambda k: np.nanmean([r[k] for r in R_])
        print(f"\n=== mean over {len(R_)} clips, n0 = {n0} ===")
        print(f"pixel share (of GT-valid): M {g('frac_M'):.2f}  U1 {g('frac_U1'):.2f}  U2 {g('frac_U2'):.2f}")
        print("class | AbsRel before -> after | realised Δl rms | cos(realised Δl, needed Δl) | ray change rms° | R² own rotation | R² frame rotation")
        for c_ in ("M", "U1", "U2"):
            print(f"  {c_:<3} | {g(f'absrel_{c_}_before'):.4f} -> {g(f'absrel_{c_}_after'):.4f} | {g(f'dl_rms_{c_}'):.4f} | "
                  f"{g(f'dl_cos_{c_}'):+.3f} | {g(f'ray_ang_{c_}'):.3f} | {g(f'ray_R2_{c_}'):.2f} | {g(f'ray_R2frame_{c_}'):.2f}")
        print(f"  all frame rotation R² {g('ray_R2_all'):.2f} | DLT cams vs GT: rot {g('cam_rot_before'):.3f} -> {g('cam_rot_after'):.3f}°  "
              f"ATE {g('cam_ate_before'):.4f} -> {g('cam_ate_after'):.4f}  focal {g('cam_focal_before'):.4f} -> {g('cam_focal_after'):.4f}")


if __name__ == "__main__":
    main()
