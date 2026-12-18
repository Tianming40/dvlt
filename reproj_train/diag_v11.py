#!/usr/bin/env python3
"""v11 divergence diagnosis (reproj_loop/README.md "v11 training diverges").
Step 1: long rollout from z_K (DVLT@K) with a fixed checkpoint, per call: GT loss, input / held-out residual, dz/z, |C|, clamp rate.
Step 3: requested vs realised change per call: requested per-pixel ΔX_req = A_i · Δ_i (from the correction map), realised
        ΔX = X' − X (decode before / after the call) -> on matched pixels: cosine and gain = Σ⟨ΔX, ΔX_req⟩ / Σ|ΔX_req|²; depth channel
        alone (Δl realised vs requested); spill = rms |ΔX| on unmatched vs matched pixels; DLT camera change per call.
python reproj_train/diag_v11.py --ckpt out/reproj_train/v11/last.pt --calls 30 --clips 4"""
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
from reproj_train.model_v11 import CMAX, RMAX, LoopV11, correction_map, dvlt_loss, gt_batch, make_loss  # noqa: E402
from reproj_train.train import CACHE, load_clip  # noqa: E402
from reproj_train.train_v11 import decode_bf16  # noqa: E402


@torch.no_grad()
def residual(d, rays, k, R, c, mt, tau):
    """own-ray points, DLT target cameras -> mean / median |r| over valid matches, valid fraction"""
    S, H, W = d.shape
    N = H * W
    X = (rays[..., 3:] + rays[..., :3] * d[..., None]).reshape(-1, 3)
    q = torch.einsum("mji,mj->mi", R[mt["tgt"]], X[mt["src"]] - c[mt["tgt"]])
    qz = q[:, 2]
    qs = torch.where(qz.abs() > 1e-9, qz, torch.full_like(qz, 1e-9))
    r = (torch.stack([k[0] * q[:, 0] / qs + k[2], k[1] * q[:, 1] / qs + k[3]], -1) - mt["u"]).norm(dim=-1)
    ok = (qz > tau) & (r < RMAX)
    return float(r[ok].mean()), float(r[ok].median()), float(ok.float().mean())


@torch.no_grad()
def requested_dX(d, rays, R, delta):
    """ΔX_req = A_i Δ_i,  A_i = [d·dir, ρ t₁, ρ t₂]  (as in correction_map) -> (S,H,W,3)"""
    S, H, W = d.shape
    dirs = rays[..., :3]
    dh = dirs / dirs.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    ex = R[:, None, None, :, 0].expand(S, H, W, 3)
    t1 = ex - (ex * dh).sum(-1, keepdim=True) * dh
    t1 = t1 / t1.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    t2 = torch.cross(dh, t1, dim=-1)
    rho = d * dirs.norm(dim=-1)
    return (d[..., None] * dirs * delta[..., 0:1] + rho[..., None] * (t1 * delta[..., 1:2] + t2 * delta[..., 2:3]))


def rot_deg(Ra, Rb):
    E = Ra.transpose(-1, -2) @ Rb
    return torch.rad2deg(torch.acos(((E.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2).clamp(-1, 1)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=f"{ROOT}/out/reproj_train/v11/last.pt")
    ap.add_argument("--calls", type=int, default=30)
    ap.add_argument("--clips", type=int, default=4)
    ap.add_argument("--K", type=int, default=16)
    ap.add_argument("--max-frames", type=int, default=8)
    ap.add_argument("--out", default=f"{ROOT}/out/reproj_train/v11_diag")
    ap.add_argument("--no-diff", action="store_true", help="force the no-diff call (default: as in the checkpoint's args)")
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    os.makedirs(a.out, exist_ok=True)
    P = Probe("nvidia/dvlt", max_frames=None)
    m = P.m; m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    dev = next(m.parameters()).device
    loop = LoopV11(m.recurrent_blocks[0]).to(dev).eval()
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    targs = ck["args"]
    groups = loop.param_groups(1, 1, 1)
    params = [p for g in groups for p in g["params"]]
    with torch.no_grad():
        for p, v in zip(params, ck["params"]):
            p.copy_(v.to(dev))
    scales = targs["c_scale"]
    loop.diff = not (a.no_diff or targs.get("no_diff", False))
    print(f"ckpt {a.ckpt} step {ck['step']} | c_scale {scales} | {'diff' if loop.diff else 'NO-DIFF'} | K {a.K} | {a.calls} calls | {a.clips} val clips (≤ {a.max_frames} frames)", flush=True)
    LOSS = make_loss().to(dev)
    pstart = m.patch_start_idx

    files = sorted(glob.glob(f"{CACHE}/val/*.npz"))[: a.clips]
    rows = {}
    for fi, f in enumerate(files):
        cl = load_clip(f, dev)
        if cl["image"].shape[1] > a.max_frames:
            cl["image"] = cl["image"][:, : a.max_frames]
            cl["gt"] = {k: (v[: a.max_frames] if k in ("depth", "c2w") else v) for k, v in cl["gt"].items()}
        gt = cl["gt"]
        S, H, W = gt["depth"].shape
        g1 = torch.Generator(device=dev).manual_seed(fi); g2 = torch.Generator(device=dev).manual_seed(1000 + fi)
        mt = dense_gt_matches(gt["depth"], gt["K"], gt["c2w"], g1, 2, 0.5, max_total=6_000_000)
        mh = dense_gt_matches(gt["depth"], gt["K"], gt["c2w"], g2, 2, 0.5, max_total=1_000_000)
        batch = gt_batch(gt, cl["image"])
        x, rope, _ = dvlt16(P, cl["image"], a.K)
        x = x.float()
        d, rays = decode_bf16(m, x, rope, H, W)
        R_ = []
        for it in range(a.calls + 1):
            with torch.no_grad():
                k, R, c = rigid_cameras(rays)
                tau = 0.01 * float(d.median())
                l, parts = dvlt_loss(LOSS, d, rays, batch)
                r_in = residual(d, rays, k, R, c, mt, tau)
                r_ho = residual(d, rays, k, R, c, mh, tau)
                row = dict(call=it, loss=float(l), **{f"p_{q}": v for q, v in parts.items()}, r_in=r_in[0], r_in_med=r_in[1], valid_in=r_in[2],
                           r_held=r_ho[0], r_held_med=r_ho[1])
                if it < a.calls:
                    Cm, info = correction_map(d, rays, k, R, c, mt, tau, scales=scales)
                    mk = info["matched"]; dl = info["delta"]
                    cm = torch.tensor(CMAX, device=dev)
                    row.update(matched=float(mk.float().mean()), C_rms=[float(Cm[:, j][mk].pow(2).mean().sqrt()) for j in range(3)],
                               dl_abs=float(dl[..., 0][mk].abs().mean()), da_abs=float(dl[..., 1:][mk].abs().mean()),
                               clamp=float((dl[mk].abs() >= 0.999 * cm).any(-1).float().mean()))
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        x2 = loop.call(x, loop.inject(Cm, pstart), rope, S).float()
                    d2, rays2 = decode_bf16(m, x2, rope, H, W)
                    # ---- step 3: requested vs realised
                    X = rays[..., 3:] + rays[..., :3] * d[..., None]
                    X2 = rays2[..., 3:] + rays2[..., :3] * d2[..., None]
                    dX = X2 - X
                    dXr = requested_dX(d, rays, R, dl)
                    v = (gt["depth"] > 0)
                    mm, um = mk & v, (~mk) & v
                    a_, b_ = dX[mm], dXr[mm]
                    dot = float((a_ * b_).sum()); nr = float((b_ * b_).sum())
                    gain = dot / max(nr, 1e-30)
                    cos = dot / max(float(a_.norm() * b_.norm()), 1e-30)
                    perp = float((a_ - gain * b_).norm() / max(float(b_.norm()), 1e-30))   # realised part orthogonal to request, rel.
                    dlr = (d2.clamp_min(1e-6).log() - d.clamp_min(1e-6).log())[mm]
                    dlq = dl[..., 0][mm]
                    gain_l = float((dlr * dlq).sum() / (dlq * dlq).sum().clamp_min(1e-30))
                    cos_l = float((dlr * dlq).sum() / (dlr.norm() * dlq.norm()).clamp_min(1e-30))
                    k2, R2, c2 = rigid_cameras(rays2)
                    scene = float(X[v].norm(dim=-1).mean())
                    row.update(gain=gain, cos=cos, perp=perp, gain_l=gain_l, cos_l=cos_l,
                               req_rms=float(b_.norm(dim=-1).pow(2).mean().sqrt()) / scene,
                               dX_m=float(a_.norm(dim=-1).pow(2).mean().sqrt()) / scene,
                               dX_u=float(dX[um].norm(dim=-1).pow(2).mean().sqrt()) / scene if um.any() else float("nan"),
                               cam_rot=float(rot_deg(R, R2).mean()), cam_c=float((c2 - c).norm(dim=-1).mean()) / scene,
                               cam_f=float(((k2[:2] / k[:2]) - 1).abs().mean()),
                               dz=float((x2 - x)[:, pstart:].pow(2).mean().sqrt() / x[:, pstart:].pow(2).mean().sqrt()))
                    x, d, rays = x2, d2, rays2
            R_.append(row)
        rows[cl["name"]] = R_
        print(f"  done {cl['name']} ({S} frames)", flush=True)
        json.dump(dict(ckpt=a.ckpt, step=ck["step"], args=vars(a), rows=rows), open(f"{a.out}/diag.json", "w"))

    keys = ["loss", "r_in", "r_held", "dz", "dl_abs", "da_abs", "clamp", "gain", "cos", "perp", "gain_l", "cos_l", "dX_m", "dX_u",
            "req_rms", "cam_rot", "cam_c", "cam_f"]
    mean = [dict(call=i, **{q: float(np.nanmean([rows[n][i].get(q, np.nan) for n in rows])) for q in keys}) for i in range(a.calls + 1)]
    json.dump(dict(ckpt=a.ckpt, step=ck["step"], args=vars(a), rows=rows, mean=mean), open(f"{a.out}/diag.json", "w"))
    print("call |  loss   r_in  r_held |  dz/z    |Δl|req |Δα|req clamp | gain   cos   ⊥/req | gain_l cos_l | |ΔX|m/|req| |ΔX|unm/|ΔX|m | "
          "cam rot°  cam c  cam f")
    for r in mean:
        print(f"{r['call']:>4} | {r['loss']:.4f} {r['r_in']:6.2f} {r['r_held']:6.2f} | {r['dz']:.2e} {r['dl_abs']:.4f} {r['da_abs']:.5f} "
              f"{r['clamp']:.3f} | {r['gain']:5.2f} {r['cos']:5.2f} {r['perp']:5.2f} | {r['gain_l']:5.2f} {r['cos_l']:5.2f} | "
              f"{r['dX_m'] / max(r['req_rms'], 1e-30):9.2f} {r['dX_u'] / max(r['dX_m'], 1e-30):12.2f} | {r['cam_rot']:.3f} "
              f"{r['cam_c']:.2e} {r['cam_f']:.2e}" if r.get("gain") == r.get("gain") else
              f"{r['call']:>4} | {r['loss']:.4f} {r['r_in']:6.2f} {r['r_held']:6.2f} |")
    print(f"-> {a.out}/diag.json")


if __name__ == "__main__":
    main()
