#!/usr/bin/env python3
"""Check ray_residual/reproj_error.py on ONE clip.
  (1) GT sanity: GT rays + GT depth -> fitted cameras ≈ GT, e1 ≈ 0, e2 ≈ 0 with noise-free matches (≈ noise with σ = 0.5 px)
  (2) DVLT z16 decode: e1 / e2 magnitudes (px), validity, decomposition π_A(X_B) − p_i = e2 + e1_i, pair_grid consistency, timings
python ray_residual/check_reproj_error.py [--split val --clip 0]"""
import argparse
import glob
import json
import os
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from dvlt.common.rays import compute_world_rays  # noqa: E402
from dvlt_probe import Probe  # noqa: E402
from ray_residual.ray_correction import interp  # noqa: E402
from ray_residual.reproj_error import frame_cameras, pair_grid, project, reproj_errors  # noqa: E402
from reproj_train.model_v5 import decode, dvlt16  # noqa: E402
from reproj_train.model_v10 import dense_gt_matches  # noqa: E402
from reproj_train.train import CACHE, load_clip  # noqa: E402


def q(x):
    x = x.float().flatten()
    if x.numel() == 0:
        return dict(n=0)
    return dict(n=x.numel(), med=float(x.median()), p90=float(x.quantile(0.9) if x.numel() < 2**24 else x[torch.randperm(x.numel(), device=x.device)[:2**24]].quantile(0.9)),
                max=float(x.max()))


def tsync():
    torch.cuda.synchronize()
    return time.time()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--clip", type=int, default=0)
    a = ap.parse_args()
    out_dir = f"{ROOT}/out/ray_residual"
    os.makedirs(out_dir, exist_ok=True)
    P = Probe("nvidia/dvlt", max_frames=None)
    m = P.m; m.eval()
    dev = next(m.parameters()).device
    f = sorted(glob.glob(f"{CACHE}/{a.split}/*.npz"))[a.clip]
    cl = load_clip(f, dev)
    gt = cl["gt"]
    gd, Kg, c2wg = gt["depth"].float(), gt["K"].float(), gt["c2w"].float()
    S, H, W = gd.shape
    gen = torch.Generator(device=dev).manual_seed(0)
    mt0 = dense_gt_matches(gd, Kg, c2wg, gen, 2, 0.0, max_total=6_000_000)
    mt5 = dense_gt_matches(gd, Kg, c2wg, gen, 2, 0.5, max_total=6_000_000)
    rec = dict(clip=cl["name"], S=S, H=H, W=W, n_match=len(mt0["src"]))
    print(f"clip {cl['name']} S {S} {H}x{W} | matches {len(mt0['src'])}")

    # ---------------- (1) GT sanity
    with torch.no_grad():
        grays = compute_world_rays(c2wg[None], Kg[None].expand(1, S, 3, 3), H, W)[0].float()
        cam_g = frame_cameras(grays)
        rec["gt_fit"] = dict(dT=float((cam_g["c2w"][:, :3, 3] - c2wg[:, :3, 3]).norm(dim=-1).max()),
                             dR=float((cam_g["c2w"][:, :3, :3] - c2wg[:, :3, :3]).abs().max()),
                             dK=float((cam_g["K"] - Kg).abs().max()))
        valid = gd > 0
        for nm, mt in (("noise0", mt0), ("noise0.5", mt5)):
            r = reproj_errors(gd, grays, mt, cam_g)
            rec[f"gt_{nm}"] = dict(e1=q(r["e1"][valid & r["v1"]].norm(dim=-1)), e2=q(r["e2"][r["v2"]].norm(dim=-1)),
                                   v2=float(r["v2"].float().mean()))
        print("GT fit:", rec["gt_fit"])
        print("GT e1 / e2 (noise 0):", rec["gt_noise0"])
        print("GT e2 (noise 0.5):", rec["gt_noise0.5"]["e2"])

        # ---------------- (2) DVLT z16
        x, rope, _ = dvlt16(P, cl["image"])
        d, rays = decode(m, x.float(), rope, H, W)
        d, rays = d.float(), rays.float()
        t0 = tsync(); cam = frame_cameras(rays); t1 = tsync()
        r = reproj_errors(d, rays, mt5, cam); t2 = tsync()
        g = pair_grid(r["e2"], r["v2"], mt5, S, H, W); t3 = tsync()
        rec["time_s"] = dict(cameras=t1 - t0, errors=t2 - t1, pair_grid=t3 - t2)
        rec["dvlt_cam_vs_gt"] = dict(f_px=cam["K"][:, 0, 0].tolist(), f_gt=float(Kg[0, 0]))
        rec["dvlt"] = dict(e1=q(r["e1"][r["v1"]].norm(dim=-1)), e1_valid=float(r["v1"].float().mean()),
                           e2=q(r["e2"][r["v2"]].norm(dim=-1)), e2_valid=float(r["v2"].float().mean()))
        # per-frame e1 medians (does frame 0 / far frames differ?)
        rec["dvlt"]["e1_med_per_frame"] = [float(r["e1"][s][r["v1"][s]].norm(dim=-1).median()) for s in range(S)]
        # decomposition:  π_A(X_B) − p_i = e2 + e1_i
        N = H * W
        src, tgt, u = mt5["src"], mt5["tgt"], mt5["u"]
        Xf = (rays[..., 3:] + d[..., None] * rays[..., :3]).reshape(-1, 3)
        uvB, _ = project(interp(Xf, H, W, tgt, u), src // N, cam)
        pix = torch.stack([(src % N % W).float() + 0.5, (src % N // W).float() + 0.5], -1)
        rec["decomp_maxerr_px"] = float((uvB - pix - (r["e2"] + r["e1"].reshape(-1, 2)[src])).abs().max())
        rec["dvlt"]["full_reproj"] = q((uvB - pix)[r["v2"]].norm(dim=-1))
        # pair_grid: coverage per (A,B) and agreement with per-match values (one match per (i,B) expected)
        has = g[..., 2]
        key = ((src // N) * S + tgt) * N + src % N
        rec["pair_grid"] = dict(shape=list(g.shape), mb=g.numel() * 4 / 2**20, n_has=int(has.sum()), n_valid_match=int(r["v2"].sum()),
                                dup_keys=int(r["v2"].sum()) - int(torch.unique(key[r["v2"]]).numel()),
                                diag_has=float(has[torch.arange(S), torch.arange(S)].sum()),
                                frac_has_per_pair_med=float(has.mean((2, 3))[~torch.eye(S, dtype=torch.bool, device=dev)].median()),
                                agree_max=float((g.reshape(-1, 3)[key[r["v2"]], :2] - r["e2"][r["v2"]]).abs().max()))
    print("DVLT cameras f px:", [round(v, 1) for v in rec["dvlt_cam_vs_gt"]["f_px"]], "GT", round(rec["dvlt_cam_vs_gt"]["f_gt"], 1))
    print("DVLT e1:", rec["dvlt"]["e1"], "valid", rec["dvlt"]["e1_valid"])
    print("DVLT e1 median per frame:", [round(v, 2) for v in rec["dvlt"]["e1_med_per_frame"]])
    print("DVLT e2:", rec["dvlt"]["e2"], "valid", rec["dvlt"]["e2_valid"])
    print("DVLT full reproj π_A(X_B) − p_i:", rec["dvlt"]["full_reproj"])
    print("decomposition max err px:", rec["decomp_maxerr_px"])
    print("pair_grid:", rec["pair_grid"])
    print("time s:", rec["time_s"])
    fn = f"{out_dir}/check_reproj_error_{a.split}{a.clip}.json"
    json.dump(rec, open(fn, "w"), indent=1)
    print("saved", fn)


if __name__ == "__main__":
    main()
