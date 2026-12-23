#!/usr/bin/env python3
"""Evaluate an opt_train snapshot (EMA weights) on the cached val clips: DVLT@16 -> up to --steps propagator steps, exactly as in
training (decode_full bf16 -> ray_residual.correction_step (frame0, focal, self_w) -> pixel_correction -> propagator bf16).
Metrics at the --report steps (same as reproj_train/eval_v11.py: eval_v10.decoded_metrics, fp32 decode): official AbsRel / ATE / rot /
focal (rays_to_pose), AbsRel covered / uncovered, DLT ATE / rot, held-out reprojection median; plus the training loss (DVLT
MultiTaskLoss with camera head) and the residual signal (median ray gap, median |δd/d|) entering each step.
Same clips / matches (gt_match_sets, seed 0) as the earlier evaluations.  Read-only on the training run (does not touch it).
python opt_train/eval.py --run prop_v1 --snap step004000   -> out/opt_train/prop_v1_eval/val_step004000.json"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from dvlt_probe import Probe  # noqa: E402
from opt_train.loss import decode_full, dvlt_loss, gt_batch, make_loss  # noqa: E402
from opt_train.propagator import CorrectionPropagator  # noqa: E402
from opt_train.propagator_reproj import ReprojPropagator  # noqa: E402
from ray_residual.ray_correction import correction_step, pixel_correction  # noqa: E402
from ray_residual.reproj_error import frame_cameras, pair_grid, reproj_errors  # noqa: E402
from reproj_train.eval_v10 import decoded_metrics, fmt_row, gt_match_sets  # noqa: E402
from reproj_train.model_v5 import decode, dvlt16  # noqa: E402
from reproj_train.model_v10 import explicit  # noqa: E402
from reproj_train.train import CACHE, load_clip  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="prop_v1")
    ap.add_argument("--snap", required=True, help="snapshot name, e.g. step004000")
    ap.add_argument("--split", default="val")
    ap.add_argument("--steps", type=int, default=128)
    ap.add_argument("--report", type=int, nargs="*", default=[1, 2, 4, 8, 12, 16, 20, 24, 32, 48, 64, 96, 128])
    ap.add_argument("--max-clips", type=int, default=20)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--noise", type=float, default=0.5)
    ap.add_argument("--max-matches", type=int, default=6_000_000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    a.report = sorted(set(q for q in a.report if q <= a.steps))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    out = f"{ROOT}/out/opt_train/{a.run}_eval"
    os.makedirs(out, exist_ok=True)

    P = Probe("nvidia/dvlt", max_frames=None)
    m = P.m; m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    dev = next(m.parameters()).device
    ck = torch.load(f"{ROOT}/out/opt_train/{a.run}/snapshots/{a.snap}.pt", map_location="cpu", weights_only=False)
    tr = ck["args"]
    residual = tr.get("residual", "corr")
    if residual == "reproj":
        net = ReprojPropagator(patch_start=m.patch_start_idx, clip=tr.get("e_clip", 16.0), scale=tr.get("e_scale", 2.0)).to(dev).eval()
    else:
        net = CorrectionPropagator(patch_start=m.patch_start_idx, incr=tr.get("incr", False)).to(dev).eval()
    net.load_state_dict(ck["state"])
    self_w = tr.get("self_w", 0.5)
    LOSS = make_loss().to(dev)
    print(f"{a.run}/{a.snap} (train step {ck['step']}, EMA weights) | self_w {self_w} | {a.split}, up to {a.steps} steps, "
          f"report {a.report}", flush=True)

    files = sorted(glob.glob(f"{CACHE}/{a.split}/*.npz"))[: a.max_clips]
    res = dict(run=a.run, snap=a.snap, train_step=ck["step"], args=vars(a), clips={})
    path = f"{out}/{a.split}_{a.snap}.json"
    for i, f in enumerate(files):
        t0 = time.time()
        cl = load_clip(f, dev)
        gt = cl["gt"]
        S, H, W = gt["depth"].shape
        mt, mh = gt_match_sets(cl, a, i)
        batch = gt_batch(gt, cl["image"])
        with torch.no_grad():
            x, rope, _ = dvlt16(P, cl["image"])
            x = x.float()
            cov0 = explicit(m, x, rope, H, W, mt, 1, bf16=False)["cov"]
            tau0 = 0.01 * float(decode(m, x, rope, H, W)[0].median())

            def evaluate(z):
                o = decoded_metrics(m, z, rope, H, W, gt, cov0, mh, tau0)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    d_, r_, pe_ = decode_full(m, z, rope, H, W)
                o["loss"] = float(dvlt_loss(LOSS, d_, r_, pe_, batch)[0])
                return o

            r = dict(S=S, n_match=len(mt["src"]), dvlt16=evaluate(x), steps=[])
            z = x.clone()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                d, rays, _ = decode_full(m, z, rope, H, W)
            for k in range(1, a.steps + 1):
                if residual == "reproj":                                  # gap_in = median |e2| (px), e1_in = median |e1| (px)
                    cam = frame_cameras(rays.float())
                    rr = reproj_errors(d.float(), rays.float(), mt, cam)
                    grid = pair_grid(rr["e2"], rr["v2"], mt, S, H, W)
                    sig = dict(gap_in=float(rr["e2"][rr["v2"]].norm(dim=-1).median()), e1_in=float(rr["e1"][rr["v1"]].norm(dim=-1).median()))
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        z_new, pinfo = net(z, rr["e1"], rr["v1"], grid)
                    del grid
                else:
                    _, _, info = correction_step(d.float(), rays.float(), mt, self_w, gauge="frame0")
                    hm = info["has_match"]
                    sig = dict(gap_in=info["gap_deg_med"], dd_in=float((info["d_d"][hm] / d.float()[hm]).abs().median()) if hm.any() else 0.0,
                               diverged=info["diverged"])
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        z_new, pinfo = net(z, pixel_correction(info))
                z_new = z_new.float()
                dz = float((z_new - z).norm() / z.norm())
                z = z_new
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    d, rays, _ = decode_full(m, z, rope, H, W)
                if k in a.report:
                    dec = evaluate(z)
                    r["steps"].append(dict(k=k, dz=dz, finite=all(np.isfinite(v) for v in dec.values()), dec=dec, **sig))
        torch.cuda.empty_cache()
        res["clips"][cl["name"]] = r
        print(f"[{i + 1}/{len(files)}] {cl['name']} S {S} ({time.time() - t0:.0f}s)\n" + fmt_row("DVLT@16", r["dvlt16"])
              + f" loss {r['dvlt16']['loss']:.4f}\n" + "\n".join(fmt_row(f"k{t['k']}", t["dec"]) + f" loss {t['dec']['loss']:.4f} "
                                                                f"gap_in {t['gap_in']:.3f} dz {t['dz']:.1e}" for t in r["steps"]), flush=True)
        json.dump(res, open(path, "w"))
    names = list(res["clips"])
    keys = list(res["clips"][names[0]]["dvlt16"])
    res["median_ratio"] = []
    for j, k in enumerate(a.report):
        row = dict(k=k)
        for q in keys:
            rr = np.array([res["clips"][n]["steps"][j]["dec"][q] / res["clips"][n]["dvlt16"][q] for n in names])
            row[q] = float(np.nanmedian(rr)); row[q + "_nbetter"] = int((rr < 1).sum())
        row["gap_in"] = float(np.median([res["clips"][n]["steps"][j]["gap_in"] / res["clips"][n]["steps"][0]["gap_in"] for n in names]))
        if "e1_in" in res["clips"][names[0]]["steps"][0]:
            row["e1_in"] = float(np.median([res["clips"][n]["steps"][j]["e1_in"] / res["clips"][n]["steps"][0]["e1_in"] for n in names]))
        res["median_ratio"].append(row)
    json.dump(res, open(path, "w"))
    print(f"\n=== {a.split} {a.run}/{a.snap}: median over {len(names)} clips of ratio to DVLT@16 [#clips better] ===")
    for row in res["median_ratio"]:
        print(f"k {row['k']:>3} | " + " | ".join(f"{q} {row[q]:.3f} [{row[q + '_nbetter']:2d}]" for q in
                                               ["loss", "absrel", "ate", "rot", "focal", "held"]) + f" | gap_in/gap_in(k1) {row['gap_in']:.3f}")
    print("saved", path)


if __name__ == "__main__":
    main()
