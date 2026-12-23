#!/usr/bin/env python3
"""Counterfactual dependence test of an opt_train snapshot: does the propagator use the CONTENT of the residual signal?
Zeroing the signal is uninformative by construction (signal = 0 => z' = z exactly), so the signal is replaced by one with the right
statistics but wrong content.  For each val clip, trajectories from DVLT@16 of up to --steps propagator steps under:
  own    : the signal computed from the clip's own current state (as in training)
  perm   : the same signal, frames cyclically shifted (frame f receives frame f+1's signal; reproj: e1 and e2-grid both axes)
  donor  : the signal of ANOTHER val clip (next one, first S frames) computed once at ITS DVLT@16 state, reused at every step
Metrics as opt_train/eval.py (decoded_metrics + training loss) at the --report steps; ratios to DVLT@16.
If perm / donor improve as much as own, the network uses the signal as a trigger, not as information.
python opt_train/eval_cf.py --run prop_v5 --snap step006000   -> out/opt_train/prop_v5_eval/cf_val_step006000.json"""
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
from reproj_train.eval_v10 import decoded_metrics, gt_match_sets  # noqa: E402
from reproj_train.model_v5 import decode, dvlt16  # noqa: E402
from reproj_train.model_v10 import explicit  # noqa: E402
from reproj_train.train import CACHE, load_clip  # noqa: E402

CONDS = ["own", "perm", "donor"]
KEYS = ["loss", "absrel", "ate", "rot", "focal", "held"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--snap", required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--steps", type=int, default=16)
    ap.add_argument("--report", type=int, nargs="*", default=[1, 2, 4, 8, 16])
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
    print(f"{a.run}/{a.snap} (train step {ck['step']}, EMA) residual {residual} | conditions {CONDS} | {a.steps} steps", flush=True)

    def signal(d, rays, mt, S, H, W):
        """residual signal of a state: corr -> (S,H,W,8); reproj -> (e1, v1, grid)"""
        if residual == "reproj":
            cam = frame_cameras(rays.float())
            rr = reproj_errors(d.float(), rays.float(), mt, cam)
            return (rr["e1"], rr["v1"], pair_grid(rr["e2"], rr["v2"], mt, S, H, W)), float(rr["e2"][rr["v2"]].norm(dim=-1).median())
        _, _, info = correction_step(d.float(), rays.float(), mt, self_w, gauge="frame0")
        return pixel_correction(info), info["gap_deg_med"]

    def permute(sig):
        if residual == "reproj":
            e1, v1, g = sig
            return e1.roll(-1, 0), v1.roll(-1, 0), g.roll(-1, 0).roll(-1, 1)
        return sig.roll(-1, 0)

    def apply(z, sig):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return (net(z, *sig) if residual == "reproj" else net(z, sig))[0].float()

    files = sorted(glob.glob(f"{CACHE}/{a.split}/*.npz"))[: a.max_clips]
    res = dict(run=a.run, snap=a.snap, train_step=ck["step"], residual=residual, args=vars(a), clips={})
    path = f"{out}/cf_{a.split}_{a.snap}.json"
    for i, f in enumerate(files):
        t0 = time.time()
        cl = load_clip(f, dev)
        gt = cl["gt"]
        S, H, W = gt["depth"].shape
        mt, mh = gt_match_sets(cl, a, i)
        batch = gt_batch(gt, cl["image"])
        with torch.no_grad():
            # donor signal: next val clip at its DVLT@16 state, first S frames
            j = (i + 1) % len(files)
            cd = load_clip(files[j], dev)
            Sd = cd["gt"]["depth"].shape[0]
            assert Sd >= S, (Sd, S)
            md, _ = gt_match_sets(cd, a, j)
            xd, roped, _ = dvlt16(P, cd["image"])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                dd, rd, _ = decode_full(m, xd.float(), roped, H, W)
            sd, _ = signal(dd, rd, md, Sd, H, W)
            sd = (sd[0][:S], sd[1][:S], sd[2][:S, :S]) if residual == "reproj" else sd[:S]
            del xd, dd, rd, cd, md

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

            r = dict(S=S, donor=os.path.basename(files[j])[:-4], dvlt16=evaluate(x))
            for cond in CONDS:
                z = x.clone()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    d, rays, _ = decode_full(m, z, rope, H, W)
                rows = []
                for k in range(1, a.steps + 1):
                    sig, gap = signal(d, rays, mt, S, H, W)                 # own-state residual magnitude (diagnostic)
                    if cond == "perm":
                        sig = permute(sig)
                    elif cond == "donor":
                        sig = sd
                    z = apply(z, sig)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        d, rays, _ = decode_full(m, z, rope, H, W)
                    if k in a.report:
                        rows.append(dict(k=k, gap_in=gap, dec=evaluate(z)))
                    del sig
                r[cond] = rows
        torch.cuda.empty_cache()
        res["clips"][cl["name"]] = r
        print(f"[{i + 1}/{len(files)}] {cl['name']} donor {r['donor']} ({time.time() - t0:.0f}s) | " +
              " | ".join(f"{c}: loss k{r[c][-1]['k']} {r[c][-1]['dec']['loss'] / r['dvlt16']['loss']:.3f}" for c in CONDS), flush=True)
        json.dump(res, open(path, "w"))

    names = list(res["clips"])
    res["median_ratio"] = {}
    print(f"\n=== {a.split} {a.run}/{a.snap}: median over {len(names)} clips of ratio to DVLT@16 [#better] ===")
    for cond in CONDS:
        rows = []
        for jj, k in enumerate(a.report):
            row = dict(k=k)
            for q in KEYS:
                rr = np.array([res["clips"][n][cond][jj]["dec"][q] / res["clips"][n]["dvlt16"][q] for n in names])
                row[q] = float(np.nanmedian(rr)); row[q + "_nbetter"] = int((rr < 1).sum())
            row["gap_in"] = float(np.median([res["clips"][n][cond][jj]["gap_in"] / res["clips"][n]["own"][0]["gap_in"] for n in names]))
            rows.append(row)
            print(f"{cond:>5} k {k:>2} | " + " | ".join(f"{q} {row[q]:.3f} [{row[q + '_nbetter']:2d}]" for q in KEYS)
                  + f" | own-residual {row['gap_in']:.3f}")
        res["median_ratio"][cond] = rows
    json.dump(res, open(path, "w"))
    print("saved", path)


if __name__ == "__main__":
    main()
