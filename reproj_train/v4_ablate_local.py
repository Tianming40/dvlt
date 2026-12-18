#!/usr/bin/env python3
"""Inference check on a train-v4 checkpoint: full model vs. LOCAL BRANCH OFF (softplus gain forced to 0 -> loc = 0 exactly;
everything else unchanged).  Same clips, same matches / held-out split (seeded) for both settings.
Per call: held-out energy, input energy, |Δz|/|z|, branch sizes; metrics (official rays_to_pose cameras) at the calls in --Ks.
python reproj_train/v4_ablate_local.py [--ckpt out/reproj_train/v4/last.pt] [--K 48]
-> out/reproj_train/v4_ablate_local/{result.json, summary.txt}"""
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
from reproj_train.model import gt_matches  # noqa: E402
from reproj_train.model_v4 import LoopV4  # noqa: E402
from reproj_train.train import CACHE, load_clip  # noqa: E402
from reproj_train.train_v4 import rollout, split_matches  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=f"{ROOT}/out/reproj_train/v4/last.pt")
    ap.add_argument("--K", type=int, default=48)
    ap.add_argument("--Ks", type=int, nargs="*", default=[8, 16, 24, 32, 48])
    ap.add_argument("--n-clips", type=int, default=20)
    ap.add_argument("--target-rms", type=float, default=0.831, help="as printed by the v4 run")
    ap.add_argument("--out", default=f"{ROOT}/out/reproj_train/v4_ablate_local")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    P = Probe("nvidia/dvlt", max_frames=None); m = P.m; m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    dev = next(m.parameters()).device
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    ar = ck["args"]
    loop = LoopV4(m, lora_rank=ar["rank"], target_rms=a.target_rms, r=ar["r"], use_global=not ar["no_global"], dz_clip=ar["dz_clip"],
                  dz_learn=not ar["no_dz_learn"], dz_max=ar["dz_max"], patches_only=not ar["update_special"]).to(dev)
    params = [p for g in loop.param_groups(1e-4, 1e-4, 1e-4) for p in g["params"]]
    with torch.no_grad():
        for p, v in zip(params, ck["params"]):
            p.copy_(v)
    loop.s0 = tuple(ck["s0"]); loop.eval()
    bias0 = loop.U.Wa.bias.detach().clone()
    print(f"{a.ckpt}: step {ck['step']} (raw weights) | s0 {loop.s0}", flush=True)

    sets = {"val": sorted(glob.glob(f"{CACHE}/val/*.npz"))[: a.n_clips], "train": sorted(glob.glob(f"{CACHE}/train/*.npz"))[: a.n_clips]}
    res = {}
    for setting in ("full", "local_off"):
        with torch.no_grad():
            loop.U.Wa.bias.copy_(bias0 if setting == "full" else torch.full_like(bias0, -1e4))
        res[setting] = {}
        for sp, files in sets.items():
            per = []
            for i, f in enumerate(files):
                c = load_clip(f, dev)
                S, H, W = c["gt"]["depth"].shape
                gen = torch.Generator(device=dev).manual_seed(1000 + i)
                mt = gt_matches(c["gt"]["depth"], c["gt"]["K"], c["gt"]["c2w"], 4000, gen)
                mi, mh = split_matches(mt, S, H, W, gen, 0.2)
                out, stats = rollout(loop, P, c, mi, mh, a.K, 0, grad=False, Ks=a.Ks)
                per.append(dict(metrics={str(k): v for k, v in out.items()},
                                calls=[{k: s[k] for k in ("E_in", "E_held", "dz_ratio_med", "dz_patch_max", "dz_loc", "dz_coup", "dz_clipped")} for s in stats]))
                print(f"{setting:9s} {sp:5s} {i + 1:2d}/{len(files)} E_held c8/16/48 "
                      f"{stats[7]['E_held']:.2f}/{stats[15]['E_held']:.2f}/{stats[-1]['E_held']:.2f} | dz last {stats[-1]['dz_ratio_med']:.4f}", flush=True)
            res[setting][sp] = per
    json.dump(dict(ckpt=a.ckpt, step=ck["step"], K=a.K, Ks=a.Ks, res=res), open(f"{a.out}/result.json", "w"))

    L = [f"v4 checkpoint {a.ckpt} (step {ck['step']}, raw weights): full vs local branch off; K = {a.K}; {a.n_clips} clips per set; "
         f"metrics with DVLT's official rays_to_pose cameras; medians over clips for the per-call values", ""]
    calls = [1, 4, 8, 12, 16, 24, 32, 48]
    for sp in sets:
        L.append(f"== {sp}")
        L.append("   held-out energy per call  " + " ".join(f"{c:>7d}" for c in calls))
        for setting in res:
            L.append(f"   {setting:24s} " + " ".join(f"{np.median([p['calls'][c - 1]['E_held'] for p in res[setting][sp]]):7.2f}" for c in calls))
        L.append("   |Δz|/|z| (%) per call     " + " ".join(f"{c:>7d}" for c in calls))
        for setting in res:
            L.append(f"   {setting:24s} " + " ".join(f"{100 * np.median([p['calls'][c - 1]['dz_ratio_med'] for p in res[setting][sp]]):7.2f}" for c in calls))
        L.append("   metrics (mean over clips): K: AbsRel / ATE / rot°")
        for setting in res:
            L.append(f"   {setting:24s} " + " | ".join(
                f"K{k} {np.mean([p['metrics'][str(k)]['absrel'] for p in res[setting][sp]]):.4f}/"
                f"{np.mean([p['metrics'][str(k)]['ate'] for p in res[setting][sp]]):.4f}/"
                f"{np.mean([p['metrics'][str(k)]['rot'] for p in res[setting][sp]]):.2f}" for k in a.Ks))
        L.append("")
    txt = "\n".join(L)
    print(txt, flush=True)
    open(f"{a.out}/summary.txt", "w").write(txt + "\n")


if __name__ == "__main__":
    main()
