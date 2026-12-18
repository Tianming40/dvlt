#!/usr/bin/env python3
"""Test of a train-v7 refiner on s10 (ScanNet++ DSLR, 27 frames), RoMa matches, same split as eval_v5_s10 (unordered frame pairs held
out with p 0.2, seed 0; ≤ --per-pair per directed pair).  K0 = z16 = DVLT@16; one rollout to max(K); metrics with DVLT's official
rays_to_pose (+ camera-head metrics h_*) at --Ks; E_in / E_held with the camera-head cameras (v7's own energy).
python reproj_train/eval_v7_s10.py --ckpt out/reproj_train/v7/snapshots/step006000.pt --out out/reproj_train/eval_v5_s10/v7_step006000"""
import argparse
import json
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from dvlt_probe import Probe  # noqa: E402
from reproj_train.eval_v4_s10 import s10  # noqa: E402
from reproj_train.model_v7 import RefinerV7  # noqa: E402
from reproj_train.train_v7 import rollout  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--Ks", type=int, nargs="*", default=[0, 16, 32, 48, 64, 80, 96, 112, 128])
    ap.add_argument("--per-pair", type=int, default=500)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    P = Probe("nvidia/dvlt", max_frames=None); m = P.m; m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    dev = next(m.parameters()).device
    clip, mt_in, mt_held, _ = s10(dev, a.per_pair)
    S, H, W = clip["gt"]["depth"].shape
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    ar, step = ck["args"], ck["step"]
    ref = RefinerV7(m.recurrent_blocks[0], alpha0=ar["alpha0"], ps=m.patch_start_idx).to(dev)
    with torch.no_grad():
        for p, v in zip([p for g in ref.param_groups(1, 1, 1) for p in g["params"]], ck["params"]):
            p.copy_(v)
    ref.eval()
    print(f"s10: {S} frames | input {len(mt_in['src'])} held {len(mt_held['src'])} | {a.ckpt} (step {step}) c {ar['gscale']:.4g}", flush=True)
    _, _, stats, out = rollout(ref, P, clip, mt_in, mt_held, max(a.Ks), 0, grad=False, c=ar["gscale"], Ks=a.Ks)
    res = {K: dict(out[K], E_held=out["E0"]["E_held"] if K == 0 else stats[K - 1]["E_held"]) for K in a.Ks}
    json.dump(dict(ckpt=a.ckpt, step=step, frames=S, matches="roma", Ks=a.Ks, res=res, calls=stats, n_in=len(mt_in["src"]),
                   n_held=len(mt_held["src"])), open(f"{a.out}/result.json", "w"), indent=1)
    L = [f"s10 ({S} frames), RoMa: input {len(mt_in['src'])}, held-out {len(mt_held['src'])}; v7 {a.ckpt} (step {step}); official rays_to_pose "
         f"(head = camera head); E with camera-head cameras", "",
         f"{'K':>4s} {'AbsRel':>8s} {'ATE':>8s} {'rot°':>7s} {'focal':>7s} | {'h_ATE':>8s} {'h_rot°':>7s} | {'E_held':>8s}"]
    for K in a.Ks:
        r = res[K]
        L.append(f"{K:4d} {r['absrel']:8.4f} {r['ate']:8.4f} {r['rot']:7.3f} {r['focal']:7.3f} | {r['h_ate']:8.4f} {r['h_rot']:7.3f} | {r['E_held']:8.2f}")
    txt = "\n".join(L); print(txt, flush=True)
    open(f"{a.out}/summary.txt", "w", encoding="utf-8").write(txt + "\n")


if __name__ == "__main__":
    main()
