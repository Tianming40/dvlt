#!/usr/bin/env python3
"""Test of a train-v5 refiner on s10 (ScanNet++ DSLR, 27 frames) with REAL RoMa matches, same split as eval_v4_s10 (unordered frame
pairs held out with p 0.2, seed 0; ≤ --per-pair matches per directed pair).  K0 = z16 = DVLT@16; one refiner rollout to max(K);
per call E_in / E_held / |αm|/|z|; metrics with DVLT's official rays_to_pose at the calls in --Ks.  References printed next to it:
v4 (out/reproj_train/eval_v4_s10/result.json) and explicit BA from z16 (README "Explicit BA from bad starts": ATE .0025, rot .065°,
AbsRel .0256 — its own metric conventions).
Control variants (to separate the causes of the s10 failure): --frames N keeps only the first N frames (RoMa matches restricted to
those frames); --matches gt replaces RoMa by clean GT matches (reproj_train.model.gt_matches, ≤ --per-pair per directed pair, as in
training), unordered pairs held out with p 0.2 (split_matches, seed 0).
python reproj_train/eval_v5_s10.py [--ckpt out/reproj_train/v5/best.pt] -> out/reproj_train/eval_v5_s10/{summary.txt, result.json}"""
import argparse
import json
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from dvlt_probe import Probe  # noqa: E402
from reproj_train.eval_v4_s10 import s10  # noqa: E402
from reproj_train.model import gt_matches  # noqa: E402
from reproj_train.model_v5 import Refiner  # noqa: E402
from reproj_train.train_v4 import split_matches  # noqa: E402
from reproj_train.train_v5 import rollout  # noqa: E402

BA = dict(absrel=0.0256, ate=0.0025, rot=0.065)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=f"{ROOT}/out/reproj_train/v5/best.pt", help="'none' = untrained refiner")
    ap.add_argument("--Ks", type=int, nargs="*", default=[0, 4, 8, 16, 32, 64])
    ap.add_argument("--per-pair", type=int, default=500)
    ap.add_argument("--out", default=f"{ROOT}/out/reproj_train/eval_v5_s10")
    ap.add_argument("--frames", type=int, default=27, help="keep only the first N frames of s10")
    ap.add_argument("--matches", choices=["roma", "gt"], default="roma")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    P = Probe("nvidia/dvlt", max_frames=None); m = P.m; m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    dev = next(m.parameters()).device
    clip, mt_in, mt_held, npair = s10(dev, a.per_pair)
    S, H, W = clip["gt"]["depth"].shape
    if a.frames < S:
        N = a.frames
        im = clip["image"]
        clip["image"] = im[:, :N] if im.dim() == 5 else im[:N]
        clip["gt"] = dict(clip["gt"], depth=clip["gt"]["depth"][:N], c2w=clip["gt"]["c2w"][:N])
        keep = lambda mt: (lambda k: {q: v[k] for q, v in mt.items()})((mt["src"] // (H * W) < N) & (mt["tgt"] < N))
        mt_in, mt_held = keep(mt_in), keep(mt_held)
        S = N
    if a.matches == "gt":
        g0 = torch.Generator(device=dev).manual_seed(0)
        mt = gt_matches(clip["gt"]["depth"], clip["gt"]["K"], clip["gt"]["c2w"], a.per_pair, g0)
        mt_in, mt_held = split_matches(mt, S, H, W, g0, 0.2)
    if a.ckpt == "none":
        ref, ar, step = Refiner(m.recurrent_blocks[0]).to(dev), {}, 0
    else:
        ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
        ar, step = ck["args"], ck["step"]
        ref = Refiner(m.recurrent_blocks[0], r=ar["r"], alpha0=ar["alpha0"], open_cam=ar.get("open_cam", False), use_loc=not ar.get("no_loc", False)).to(dev)
        params = [p for g in ref.param_groups(1, 1, 1, 1) for p in g["params"]]
        with torch.no_grad():
            for p, v in zip(params, ck["params"]):
                p.copy_(v)
    ref.eval()
    gen = torch.Generator(device=dev).manual_seed(0)
    print(f"s10: {S} frames {H}x{W} | matches {a.matches} | input {len(mt_in['src'])} held-out {len(mt_held['src'])} | refiner {a.ckpt} (step {step})", flush=True)
    _, _, stats, out = rollout(ref, P, clip, mt_in, mt_held, max(a.Ks), 0, grad=False, gen=gen, Ks=a.Ks, fd_rel=ar.get("fd_rel", 1e-3))
    res = {K: dict(out[K], E_held=out["E0"]["E_held"] if K == 0 else stats[K - 1]["E_held"]) for K in a.Ks}
    v4 = None
    if S == 27 and a.matches == "roma" and os.path.exists(f"{ROOT}/out/reproj_train/eval_v4_s10/result.json"):
        v4 = json.load(open(f"{ROOT}/out/reproj_train/eval_v4_s10/result.json"))["res"]["v4"]
    json.dump(dict(ckpt=a.ckpt, step=step, frames=S, matches=a.matches, Ks=a.Ks, res=res, calls=stats, n_in=len(mt_in["src"]), n_held=len(mt_held["src"])),
              open(f"{a.out}/result.json", "w"), indent=1)
    L = [f"s10 ({S} frames {H}x{W}), matches {a.matches}: input {len(mt_in['src'])}, held-out {len(mt_held['src'])}; official rays_to_pose; "
         f"v5 refiner {a.ckpt} (step {step}); K = refinement calls after DVLT@16 (K0 = DVLT@16)", "",
         f"{'K':>4s} {'AbsRel':>8s} {'ATE':>8s} {'rot°':>7s} {'focal':>7s} {'E_held':>8s}   v4 at the same total steps (16+K): AbsRel / ATE / rot"]
    for K in a.Ks:
        r = res[K]
        ref4 = v4.get(str(16 + K)) if v4 else None
        L.append(f"{K:4d} {r['absrel']:8.4f} {r['ate']:8.4f} {r['rot']:7.3f} {r['focal']:7.3f} {r['E_held']:8.2f}   " +
                 (f"{ref4['absrel']:.4f} / {ref4['ate']:.4f} / {ref4['rot']:.3f}" if ref4 else "-"))
    L.append(f"explicit BA from z16 (own conventions): AbsRel {BA['absrel']} ATE {BA['ate']} rot {BA['rot']}°")
    L.append("per call: E_in / E_held / |αm|/|z| : " + " ".join(f"{i + 1}:{s['E_in']:.2f}/{s.get('E_held', float('nan')):.2f}/"
                                                       f"{s['ref_alpha'] * s['ref_m']:.1e}" for i, s in enumerate(stats) if i + 1 in a.Ks))
    txt = "\n".join(L); print(txt, flush=True)
    open(f"{a.out}/summary.txt", "w", encoding="utf-8").write(txt + "\n")


if __name__ == "__main__":
    main()
