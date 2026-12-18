#!/usr/bin/env python3
"""Step-scale check for a trained v8 refiner: multiply the learned update of BOTH half-steps by a factor c at eval time
(camera half: z' = z + c·(cam_half(z) − z); depth half likewise) and evaluate exactly like train_v8 (val clips, GT input matches,
20 % held out).  c = 1 reproduces the training-time eval.
  bigger c worse  -> the direction is the limit (conditioning / representability)
  bigger c better -> training settled on a conservative step
python reproj_train/s_scale_check.py --ckpt out/reproj_train/v8/best.pt -> out/reproj_train/s_scale_check/<name>.json"""
import argparse
import glob
import json
import os
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from dvlt_probe import Probe  # noqa: E402
from reproj_train.model_v8 import RefinerV8  # noqa: E402
from reproj_train.train import CACHE, load_clip  # noqa: E402
from reproj_train.train_v8 import evaluate  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=f"{ROOT}/out/reproj_train/v8/best.pt")
    ap.add_argument("--scales", type=float, nargs="+", default=[1, 2, 5, 10])
    ap.add_argument("--eval-K", type=int, nargs="+", default=[0, 8, 16, 32])
    ap.add_argument("--split", default="val")
    ap.add_argument("--max-eval", type=int, default=None)
    ap.add_argument("--out", default=f"{ROOT}/out/reproj_train/s_scale_check")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    P = Probe("nvidia/dvlt", max_frames=None)
    m = P.m; m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    dev = next(m.parameters()).device
    ref = RefinerV8(m.recurrent_blocks[0], ps=m.patch_start_idx).to(dev)
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    params = [p for g in ref.param_groups(1, 1, 1, 0) for p in g["params"]]
    assert len(params) == len(ck["params"])
    with torch.no_grad():
        for p, v in zip(params, ck["params"]):
            p.copy_(v)
    clips = [load_clip(f, dev) for f in sorted(glob.glob(f"{CACHE}/{a.split}/*.npz"))[: a.max_eval]]
    name = f"{os.path.basename(os.path.dirname(a.ckpt))}_step{ck['step']}_{a.split}"
    print(f"{a.ckpt} (step {ck['step']}) | {len(clips)} {a.split} clips | scales {a.scales} | K {a.eval_K}", flush=True)

    cam0, dep0 = ref.cam_half, ref.depth_half
    res = {}
    for c in a.scales:
        ref.cam_half = lambda z, *r, c=c: z + c * (cam0(z, *r) - z)
        ref.depth_half = lambda z, *r, c=c: z + c * (dep0(z, *r) - z)
        t0 = time.time()
        ev = evaluate(ref, P, clips, a.eval_K)
        res[str(c)] = ev
        print(f"== c {c:g} ({time.time() - t0:.0f}s) " + " | ".join(
            f"K{k}: absrel {v['absrel']:.4f} ate {v['ate']:.4f} rot {v['rot']:.2f} (head ate {v['h_ate']:.4f} rot {v['h_rot']:.2f}) "
            f"Eh {v['E_held']:.2f}" for k, v in ev.items()), flush=True)
        json.dump(dict(ckpt=a.ckpt, step=ck["step"], split=a.split, Ks=a.eval_K, res=res), open(f"{a.out}/{name}.json", "w"))


if __name__ == "__main__":
    main()
