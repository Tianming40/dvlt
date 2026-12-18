#!/usr/bin/env python3
"""v3 (v3_res) held-out evaluation, post hoc: the run stopped at step ~1210 before its first in-training eval (eval_every 2000).
Rebuilds the loop exactly as train.py main() from the checkpoint args, loads the EMA weights of last.pt (step 1000) and the stored
input scales, then runs train.evaluate() on val / ood_bf (same protocol as the v2 log.json evals: 4000 GT matches per pair, seed i,
camera HEAD + depth metrics, K ∈ eval_K) plus the DVLT K16 baseline.
python reproj_train/eval_v3.py   -> out/reproj_train/v3_res/eval_step001000.json"""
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
from reproj_train.model import ResidualLoop, gt_matches  # noqa: E402
from reproj_train.train import CACHE, dvlt_schedule, evaluate, fmt, load_clip  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=f"{ROOT}/out/reproj_train/v3_res/last.pt")
    ap.add_argument("--max-eval", type=int, default=None)
    a = ap.parse_args()
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    t = ck["args"]
    torch.manual_seed(t["seed"]); np.random.seed(t["seed"])
    torch.backends.cuda.matmul.allow_tf32 = True                                   # as train.py

    P = Probe("nvidia/dvlt", max_frames=None)
    m = P.m; m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    dev = next(m.parameters()).device
    tr_files = sorted(glob.glob(f"{CACHE}/train/*.npz"))
    evs = {sp: [load_clip(f, dev) for f in sorted(glob.glob(f"{CACHE}/{sp}/*.npz"))[: a.max_eval]] for sp in ("val", "ood_bf")}
    rs = []                                                                        # target RMS exactly as train.py main()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for f in tr_files[:8]:
            c = load_clip(f, dev)
            x, rope, (B, S, H, W) = P.init_state(c["image"])
            x = x.float(); ts = torch.linspace(0, 1, 16).tolist()
            for i in range(16):
                x = m._interval_step(x, ts[i], ts[i + 1] if i + 1 < 16 else 1.0, rope, B, S).float()
            rs.append(float(x.pow(2).mean().sqrt()))
    loop = ResidualLoop(m, lora_rank=t["rank"], target_rms=float(np.mean(rs)), u_type=t["u"], residual=t["residual"],
                        dz_clip=t["dz_clip"], dz_mode=t["dz_mode"], dz_learn=t["dz_learn"], dz_max=t["dz_max"],
                        feat_cfg=dict(strides=tuple(t["feat_strides"]), sigma_f=t["feat_sigma"], w_feat=t["feat_weight"])).to(dev)
    loop.in_scale.copy_(ck["in_scale"].to(dev))
    params = [p for g in loop.param_groups(t["lr"], t["lr_gates"], t["lr_u"]) for p in g["params"]]
    w = ck["ema"] if ck.get("ema") is not None else ck["params"]
    assert len(params) == len(w), (len(params), len(w))
    with torch.no_grad():
        for p, v in zip(params, w):
            p.copy_(v.to(p.device))
    bad = [i for i, v in enumerate(w) if not torch.isfinite(v).all()]
    print(f"v3: {a.ckpt} step {ck['step']} ({'EMA' if ck.get('ema') is not None else 'raw'}) | target RMS {np.mean(rs):.3f} | "
          f"in_scale {loop.in_scale.tolist()} | non-finite param tensors {bad}", flush=True)

    out = dict(ckpt=a.ckpt, step=ck["step"], weights="ema" if ck.get("ema") is not None else "raw", eval_K=t["eval_K"], baseline={}, eval={})
    for sp, cl in evs.items():
        g0 = lambda i: torch.Generator(device=dev).manual_seed(i)
        dv = [dvlt_schedule(P, loop, c, gt_matches(c["gt"]["depth"], c["gt"]["K"], c["gt"]["c2w"], 4000, g0(i))) for i, c in enumerate(cl)]
        out["baseline"][sp] = {k: float(np.mean([v[k] for v in dv])) for k in dv[0]}
        out["eval"][sp] = evaluate(loop, P, cl, t["eval_K"], not t["no_residual"])
        b = out["baseline"][sp]
        print(f"[{sp}] DVLT K16 (head+depth): absrel {b['absrel']:.4f} ate {b['ate']:.4f} rot {b['rot']:.2f} res {b['res_med']:.2f}\n"
              f"[{sp}] v3 step {ck['step']}: " + fmt(out["eval"][sp]), flush=True)
        json.dump(out, open(f"{os.path.dirname(a.ckpt)}/eval_step{ck['step']:06d}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
