#!/usr/bin/env python3
"""Smoke test of reproj_train: GT-geometry residual sanity, one training rollout (K = kmax) with backward, gradients reach
every trainable group, peak memory, eval rollout.   python reproj_train/smoke.py --K 24"""
import argparse
import glob
import math
import os
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from dvlt_probe import Probe  # noqa: E402
from dvlt.common.rotation import mat_to_quat  # noqa: E402
from reproj_train.model import ResidualLoop, gt_matches, residual_energy  # noqa: E402
from reproj_train.train import load_clip, rollout  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--K", type=int, nargs="*", default=[8, 24])
    ap.add_argument("--u", default="mlp", choices=["mlp", "xattn"])
    a = ap.parse_args()
    P = Probe("nvidia/dvlt", max_frames=None); m = P.m; m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    dev = next(m.parameters()).device
    c = load_clip(sorted(glob.glob("/storage/user/zhtia/reproj_train_cache/train/*.npz"))[0], dev)
    gd, K, c2w = c["gt"]["depth"], c["gt"]["K"], c["gt"]["c2w"]
    S, H, W = gd.shape
    gen = torch.Generator(device=dev).manual_seed(0)
    mt = gt_matches(gd, K, c2w, 3000, gen)
    print(f"clip {c['name']} | matches {len(mt['src'])} | K {K.tolist()}", flush=True)
    # GT geometry in camera-head format (principal point forced to the centre -> small residual expected)
    pose = torch.cat([c2w[:, :3, 3], mat_to_quat(c2w[:, :3, :3]),
                      (2 * torch.atan((H / 2) / K[1, 1])).expand(S, 1), (2 * torch.atan((W / 2) / K[0, 0])).expand(S, 1)], -1)
    E, r, v = residual_energy(gd.clamp_min(1e-3), pose, mt, H, W)
    print(f"GT geometry through the head parameterisation: E {float(E):.3f} | median |r| {float(r[v].norm(dim=-1).median()):.3f} px | "
          f"valid {float(v.float().mean()):.3f} | principal point offset px {float(K[0, 2] - W / 2):.2f}, {float(K[1, 2] - H / 2):.2f}", flush=True)
    loop = ResidualLoop(m, 8, target_rms=0.83, u_type=a.u).to(dev)
    if a.u == "xattn":
        x, rope, (B, S_, H_, W_) = P.init_state(c["image"])
        d0, p0 = loop.decode(x.float(), rope, H_, W_)
        gpi, hci, st = loop.features(d0, p0, mt, H_, W_)
        print(f"v2 inputs at x0: patch |g~| mean {float(gpi.abs().mean()):.3f} max {float(gpi.abs().max()):.2f} nonzero {float((gpi != 0).float().mean()):.3f} | "
              f"camera |h~| mean {float(hci.abs().mean()):.2f} max {float(hci.abs().max()):.2f} | stats {st}", flush=True)
        with torch.no_grad():
            Wo_saved = loop.U.Wo.weight.clone(); torch.nn.init.normal_(loop.U.Wo.weight, std=0.02)
            dz0 = loop.U(x.float(), torch.zeros_like(gpi), torch.zeros_like(hci), loop.pstart)
            dz1 = loop.U(x.float(), gpi, hci, loop.pstart)
            print(f"zero residual -> max |Δz| {float(dz0.abs().max()):.3e} (must be 0) | real residual -> mean |Δz| {float(dz1.abs().mean()):.3e}", flush=True)
            loop.U.Wo.weight.copy_(Wo_saved)
    for Kc in a.K:
        torch.cuda.reset_peak_memory_stats(); loop.zero_grad(set_to_none=True)
        t = time.time()
        loss, parts, stats = rollout(loop, P, c, mt, Kc, True, grad=True)
        loss.backward()
        print(f"K={Kc}: loss {float(loss):.4f} {parts} | E first/last {stats[0]['E']:.2f}/{stats[-1]['E']:.2f} res_med "
              f"{stats[0]['res_med']:.2f}/{stats[-1]['res_med']:.2f} | {time.time() - t:.1f}s | peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB",
              flush=True)
    Ugrads = [("U.p2.weight", loop.U.p2.weight), ("U.c2.weight", loop.U.c2.weight)] if a.u == "mlp" else \
        [("U.Wo", loop.U.Wo.weight), ("U.We", loop.U.We.weight), ("U.Wc", loop.U.Wc.weight), ("U.Wk", loop.U.Wk.weight), ("U.Wq", loop.U.Wq.weight)]
    for n, p in Ugrads + [("lora qkv.B", loop.lora[1]),
                 ("lora proj.B", loop.lora[3]), ("g_global", loop.stat.g_global), ("g_frame", loop.stat.g_frame)]:
        print(f"  grad {n}: {float(p.grad.norm()) if p.grad is not None else 'NONE'}", flush=True)
    with torch.no_grad():
        o = rollout(loop, P, c, mt, 8, True, grad=False, Ks=[1, 4, 8])
    print("eval rollout (untrained):", {k: {kk: round(vv, 4) for kk, vv in v.items()} for k, v in o.items()}, flush=True)


if __name__ == "__main__":
    main()
