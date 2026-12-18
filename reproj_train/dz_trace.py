#!/usr/bin/env python3
"""Per-call trace of the update size of a trained v2 loop: |Δz| / |z| per token (camera / registers / patches), the residual energy
and the geometry, over K calls on the val clips.  Used to choose the clamp β of Δz (train v2 diverged at step ~1150; the step-1000
checkpoint is the last healthy one).
python reproj_train/dz_trace.py --ckpt out/reproj_train/v2_res/step1000_before_divergence.pt [--ema]
-> out/reproj_train/dz_trace/<name>.{txt,json,png}
"""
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
from reproj_train.model import ResidualLoop, gt_matches, metrics  # noqa: E402
from reproj_train.train import load_clip  # noqa: E402

CACHE = "/storage/user/zhtia/reproj_train_cache"


def rms(t):
    return t.float().pow(2).mean(-1).sqrt()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=f"{ROOT}/out/reproj_train/v2_res/step1000_before_divergence.pt")
    ap.add_argument("--ema", action="store_true", help="use the EMA weights stored in the checkpoint instead of the raw ones")
    ap.add_argument("--K", type=int, default=64)
    ap.add_argument("--split", default="val")
    ap.add_argument("--max-clips", type=int, default=None)
    ap.add_argument("--out", default=f"{ROOT}/out/reproj_train/dz_trace")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    name = os.path.basename(a.ckpt)[:-3] + ("_ema" if a.ema else "")

    P = Probe("nvidia/dvlt", max_frames=None); m = P.m; m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    dev = next(m.parameters()).device
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    ar = ck["args"]
    loop = ResidualLoop(m, lora_rank=ar["rank"], target_rms=None, u_type=ar["u"], dz_clip=0.0).to(dev)   # trace the UNclamped Δz
    if "in_scale" in ck:
        loop.in_scale.copy_(ck["in_scale"])
    params = [p for g in loop.param_groups(1e-4, 1e-4, ar.get("lr_u")) for p in g["params"]]
    src = ck["ema"] if a.ema else ck["params"]
    assert len(src) == len(params)
    with torch.no_grad():
        for p, v in zip(params, src):
            p.copy_(v)
    # target RMS is not in last.pt -> same value as the run (printed in its log); fall back to 0.831
    loop.stat.target_rms = float(ck.get("target_rms", 0.831))
    loop.eval()
    print(f"{a.ckpt} step {ck['step']} | {'EMA' if a.ema else 'raw'} weights | target RMS {loop.stat.target_rms}", flush=True)

    Ks = [k for k in (1, 2, 4, 8, 16, 24, 32, 48, 64) if k <= a.K]
    files = sorted(glob.glob(f"{CACHE}/{a.split}/*.npz"))[: a.max_clips]
    keys = ["cam", "reg", "patch", "all"]
    tr = {k: {q: [] for q in ("med", "p90", "p99", "max")} for k in keys}   # [clip][call]
    E, gin, met = [], [], {k: [] for k in Ks}
    for ci, f in enumerate(files):
        c = load_clip(f, dev)
        mt = gt_matches(c["gt"]["depth"], c["gt"]["K"], c["gt"]["c2w"], 4000, torch.Generator(device=dev).manual_seed(ci))
        x, rope, (B, S, H, W) = P.init_state(c["image"])
        ps = loop.pstart
        cur = {k: {q: [] for q in tr[k]} for k in keys}
        e_c, g_c = [], []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            x = x.float()
            d, pose = loop.decode(x, rope, H, W)
            for k in range(1, a.K + 1):
                fp, fc, st = loop.features(d, pose, mt, H, W, use=True)
                dz = loop.U(x, fp, fc, ps).float()
                r = rms(dz) / rms(x).clamp_min(1e-8)                      # (S, T) per token
                parts = dict(cam=r[:, :1], reg=r[:, 1:ps], patch=r[:, ps:], all=None)
                parts["all"] = (dz.pow(2).mean().sqrt() / x.pow(2).mean().sqrt()).reshape(1)
                for kk, v in parts.items():
                    v = v.reshape(-1).float()
                    cur[kk]["med"].append(float(v.median())); cur[kk]["p90"].append(float(v.quantile(0.9)))
                    cur[kk]["p99"].append(float(v.quantile(0.99))); cur[kk]["max"].append(float(v.max()))
                e_c.append(st.get("E", float("nan")))
                g_c.append((float(fp.abs().mean()), float(fc.abs().mean())))
                x = loop.stat.call(x + dz, x + dz, rope, 1, S).float()     # = loop.step
                d, pose = loop.decode(x, rope, H, W)
                if k in Ks:
                    met[k].append(metrics(d.float(), pose.float(), c["gt"], H, W))
        for kk in keys:
            for q in cur[kk]:
                tr[kk][q].append(cur[kk][q])
        E.append(e_c); gin.append(g_c)
        print(f"{ci + 1}/{len(files)} {c['name']} S={S} | patch |Δz|/|z| median call1/16/64 "
              f"{cur['patch']['med'][0]:.4f}/{cur['patch']['med'][min(15, a.K - 1)]:.4f}/{cur['patch']['med'][-1]:.4f} | "
              f"E call1/64 {e_c[0]:.2f}/{e_c[-1]:.2f}", flush=True)

    mean = lambda L: np.nanmean(np.array(L), 0)
    res = dict(ckpt=a.ckpt, step=ck["step"], ema=a.ema,
               ratio={kk: {q: mean(tr[kk][q]).tolist() for q in tr[kk]} for kk in keys},
               E=mean(E).tolist(), in_patch=mean([[g[0] for g in c] for c in gin]).tolist(),
               in_cam=mean([[g[1] for g in c] for c in gin]).tolist(),
               metrics={k: {q: float(np.mean([v[q] for v in met[k]])) for q in met[k][0]} for k in Ks})
    json.dump(res, open(f"{a.out}/{name}.json", "w"), indent=1)
    L = [f"|Δz|/|z| per token, mean over {len(files)} {a.split} clips — {a.ckpt} (step {ck['step']}, {'EMA' if a.ema else 'raw'})",
         "call | cam med  p90 | reg med  p90 | patch med  p90  p99  max | whole state | E (per match) | |in| patch, cam | absrel ate rot"]
    R = res["ratio"]
    for k in Ks:
        i = k - 1
        mm = res["metrics"][k]
        L.append(f"{k:4d} | {R['cam']['med'][i]:.4f} {R['cam']['p90'][i]:.4f} | {R['reg']['med'][i]:.4f} {R['reg']['p90'][i]:.4f} | "
                 f"{R['patch']['med'][i]:.4f} {R['patch']['p90'][i]:.4f} {R['patch']['p99'][i]:.4f} {R['patch']['max'][i]:.4f} | "
                 f"{R['all']['med'][i]:.4f} | {res['E'][i]:.2f} | {res['in_patch'][i]:.4f} {res['in_cam'][i]:.2f} | "
                 f"{mm['absrel']:.4f} {mm['ate']:.4f} {mm['rot']:.2f}")
    txt = "\n".join(L)
    print(txt, flush=True)
    open(f"{a.out}/{name}.txt", "w").write(txt + "\n")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ks = np.arange(1, a.K + 1)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for kk, col in (("cam", "#d62728"), ("reg", "#9467bd"), ("patch", "#1f77b4")):
        ax[0].plot(ks, R[kk]["med"], "-", color=col, label=f"{kk} median")
        ax[0].plot(ks, R[kk]["p90"], "--", color=col, label=f"{kk} p90")
    ax[0].plot(ks, R["all"]["med"], "k-", lw=2, label="whole state")
    ax[0].set(xlabel="call k", ylabel="|Δz| / |z| (per token RMS)", title="update size per call", yscale="log")
    ax[1].plot(ks, res["E"], "k-"); ax[1].set(xlabel="call k", ylabel="residual energy per match (input of the call)",
                                              title="residual energy", yscale="log")
    ax[2].plot(ks, res["in_patch"], label="patch input |g~| mean"); ax[2].plot(ks, res["in_cam"], label="camera input |h~| mean")
    ax[2].set(xlabel="call k", title="U_θ input magnitude", yscale="log")
    for x_ in ax:
        x_.grid(alpha=0.3)
    ax[0].legend(fontsize=7); ax[2].legend(fontsize=8)
    fig.suptitle(f"{name} (step {ck['step']}, {a.split})")
    fig.tight_layout(); fig.savefig(f"{a.out}/{name}.png", dpi=130)


if __name__ == "__main__":
    main()
