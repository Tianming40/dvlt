#!/usr/bin/env python3
"""Check 1 of the feature residual: is the feature-distance minimum at the true correspondence, and how wide is the basin?

For GT matches (GT depth + pose + occlusion test) of the ScanNet val clips, the true target position is m(u).  For offsets
δ = (dx, dy) in [-R, R]^2 px we measure the feature distance  D(δ) = |F^_b(m(u) + δ) - F^_a(u)|  (RoMa v2 fine features, channel
normalised, strides 1 / 2 / 4) and report
  * radial profile: mean D over all matches vs |δ| (and relative to D(0))
  * localisation: share of matches whose argmin of D over the window |δ|_inf <= k lies within |δ|_inf <= 1 of the truth
    (chance = 9 / (2k+1)^2)
python reproj_train/feat_check.py   -> out/reproj_train/feat_check/{summary.txt, check1.json, check1.png}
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
from reproj_train.train import load_clip  # noqa: E402
from reproj_train.model import gt_matches  # noqa: E402
from reproj_train.feat_residual import RomaFineFeatures, sample_per_frame  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--R", type=int, default=10)
    ap.add_argument("--matches", type=int, default=300, help="GT matches per ordered frame pair")
    ap.add_argument("--out", default=f"{ROOT}/out/reproj_train/feat_check")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    fx = RomaFineFeatures().to(dev)
    strides = (1, 2, 4)
    R = a.R
    offs = torch.stack(torch.meshgrid(torch.arange(-R, R + 1), torch.arange(-R, R + 1), indexing="xy"), -1).reshape(-1, 2).float().to(dev)
    D = {s: [] for s in strides}                                     # per clip: (n, #offsets)
    files = sorted(glob.glob(f"/storage/user/zhtia/reproj_train_cache/{a.split}/*.npz"))
    for ci, f in enumerate(files):
        c = load_clip(f, dev)
        gd, K, c2w = c["gt"]["depth"], c["gt"]["K"], c["gt"]["c2w"]
        S, H, W = gd.shape
        mt = gt_matches(gd, K, c2w, a.matches, torch.Generator(device=dev).manual_seed(ci))
        feats = fx(c["image"][0], strides)
        fs, pix = mt["src"] // (H * W), mt["src"] % (H * W)
        uv = torch.stack([(pix % W).float() + 0.5, (pix // W).float() + 0.5], -1)
        for s in strides:
            fa = sample_per_frame(feats[s], fs, uv, H, W)
            ds = []
            for o in offs:
                ut = mt["u"] + o
                ok = (ut[:, 0] > 0) & (ut[:, 0] < W) & (ut[:, 1] > 0) & (ut[:, 1] < H)
                fb = sample_per_frame(feats[s], mt["tgt"], ut.clamp(min=torch.tensor([0.0, 0.0], device=dev),
                                                                    max=torch.tensor([W - 1e-3, H - 1e-3], device=dev)), H, W)
                dist = (fb - fa).norm(dim=-1)
                ds.append(torch.where(ok, dist, torch.full_like(dist, float("nan"))))
            D[s].append(torch.stack(ds, 1).cpu())
        print(f"{ci + 1}/{len(files)} {c['name']} S={S} matches {len(fs)}", flush=True)
        del feats

    r = offs.norm(dim=-1).cpu()
    cheb = offs.abs().amax(-1).cpu()
    res, lines = {}, [f"Check 1 — feature-distance basin around the true correspondence ({a.split}: {len(files)} clips, GT matches)", ""]
    for s in strides:
        Ds = torch.cat(D[s])
        Ds = Ds[~torch.isnan(Ds).any(1)]                              # matches whose whole window is inside the image
        mean = Ds.mean(0)
        prof = {int(k): float(mean[(r.round() == k)].mean()) for k in range(R + 1)}
        loc = {}
        for k in (2, 3, 5, 10):
            if k > R:
                continue
            w = cheb <= k
            am = Ds[:, w].argmin(1)
            loc[k] = float((cheb[w][am] <= 1).float().mean())
        rand = float(Ds[:, 0].mean())                                # corner offset, far
        res[s] = dict(profile=prof, loc=loc, n=len(Ds), d0_median=float(Ds[:, (cheb == 0)].median()))
        lines.append(f"stride {s} ({Ds.shape[0]} matches):  mean D vs |δ| px: " + " ".join(f"{k}:{v:.3f}" for k, v in prof.items()))
        lines.append(f"   relative to D(0): " + " ".join(f"{k}:{v / prof[0]:.2f}" for k, v in prof.items()))
        lines.append(f"   argmin within 1 px of the truth, window ±k: " +
                     " ".join(f"k={k}: {v:.3f} (chance {9 / (2 * k + 1) ** 2:.3f})" for k, v in loc.items()))
    txt = "\n".join(lines)
    print(txt, flush=True)
    open(f"{a.out}/summary.txt", "w").write(txt + "\n")
    json.dump(res, open(f"{a.out}/check1.json", "w"), indent=1)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cols = {1: "#1f77b4", 2: "#ff7f0e", 4: "#2ca02c"}
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for s in strides:
        p = res[s]["profile"]
        ax[0].plot(list(p), [v / p[0] for v in p.values()], "o-", color=cols[s], label=f"stride {s} ({ {1: 64, 2: 128, 4: 256}[s]} ch)")
        lk = res[s]["loc"]
        ax[1].plot(list(lk), list(lk.values()), "o-", color=cols[s], label=f"stride {s}")
    ks = [2, 3, 5, 10]
    ax[1].plot(ks, [9 / (2 * k + 1) ** 2 for k in ks], "k--", label="chance")
    ax[0].set(xlabel="offset from true correspondence |δ| (px)", ylabel="mean feature distance / value at δ=0",
              title="basin of the feature distance")
    ax[1].set(xlabel="search window ±k (px)", ylabel="share: argmin within 1 px of truth", title="localisation", ylim=(0, 1.02))
    for x in ax:
        x.grid(alpha=0.3); x.legend()
    fig.tight_layout(); fig.savefig(f"{a.out}/check1.png", dpi=130)


if __name__ == "__main__":
    main()
