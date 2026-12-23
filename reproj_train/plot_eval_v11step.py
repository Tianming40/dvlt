#!/usr/bin/env python3
"""Eval curves of v11-family runs: metric after call j relative to DVLT@16 (same clips), per split.
Reads out/reproj_train/<run>_eval/<split>.json (written by reproj_train/eval_v11.py) and writes ONE figure
out/reproj_train/figures/eval_<run1>_vs_<run2>....png (name lists the runs compared -> unique per comparison).
python reproj_train/plot_eval_v11step.py --runs v11step v11nd"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
METRICS = [("absrel", "AbsRel"), ("ate", "ATE"), ("rot", "rot err"), ("focal", "focal err"), ("held", "held-out reproj px")]
COLORS = ["#2e86ab", "#e4572e", "#3d9a3d", "#8e44ad"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["v11step", "v11nd"])
    ap.add_argument("--splits", nargs="+", default=["val", "ood_bf", "s10"])
    a = ap.parse_args()
    out_dir = f"{ROOT}/out/reproj_train/figures"
    os.makedirs(out_dir, exist_ok=True)
    path = f"{out_dir}/eval_{'_vs_'.join(a.runs)}.png"
    fig, ax = plt.subplots(len(a.splits), len(METRICS), figsize=(3.6 * len(METRICS), 3.0 * len(a.splits)), squeeze=False)
    for i, sp in enumerate(a.splits):
        for r, run in enumerate(a.runs):
            f = f"{ROOT}/out/reproj_train/{run}_eval/{sp}.json"
            if not os.path.exists(f):
                continue
            m = json.load(open(f))["mean"]
            n_clips = len(json.load(open(f))["clips"])
            calls = [0] + [t["call"] for t in m["net"]]
            for k, (q, name) in enumerate(METRICS):
                base = m["dvlt16"][q]
                y = [1.0] + [t["dec"][q] / base for t in m["net"]]
                ax[i, k].plot(calls, y, color=COLORS[r], marker="o", ms=3.5, lw=1.8, label=run)
                if r == 0:
                    ax[i, k].set_title(f"{sp} ({n_clips} clips): {name}\nDVLT@16 = {base:.4g}", fontsize=9)
        for k in range(len(METRICS)):
            q = ax[i, k]
            q.axhline(1, color="k", lw=1.4, ls="--", label="DVLT@16 baseline", zorder=0)
            q.set_yscale("log"); q.set_xlabel("calls after z16"); q.grid(alpha=0.25, which="both")
            q.set_xticks([0, 1, 2, 3, 5, 10, 20, 32])
        ax[i, 0].set_ylabel("metric / DVLT@16  (<1 = better)")
    ax[0, 0].legend(fontsize=8)
    fig.suptitle(f"eval vs number of calls from z16 (call 0 = DVLT@16) — {', '.join(a.runs)}", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    print("saved", path)


if __name__ == "__main__":
    main()
