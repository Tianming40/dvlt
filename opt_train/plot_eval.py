#!/usr/bin/env python3
"""Plot opt_train snapshot evaluations (opt_train/eval.py outputs): median over clips of metric / DVLT@16 vs propagator step k,
one line per snapshot; shaded = k range seen in training (≤ kmax).  Panels: training loss, AbsRel, AbsRel covered / uncovered, ATE,
rot, focal, held-out reprojection, residual gap entering step k (relative to k = 1).
Output: out/opt_train/figures/eval_<run>_<split>_<first>-<last>_k<K>.png  (unique: _v2, _v3 ... if it exists)
python opt_train/plot_eval.py --run prop_v1"""
import argparse
import glob
import json
import os

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="prop_v1")
    ap.add_argument("--split", default="val")
    ap.add_argument("--kmax-train", type=int, default=32)
    a = ap.parse_args()
    files = sorted(glob.glob(f"{ROOT}/out/opt_train/{a.run}_eval/{a.split}_step*.json"))
    runs = [json.load(open(f)) for f in files]
    runs = [r for r in runs if "median_ratio" in r]
    cmap = plt.get_cmap("viridis")
    panels = [("loss", "training loss (DVLT MultiTaskLoss)"), ("absrel", "AbsRel (official)"), ("absrel_cov", "AbsRel, covered pixels"),
              ("absrel_unc", "AbsRel, uncovered pixels"), ("ate", "ATE (official)"), ("rot", "rotation error (official)"),
              ("focal", "focal error (official)"), ("held", "held-out reprojection (px)"), ("gap_in", "residual ray gap entering step k")]
    fig, ax = plt.subplots(3, 3, figsize=(19, 14))
    kmax = 1
    for i, r in enumerate(runs):
        c = cmap(i / max(len(runs) - 1, 1))
        rows = r["median_ratio"]
        ks = [row["k"] for row in rows]
        kmax = max(kmax, max(ks))
        for q, (key, _) in zip(ax.flat, panels):
            ys = [row[key] for row in rows]
            if key == "gap_in":
                ks_, ys_ = [0.85] + ks, [1.0] + ys
            else:
                ks_, ys_ = [0.85] + ks, [1.0] + ys                                # k = 0 (DVLT@16) plotted at 0.85 on the log axis
            q.plot(ks_, ys_, color=c, lw=2.2, marker="o", ms=3.5, label=f"{r['snap']} (train step {r['train_step']})")
    for q, (key, name) in zip(ax.flat, panels):
        q.axvspan(0.85, a.kmax_train, color="0.9", zorder=0)
        q.axhline(1, color="0.25", ls="--", lw=1.3, label="DVLT@16 baseline" if key != "gap_in" else "gap at k = 1")
        q.set_xscale("log", base=2)
        q.set_xticks([1, 2, 4, 8, 16, 32, 64, 128]); q.set_xticklabels(["1", "2", "4", "8", "16", "32", "64", "128"])
        q.set_xlim(0.8, kmax * 1.1)
        q.set_xlabel("propagator step k  (grey: k range used in training)")
        q.set_ylabel("ratio to DVLT@16 (median over clips)" if key != "gap_in" else "ratio to gap at k = 1")
        q.set_title(name, fontsize=11)
        q.grid(alpha=0.25, which="both")
    ax[0, 0].legend(fontsize=8.5, loc="upper left")
    n = len(runs[0]["clips"]) if runs else 0
    fig.suptitle(f"{a.run} snapshots (EMA) on {a.split} ({n} clips): DVLT@16 → {kmax} propagator steps, median ratio to DVLT@16 "
                 f"(< 1 = better)", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    os.makedirs(f"{ROOT}/out/opt_train/figures", exist_ok=True)
    base = f"{ROOT}/out/opt_train/figures/eval_{a.run}_{a.split}_{runs[0]['snap']}-{runs[-1]['snap']}_k{kmax}"
    path, v = f"{base}.png", 2
    while os.path.exists(path):
        path, v = f"{base}_v{v}.png", v + 1
    fig.savefig(path, dpi=110)
    print("saved", path)


if __name__ == "__main__":
    main()
