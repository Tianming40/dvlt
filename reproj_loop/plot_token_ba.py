#!/usr/bin/env python3
"""Figures for token_ba.py (env dvlt): out/reproj_loop/token_ba/K{16,64}_v1_failed_clamp/curves.png.
Each step is drawn as 'before' (at k) -> 'after' (at k + 0.5): a jump inside a step = the token update, a jump from k + 0.5 to
k + 1 = what the next DVLT step does to it.  Last panel: energy of every inner iteration (batch value before the update)."""
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e3", "legend.frameon": False})
COL = {"none": "#8a8a84", "roma": "#2a78d6", "gtm": "#6250d6", "random": "#eda100"}
LAB = {"none": "none (original DVLT)", "roma": "RoMa matches", "gtm": "GT matches (perfect observation)", "random": "random direction"}
for K in (16, 64):
    f = f"{ROOT}/out/reproj_loop/token_ba/K{K}_v1_failed_clamp/log.json"
    if not os.path.exists(f):
        continue
    L = json.load(open(f))["res"]
    fig, ax = plt.subplots(2, 3, figsize=(17, 9))
    for a, (k, t) in zip(ax.flat, [("test_med", "held-out pairs: residual to RoMa [px]"), ("true_med", "held-out pairs: true error [px]"), ("ate", "camera ATE"),
                                   ("rot", "relative rotation error [deg]"), ("absrel", "depth AbsRel")]):
        for mode, log in L.items():
            xs, ys = [], []
            for r in log:
                xs.append(r["step"]); ys.append(r["before"][k])
                if "after" in r:
                    xs.append(r["step"] + 0.5); ys.append(r["after"][k])
            a.plot(xs, ys, color=COL[mode], lw=1.6 if mode != "none" else 2.4, alpha=0.9, label=LAB[mode], zorder=3 if mode == "none" else 2)
        a.set_yscale("log"); a.set_title(t); a.set_xlabel("loop step (k = before, k + 0.5 = after the token update)")
        a.axvline(4, color="#cccccc", ls=":")
    ax[0, 0].legend(fontsize=9)
    a = ax[1, 2]
    for mode, log in L.items():
        e = [(r["step"] + j / max(len(r["inner"]), 1) * 0.5, i["E0"]) for r in log if "inner" in r and mode != "random" for j, i in enumerate(r["inner"])]
        if e:
            e = np.array(e); a.scatter(e[:, 0], e[:, 1], s=14, color=COL[mode], label=LAB[mode], alpha=0.8)
    a.set_yscale("log"); a.set_title("energy E of every inner iteration (should be ~10-30)"); a.set_xlabel("loop step"); a.legend(fontsize=9)
    fig.suptitle(f"Token update inside the DVLT loop, K{K} (first version - energy dominated by extreme points, see text)", fontsize=12)
    fig.tight_layout(); p = f"{ROOT}/out/reproj_loop/token_ba/K{K}_v1_failed_clamp/curves.png"; fig.savefig(p, dpi=110); plt.close(fig); print(p)
