#!/usr/bin/env python3
"""Token BA v5 (residual-driven stationary loop, variant A: from x0, constant gates, 128 calls) - curves per call (env dvlt).
  -> out/reproj_loop/token_ba_v5/K0_stat128/curves.png"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = f"{ROOT}/out/reproj_loop/token_ba_v5/K0_stat128"
STY = {"none": ("#6b6b6b", "-", "none: constant gates only"), "pull": ("#257de0", "-", "pull: + 0.05 (z − x0)  (stage 3)"),
       "roma": ("#f47230", "-", "roma: + one residual step per call"), "gtm": ("#00b894", "--", "gtm: same with GT matches")}
DVLT16 = dict(train_med=1.62, test_med=1.58, true_med=1.66, absrel=0.0309, ate=0.0083, rot=0.516, znorm=25.61)
MET = [("test_med", "residual on HELD-OUT pairs [px]"), ("true_med", "true error on held-out [px]"), ("absrel", "depth AbsRel"),
       ("ate", "ATE (camera centres)"), ("rot", "relative rotation error [deg]"), ("znorm", "mean token norm |z|")]
TXT, SUB, GRID = "#222222", "#6b6b6b", "#e6e6e6"
plt.rcParams.update({"font.size": 10.5, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#bdbdbd",
                     "xtick.color": SUB, "ytick.color": SUB})


def main():
    res = json.load(open(f"{D}/log.json"))["res"]
    fig, ax = plt.subplots(2, 3, figsize=(18, 9.5))
    for i, (key, lab) in enumerate(MET):
        a = ax.ravel()[i]
        for m, log in res.items():
            c, ls, name = STY[m]
            xs = [r["step"] for r in log[1:]]
            ys = [r["before"][key] for r in log[1:]]
            a.plot(xs, ys, color=c, ls=ls, lw=2 if m != "gtm" else 1.6, label=name)
        a.axhline(DVLT16[key], color=TXT, ls=(0, (2, 3)), lw=1)
        a.text(128, DVLT16[key], "DVLT@16 (original schedule)", color=SUB, fontsize=9, ha="right", va="bottom")
        if key != "znorm":
            a.set_yscale("log")
        a.set_xlabel("call of the stationary block (constant gates), starting from x0")
        a.set_title(lab, loc="left", fontsize=11, color=TXT); a.grid(color=GRID, which="both", lw=0.6)
    ax[0, 0].legend(frameon=False, fontsize=9.5, loc="upper left")
    fig.suptitle("Token BA v5, variant A: residual instead of the linear pull — frozen DVLT, constant gates depth_scale(0.5, 0.5), "
                 "η = 0.002 per call (values before each call's update)", fontsize=12.5, color=TXT)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    p = f"{D}/curves.png"; fig.savefig(p, dpi=110); print(p)


if __name__ == "__main__":
    main()
