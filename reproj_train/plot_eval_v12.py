"""v12 vs v10 evaluation: error vs call (0 = DVLT@16).  v12 up to 32 line-searched calls (stops at the first rejection, later values
carried), v10 net / explicit 3 write-back calls.  Same clips, matches, metrics.  -> out/reproj_train/v12_eval/curves_v12_v10.png"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D12, D10 = f"{ROOT}/out/reproj_train/v12_eval", f"{ROOT}/out/reproj_train/v10_eval"
SPL = [("val", "val (20 clips, dense GT matches)"), ("ood_bf", "ood_bf (32 clips, dense GT matches)"), ("s10", "s10 (1 clip, RoMa)")]
MET = [("absrel", "AbsRel (all)"), ("absrel_unc", "AbsRel (unmatched px)"), ("ate", "ATE"), ("rot", "rot error (°)"),
       ("held", "held-out reprojection (px)")]
SER = [("v12", "v12 (learned, line search)", "#257de0"), ("net", "v10 net (explicit LM + PropNet)", "#f47230"),
       ("explicit", "v10 explicit LM", "#00b894")]
INK, MUTED, GRID = "#1f2328", "#6b7280", "#e5e7eb"
CALLS = [0, 1, 2, 3, 5, 10, 20, 32]                  # evenly spaced positions
POS = {c: i for i, c in enumerate(CALLS)}

plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED})
fig, axs = plt.subplots(len(SPL), len(MET), figsize=(19, 10.5), squeeze=False)
for i, (sp, stitle) in enumerate(SPL):
    r12 = json.load(open(f"{D12}/{sp}.json"))["mean"]
    r10 = json.load(open(f"{D10}/{sp}.json"))["mean"]
    for j, (key, mtitle) in enumerate(MET):
        ax = axs[i, j]
        y0 = r12["dvlt16"][key]
        ax.axhline(y0, color=MUTED, lw=1, ls=(0, (2, 2)), zorder=1)
        for name, lab, col in SER:
            if name == "v12":
                xs = [0] + [POS[t["call"]] for t in r12["v12"]]
                ys = [y0] + [t["dec"][key] for t in r12["v12"]]
            else:
                xs = [0, 1, 2, 3]
                ys = [r10["dvlt16"][key]] + [t["dec"][key] for t in r10[name]]
            ax.plot(xs, ys, color=col, lw=2, marker="o", ms=5, label=lab, zorder=3, markeredgecolor="white", markeredgewidth=1)
        ax.set_xticks(range(len(CALLS))); ax.set_xticklabels(["DVLT"] + [f"c{c}" for c in CALLS[1:]])
        ax.set_xlim(-0.3, len(CALLS) - 0.7)
        ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        if i == 0:
            ax.set_title(mtitle, color=INK, fontsize=10)
        if j == 0:
            ax.set_ylabel(stitle, color=INK, fontsize=9)
h, l = axs[0, 0].get_legend_handles_labels()
h.append(Line2D([], [], color=MUTED, lw=1, ls=(0, (2, 2)))); l.append("DVLT@16 (start)")
fig.legend(h, l, loc="upper center", ncol=4, frameon=False, fontsize=9.5, bbox_to_anchor=(0.5, 0.965))
fig.suptitle("v12 vs v10 on the same clips / matches (lower = better).  x: number of calls (not to scale).  v12 stops at its first "
             "rejected call (median 4 accepted on val); v10 runs 3 calls", y=0.995, fontsize=10, color=INK)
fig.tight_layout(rect=(0, 0, 1, 0.94), w_pad=2.5)
fn = f"{D12}/curves_v12_v10.png"
fig.savefig(fn, dpi=130)
print(fn)
