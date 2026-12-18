"""v10b write-back evaluation: error vs call (0 = DVLT@16) for explicit / harmonic / net, with v8 K32 and v9 K16 as reference levels.
-> out/reproj_train/v10_eval/curves.png"""
import json
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = f"{ROOT}/out/reproj_train/v10_eval"
SPL = [("val", "val (20 clips, dense GT matches)"), ("ood_bf", "ood_bf (32 clips, dense GT matches)"), ("s10", "s10 (1 clip, RoMa)")]
MET = [("absrel", "AbsRel (all)"), ("absrel_unc", "AbsRel (unmatched px)"), ("ate", "ATE / traj. radius"), ("rot", "rot error (°)"),
       ("held", "held-out residual (px)")]
METH = [("net", "net", "#257de0"), ("harm", "harmonic", "#00b894"), ("explicit", "explicit", "#f47230")]
REF = [("v8", "32", "v8 K32", (0, (5, 2))), ("v9", "16", "v9 K16", (0, (1, 1.5)))]
INK, MUTED, GRID = "#1f2328", "#6b7280", "#e5e7eb"

summ = open(f"{D}/summary.txt").read()
ONLY = sys.argv[1:]                     # e.g. `s10` -> only that row, saved as curves_s10.png
if ONLY:
    SPL = [t for t in SPL if t[0] in ONLY]


def ref_val(split, kind, K, key):
    blk = summ.split(f"=== {split}:")[1].split("===")[1] if False else summ.split(f"=== {split}:")[1]
    blk = blk.split("\n=== ")[0]
    mm = re.search(rf"{kind} K{K}\s+AbsRel ([\d.na]+) \(cov [\w.]+ / unc [\w.]+\) ATE ([\d.]+) rot ([\d.]+)", blk)
    if not mm:
        return None
    return {"absrel": float(mm.group(1)), "ate": float(mm.group(2)), "rot": float(mm.group(3))}.get(key)


plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED})
fig, axs = plt.subplots(len(SPL), len(MET), figsize=(18, 10 if len(SPL) == 3 else 1.2 + 3.2 * len(SPL)), squeeze=False)
for i, (sp, stitle) in enumerate(SPL):
    r = json.load(open(f"{D}/{sp}.json"))["mean"]
    for j, (key, mtitle) in enumerate(MET):
        ax = axs[i, j]
        y0 = r["dvlt16"][key]
        ax.axhline(y0, color=MUTED, lw=1, ls=(0, (2, 2)), zorder=1)
        labs = [(y0, "DVLT@16", MUTED)]
        for meth, lab, col in METH:
            ys = [y0] + [t["dec"][key] for t in r[meth]]
            ax.plot(range(4), ys, color=col, lw=2, marker="o", ms=4.5, label=lab, zorder=3,
                    markeredgecolor="white", markeredgewidth=1)
        for kind, K, lab, ls in REF:
            v = ref_val(sp, kind, K, key)
            if v is not None:
                ax.axhline(v, color=INK, lw=1, ls=ls, zorder=2)
                labs.append((v, lab, INK))
        ax.set_xticks(range(4)); ax.set_xticklabels(["DVLT", "c1", "c2", "c3"])
        ax.set_xlim(-0.2, 3.2)
        lo, hi = ax.get_ylim()
        fr = sorted(((v - lo) / (hi - lo), lab, c) for v, lab, c in labs)
        ys = []
        for f, lab, c in fr:                      # labels right of the axes, nudged apart (min gap 7 % of height)
            ys.append(max(f, ys[-1] + 0.07) if ys else f)
        if ys and ys[-1] > 1.0:
            sh = ys[-1] - 1.0; ys = [y - sh for y in ys]
        for (f, lab, c), y in zip(fr, ys):
            ax.annotate(lab, xy=(1.0, f), xycoords="axes fraction", xytext=(1.02, y), textcoords="axes fraction", color=c,
                        fontsize=8, va="center", arrowprops=dict(arrowstyle="-", color=GRID, lw=0.6) if abs(y - f) > 0.01 else None)
        ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        if i == 0:
            ax.set_title(mtitle, color=INK, fontsize=10)
        if j == 0:
            ax.set_ylabel(stitle, color=INK, fontsize=9)
h, l = axs[0, 0].get_legend_handles_labels()
from matplotlib.lines import Line2D
h += [Line2D([], [], color=INK, lw=1, ls=ls) for *_, ls in REF] + [Line2D([], [], color=MUTED, lw=1, ls=(0, (2, 2)))]
l += [lab for _, _, lab, _ in REF] + ["DVLT@16 (start)"]
fig.legend(h, l, loc="upper center", ncol=6, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.965 if len(SPL) == 3 else 0.93))
fig.suptitle("v10b write-back: error per call (lower = better).  v8 / v9 = reference levels from their own evals "
             "(val / ood: sparse clean GT matches; s10: 150k RoMa subset) — inputs differ from v10", y=0.995, fontsize=10, color=INK)
fig.tight_layout(rect=(0, 0, 1, 0.93 if len(SPL) == 3 else 0.86), w_pad=4.5)
fn = f"{D}/curves{'_' + '_'.join(ONLY) if ONLY else ''}.png"
fig.savefig(fn, dpi=130)
print(fn)
