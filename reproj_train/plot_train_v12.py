"""v12 training curves from out/reproj_train/v12/diag.jsonl (training clips, not a held-out eval).  Rolling mean over 250 steps;
requeue duplicates removed (last record per step kept).  -> out/reproj_train/v12/train_curves.png"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = f"{ROOT}/out/reproj_train/v12"
W = 250
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#1f2328", "#6b7280", "#e5e7eb"

rec = {}
for l in open(f"{D}/diag.jsonl"):
    r = json.loads(l)
    rec[r["step"]] = r
steps = np.array(sorted(rec))
R = [rec[s] for s in steps]


def roll(v):
    v = np.asarray(v, float)
    c = np.convolve(v, np.ones(W) / W, mode="valid")
    return steps[W - 1:], c


al = [r["alpha_n0"] + r["alpha_win"] for r in R]
PAN = [
    ("GT loss ratio (DVLT MultiTaskLoss)", [
        ("accepted end state / A(z_K)", [r["l_end"] / r["l_A"] for r in R], BLUE),
        ("first proposal / window start", [r["l_prop"][0] / r["l_start"] for r in R], ORANGE)], 1.0),
    ("reprojection energy E: end / first", [("E_end / E_first", [r["E_end"] / r["E_first"] for r in R], BLUE)], 1.0),
    ("mean reprojection residual (px)", [
        ("A(z_K)", [r["r_first"] for r in R], MUTED),
        ("accepted end state", [r["r_end"] for r in R], BLUE)], None),
    ("line search", [
        ("accept rate", [np.mean([a > 0 for a in x]) if x else np.nan for x in al], BLUE),
        ("share of accepted calls at α = 1", [np.mean([a == 1.0 for a in x if a > 0]) if any(a > 0 for a in x) else np.nan for x in al],
         AQUA)], None),
    ("|Δz| / |z| (last window call)", [("dz/z", [r["dz_rel"] for r in R], BLUE)], None),
]

plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED})
fig, axs = plt.subplots(1, len(PAN), figsize=(21, 4.6))
for ax, (title, series, ref) in zip(axs, PAN):
    for lab, v, col in series:
        v = np.asarray(v, float)
        ok = np.isfinite(v)
        x, y = roll(np.where(ok, v, np.nanmean(v)))
        ax.plot(x, y, color=col, lw=2, label=lab)
    if ref is not None:
        ax.axhline(ref, color=MUTED, lw=1, ls=(0, (2, 2)))
    ax.set_title(title, color=INK, fontsize=10)
    ax.set_xlabel("training step")
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if len(series) > 1:
        ax.legend(frameon=False, fontsize=8.5, loc="best")
axs[-1].ticklabel_format(axis="y", style="sci", scilimits=(-2, 2))
fig.suptitle(f"v12 training (training clips, rolling mean over {W} steps; dashed = 1, no change)", fontsize=10.5, color=INK)
fig.tight_layout(rect=(0, 0, 1, 0.94), w_pad=2.5)
fn = f"{D}/train_curves.png"
fig.savefig(fn, dpi=130)
print(fn, len(steps), "steps")
