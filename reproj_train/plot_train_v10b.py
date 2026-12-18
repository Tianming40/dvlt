#!/usr/bin/env python3
"""v10b training curves -> out/reproj_train/v10b/curves.png
(a) training loss on uncovered pixels, net vs LM-only (rolling mean 200 steps); (b, c) geometry-only eval, uncovered-pixel AbsRel
(val / ood_bf) for DVLT@16, LM, LM + harmonic fill, LM + net (EMA) over training steps."""
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUN = f"{ROOT}/out/reproj_train/v10b"
C = dict(dvlt="#257de0", lm="#f47230", harm="#00b894", net="#f2a600")          # categorical slots 1-4 (validated)
INK, INK2, GRID = "#1f1f1f", "#5c5c5c", "#e6e6e6"
NAMES = dict(dvlt="DVLT@16", lm="LM only", harm="LM + harmonic", net="LM + net")


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def end_label(ax, x, y, text, dy=0.0):
    ax.annotate(text, (x, y), xytext=(6, dy), textcoords="offset points", va="center", fontsize=9, color=INK)


def main():
    L = [json.loads(l) for l in open(f"{RUN}/diag.jsonl")]
    st = np.array([d["step"] for d in L])
    net = np.array([d["parts"]["l_un"] for d in L]); lm = np.array([d["l_un_lm"] for d in L])
    w = 200
    sm = lambda v: np.convolve(v, np.ones(w) / w, mode="valid")
    xs = st[w - 1:]

    evs = sorted(glob.glob(f"{RUN}/evals/step*.json"))
    E = [json.load(open(f)) for f in evs]
    es = np.array([e["step"] for e in E])

    fig, axs = plt.subplots(1, 3, figsize=(15, 4.4), gridspec_kw=dict(wspace=0.42))
    ax = axs[0]; style(ax)
    ax.plot(xs, sm(lm), color=C["lm"], lw=2)
    ax.plot(xs, sm(net), color=C["net"], lw=2)
    end_label(ax, xs[-1], sm(lm)[-1], "LM only", 6); end_label(ax, xs[-1], sm(net)[-1], "LM + net", -6)
    ax.set_title("(a) training loss, uncovered pixels\n(SI log-depth L1, rolling mean 200 steps)", fontsize=10, color=INK, loc="left")
    ax.set_xlabel("step", color=INK2, fontsize=9)
    ax.set_xlim(0, xs[-1] * 1.18)

    for ax, sp, tag in ((axs[1], "val", "(b) val (20 clips)"), (axs[2], "ood_bf", "(c) ood_bf (32 clips)")):
        style(ax)
        offs = dict(dvlt=0, lm=0, harm=-5, net=5)
        for k in ("dvlt", "lm", "harm", "net"):
            y = np.array([e["mean"][sp][f"{k}_absrel_unc"] for e in E])
            ls = "-" if k == "net" else "--"
            ax.plot(es, y, color=C[k], lw=2, ls=ls, marker="o" if k == "net" else None, ms=5,
                    markeredgecolor="white", markeredgewidth=1.2, label=NAMES[k])
            end_label(ax, es[-1], y[-1], NAMES[k], offs[k])
        ax.set_title(f"{tag}: uncovered-pixel AbsRel\n(geometry only, EMA; baselines flat = untrained)", fontsize=10, color=INK, loc="left")
        ax.set_xlabel("training step", color=INK2, fontsize=9)
        ax.set_xlim(-200, es[-1] * 1.25)
    axs[2].legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(-0.2, -0.16), ncol=4, labelcolor=INK)
    fig.savefig(f"{RUN}/curves.png", dpi=130, bbox_inches="tight", facecolor="white")
    print(f"{RUN}/curves.png")


if __name__ == "__main__":
    main()
