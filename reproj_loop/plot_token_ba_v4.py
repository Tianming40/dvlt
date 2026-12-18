#!/usr/bin/env python3
"""Token BA versions compared, K16, token update only after loop step 16 (env dvlt, CPU only):
before | v2 (rigid camera) | v3 (rigid + ray terms) | v4 (patch-local camera of b) | v4 + ray terms.
  -> out/reproj_loop/token_ba_v4/versions_start16.png"""
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from reproj_loop.viz_rays import analyse, F  # noqa: E402

O = f"{ROOT}/out/reproj_loop"
RUNS = [("v2", "v2: rigid camera", f"{O}/token_ba_v2/K16_start16", "#257de0"),
        ("v3", "v3: rigid + ray terms", f"{O}/token_ba_v3/K16_start16_login", "#f47230"),
        ("v4", "v4: patch-local camera", f"{O}/token_ba_v4/K16_start16", "#00b894"),
        ("v4r", "v4 + ray terms", f"{O}/token_ba_v4/K16_start16_rayterms", "#f2a600")]
TXT, SUB, GRID, GREY = "#222222", "#6b6b6b", "#e6e6e6", "#9a9a9a"
plt.rcParams.update({"font.size": 10.5, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#bdbdbd",
                     "xtick.color": SUB, "ytick.color": SUB})


def load():
    rows = []
    first = json.load(open(f"{RUNS[0][2]}/log.json"))["res"]["roma"][-1]
    rows.append(("before", "before (DVLT@16)", first["before"], GREY, None, None))
    for key, lab, d, c in RUNS:
        r = json.load(open(f"{d}/log.json"))["res"]["roma"][-1]
        gc = r["grad_check"]["gradient_h0.001"]
        rows.append((key, lab, r["after"], c, gc["fd"] / gc["analytic"], np.load(f"{d}/maps_roma.npz")))
    return rows


def bars(a, rows, keys, labels, title, fmt="{:.2f}", ref=None, rot=0, ylim=None):
    n = len(rows); w = 0.8 / n
    for j, (key, lab, m, c, _, _) in enumerate(rows):
        for i, k in enumerate(keys):
            x = i + (j - (n - 1) / 2) * w
            a.bar(x, m[k], w * 0.9, color=c, zorder=3, label=lab if i == 0 else None)
            a.text(x, m[k] * 1.005, fmt.format(m[k]), ha="center", va="bottom", fontsize=8, color=TXT, rotation=rot)
    if ref:
        for i, r in enumerate(ref):
            if r is not None:
                a.plot([i - 0.42, i + 0.42], [r, r], color=TXT, ls=(0, (2, 2)), lw=1)
    a.set_xticks(range(len(keys)), labels); a.grid(axis="y", color=GRID, zorder=0)
    if ylim:
        a.set_ylim(*ylim)
    a.set_title(title, loc="left", fontsize=11, color=TXT)


def main():
    rows = load()
    fig = plt.figure(figsize=(19, 11.5))
    gs = fig.add_gridspec(2, 4, hspace=0.45, wspace=0.28, width_ratios=[1.5, 1, 1, 1])
    a = fig.add_subplot(gs[0, 0])
    bars(a, rows, ["train_med", "test_med", "true_med"], ["TRAINING pairs", "HELD-OUT pairs", "true error\n(held-out vs GT)"],
         "(a) median reprojection residual [px] (rigid-camera evaluation for all)\n"
         "patch-local camera (v4): held-out falls together with training", ylim=(0.9, 1.85))
    h, l = a.get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=5, frameon=False, fontsize=10.5, bbox_to_anchor=(0.5, 0.955))
    a = fig.add_subplot(gs[0, 1])
    bars(a, rows, ["absrel", "absrel_con", "absrel_unc"], ["all", "with a\ntraining match", "without"],
         "(b) depth AbsRel", fmt="{:.4f}", rot=90, ylim=(0, 0.105))
    a = fig.add_subplot(gs[0, 2])
    bars(a, rows, ["ate"], ["ATE (camera centres)"], "(c) camera centres (explicit BA .0025)", fmt="{:.4f}", rot=90, ylim=(0, 0.015))
    a = fig.add_subplot(gs[0, 3])
    bars(a, rows, ["rot"], ["rotation error [deg]"], "(d) rotation (explicit BA 0.065°)", rot=90, ylim=(0, 0.75))

    # (e) gradient check along the gradient
    a = fig.add_subplot(gs[1, 0])
    for j, (key, lab, m, c, g, _) in enumerate(rows[1:]):
        a.bar(j, g, 0.6, color=c, zorder=3); a.text(j, g + 0.02, f"{g:.2f}", ha="center", fontsize=9.5)
    a.axhline(1, color=TXT, ls=(0, (2, 2)), lw=1)
    a.set_xticks(range(4), ["v2", "v3", "v4", "v4 + ray"]); a.set_ylim(0, 1.15); a.grid(axis="y", color=GRID, zorder=0)
    a.set_title("(e) gradient check along the gradient (fd / analytic, h = 1e-3‖z‖)\n1 = the linear model holds", loc="left", fontsize=11, color=TXT)
    # (f)-(h) origin offset maps of frame F
    Rb = analyse(rows[1][5]["before_16_rays"][F].astype(np.float32))
    maps = [("before (DVLT@16)", Rb)] + [(rows[k][1], analyse(rows[k][5]["after_16_rays"][F].astype(np.float32))) for k in (3, 4)]
    vmax = np.percentile(Rb["off"], 99)
    for j, (lab, R) in enumerate(maps):
        a = fig.add_subplot(gs[1, j + 1])
        im = a.imshow(R["off"], cmap="magma", vmin=0, vmax=vmax); a.set_xticks([]); a.set_yticks([])
        a.set_title(f"({'fgh'[j]}) {lab.split(':')[0]}\norigin offset frame {F}: median {np.median(R['off']):.4f}\npinhole fit "
                    f"{np.median(R['err']):.2f} px", loc="left", fontsize=10.5, color=TXT)
        fig.colorbar(im, ax=a, fraction=0.035, pad=0.02).ax.tick_params(labelsize=8)
    fig.suptitle("Token BA versions, K16, RoMa, token update only after loop step 16 (no loop afterwards); 3–5 accepted updates each",
                 fontsize=13, color=TXT, y=0.995)
    p = f"{O}/token_ba_v4/versions_start16.png"; fig.savefig(p, dpi=105, bbox_inches="tight"); print(p)


if __name__ == "__main__":
    main()
