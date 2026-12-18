#!/usr/bin/env python3
"""Token BA v3 (ray-bundle terms) vs v2, both K16 'only after step 16' (env dvlt, CPU only).
  -> out/reproj_loop/token_ba_v3/K16_start16_login/v3_vs_v2.png"""
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from reproj_loop.viz_rays import analyse, F, PS, H, W  # noqa: E402

D2 = f"{ROOT}/out/reproj_loop/token_ba_v2/K16_start16"
D3 = f"{ROOT}/out/reproj_loop/token_ba_v3/K16_start16_login"
C = {"before": "#9a9a9a", "v2": "#257de0", "v3": "#f47230"}
TXT, SUB, GRID = "#222222", "#6b6b6b", "#e6e6e6"
plt.rcParams.update({"font.size": 10.5, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#bdbdbd",
                     "xtick.color": SUB, "ytick.color": SUB})


def bars(a, keys, labels, vals, title, fmt="{:.2f}", ylabel=None, ref=None, rot=0):
    w = 0.26
    for j, n in enumerate(("before", "v2", "v3")):
        for i, k in enumerate(keys):
            x = i + (j - 1) * w
            v = vals[n][k]
            a.bar(x, v, w - 0.03, color=C[n], zorder=3, label={"before": "before (DVLT@16)", "v2": "v2 after (reprojection only)",
                                                              "v3": "v3 after (+ origin & direction terms)"}[n] if i == 0 else None)
            a.text(x, v * 1.01, fmt.format(v), ha="center", va="bottom", fontsize=8.5, color=TXT, rotation=rot)
    if ref is not None:
        for i, r in enumerate(ref):
            if r is not None:
                a.plot([i - 1.5 * w, i + 1.5 * w], [r, r], color=TXT, ls=(0, (2, 2)), lw=1)
    a.set_xticks(range(len(keys)), labels); a.grid(axis="y", color=GRID, zorder=0)
    a.set_title(title, loc="left", fontsize=11, color=TXT)
    if ylabel:
        a.set_ylabel(ylabel)


def main():
    l2 = json.load(open(f"{D2}/log.json"))["res"]["roma"][-1]
    l3 = json.load(open(f"{D3}/log.json"))["res"]["roma"][-1]
    vals = {"before": l3["before"], "v2": l2["after"], "v3": l3["after"]}
    m2, m3 = np.load(f"{D2}/maps_roma.npz"), np.load(f"{D3}/maps_roma.npz")
    R = {"before": analyse(m3["before_16_rays"][F].astype(np.float32)), "v2": analyse(m2["after_16_rays"][F].astype(np.float32)),
         "v3": analyse(m3["after_16_rays"][F].astype(np.float32))}

    fig = plt.figure(figsize=(19, 13.5))
    gs = fig.add_gridspec(3, 4, hspace=0.42, wspace=0.25, height_ratios=[1, 1, 1])
    a = fig.add_subplot(gs[0, :2])
    bars(a, ["train_med", "test_med", "true_med"], ["residual, TRAINING pairs", "residual, HELD-OUT pairs", "true error (held-out, vs GT)"],
         vals, "(a) median reprojection residual [px]\n     v2: training ↓ but held-out ↑;  v3: held-out no longer gets worse",
         ylabel="px")
    a.set_ylim(1.0, 1.85); a.legend(frameon=False, loc="upper left", ncol=3, fontsize=9.5)
    a = fig.add_subplot(gs[0, 2])
    bars(a, ["ate"], ["ATE (camera centres)"], vals, "(b) camera centres", fmt="{:.4f}", ref=[0.0025])
    a.text(0.28, 0.0028, "explicit BA", fontsize=8.5, color=SUB)
    a = fig.add_subplot(gs[0, 3])
    bars(a, ["rot", "fit_err"], ["rotation error [deg]", "pinhole fit error [px]"], vals,
         "(c) rotation and how pinhole-like the rays are", ref=[0.065, None])

    # (d) inner iterations of v3
    a = fig.add_subplot(gs[1, 0])
    inn = l3["inner"]
    line = next(l for l in open(f"{os.path.dirname(D3)}/login_start16.log") if l.startswith("normalisation"))
    r0, o0, d0 = (float(line.split(name)[1].split(",")[0]) for name in ("E_reproj ", "E_origin ", "E_dir "))
    it = np.arange(len(inn) + 1)
    rep = [r0] + [i["parts1"]["reproj"] for i in inn]
    org = [r0] + [r0 * i["parts1"]["origin"] / o0 for i in inn]
    dr = [r0] + [r0 * i["parts1"]["dir"] / d0 for i in inn]
    a.plot(it, rep, color=C["v3"], lw=2, marker="o", label="reprojection part")
    a.plot(it, org, color=TXT, lw=1.6, ls="--", marker="s", ms=4, label="origin part (normalised)")
    a.plot(it, dr, color=SUB, lw=1.6, ls=":", marker="^", ms=4, label="direction part (normalised)")
    a.set_xlabel("accepted inner update"); a.set_ylabel("energy on the update's batch"); a.grid(color=GRID)
    a.legend(frameon=False, fontsize=9); a.set_ylim(0, 13)
    a.set_title("(d) v3, 5 updates: most of the decrease is the\nray terms; reprojection 9.9 → 7.7 with ups and downs", loc="left", fontsize=11, color=TXT)

    # (e)-(g) origin offset maps, (h)-(j) direction error maps (frame F)
    vo = np.percentile(R["before"]["off"], 99); ve = np.percentile(R["before"]["err"], 99)
    names = {"before": "before (DVLT@16)", "v2": "v2 after", "v3": "v3 after"}
    for j, k in enumerate(("before", "v2", "v3")):
        a = fig.add_subplot(gs[1, j + 1])
        im = a.imshow(R[k]["off"], cmap="magma", vmin=0, vmax=vo); a.set_xticks([]); a.set_yticks([])
        a.set_title(f"({'efg'[j]}) {names[k]}: origin offset |o − mean o|\nmedian {np.median(R[k]['off']):.4f} scene units",
                    loc="left", fontsize=10.5, color=TXT)
        fig.colorbar(im, ax=a, fraction=0.035, pad=0.02).ax.tick_params(labelsize=8)
        a = fig.add_subplot(gs[2, j + 1])
        im = a.imshow(R[k]["err"], cmap="magma", vmin=0, vmax=ve); a.set_xticks([]); a.set_yticks([])
        a.set_title(f"({'hij'[j]}) {names[k]}: direction vs best pinhole [px]\nmedian {np.median(R[k]['err']):.2f} px",
                    loc="left", fontsize=10.5, color=TXT)
        fig.colorbar(im, ax=a, fraction=0.035, pad=0.02).ax.tick_params(labelsize=8)
    # (k) depth error
    a = fig.add_subplot(gs[2, 0])
    bars(a, ["absrel", "absrel_con", "absrel_unc"], ["all pixels", "with a\ntraining match", "without"], vals,
         "(k) depth error AbsRel — essentially unchanged", fmt="{:.4f}", rot=90)
    a.set_ylim(0, 0.11)
    fig.suptitle(f"Token BA v3 vs v2 — K16, token update only after loop step 16 (no loop afterwards), RoMa; maps: frame {F}",
                 fontsize=13, color=TXT, y=0.955)
    p = f"{D3}/v3_vs_v2.png"; fig.savefig(p, dpi=105, bbox_inches="tight"); print(p)


if __name__ == "__main__":
    main()
