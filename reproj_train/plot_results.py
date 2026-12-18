#!/usr/bin/env python3
"""Residual-driven loop (lora_res) vs the no-residual control (lora_nores): metrics vs number of calls K at the end of training,
and over training at K16 / K24; baselines DVLT schedule K16 (camera head + depth) and the untrained constant-gate loop.
  -> out/reproj_train/compare.png"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
O = f"{ROOT}/out/reproj_train"
MET = [("absrel", "depth AbsRel"), ("ate", "ATE (camera head centres)"), ("rot", "rotation error [deg]"), ("res_med", "reprojection residual [px]")]
TXT, SUB, GRID = "#222222", "#6b6b6b", "#e6e6e6"
C_RES, C_NO, C_UN = "#f47230", "#257de0", "#9a9a9a"
plt.rcParams.update({"font.size": 10.5, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#bdbdbd",
                     "xtick.color": SUB, "ytick.color": SUB})


def main():
    R = json.load(open(f"{O}/lora_res/log.json")); N = json.load(open(f"{O}/lora_nores/log.json"))
    fig, ax = plt.subplots(3, 4, figsize=(21, 13.5))
    for row, sp in enumerate(("val", "ood_bf")):
        base, un = R["baseline"][sp]["dvlt_K16"], R["baseline"][sp]["untrained"]
        fr, fn = R["log"][-1]["eval"][sp], N["log"][-1]["eval"][sp]
        Ks = sorted(int(k) for k in fr)
        for j, (key, lab) in enumerate(MET):
            a = ax[row, j]
            a.plot(Ks, [un[str(k)][key] for k in Ks], color=C_UN, lw=1.5, ls=":", marker="o", ms=3, label="untrained constant-gate loop")
            a.plot(Ks, [fn[str(k)][key] for k in Ks], color=C_NO, lw=2, marker="o", ms=4, label="trained, NO residual (h = 0)")
            a.plot(Ks, [fr[str(k)][key] for k in Ks], color=C_RES, lw=2.4, marker="o", ms=4, label="trained, WITH residual")
            a.axhline(base[key], color=TXT, ls=(0, (3, 3)), lw=1.2, label="DVLT schedule K16 (head + depth)")
            a.axvspan(8, 24, color="#f2f2f2", zorder=0)
            a.set_xscale("log", base=2); a.set_xticks(Ks, [str(k) for k in Ks]); a.set_yscale("log")
            a.set_xlabel("number of calls K (grey band: K range seen in training)"); a.grid(color=GRID, which="both", lw=0.6)
            a.set_title(f"{'ScanNet val (20 unseen rooms)' if sp == 'val' else 'BundleFusion (OOD, 32 clips)'}: {lab}", loc="left", fontsize=10.5, color=TXT)
    h, l = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, frameon=False, fontsize=11, bbox_to_anchor=(0.5, 0.965))
    # row 3: over training (val), K16 and K24
    steps = [e["step"] for e in R["log"]]
    for j, (key, lab) in enumerate(MET):
        a = ax[2, j]
        for K, ls in ((16, "-"), (24, "--")):
            a.plot(steps, [e["eval"]["val"][str(K)][key] for e in N["log"]], color=C_NO, lw=1.8, ls=ls, marker="o", ms=3, label=f"no residual, K{K}")
            a.plot(steps, [e["eval"]["val"][str(K)][key] for e in R["log"]], color=C_RES, lw=2.2, ls=ls, marker="o", ms=3, label=f"with residual, K{K}")
        a.axhline(R["baseline"]["val"]["dvlt_K16"][key], color=TXT, ls=(0, (3, 3)), lw=1.2)
        a.set_xlabel("training step"); a.grid(color=GRID, lw=0.6)
        a.set_title(f"ScanNet val over training: {lab}", loc="left", fontsize=10.5, color=TXT)
        if j == 0:
            a.legend(frameon=False, fontsize=9)
    fig.suptitle("Residual-driven stationary DVLT loop (LoRA on global attention + U_θ + constant gates + RMS), GT matches, 6000 steps — "
                 "with vs without the residual", fontsize=13, color=TXT, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.945))
    p = f"{O}/compare.png"; fig.savefig(p, dpi=100); print(p)


if __name__ == "__main__":
    main()
