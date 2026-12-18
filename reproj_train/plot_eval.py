#!/usr/bin/env python3
"""Plot out/reproj_train/eval/eval.json (evaluate.py): metrics vs K for the residual model and the h = 0 control on ScanNet val,
BundleFusion and s10 (real RoMa matches), cameras fitted to the rays (solid) and from the camera head (dashed); DVLT schedule K16
as horizontal lines; for s10 also the untrained constant-gate loop (token_ba_v5 'none', no RMS, no training) for reference.
  -> out/reproj_train/eval/eval.png"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
E = json.load(open(f"{ROOT}/out/reproj_train/eval/eval.json"))
TXT, SUB, GRID = "#222222", "#6b6b6b", "#e6e6e6"
C = {"lora_res": "#f47230", "lora_nores": "#257de0"}
LAB = {"lora_res": "trained WITH residual", "lora_nores": "trained, NO residual (h = 0)"}
plt.rcParams.update({"font.size": 10.5, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#bdbdbd",
                     "xtick.color": SUB, "ytick.color": SUB})
COLS = [("absrel", None, "depth AbsRel"), ("ate_rays", "ate", "ATE (solid: rays, dashed: head)"),
        ("rot_rays", "rot", "rotation error [deg] (solid: rays, dashed: head)"), ("res_med", None, "reprojection residual [px]")]
ROWS = [("val", "ScanNet val (20 clips, 8 frames, GT matches)"), ("ood_bf", "BundleFusion OOD (32 clips, 8 frames, GT matches)"),
        ("s10_roma", "s10 ScanNet++ (27 frames, real RoMa matches)")]


def main():
    v5 = None
    p5 = f"{ROOT}/out/reproj_loop/token_ba_v5/K0_stat128/log.json"
    if os.path.exists(p5):
        v5 = json.load(open(p5))["res"]["none"][16]["before"]        # call 16 of the untrained constant-gate loop on s10
    fig, ax = plt.subplots(3, 4, figsize=(21, 13))
    for i, (sp, title) in enumerate(ROWS):
        d = E[sp]; b = d["dvlt_K16"]
        for j, (key, key2, lab) in enumerate(COLS):
            a = ax[i, j]
            for run in ("lora_nores", "lora_res"):
                Ks = sorted(int(k) for k in d[run])
                a.plot(Ks, [d[run][str(k)][key] for k in Ks], color=C[run], lw=2.2, marker="o", ms=4, label=LAB[run])
                if key2:
                    a.plot(Ks, [d[run][str(k)][key2] for k in Ks], color=C[run], lw=1.2, ls="--", marker="o", ms=2.5)
            a.axhline(b[key], color=TXT, lw=1.3, ls=(0, (4, 2)), label="DVLT schedule K16 (rays)" if key2 else "DVLT schedule K16")
            if key2:
                a.axhline(b[key2], color=SUB, lw=1.0, ls=(0, (1, 2)), label="DVLT schedule K16 (head)")
            if sp == "s10_roma" and v5 is not None:
                vv = {"absrel": v5["absrel"], "ate_rays": v5["ate"], "rot_rays": v5["rot"]}.get(key)
                if vv is not None:
                    a.scatter([16], [vv], marker="*", s=180, color="#00b894", zorder=5, label="untrained constant-gate loop, call 16 (v5, no RMS)")
            a.axvspan(8, 24, color="#f4f4f4", zorder=0)
            a.set_xscale("log", base=2); a.set_xticks(Ks, [str(k) for k in Ks]); a.set_yscale("log")
            a.grid(color=GRID, which="both", lw=0.6); a.set_xlabel("number of calls K (grey: trained K range)")
            a.set_title(f"{title}\n{lab}", loc="left", fontsize=10, color=TXT)
    h, l = ax[2, 0].get_legend_handles_labels()
    h2, l2 = ax[2, 1].get_legend_handles_labels()
    for hh, ll in zip(h2, l2):
        if ll not in l:
            h.append(hh); l.append(ll)
    fig.legend(h, l, loc="upper center", ncol=3, frameon=False, fontsize=10.5, bbox_to_anchor=(0.5, 0.975))
    fig.suptitle("Evaluation of the trained loops (train v1): fine on the training distribution, fails on s10", fontsize=13, color=TXT, y=0.998)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    p = f"{ROOT}/out/reproj_train/eval/eval.png"; fig.savefig(p, dpi=100); print(p)


if __name__ == "__main__":
    main()
