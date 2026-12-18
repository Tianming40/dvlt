#!/usr/bin/env python3
"""Line plots over the loop step: token BA v4 (patch-local camera + ray terms + r_max 50 + geometric acceptance), injection from
step 4 at every step, vs no injection and vs v2 (rigid camera).  Sawtooth = before -> after the update at each step.
  -> out/reproj_loop/token_ba_v4/steps_K16.png, steps_K64.png   (env dvlt)"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
O = f"{ROOT}/out/reproj_loop"
TXT, SUB, GRID = "#222222", "#6b6b6b", "#e6e6e6"
MET = [("train_med", "residual, TRAINING pairs [px]"), ("test_med", "residual, HELD-OUT pairs [px]"), ("true_med", "true error (held-out vs GT) [px]"),
       ("absrel_con", "AbsRel, pixels with a match"), ("absrel_unc", "AbsRel, pixels without a match"), ("ate", "ATE (camera centres)"),
       ("rot", "rotation error [deg]"), ("fit_err", "pinhole fit error of the rays [px]")]
EXPL = dict(test_med=0.19, true_med=0.26, ate=0.0025, rot=0.065)
plt.rcParams.update({"font.size": 10.5, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#bdbdbd",
                     "xtick.color": SUB, "ytick.color": SUB})


def series(log, key):
    xs, ys = [], []
    for r in log:
        if key not in r["before"]:
            return [], []
        xs.append(r["step"]); ys.append(r["before"][key])
        if "after" in r:
            xs.append(r["step"] + 0.45); ys.append(r["after"][key])
    return xs, ys


def main():
    import sys
    Ks = [int(k) for k in sys.argv[1:]] or [16, 64]
    for K in Ks:
        v4 = json.load(open(f"{O}/token_ba_v4/K{K}_start4_rmax50_geoacc_rayterms/log.json"))["res"]
        v2 = json.load(open(f"{O}/token_ba_v2/K{K}/log.json"))["res"]
        lines = [("no injection", v4["none"], "#6b6b6b", "-", 2.4), ("v2: rigid camera (detached)", v2["roma"], "#257de0", "-", 1.2),
                 ("v4: patch-local camera + ray terms + r_max 50", v4["roma"], "#f2a600", "-", 1.8)]
        p6 = f"{O}/token_ba_v6/K{K}_start4_rmax50/log.json"
        if os.path.exists(p6) and "roma" in json.load(open(p6))["res"]:
            lines.append(("v6: rigid cameras extracted differentiably (rig) + r_max 50", json.load(open(p6))["res"]["roma"], "#d6304f", "-", 2.0))
        fig, ax = plt.subplots(2, 4, figsize=(21, 9.5))
        for i, (key, lab) in enumerate(MET):
            a = ax.ravel()[i]
            for name, log, c, ls, lw in lines:
                xs, ys = series(log, key)
                if xs:
                    a.plot(xs, ys, color=c, ls=ls, lw=lw, label=name)
            if K == 16 and key in EXPL:
                a.axhline(EXPL[key], color=TXT, ls=(0, (2, 3)), lw=1); a.text(1, EXPL[key], "explicit BA end", color=SUB, fontsize=9, va="bottom")
            a.set_yscale("log"); a.set_xlabel("loop step"); a.grid(color=GRID, which="both", lw=0.6)
            a.set_title(lab, loc="left", fontsize=11, color=TXT)
            if K == 16:
                a.set_xlim(3, 16.6)
                b = v4["none"][-1]["before"][key]; f = v4["roma"][-1]["after"][key]
                txt = f"step 16: none {b:.3g} | v4 {f:.3g} ({(f - b) / b:+.0%})"
                if len(lines) > 3:
                    f6 = lines[3][1][-1]["after"][key]; txt += f" | v6 {f6:.3g} ({(f6 - b) / b:+.0%})"
                a.text(0.98, 0.95, txt, transform=a.transAxes, ha="right", va="top", fontsize=9, color=TXT, bbox=dict(fc="white", ec="none", alpha=0.8))
        h, l = ax[0, 0].get_legend_handles_labels()
        fig.legend(h, l, loc="upper center", ncol=4, frameon=False, fontsize=11, bbox_to_anchor=(0.5, 0.955))
        fig.suptitle(f"Token BA over the loop, K{K}, RoMa, injection at every step from step 4 (sawtooth = before → after the token update)",
                     fontsize=13, color=TXT, y=0.995)
        fig.tight_layout(rect=(0, 0, 1, 0.93))
        p = f"{O}/token_ba_v4/steps_K{K}.png"; fig.savefig(p, dpi=105); plt.close(fig); print(p)


if __name__ == "__main__":
    main()
