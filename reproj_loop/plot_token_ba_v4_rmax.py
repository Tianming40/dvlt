#!/usr/bin/env python3
"""v4 family, K16, token update only after step 16: effect of excluding matches with |r| > 50 px (r_max) (env dvlt, CPU only).
  -> out/reproj_loop/token_ba_v4/rmax50.png"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = f"{ROOT}/out/reproj_loop/token_ba_v4"
RUNS = [("v4", "K16_start16", "#00b894", None), ("v4 + r_max 50", "K16_start16_rmax50", "#00b894", "//"),
        ("v4 + ray terms", "K16_start16_rayterms", "#f2a600", None), ("v4 + ray terms + r_max 50", "K16_start16_rmax50_rayterms", "#f2a600", "//")]
TXT, SUB, GRID, GREY = "#222222", "#6b6b6b", "#e6e6e6", "#9a9a9a"
plt.rcParams.update({"font.size": 10.5, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#bdbdbd",
                     "xtick.color": SUB, "ytick.color": SUB})


def main():
    logs = {n: json.load(open(f"{D}/{t}/log.json"))["res"]["roma"][-1] for n, t, _, _ in RUNS}
    rows = [("before (DVLT@16)", logs["v4"]["before"], GREY, None)] + [(n, logs[n]["after"], c, h) for n, _, c, h in RUNS]
    fig = plt.figure(figsize=(19, 10.5))
    gs = fig.add_gridspec(2, 4, hspace=0.5, wspace=0.3, width_ratios=[1.5, 1, 1, 1])

    def bars(a, keys, labels, title, fmt="{:.2f}", rot=0, ylim=None):
        n = len(rows); w = 0.8 / n
        for j, (lab, m, c, h) in enumerate(rows):
            for i, k in enumerate(keys):
                x = i + (j - (n - 1) / 2) * w
                a.bar(x, m[k], w * 0.9, color=c if h is None else "white", edgecolor=c, hatch=h, lw=1.4, zorder=3, label=lab if i == 0 else None)
                a.text(x, m[k] * 1.005, fmt.format(m[k]), ha="center", va="bottom", fontsize=8, rotation=rot)
        a.set_xticks(range(len(keys)), labels); a.grid(axis="y", color=GRID, zorder=0); a.set_title(title, loc="left", fontsize=11, color=TXT)
        if ylim:
            a.set_ylim(*ylim)

    a = fig.add_subplot(gs[0, 0])
    bars(a, ["train_med", "test_med", "true_med"], ["TRAINING pairs", "HELD-OUT pairs", "true error"],
         "(a) median reprojection residual [px] (rigid evaluation)\nr_max 50 (hatched) improves LESS than without", ylim=(0.9, 1.75))
    h, l = a.get_legend_handles_labels(); fig.legend(h, l, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 0.96))
    a = fig.add_subplot(gs[0, 1]); bars(a, ["absrel_con", "absrel_unc"], ["with a match", "without"], "(b) depth AbsRel", fmt="{:.4f}", rot=90, ylim=(0, 0.1))
    a = fig.add_subplot(gs[0, 2]); bars(a, ["ate"], ["ATE"], "(c) camera centres", fmt="{:.4f}", rot=90, ylim=(0, 0.013))
    a = fig.add_subplot(gs[0, 3]); bars(a, ["rot"], ["rotation [deg]"], "(d) rotation", rot=90, ylim=(0, 0.6))

    # (e) gradient check
    a = fig.add_subplot(gs[1, 0])
    for j, (n, _, c, hh) in enumerate(RUNS):
        gc = logs[n]["grad_check"]
        for i, hkey in enumerate(("gradient_h0.001", "gradient_h0.0001")):
            v = gc[hkey]["fd"] / gc[hkey]["analytic"]; x = i + (j - 1.5) * 0.2
            a.bar(x, v, 0.18, color=c if hh is None else "white", edgecolor=c, hatch=hh, lw=1.4, zorder=3)
            a.text(x, v + 0.02, f"{v:.2f}", ha="center", fontsize=8.5)
    a.axhline(1, color=TXT, ls=(0, (2, 2)), lw=1); a.set_ylim(0, 1.15); a.grid(axis="y", color=GRID, zorder=0)
    a.set_xticks([0, 1], ["h = 1e-3 |z|", "h = 1e-4 |z|"])
    a.set_title("(e) gradient check along the gradient (fd / analytic)\nr_max: the small-step linear model holds exactly", loc="left", fontsize=11, color=TXT)

    # (f)-(h) inner iterations: E before -> after the (last tried) step, accepted or rejected, excluded counts
    for j, (n, _, c, hh) in enumerate(RUNS):
        if j == 0:
            continue
        a = fig.add_subplot(gs[1, j])
        for i, it in enumerate(logs[n]["inner"]):
            acc = it["eta"] > 0
            a.plot([i, i + 0.6], [it["E0"], it["E1"]], color=c, lw=2)
            a.scatter([i + 0.6], [it["E1"]], marker="o" if acc else "X", s=70, color=c if acc else "#d6304f", zorder=4)
            why = "" if acc else ("E ↑" if it["E1"] >= it["E0"] else "excl ↑")
            a.text(i + 0.3, max(it["E0"], it["E1"]) * 1.03, f"η {it['eta']:.4f}\nexcl {it['excl0']}→{it['excl1']}" + (f"\nREJECTED: {why}" if why else ""),
                   ha="center", fontsize=8, color=TXT if acc else "#d6304f")
        a.set_xlabel("inner update (E on that update's batch)"); a.grid(color=GRID)
        a.set_ylim(0, max(it["E0"] for it in logs[n]["inner"]) * 1.35)
        a.set_title(f"({'efgh'[j]}) {n}", loc="left", fontsize=11, color=TXT)
    fig.suptitle("Token BA v4, K16, update only after step 16: excluding |r| > 50 px (the near-plane matches that carried ~100 % of the gradient)",
                 fontsize=13, color=TXT, y=0.995)
    p = f"{D}/rmax50.png"; fig.savefig(p, dpi=105, bbox_inches="tight"); print(p)


if __name__ == "__main__":
    main()
