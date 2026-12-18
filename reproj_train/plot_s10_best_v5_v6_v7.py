#!/usr/bin/env python3
"""s10 error curves: DVLT@16 vs the best.pt of v5 (step 12000), v6 (14000), v7 (16000), refiner calls K = 0..128
after DVLT@16 (RoMa, official rays_to_pose).  Reads out/reproj_train/eval_v5_s10/{v5_step012000,v6_step014000,v7_step016000}/result.json.
-> out/reproj_train/figures/s10_best_v5_v6_v7.png"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = [("v5_step012000", "v5 best（第 12000 步，含 loc 分支）", "#2a78d6"), ("v6_step014000", "v6 best（第 14000 步，无 loc + 相机 token 梯度）", "#eb6834"),
        ("v7_step016000", "v7 best（第 16000 步，相机头读数）", "#1a9e5a")]
BA = dict(absrel=0.0256, ate=0.0025, rot=0.065)
plt.rcParams.update({"font.family": ["Noto Sans CJK JP", "DejaVu Sans"], "font.size": 11, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e3", "axes.unicode_minus": False})


def main():
    R = {c: json.load(open(f"{ROOT}/out/reproj_train/eval_v5_s10/{c}/result.json"))["res"] for c, _, _ in RUNS}
    fig, ax = plt.subplots(2, 4, figsize=(21, 9.5), gridspec_kw=dict(height_ratios=[1, 1]))
    fig.subplots_adjust(wspace=0.28, hspace=0.38, top=0.88)
    spec = [("absrel", "深度 AbsRel", True), ("ate", "相机 ATE", True), ("rot", "相对旋转误差（°）", True), ("E_held", "留出匹配能量 E_held", False)]
    for j, (k, t, has_ba) in enumerate(spec):
        k0 = R[RUNS[0][0]]["0"][k]
        for row in (0, 1):
            a = ax[row, j]
            for c, lab, col in RUNS:
                if row == 1 and c.startswith("v5"):
                    continue                                  # bottom row: v6 / v7 only (v5 overshoots), zoomed
                Ks = sorted(int(x) for x in R[c])
                v = [R[c][str(K)][k] for K in Ks]
                a.plot(Ks, v, "-o", color=col, lw=2, ms=5, label=lab)
                a.annotate(f"{v[-1]:.4g}", (Ks[-1], v[-1]), xytext=(6, 0), textcoords="offset points", va="center", fontsize=9)
            a.axhline(k0, color="#555555", lw=1.5, ls=":", label=f"DVLT@16（K0）{k0:.4g}")
            if has_ba and row == 0:
                a.axhline(BA[k], color="#222222", lw=1.2, ls="--", label=f"显式 BA（从 z16）{BA[k]:.4g}")
            a.set_xticks(range(0, 129, 16)); a.set_xlabel("精修器调用次数 K（在 DVLT 16 步之后）")
            a.set_title(t + ("" if row == 0 else "（只看 v6 / v7，放大）"), loc="left")
            if row == 0:
                a.set_ylim(bottom=0)
            if row == 1:
                for c, _, col in RUNS[1:]:
                    Kb = min(R[c], key=lambda x: R[c][x][k])
                    a.annotate(f"最低 {R[c][Kb][k]:.4g}（K{Kb}）", (int(Kb), R[c][Kb][k]), xytext=(0, 12), textcoords="offset points",
                               ha="center", fontsize=9, color=col)
    ax[0, 0].legend(fontsize=9, frameon=False, loc="lower right")
    ax[1, 0].legend(fontsize=9, frameon=False, loc="upper left")
    fig.suptitle("s10（27 帧，RoMa 匹配，官方 rays_to_pose 相机）：DVLT@16 与 v5 / v6 / v7 的 best.pt 精修到 128 次调用，越低越好。"
                 "下排只画 v6 / v7 并放大纵轴。E_held：v5 / v6 用 DLT 相机，v7 用相机头相机（各自训练时的能量）", fontsize=13, x=0.01, ha="left")
    out = f"{ROOT}/out/reproj_train/figures/s10_best_v5_v6_v7.png"
    fig.savefig(out, dpi=105, bbox_inches="tight"); print(out)


if __name__ == "__main__":
    main()
