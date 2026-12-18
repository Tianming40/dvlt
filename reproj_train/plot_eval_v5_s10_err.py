#!/usr/bin/env python3
"""Plain error curves of the v5 refiner on s10: AbsRel / ATE / rotation vs refiner calls K (K0 = DVLT@16), snapshots step 6000 / 8000,
with DVLT@16 and explicit BA from z16 as references.  Reads out/reproj_train/eval_v5_s10/step00{6,8}000/result.json.
-> out/reproj_train/figures/v5_s10_err.png"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CK = [("step006000", "精修器 第 6000 步", "#2a78d6"), ("step008000", "精修器 第 8000 步", "#eb6834")]
BA = dict(absrel=0.0256, ate=0.0025, rot=0.065)
plt.rcParams.update({"font.family": ["Noto Sans CJK JP", "DejaVu Sans"], "font.size": 11, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e3", "axes.unicode_minus": False})


def main():
    R = {c: json.load(open(f"{ROOT}/out/reproj_train/eval_v5_s10/{c}/result.json"))["res"] for c, _, _ in CK}
    fig, ax = plt.subplots(1, 3, figsize=(17, 5.2))
    fig.subplots_adjust(wspace=0.25, top=0.82)
    for a, k, t in zip(ax, ("absrel", "ate", "rot"), ("深度 AbsRel", "相机 ATE", "相对旋转误差（°）")):
        k0 = R[CK[0][0]]["0"][k]
        ends = sorted((R[c][max(R[c], key=int)][k], c) for c, _, _ in CK)
        dy = {c: (-7 if i == 0 else 7) for i, (_, c) in enumerate(ends)}
        for c, lab, col in CK:
            Ks = sorted(int(x) for x in R[c])
            v = [R[c][str(K)][k] for K in Ks]
            a.plot(Ks, v, "-o", color=col, lw=2, ms=5, label=lab)
            a.annotate(f"{v[-1]:.4g}", (Ks[-1], v[-1]), xytext=(6, dy[c]), textcoords="offset points", va="center", fontsize=9)
        a.axhline(k0, color="#555555", lw=1.5, ls=":", label=f"DVLT@16（K0）{k0:.4g}")
        a.axhline(BA[k], color="#222222", lw=1.2, ls="--", label=f"显式 BA（从 z16）{BA[k]:.4g}")
        a.set_xlabel("精修器调用次数 K（在 DVLT 16 步之后）"); a.set_title(t, loc="left")
        a.set_ylim(bottom=0); a.set_xticks(range(0, 129, 16))
    ax[0].legend(fontsize=9.5, frameon=False, loc="lower right")
    fig.suptitle("s10（27 帧，RoMa 匹配，官方 rays_to_pose 相机）：v5 精修器各档误差，越低越好", fontsize=13, x=0.01, ha="left")
    out = f"{ROOT}/out/reproj_train/figures/v5_s10_err.png"
    fig.savefig(out, dpi=110, bbox_inches="tight"); print(out)


if __name__ == "__main__":
    main()
