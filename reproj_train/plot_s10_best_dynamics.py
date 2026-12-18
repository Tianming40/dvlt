#!/usr/bin/env python3
"""s10, the three best.pt (v5 step 12000, v6 14000, v7 16000), RoMa, refiner calls 1..128 after DVLT@16: what the refiner DOES per call.
(a) per-call update |α|·|m|/|z| (v7: α_patch), (b) cos(αm, −g) of the actual update, (c) E_in per call relative to the first call
(each version's own energy), (d) v7: official rays_to_pose vs camera-head read-out (ATE and rot, relative to K0) — the read-out split.
Reads out/reproj_train/eval_v5_s10/{v5_step012000,v6_step014000,v7_step016000}/result.json -> out/reproj_train/figures/s10_best_dynamics.png"""
import json
import os

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = [("v5_step012000", "v5 best（第 12000 步）", "#2a78d6"), ("v6_step014000", "v6 best（第 14000 步）", "#eb6834"),
        ("v7_step016000", "v7 best（第 16000 步）", "#1a9e5a")]
plt.rcParams.update({"font.family": ["Noto Sans CJK JP", "DejaVu Sans"], "font.size": 10.5, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e3", "axes.unicode_minus": False})


def main():
    R = {c: json.load(open(f"{ROOT}/out/reproj_train/eval_v5_s10/{c}/result.json")) for c, *_ in RUNS}
    fig, ax = plt.subplots(2, 3, figsize=(19, 10.5))
    fig.subplots_adjust(hspace=0.38, wspace=0.26, top=0.9)
    k = np.arange(1, 129)
    for c, lab, col in RUNS:
        cl = R[c]["calls"]
        dz = [abs(x["ref_alpha"]) * x["ref_m"] for x in cl]
        ax[0, 0].plot(k, dz, color=col, lw=1.8, label=lab)
        ax[0, 1].plot(k, [np.sign(x["ref_alpha"]) * x["ref_cos_m"] for x in cl], color=col, lw=1.5, label=lab)
        e = np.array([x["E_in"] for x in cl])
        ax[0, 2].plot(k, e / e[0], color=col, lw=1.8, label=lab)
        ax[0, 0].annotate(f"{dz[-1]:.1e}", (128, dz[-1]), xytext=(5, 0), textcoords="offset points", va="center", fontsize=9)
    ax[0, 0].set_yscale("log"); ax[0, 0].set_title("(a) 每次调用的更新幅度 |α|·|m|/|z|", loc="left")
    ax[0, 1].axhline(0, color="#555555", lw=1, ls=":"); ax[0, 1].set_title("(b) cos(αm, −g)：更新与能量下降方向的夹角余弦", loc="left")
    ax[0, 2].axhline(1, color="#555555", lw=1, ls=":"); ax[0, 2].set_title("(c) 输入能量 E_in / 第 1 次调用（各自的能量）", loc="left")
    ax[0, 0].legend(fontsize=9.5, frameon=False)

    # (d–f) official vs head read-out, v7; official for v5 / v6 as reference
    v7 = R["v7_step016000"]["res"]
    Ks = sorted(int(x) for x in v7)
    for a, key, hkey, t in ((ax[1, 0], "ate", "h_ate", "(d) 相机 ATE"), (ax[1, 1], "rot", "h_rot", "(e) 相对旋转误差（°）")):
        for c, lab, col in RUNS[:2]:
            r = R[c]["res"]
            a.plot(Ks, [r[str(K)][key] for K in Ks], "-o", color=col, lw=1.4, ms=3.5, alpha=0.55, label=f"{lab}：官方读数")
        a.plot(Ks, [v7[str(K)][key] for K in Ks], "-o", color="#1a9e5a", lw=2, ms=5, label="v7：官方读数（射线 → rays_to_pose）")
        a.plot(Ks, [v7[str(K)][hkey] for K in Ks], "--s", color="#1a9e5a", lw=2, ms=5, label="v7：相机头读数（训练和能量用的）")
        a.axhline(v7["0"][key], color="#555555", lw=1.2, ls=":", label=f"DVLT@16 官方 {v7['0'][key]:.4g}")
        a.set_title(t + "：v7 两种读数分裂", loc="left"); a.set_xticks(range(0, 129, 16))
        a.set_ylim(0, None if key == "rot" else 0.03)
    ax[1, 0].legend(fontsize=8.5, frameon=False, loc="upper right")
    a = ax[1, 2]
    for c, lab, col in RUNS:
        r = R[c]["res"]
        a.plot(Ks, [r[str(K)]["absrel"] for K in Ks], "-o", color=col, lw=1.8, ms=4.5, label=lab)
    a.axhline(v7["0"]["absrel"], color="#555555", lw=1.2, ls=":", label=f"DVLT@16 {v7['0']['absrel']:.4g}")
    a.set_title("(f) 深度 AbsRel", loc="left"); a.set_xticks(range(0, 129, 16)); a.legend(fontsize=9, frameon=False)
    for a in ax.flat:
        a.set_xlabel("精修器调用次数 K（在 DVLT 16 步之后）")
    fig.suptitle("s10（27 帧，RoMa）：三个 best.pt 每次调用在做什么。上排 = 更新幅度 / 方向 / 能量；下排 = 误差，v7 的官方读数与相机头读数对比",
                 fontsize=13, x=0.01, ha="left")
    out = f"{ROOT}/out/reproj_train/figures/s10_best_dynamics.png"
    fig.savefig(out, dpi=100, bbox_inches="tight"); print(out)


if __name__ == "__main__":
    main()
