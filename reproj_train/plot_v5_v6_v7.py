#!/usr/bin/env python3
"""Overview v5 / v6 / v7: top two rows = eval at K64 (official rays_to_pose) vs training step, val and OOD (AbsRel / ATE / rot);
bottom row = v7 internals from diag.jsonl (three step sizes α, four routing weights λ, camera-token leak share in FA / GA).
v5's step-2000 eval file was overwritten in the requeue incident: its AbsRel / ATE come from the conversation record, rot is missing.
-> out/reproj_train/figures/v5_v6_v7.png"""
import json
import os

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = [("v5", "v5（DLT 相机，含 loc）", "#2a78d6"), ("v6", "v6（DLT 相机，无 loc，相机 token 梯度）", "#eb6834"),
        ("v7", "v7（相机头读数，λ 路由，3 个 α）", "#1a9e5a")]
V5_2000 = {"val": dict(absrel=0.0153, ate=0.0498), "ood_bf": dict(absrel=0.0207, ate=0.0902)}
plt.rcParams.update({"font.family": ["Noto Sans CJK JP", "DejaVu Sans"], "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e3", "axes.unicode_minus": False})


def evals(r):
    E = {}
    d = f"{ROOT}/out/reproj_train/{r}/evals"
    for f in sorted(os.listdir(d)):
        s = int(f[4:10])
        E[s] = json.load(open(f"{d}/{f}"))["mean"]
    return E


def roll(x, w=200):
    x = np.asarray(x, float)
    return np.array([np.nanmedian(x[max(0, i - w + 1):i + 1]) for i in range(len(x))])


def main():
    fig, ax = plt.subplots(3, 3, figsize=(18, 14))
    fig.subplots_adjust(hspace=0.42, wspace=0.25, top=0.92)
    for i, sp in enumerate(("val", "ood_bf")):
        for j, (k, t) in enumerate((("absrel", "深度 AbsRel"), ("ate", "相机 ATE"), ("rot", "相对旋转误差（°）"))):
            a = ax[i, j]
            for r, lab, col in RUNS:
                E = evals(r)
                pts = {}
                for s, e in E.items():
                    if r == "v5" and s == 2000:
                        if k in V5_2000[sp]:
                            pts[s] = V5_2000[sp][k]
                        continue
                    pts[s] = e[sp]["64"][k]
                ss = sorted(pts)
                a.plot(ss, [pts[s] for s in ss], "-o", color=col, lw=2, ms=5, label=lab)
                a.annotate(f"{pts[ss[-1]]:.4g}", (ss[-1], pts[ss[-1]]), xytext=(6, 0), textcoords="offset points", va="center",
                           fontsize=9, color="#333333")
            k0 = evals("v7")[0][sp]["0"][k]
            a.axhline(k0, color="#555555", lw=1.3, ls=":", label=f"DVLT@16（K0）{k0:.4g}")
            a.set_title(f"{'val' if sp == 'val' else 'OOD'}：K64 {t}", loc="left")
            a.set_xlabel("训练步数")
    ax[0, 0].legend(fontsize=9, frameon=False, loc="lower left")

    # v7 internals (last occurrence of every step: requeues re-run steps after the last checkpoint)
    D = {}
    for l in open(f"{ROOT}/out/reproj_train/v7/diag.jsonl"):
        d = json.loads(l)
        D[d["step"]] = d
    st = sorted(D)
    al = np.array([D[s]["alpha"] for s in st])
    lam = np.array([D[s]["lam"] for s in st])
    lf = [np.mean([c["ref_leak_fa"] for c in D[s]["calls"]]) for s in st]
    lg = [np.mean([c["ref_leak_ga"] for c in D[s]["calls"]]) for s in st]
    a = ax[2, 0]
    for q, lab, ls in ((0, "α 相机 token", "-"), (1, "α 寄存器", "--"), (2, "α patch", ":")):
        a.plot(st, al[:, q], color="#1a9e5a", lw=1.8, ls=ls, label=lab)
    a.axhline(0, color="#555555", lw=1); a.set_title("v7：三个步长 α（初始 +0.01）", loc="left"); a.legend(fontsize=9, frameon=False)
    a = ax[2, 1]
    for q, lab, col, ls in ((0, "λ_c FA（相机梯度→帧内）", "#1a9e5a", "-"), (1, "λ_d FA（深度梯度→帧内）", "#8a5cc2", "-"),
                            (2, "λ_c GA（相机梯度→全局）", "#1a9e5a", "--"), (3, "λ_d GA（深度梯度→全局）", "#8a5cc2", "--")):
        a.plot(st, lam[:, q], color=col, lw=1.8, ls=ls, label=lab)
    a.axhline(1, color="#555555", lw=1, ls=":"); a.set_title("v7：四个路由权重 λ（初始 1）", loc="left"); a.legend(fontsize=9, frameon=False)
    a = ax[2, 2]
    a.plot(st, roll(lf), color="#1a9e5a", lw=1.8, label="帧内注意力 FA")
    a.plot(st, roll(lg), color="#1a9e5a", lw=1.8, ls="--", label="全局注意力 GA")
    a.set_ylim(0, None); a.set_title("v7：patch 的注意力更新中来自相机 token 的比例", loc="left"); a.legend(fontsize=9, frameon=False)
    a.text(0.02, 0.03, "200 步滑动中位数", transform=a.transAxes, fontsize=8.5, color="#555555")
    for a in ax[2]:
        a.set_xlabel("训练步数")
    fig.suptitle("v5 / v6 / v7：上两排 = 精修 64 次后的评估（官方 rays_to_pose，越低越好），下排 = v7 内部参数", fontsize=13, x=0.01, ha="left")
    out = f"{ROOT}/out/reproj_train/figures/v5_v6_v7.png"
    fig.savefig(out, dpi=100, bbox_inches="tight"); print(out)


if __name__ == "__main__":
    main()
