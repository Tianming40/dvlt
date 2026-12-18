#!/usr/bin/env python3
"""v7 training curves (out/reproj_train/v7/diag.jsonl, last occurrence of every step — requeues re-ran steps after the last checkpoint)
+ evals.  Row 1: loss, window end / start L_GT, per-part window mean / start (depth, rot, trans, focal, ray), E_in last / first call.
Row 2: three step sizes α, four routing weights λ, per-call update |Δz|/|z| (patch / camera token), cos(αm, −g).
Row 3: leak share (camera-token value in the patch attention message), eval K64 val / OOD: AbsRel, ATE, rot (official rays_to_pose).
-> out/reproj_train/figures/train_v7.png"""
import json
import os

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WIN = 200
G, P = "#1a9e5a", "#8a5cc2"
plt.rcParams.update({"font.family": ["Noto Sans CJK JP", "DejaVu Sans"], "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e3", "axes.unicode_minus": False})


def roll(x, w=WIN):
    x = np.asarray(x, float)
    return np.array([np.nanmedian(x[max(0, i - w + 1):i + 1]) for i in range(len(x))])


def main():
    D = {}
    for l in open(f"{ROOT}/out/reproj_train/v7/diag.jsonl"):
        d = json.loads(l)
        D[d["step"]] = d
    st = [s for s in sorted(D) if not D[s]["skipped"] and any("L_GT" in c for c in D[s]["calls"])]
    W = {s: [c for c in D[s]["calls"] if "L_GT" in c] for s in st}
    x = np.array(st)
    f = lambda fn: np.array([fn(s) for s in st], float)
    loss = f(lambda s: D[s]["loss"])
    ratio = f(lambda s: W[s][-1]["L_GT"] / D[s]["parts"]["start"]["L_GT"])
    parts = {k: f(lambda s, k=k: D[s]["parts"][k] / D[s]["parts"]["start"][k] if D[s]["parts"]["start"][k] > 0 else np.nan)
             for k in ("depth", "rot", "trans", "focal", "ray")}
    e_ratio = f(lambda s: D[s]["calls"][-1]["E_in"] / D[s]["calls"][0]["E_in"] if D[s]["calls"][0]["E_in"] > 0 else np.nan)
    al = np.array([D[s]["alpha"] for s in st]); lam = np.array([D[s]["lam"] for s in st])
    dzp = f(lambda s: np.mean([c["ref_dz_patch"] for c in W[s]])); dzc = f(lambda s: np.mean([c["ref_dz_cam"] for c in W[s]]))
    cos = f(lambda s: np.mean([np.sign(c["ref_alpha"]) * c["ref_cos_m"] for c in W[s]]))
    lf = f(lambda s: np.mean([c["ref_leak_fa"] for c in W[s]])); lg = f(lambda s: np.mean([c["ref_leak_ga"] for c in W[s]]))
    skipped = sum(D[s]["skipped"] for s in D)

    fig, ax = plt.subplots(3, 4, figsize=(22, 14))
    fig.subplots_adjust(hspace=0.42, wspace=0.27, top=0.92)
    a = ax[0, 0]; a.plot(x, roll(loss), color=G, lw=1.6); a.set_title("(a) 训练损失（窗口 8 次调用的 L_GT 均值）", loc="left")
    a.text(0.02, 0.03, f"{WIN} 步滑动中位数；跳过的尖峰步 {skipped} 个", transform=a.transAxes, fontsize=8.5, color="#555555")
    a = ax[0, 1]; a.plot(x, roll(ratio), color=G, lw=1.6); a.axhline(1, color="#555555", lw=1, ls=":")
    a.set_title("(b) 窗口末 / 窗口起点 的 L_GT（<1 = 在精修）", loc="left")
    a = ax[0, 2]
    for k, col, ls in (("depth", P, "-"), ("rot", G, "-"), ("trans", G, "--"), ("focal", "#999999", ":"), ("ray", "#2a78d6", "-")):
        a.plot(x, roll(parts[k]), color=col, lw=1.6, ls=ls, label={"depth": "深度", "rot": "旋转", "trans": "平移", "focal": "焦距",
                                                                    "ray": "射线 RayLoss"}[k])
    a.axhline(1, color="#555555", lw=1, ls=":"); a.legend(fontsize=9, frameon=False)
    a.set_title("(c) 各损失项：窗口均值 / 窗口起点", loc="left")
    a = ax[0, 3]; a.plot(x, roll(e_ratio), color=G, lw=1.6); a.axhline(1, color="#555555", lw=1, ls=":")
    a.set_title("(d) 重投影能量 E_in：最后一次 / 第一次调用", loc="left")

    a = ax[1, 0]
    for q, lab, ls in ((0, "α 相机 token", "-"), (1, "α 寄存器", "--"), (2, "α patch", ":")):
        a.plot(x, al[:, q], color=G, lw=1.8, ls=ls, label=lab)
    a.axhline(0, color="#555555", lw=1); a.set_title("(e) 三个步长 α（初始 +0.01）", loc="left"); a.legend(fontsize=9, frameon=False)
    a = ax[1, 1]
    for q, lab, col, ls in ((0, "λ_c FA（相机梯度→帧内）", G, "-"), (1, "λ_d FA（深度梯度→帧内）", P, "-"),
                            (2, "λ_c GA（相机梯度→全局）", G, "--"), (3, "λ_d GA（深度梯度→全局）", P, "--")):
        a.plot(x, lam[:, q], color=col, lw=1.8, ls=ls, label=lab)
    a.axhline(1, color="#555555", lw=1, ls=":"); a.set_title("(f) 四个路由权重 λ（初始 1）", loc="left"); a.legend(fontsize=9, frameon=False)
    a = ax[1, 2]
    a.plot(x, roll(dzp), color=G, lw=1.6, label="patch"); a.plot(x, roll(dzc), color=G, lw=1.6, ls="--", label="相机 token")
    a.set_yscale("log"); a.set_title("(g) 每次调用的更新幅度 |Δz|/|z|", loc="left"); a.legend(fontsize=9, frameon=False)
    a = ax[1, 3]; a.plot(x, roll(cos), color=G, lw=1.6); a.axhline(0, color="#555555", lw=1, ls=":")
    a.set_title("(h) cos(αm, −g)：实际更新与下降方向（已计入 α 的符号）", loc="left")

    a = ax[2, 0]
    a.plot(x, roll(lf), color=G, lw=1.6, label="帧内注意力 FA"); a.plot(x, roll(lg), color=G, lw=1.6, ls="--", label="全局注意力 GA")
    a.set_ylim(0, None); a.set_title("(i) patch 注意力更新中来自相机 token 的比例", loc="left"); a.legend(fontsize=9, frameon=False)
    E = {}
    for fn in sorted(os.listdir(f"{ROOT}/out/reproj_train/v7/evals")):
        E[int(fn[4:10])] = json.load(open(f"{ROOT}/out/reproj_train/v7/evals/{fn}"))["mean"]
    es = sorted(E)
    for a, k, t in ((ax[2, 1], "absrel", "(j) 评估 K64 深度 AbsRel"), (ax[2, 2], "ate", "(k) 评估 K64 相机 ATE"),
                    (ax[2, 3], "rot", "(l) 评估 K64 相对旋转误差（°）")):
        for sp, lab, ls in (("val", "val", "-"), ("ood_bf", "OOD", "--")):
            v = [E[s][sp]["64"][k] for s in es]
            a.plot(es, v, "o" + ls, color=G, lw=1.8, ms=5, label=f"{lab}（K64）")
            a.axhline(E[es[0]][sp]["0"][k], color="#555555", lw=1.1, ls=ls if ls == "--" else ":", label=f"{lab} DVLT@16 {E[es[0]][sp]['0'][k]:.4g}")
            kb = es[int(np.argmin(v))]
            a.annotate(f"最低 {min(v):.4g}（第 {kb} 步）", (kb, min(v)), xytext=(0, -14), textcoords="offset points", ha="center",
                       fontsize=8.5, color="#333333")
        a.set_title(t, loc="left"); a.legend(fontsize=8.5, frameon=False)
    for a in ax.flat:
        a.set_xlabel("训练步数")
    fig.suptitle("v7 训练过程（相机头读数，λ 路由，3 个 α；20000 步）：第一、二排为训练日志，第三排 (j)–(l) 为评估（官方 rays_to_pose）",
                 fontsize=13, x=0.01, ha="left")
    out = f"{ROOT}/out/reproj_train/figures/train_v7.png"
    fig.savefig(out, dpi=100, bbox_inches="tight"); print(out)


if __name__ == "__main__":
    main()
