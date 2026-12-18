#!/usr/bin/env python3
"""Training curves of v5, v6, v7 over all steps logged so far (diag.jsonl = original run cut at the continuation step + continuation;
last occurrence of every step, because requeues re-run the steps after the last checkpoint) + evals.
Losses / energies are each version's OWN training quantities (v5 / v6: DLT cameras; v7: camera head + RayLoss) -> compare shapes, not
levels.  Evals (rows 3–4) use the official rays_to_pose for all three -> directly comparable.  Dotted vertical lines: v5 / v6 continued
from their step-10000 / step-8000 snapshots after the requeue incident (fresh AdamW moments).  v5's step-2000 eval was overwritten in the
incident: AbsRel / ATE from the conversation record, rot missing.
-> out/reproj_train/figures/train_v5_v6_v7.png"""
import json
import os

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = [("v5", "v5（DLT 相机，含 loc）", "#2a78d6", 10000), ("v6", "v6（DLT 相机，无 loc，相机 token 梯度）", "#eb6834", 8000),
        ("v7", "v7（相机头读数，λ 路由，3 个 α）", "#1a9e5a", None)]
V5_2000 = {"val": dict(absrel=0.0153, ate=0.0498), "ood_bf": dict(absrel=0.0207, ate=0.0902)}
WIN = 200
plt.rcParams.update({"font.family": ["Noto Sans CJK JP", "DejaVu Sans"], "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e3", "axes.unicode_minus": False})


def roll(x, w=WIN):
    x = np.asarray(x, float)
    return np.array([np.nanmedian(x[max(0, i - w + 1):i + 1]) for i in range(len(x))])


def load(r):
    D = {}
    for l in open(f"{ROOT}/out/reproj_train/{r}/diag.jsonl"):
        d = json.loads(l)
        D[d["step"]] = d
    st = [s for s in sorted(D) if not D[s]["skipped"] and any("L_GT" in c for c in D[s]["calls"])]
    W = {s: [c for c in D[s]["calls"] if "L_GT" in c] for s in st}
    f = lambda fn: np.array([fn(s) for s in st], float)
    rp = lambda k: f(lambda s: D[s]["parts"][k] / D[s]["parts"]["start"][k] if D[s]["parts"]["start"][k] > 0 else np.nan)
    o = dict(step=np.array(st), loss=f(lambda s: D[s]["loss"]),
             ratio=f(lambda s: W[s][-1]["L_GT"] / D[s]["parts"]["start"]["L_GT"]),
             depth=rp("depth"), rot=rp("rot"), trans=rp("trans"),
             eratio=f(lambda s: D[s]["calls"][-1]["E_in"] / D[s]["calls"][0]["E_in"] if D[s]["calls"][0]["E_in"] > 0 else np.nan),
             dz=f(lambda s: np.mean([abs(c["ref_alpha"]) * c["ref_m"] for c in W[s]])),
             cos=f(lambda s: np.mean([np.sign(c["ref_alpha"]) * c["ref_cos_m"] for c in W[s]])),
             alpha=np.array([D[s]["alpha"] if isinstance(D[s]["alpha"], list) else [D[s]["alpha"]] for s in st]),
             last=max(D))
    E = {}
    for fn in sorted(os.listdir(f"{ROOT}/out/reproj_train/{r}/evals")):
        E[int(fn[4:10])] = json.load(open(f"{ROOT}/out/reproj_train/{r}/evals/{fn}"))["mean"]
    return o, E


def main():
    R = {r: load(r) for r, *_ in RUNS}
    fig, ax = plt.subplots(4, 4, figsize=(22, 18))
    fig.subplots_adjust(hspace=0.45, wspace=0.27, top=0.93)

    def cont(a):
        for r, _, col, c in RUNS:
            if c:
                a.axvline(c, color=col, lw=0.9, ls=":", alpha=0.8)

    panels = [((0, 0), "loss", "(a) 训练损失（各自的定义，只比形状）", None, False),
              ((0, 1), "ratio", "(b) 窗口末 / 窗口起点 的 L_GT（<1 = 在精修）", 1.0, False),
              ((0, 2), "eratio", "(c) 重投影能量：最后一次 / 第一次调用（各自的能量）", 1.0, False),
              ((0, 3), "cos", "(d) cos(αm, −g)：实际更新与下降方向", 0.0, False),
              ((1, 0), "depth", "(e) 深度损失：窗口均值 / 起点", 1.0, False),
              ((1, 1), "rot", "(f) 旋转损失：窗口均值 / 起点", 1.0, False),
              ((1, 2), "trans", "(g) 平移损失：窗口均值 / 起点", 1.0, False),
              ((1, 3), "dz", "(h) 每次调用的更新幅度 |α|·|m|/|z|（v7 用 α_patch）", None, True)]
    for (i, j), k, t, ref, logy in panels:
        a = ax[i, j]
        for r, lab, col, _ in RUNS:
            o = R[r][0]
            a.plot(o["step"], roll(o[k]), color=col, lw=1.5, label=lab)
        if ref is not None:
            a.axhline(ref, color="#555555", lw=1, ls=":")
        if logy:
            a.set_yscale("log")
        cont(a); a.set_title(t, loc="left", fontsize=10.5)
    ax[0, 0].legend(fontsize=9, frameon=False)
    ax[0, 0].text(0.02, 0.03, f"{WIN} 步滑动中位数；竖虚线 = v5 / v6 事故后续训起点",
                  transform=ax[0, 0].transAxes, fontsize=8.5, color="#555555")

    # (i) α
    a = ax[2, 0]
    for r, lab, col, _ in RUNS:
        o = R[r][0]
        if r == "v7":
            for q, ls, nm in ((0, "-", "α 相机 token"), (1, "--", "α 寄存器"), (2, ":", "α patch")):
                a.plot(o["step"], o["alpha"][:, q], color=col, lw=1.5, ls=ls, label=f"v7 {nm}")
        else:
            a.plot(o["step"], o["alpha"][:, 0], color=col, lw=1.5, label=f"{r} α")
    a.axhline(0, color="#555555", lw=1); cont(a); a.set_title("(i) 步长 α", loc="left", fontsize=10.5); a.legend(fontsize=8.5, frameon=False)

    # evals K64: val row 3 (j–l), OOD row 4 (n–p); (m) = progress
    spec = [("absrel", "深度 AbsRel"), ("ate", "相机 ATE"), ("rot", "相对旋转误差（°）")]
    for i, sp, tag in ((2, "val", "val"), (3, "ood_bf", "OOD")):
        for j, (k, t) in enumerate(spec):
            a = ax[i, j + 1]
            for r, lab, col, _ in RUNS:
                E = R[r][1]
                pts = {}
                for s, e in E.items():
                    if r == "v5" and s == 2000:
                        if k in V5_2000[sp]:
                            pts[s] = V5_2000[sp][k]
                        continue
                    pts[s] = e[sp]["64"][k]
                ss = sorted(pts)
                a.plot(ss, [pts[s] for s in ss], "-o", color=col, lw=1.8, ms=4.5, label=lab)
                a.annotate(f"{pts[ss[-1]]:.4g}", (ss[-1], pts[ss[-1]]), xytext=(5, 0), textcoords="offset points", va="center",
                           fontsize=8.5, color="#333333")
            k0 = R["v7"][1][0][sp]["0"][k]
            a.axhline(k0, color="#555555", lw=1.2, ls="--", label=f"DVLT@16 {k0:.4g}")
            cont(a); a.set_title(f"({'jklnop'[(i - 2) * 3 + j]}) 评估 {tag}：K64 {t}", loc="left", fontsize=10.5)
            if j == 0:
                a.legend(fontsize=8.5, frameon=False)
    a = ax[3, 0]
    for n, (r, lab, col, c) in enumerate(RUNS):
        o = R[r][0]
        a.barh(n, o["last"], color=col, height=0.55)
        a.text(o["last"], n, f"  第 {o['last']} 步" + ("（已完成）" if o["last"] >= 20000 else "（仍在训）"), va="center", fontsize=9.5)
    a.set_yticks(range(3)); a.set_yticklabels([r for r, *_ in RUNS]); a.set_xlim(0, 26000); a.grid(axis="y")
    a.set_title("(m) 目前的训练进度（共 20000 步）", loc="left", fontsize=10.5)
    for a in ax.flat:
        a.set_xlabel("训练步数")
    fig.suptitle("v5 / v6 / v7 训练过程（目前已有的全部步数）：(a)–(i) 训练日志，(j)–(p) 评估（精修 64 次，官方 rays_to_pose，越低越好）",
                 fontsize=13, x=0.01, ha="left")
    out = f"{ROOT}/out/reproj_train/figures/train_v5_v6_v7.png"
    fig.savefig(out, dpi=95, bbox_inches="tight"); print(out)


if __name__ == "__main__":
    main()
