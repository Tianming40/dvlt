#!/usr/bin/env python3
"""Diagnosis of train v4 from out/reproj_train/v4/diag.jsonl (no new runs).
(a) training curves over steps, (b) per-call held-out energy and (c) per-call |Δz|/|z| for three phases (clips with K ≥ 48),
(d) share of calls that RAISE the held-out energy, (e) branch sizes, (f) loss by K.  -> out/reproj_train/figures/v4_diag.png"""
import json
import os

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
plt.rcParams.update({"font.family": ["Noto Sans CJK JP", "DejaVu Sans"], "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25, "axes.unicode_minus": False})
C = ["#257de0", "#f47230", "#00b894"]                       # validated categorical slots 1–3 (phases)
PH = [(1001, 1500, "第 1001–1500 步（最好）"), (2001, 2500, "第 2001–2500 步"), (3001, 10 ** 9, "第 3001 步以后（现在）")]


def main():
    D = {}
    for l in open(f"{ROOT}/out/reproj_train/v4/diag.jsonl"):
        r = json.loads(l); D[r["step"]] = r                    # last record per step (re-runs after resume)
    R = [D[k] for k in sorted(D) if not D[k]["skipped"]]
    last = R[-1]["step"]
    sel = lambda a, b: [r for r in R if a <= r["step"] <= b]

    fig = plt.figure(figsize=(16.5, 9.5))
    gs = fig.add_gridspec(2, 3, hspace=0.38, wspace=0.48)

    # (a) training curves
    ax = fig.add_subplot(gs[0, 0])
    st = np.array([r["step"] for r in R])
    sm = lambda v, w=100: np.convolve(v, np.ones(w) / w, mode="valid")
    Eh = np.array([r["calls"][-1]["E_held"] for r in R]); dz = np.array([r["calls"][-1]["dz_ratio_med"] for r in R])
    l1, = ax.plot(st[99:], sm(Eh), color=C[0], label="末次调用留出能量（滑动 100 步）")
    ax.set_ylabel("留出能量（平均 Huber）"); ax.set_xlabel("训练步")
    ax2 = ax.twinx(); ax2.spines["right"].set_visible(True)
    l2, = ax2.plot(st[99:], 100 * sm(dz), color=C[1], label="末次调用 |Δz|/|z| (%)")
    ax2.set_ylabel("|Δz|/|z| (%)"); ax2.grid(False)
    for a, b, _ in PH:
        ax.axvspan(a, min(b, last), color="0.85", alpha=0.35, lw=0)
    ax.legend(handles=[l1, l2], loc="upper right", fontsize=8.5, frameon=False)
    ax.set_title("(a) 训练过程：能量先降后回升，修正量一直变大", fontsize=11, loc="left")

    calls = np.arange(1, 49)
    # (b) per-call held-out energy
    ax = fig.add_subplot(gs[0, 1])
    for (a, b, nm), c in zip(PH, C):
        w = [r for r in sel(a, b) if r["K"] >= 48]
        prof = [np.median([r["calls"][k - 1]["E_held"] for r in w]) for k in calls]
        ax.plot(calls, prof, color=c, lw=2, label=f"{nm}（n={len(w)}）")
    ax.set_yscale("log"); ax.set_xlabel("调用次数 k"); ax.set_ylabel("留出能量（中位数，对数轴）")
    ax.legend(fontsize=8.5, frameon=False)
    ax.set_title("(b) 逐次调用的留出能量（K ≥ 48 的片段）", fontsize=11, loc="left")
    ax.annotate("收敛水平 3.0 → 4.1", xy=(32, 4.1), xytext=(20, 15), fontsize=9, arrowprops=dict(arrowstyle="->", color="0.4"))

    # (c) per-call |Δz|/|z|
    ax = fig.add_subplot(gs[0, 2])
    for (a, b, nm), c in zip(PH, C):
        w = [r for r in sel(a, b) if r["K"] >= 48]
        prof = [100 * np.median([r["calls"][k - 1]["dz_ratio_med"] for r in w]) for k in calls]
        ax.plot(calls, prof, color=c, lw=2, label=nm)
    ax.set_xlabel("调用次数 k"); ax.set_ylabel("|Δz|/|z|，patch 中位数 (%)")
    ax.legend(fontsize=8.5, frameon=False)
    ax.set_title("(c) 逐次调用的修正量：平台期仍在做 2.5% 的修正", fontsize=11, loc="left")

    # (d) share of calls that raise the held-out energy
    ax = fig.add_subplot(gs[1, 0])
    rng_names = ["第 2–8 次", "第 9–24 次", "第 25 次以后"]
    x = np.arange(3); bw = 0.26
    for i, ((a, b, nm), c) in enumerate(zip(PH, C)):
        up = {0: [], 1: [], 2: []}
        for r in sel(a, b):
            e = [cc["E_held"] for cc in r["calls"]]
            for k in range(1, len(e)):
                up[0 if k < 8 else (1 if k < 24 else 2)].append(e[k] > e[k - 1] * 1.001)
        v = [100 * np.mean(up[j]) for j in range(3)]
        bars = ax.bar(x + (i - 1) * bw, v, bw - 0.03, color=c, label=nm)
        for xx, vv in zip(x + (i - 1) * bw, v):
            ax.text(xx, vv + 1, f"{vv:.0f}", ha="center", fontsize=8)
    ax.axhline(50, color="0.4", ls="--", lw=1); ax.text(2.45, 51.5, "50% = 随机", fontsize=8, ha="right", color="0.35")
    ax.set_xticks(x); ax.set_xticklabels(rng_names); ax.set_ylabel("让留出能量升高的调用比例 (%)"); ax.set_ylim(0, 62)
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    ax.set_title("(d) 平台期一半的调用在\"上坡\"", fontsize=11, loc="left")

    # (e) branch sizes over training
    ax = fig.add_subplot(gs[1, 1])
    loc = np.array([r["calls"][-1]["dz_loc"] for r in R]); coup = np.array([r["calls"][-1]["dz_coup"] for r in R])
    beta = np.array([r["beta"][-1] for r in R])
    ax.plot(st[99:], sm(loc), color=C[0], lw=2, label="局部支路（末次调用 RMS）")
    ax.plot(st[99:], sm(coup), color=C[1], lw=2, label="耦合支路（末次调用 RMS）")
    ax.set_yscale("log"); ax.set_xlabel("训练步"); ax.set_ylabel("支路输出大小（对数轴）")
    ax2 = ax.twinx(); ax2.spines["right"].set_visible(True); ax2.grid(False)
    ax2.plot(st, beta, color=C[2], lw=1.6, ls="--", label="patch 的 β（右轴）"); ax2.set_ylabel("β")
    h1, l1_ = ax.get_legend_handles_labels(); h2, l2_ = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1_ + l2_, fontsize=8.5, frameon=False, loc="center right")
    ax.set_title("(e) 局部支路涨了 36 倍；β 在收紧", fontsize=11, loc="left")

    # (f) loss by K
    ax = fig.add_subplot(gs[1, 2])
    Kb = [(8, 16), (17, 32), (33, 48), (49, 64)]
    x = np.arange(4)
    for i, ((a, b, nm), c) in enumerate(zip(PH, C)):
        v = [np.mean([r["loss"] for r in sel(a, b) if lo <= r["K"] <= hi]) for lo, hi in Kb]
        ax.bar(x + (i - 1) * bw, v, bw - 0.03, color=c, label=nm)
    ax.set_xticks(x); ax.set_xticklabels([f"K {lo}–{hi}" for lo, hi in Kb]); ax.set_ylabel("平均训练损失")
    ax.legend(fontsize=8, frameon=False)
    ax.set_title("(f) 按 K 分组的损失：K 小时变差最多", fontsize=11, loc="left")

    fig.suptitle(f"train v4 诊断（diag.jsonl，第 1–{last} 步，只用未被跳过的步）", fontsize=13, x=0.01, ha="left")
    out = f"{ROOT}/out/reproj_train/figures/v4_diag.png"
    fig.savefig(out, dpi=130, bbox_inches="tight"); print(out)




def plot_loss():
    """plain training curves: total loss (every step + moving average), the weighted loss parts, learning rate, skipped steps
    -> out/reproj_train/figures/v4_loss.png"""
    D = {}
    for l in open(f"{ROOT}/out/reproj_train/v4/diag.jsonl"):
        r = json.loads(l); D[r["step"]] = r
    R = [D[k] for k in sorted(D)]
    st = np.array([r["step"] for r in R]); sk = np.array([r["skipped"] for r in R])
    loss = np.array([r["loss"] for r in R])
    ok = ~sk & np.isfinite(loss)
    w = 100
    mavg = lambda v: np.convolve(v, np.ones(w) / w, mode="valid")
    fig, ax = plt.subplots(1, 4, figsize=(22, 4.8), gridspec_kw=dict(width_ratios=[1.25, 1.25, 1.1, 0.8], wspace=0.32))
    a = ax[0]
    a.scatter(st[ok], loss[ok], s=2, color="0.75", label="每一步")
    a.scatter(st[sk], np.clip(loss[sk], None, 2.0), s=8, marker="x", color="#d6407f", label=f"被跳过的步（{int(sk.sum())}）")
    a.plot(st[ok][w - 1:], mavg(loss[ok]), color="#257de0", lw=2, label=f"滑动平均（{w} 步）")
    a.set_ylim(0, 1.0); a.set_xlabel("训练步"); a.set_ylabel("训练损失（窗口内加权平均）")
    a.axvline(2000, color="0.4", ls=":", lw=1); a.text(2010, 0.95, "评估 @2000", fontsize=8.5, color="0.35")
    a.legend(fontsize=8.5, frameon=True, framealpha=0.95, loc="upper left", bbox_to_anchor=(0.0, 1.0)); a.set_title("(a) 总损失", fontsize=11, loc="left")
    a = ax[1]
    parts = [("depth", 1.0, "深度"), ("rot", 1.0, "旋转"), ("trans", 1.0, "平移"), ("focal", 0.5, "0.5 × 焦距"), ("E_held", 0.02, "0.02 × 留出能量")]
    cols = ["#257de0", "#f47230", "#00b894", "#f2a600", "#d6407f"]
    for (k, wt, nm), c in zip(parts, cols):
        v = np.array([r["parts"].get(k, np.nan) * wt for r in R])[ok]
        a.plot(st[ok][w - 1:], mavg(v), color=c, lw=2, label=nm)
    a.set_xlabel("训练步"); a.set_ylabel("损失各项（已乘权重，滑动平均）"); a.set_ylim(0, None)
    a.legend(fontsize=8.5, frameon=False, loc="upper right"); a.set_title("(b) 损失的组成", fontsize=11, loc="left")
    a = ax[2]
    L = json.load(open(f"{ROOT}/out/reproj_train/v4/log.json"))
    pts = [(0, L["baseline"]["val"]["untrained"])] + [(e["step"], e["eval"]["val"]) for e in L["log"]]
    dv = L["baseline"]["val"]["dvlt_K16"]
    for k, c in (("16", "#257de0"), ("32", "#f47230"), ("64", "#00b894")):
        a.plot([p_[0] for p_ in pts], [p_[1][k]["absrel"] for p_ in pts], "o-", color=c, lw=2, ms=6, label=f"v4 K{k}")
    a.axhline(dv["absrel"], color="0.3", ls="--", lw=1.2); a.text(50, dv["absrel"] - 0.0015, "DVLT 原版 K16", fontsize=8.5, color="0.3")
    a.set_xlabel("训练步（0 = 未训练）"); a.set_ylabel("验证集 AbsRel（官方射线相机）")
    a.set_xlim(-200, max(p_[0] for p_ in pts) + 400); a.legend(fontsize=8.5, frameon=False)
    a.set_title("(c) 验证集（20 片段，EMA 权重；只评估过一次）", fontsize=11, loc="left")
    a = ax[3]
    steps = np.arange(1, 20001)
    lr_fac = np.minimum(1, steps / 1000) * 0.5 * (1 + np.cos(np.pi * np.minimum(steps, 20000) / 20000))
    for base, nm, c in ((1e-4, "LoRA", "#257de0"), (3e-5, "U", "#f47230"), (2e-4, "门控 + β", "#00b894")):
        a.plot(steps, base * lr_fac, color=c, lw=2, label=nm)
    a.axvline(st.max(), color="0.4", ls=":", lw=1); a.text(st.max() + 200, 1.9e-4, f"现在 {st.max()}", fontsize=8.5, color="0.35")
    a.set_xlabel("训练步"); a.set_ylabel("学习率"); a.legend(fontsize=8.5, frameon=False); a.set_title("(d) 学习率调度（全程 2 万步）", fontsize=11, loc="left")
    fig.suptitle(f"train v4 训练曲线（diag.jsonl，第 1–{st.max()} 步）", fontsize=13, x=0.01, ha="left", y=1.02)
    out = f"{ROOT}/out/reproj_train/figures/v4_loss.png"
    fig.savefig(out, dpi=130, bbox_inches="tight"); print(out)


if __name__ == "__main__":
    main()
    plot_loss()
