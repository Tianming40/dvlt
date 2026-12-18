#!/usr/bin/env python3
"""Figure for out/reproj_train/eval_v4_s10/result.json: DVLT (own schedule, K steps) vs v4 (best.pt) on s10 with real RoMa matches,
metrics with the official rays_to_pose cameras; reference = explicit BA on the same scene and matches (README 2026-11-25, its own
metric conventions: fitted pinhole z-depth, start DVLT K16).  -> out/reproj_train/figures/eval_v4_s10.png"""
import json
import os

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
plt.rcParams.update({"font.family": ["Noto Sans CJK JP", "DejaVu Sans"], "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25, "axes.unicode_minus": False})
C_DV, C_V4, C_BA = "#257de0", "#f47230", "#00b894"
BA = dict(ate=0.0025, rot=0.065)          # explicit BA, s10, RoMa, cams + depth (README "explicit BA works")

TEXT = dict(
    zh=dict(ate="ATE（/ 轨迹半径）", rot="相对旋转误差（°）", eheld="留出匹配能量（平均 Huber，px）", dvlt_sched="DVLT 原版（自己的 K 步调度）",
            v4best="v4 best（第 2000 步，EMA）", ba="显式 BA（同场景同匹配）", K="K（步数 / 调用次数）", rotdeg="旋转（°）", dvlt="DVLT 原版",
            scaled="数值（按左上角缩放；> 2.5 截断）", zoom="K = 8–64 放大：K16 时 DVLT 更好，K32 起 v4 更好，K64 DVLT 已崩",
            v4held="v4：每次调用后的留出能量", v4in="v4：输入匹配上的能量", dvltK="DVLT 原版跑 K 步的结果", dz="v4 |Δz|/|z| (%)，右轴",
            call="调用次数 k", huber="平均 Huber（px，对数轴）", percall="v4 逐次调用：k ≈ 16–40 最低（≈ 3.3），之后慢慢上升",
            title="s10（ScanNet++，27 帧）真实 RoMa 匹配：v4 vs DVLT 原版   输入 {n_in} / 留出 {n_held} 条；相机均用官方 rays_to_pose"),
    en=dict(ate="ATE (/ trajectory radius)", rot="Relative rotation error (°)", eheld="Held-out match energy (mean Huber, px)",
            dvlt_sched="DVLT (its own K-step schedule)", v4best="v4 best (step 2000, EMA)", ba="Explicit BA (same scene, same matches)",
            K="K (steps / calls)", rotdeg="Rotation (°)", dvlt="DVLT", scaled="Value (scaled as labelled; clipped at 2.5)",
            zoom="K = 8–64: DVLT better at K16, v4 better from K32, DVLT collapses at K64",
            v4held="v4: held-out energy after each call", v4in="v4: energy on the input matches", dvltK="DVLT run for K steps",
            dz="v4 |Δz|/|z| (%), right axis", call="Call k", huber="Mean Huber (px, log scale)",
            percall="v4 per call: lowest at k ≈ 16–40 (≈ 3.3), then slowly rising",
            title="s10 (ScanNet++, 27 frames), real RoMa matches: v4 vs DVLT   input {n_in} / held-out {n_held} matches; "
                  "cameras: official rays_to_pose for both"),
)


def main(lang="zh"):
    TX = TEXT[lang]
    R = json.load(open(f"{ROOT}/out/reproj_train/eval_v4_s10/result.json"))
    Ks = R["Ks"]
    get = lambda who, k: [R["res"][who][str(K)][k] for K in Ks]
    fig = plt.figure(figsize=(17, 8.6))
    gs = fig.add_gridspec(2, 4, hspace=0.42, wspace=0.34)
    panels = [("absrel", "AbsRel", False, None), ("ate", TX["ate"], True, "ate"), ("rot", TX["rot"], True, "rot"),
              ("E_held", TX["eheld"], True, None)]
    for i, (k, lab, logy, ba) in enumerate(panels):
        ax = fig.add_subplot(gs[0, i])
        ax.plot(Ks, get("dvlt", k), "o-", color=C_DV, lw=2, ms=6, label=TX["dvlt_sched"])
        ax.plot(Ks, get("v4", k), "s-", color=C_V4, lw=2, ms=6, label=TX["v4best"])
        if ba:
            ax.axhline(BA[ba], color=C_BA, ls="--", lw=1.5, label=TX["ba"])
        ax.set_xscale("log", base=2); ax.set_xticks(Ks); ax.set_xticklabels(Ks)
        if logy:
            ax.set_yscale("log")
        else:
            ax.set_ylim(0, 0.12)
        ax.set_xlabel(TX["K"]); ax.set_title(lab, fontsize=11, loc="left")
        if i == 0:
            ax.legend(fontsize=8.5, frameon=False, loc="upper left")
        if ba == "ate":
            ax.legend(fontsize=8.5, frameon=False, loc="upper left")
    # zoom on the useful range
    ax = fig.add_subplot(gs[1, 0:2])
    sub = [K for K in Ks if 8 <= K <= 64]
    x = np.arange(len(sub)); bw = 0.38
    met = [("absrel", "AbsRel ×10", 10), ("ate", "ATE ×100", 100), ("rot", TX["rotdeg"], 1)]
    xx, labels = [], []
    for j, (k, nm, sc) in enumerate(met):
        base = j * (len(sub) + 1)
        for i, K in enumerate(sub):
            d = R["res"]["dvlt"][str(K)][k] * sc; v = R["res"]["v4"][str(K)][k] * sc
            ax.bar(base + i - bw / 2, min(d, 2.5), bw, color=C_DV, label=TX["dvlt"] if (j == 0 and i == 0) else None)
            ax.bar(base + i + bw / 2, min(v, 2.5), bw, color=C_V4, label="v4" if (j == 0 and i == 0) else None)
            if d > 2.5:
                ax.text(base + i - bw / 2, 2.52, f"{d:.0f}", ha="center", fontsize=7.5, color=C_DV)
            if v > 2.5:
                ax.text(base + i + bw / 2, 2.52, f"{v:.1f}", ha="center", fontsize=7.5, color=C_V4)
            xx.append(base + i); labels.append(f"K{K}")
        ax.text(base + (len(sub) - 1) / 2, 2.75, nm, ha="center", fontsize=10, fontweight="bold")
    ax.set_xticks(xx); ax.set_xticklabels(labels, fontsize=8.5); ax.set_ylim(0, 2.9)
    ax.set_ylabel(TX["scaled"]); ax.legend(fontsize=9, frameon=True, framealpha=0.95, loc="upper left", bbox_to_anchor=(0.0, 0.93))
    ax.set_title(TX["zoom"], fontsize=11, loc="left")
    # v4 per-call held-out energy
    ax = fig.add_subplot(gs[1, 2:4])
    calls = R["v4_calls"]; k = np.arange(1, len(calls) + 1)
    ax.plot(k, [c["E_held"] for c in calls], color=C_V4, lw=2, label=TX["v4held"])
    ax.plot(k, [c["E_in"] for c in calls], color=C_V4, lw=1.2, ls=":", label=TX["v4in"])
    ax.plot(Ks, get("dvlt", "E_held"), "o", color=C_DV, ms=7, label=TX["dvltK"])
    ax2 = ax.twinx(); ax2.spines["right"].set_visible(True); ax2.grid(False)
    ax2.plot(k, [100 * c["dz"] for c in calls], color="0.55", lw=1, label=TX["dz"]); ax2.set_ylabel("|Δz|/|z| (%)")
    ax.set_yscale("log"); ax.set_xlabel(TX["call"]); ax.set_ylabel(TX["huber"])
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8.5, frameon=True, framealpha=0.95, loc="upper left", bbox_to_anchor=(0.18, 0.80))
    ax.set_title(TX["percall"], fontsize=11, loc="left")
    fig.suptitle(TX["title"].format(n_in=R['n_in'], n_held=R['n_held']),
                 fontsize=13, x=0.01, ha="left")
    out = f"{ROOT}/out/reproj_train/figures/eval_v4_s10{'_en' if lang == 'en' else ''}.png"
    fig.savefig(out, dpi=130, bbox_inches="tight"); print(out)


if __name__ == "__main__":
    main("zh")
    main("en")
