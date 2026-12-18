#!/usr/bin/env python3
"""Figure for the v5 refiner on s10 (eval_v5_s10.py, snapshots step 6000 / 8000) vs what the same weights do on the training-time
val / OOD evals.  Reads out/reproj_train/eval_v5_s10/step00{6,8}000/result.json, out/reproj_train/v5/evals/*.json,
out/reproj_train/v5/diag.jsonl.  -> out/reproj_train/figures/v5_s10.png"""
import json
import os

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CK = [("step006000", "第 6000 步", "#2a78d6"), ("step008000", "第 8000 步", "#eb6834")]
GRAY, BAND = "#555555", "#bbbbbb"
BA = dict(absrel=0.0256, ate=0.0025, rot=0.065)
plt.rcParams.update({"font.family": ["Noto Sans CJK JP", "DejaVu Sans"], "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e3", "axes.unicode_minus": False})


def main():
    S10 = {c: json.load(open(f"{ROOT}/out/reproj_train/eval_v5_s10/{c}/result.json")) for c, _, _ in CK}
    EV = {c: json.load(open(f"{ROOT}/out/reproj_train/v5/evals/{c}.json"))["mean"] for c, _, _ in CK}
    D = [json.loads(l) for l in open(f"{ROOT}/out/reproj_train/v5/diag.jsonl")]
    late = [d for d in D if 6000 <= d["step"] <= 8000]
    tr_step = np.array([[x["ref_alpha"] * x["ref_m"] for x in d["calls"]] for d in late], dtype=object)
    flat_step = np.concatenate([np.array(r, float) for r in tr_step])
    flat_cos = np.concatenate([np.array([x["ref_cos_m"] for x in d["calls"]]) for d in late])
    e0_train = np.array([d["calls"][0]["E_in"] for d in D])
    S_train = np.array([d["S"] for d in D])

    fig, ax = plt.subplots(2, 3, figsize=(18, 10.5))
    fig.subplots_adjust(hspace=0.38, wspace=0.28, top=0.9)
    calls = np.arange(1, 129)

    # (a) energy per call
    a = ax[0, 0]
    for c, lab, col in CK:
        st = S10[c]["calls"]
        a.plot(calls, [s["E_in"] for s in st], color=col, lw=2, label=f"{lab} 输入匹配 E_in")
        a.plot(calls, [s["E_held"] for s in st], color=col, lw=1.2, ls="--", label=f"{lab} 留出匹配 E_held")
    e0 = S10[CK[0][0]]["res"]["0"]["E_held"]
    a.axhline(e0, color=GRAY, lw=1.2, ls=":", label=f"z16 留出能量 {e0:.2f}")
    a.set_yscale("log"); a.set_xlabel("精修器调用次数"); a.set_title("(a) s10 每次调用的重投影能量：头 4 步爆到 10 倍", loc="left")
    a.legend(fontsize=8.5, frameon=False)

    # (b) step size per call vs training
    a = ax[0, 1]
    p10, p50, p90 = np.percentile(flat_step, [10, 50, 90])
    a.axhspan(p10, p90, color=BAND, alpha=0.5, label=f"训练时（第 6000–8000 步）10–90% 分位")
    a.axhline(p50, color=GRAY, lw=1.2, label=f"训练时中位数 {p50:.1e}")
    for c, lab, col in CK:
        a.plot(calls, [s["ref_alpha"] * s["ref_m"] for s in S10[c]["calls"]], color=col, lw=2, label=f"{lab}（s10）")
    a.set_yscale("log"); a.set_xlabel("精修器调用次数"); a.set_title("(b) 每步更新幅度 |αm|/|z|：s10 上比训练时大数倍", loc="left")
    a.legend(fontsize=8.5, frameon=False)

    # (c) direction: cos(m, -g)
    a = ax[0, 2]
    q10, q50, q90 = np.percentile(flat_cos, [10, 50, 90])
    a.axhspan(q10, q90, color=BAND, alpha=0.5, label="训练时 10–90% 分位")
    a.axhline(q50, color=GRAY, lw=1.2, label=f"训练时中位数 {q50:.3f}")
    a.axhline(0, color="#222222", lw=0.8)
    for c, lab, col in CK:
        a.plot(calls, [s["ref_cos_m"] for s in S10[c]["calls"]], color=col, lw=1.5, label=f"{lab}（s10）")
    a.set_xlabel("精修器调用次数"); a.set_title("(c) 更新方向与 −g̃ 的余弦：s10 上反而比训练时更沿梯度", loc="left")
    a.legend(fontsize=8.5, frameon=False)

    # (d, e) metrics relative to K0: s10 vs val / OOD, same weights
    for a, k, t in ((ax[1, 0], "ate", "(d) 相机 ATE"), (ax[1, 1], "absrel", "(e) 深度 AbsRel")):
        for c, lab, col in CK:
            r = S10[c]["res"]; Ks = sorted(int(x) for x in r)
            a.plot(Ks, [r[str(K)][k] / r["0"][k] for K in Ks], "-o", color=col, lw=2, ms=4, label=f"{lab} s10（27 帧，RoMa）")
            for sp, ls, n in (("val", "--", "val"), ("ood_bf", ":", "OOD")):
                e = EV[c][sp]; Kv = sorted(int(x) for x in e)
                a.plot(Kv, [e[str(K)][k] / e["0"][k] for K in Kv], ls, color=col, lw=1.3, marker="s", ms=3,
                       label=f"{lab} {n}（≤16 帧，GT 匹配）")
        a.axhline(1, color=GRAY, lw=1.2, ls=":", label="DVLT@16（K0）")
        a.set_xlabel("精修器调用次数 K"); a.set_ylabel("相对 K0 的比值（<1 = 变好）")
        a.set_title(f"{t}：同一权重，val/OOD 变好，s10 变差", loc="left")
        if k == "ate":
            a.legend(fontsize=7.8, frameon=False, ncol=1, loc="upper right")
    ax[1, 0].set_yscale("log"); ax[1, 0].set_yticks([0.6, 0.8, 1, 2, 3, 5]); ax[1, 0].set_yticklabels(["0.6", "0.8", "1", "2", "3", "5"])

    # (f) where s10's start sits in the training distribution
    a = ax[1, 2]
    a.hist(e0_train, bins=np.logspace(np.log10(max(e0_train.min(), 0.3)), np.log10(e0_train.max()), 50), color=BAND,
           edgecolor="white", label=f"训练片段在 z16 的 E_in（{len(e0_train)} 步）")
    s10e = S10[CK[0][0]]["calls"][0]["E_in"]
    frac = (e0_train <= s10e).mean()
    a.axvline(s10e, color="#222222", lw=2, label=f"s10 在 z16：E_in {s10e:.2f}（训练中仅 {100 * frac:.0f}% 更小）")
    a.axvline(np.median(e0_train), color=GRAY, lw=1.2, ls="--", label=f"训练中位数 {np.median(e0_train):.1f}")
    a.set_xscale("log"); a.set_xlabel("z16 处的输入能量 E_in"); a.set_ylabel("训练步数")
    a.set_title(f"(f) 起点：s10 比典型训练片段更接近收敛\n（训练帧数 {S_train.min()}–{S_train.max()}，s10 为 27 帧）", loc="left")
    a.set_ylim(top=a.get_ylim()[1] * 1.35); a.legend(fontsize=8.5, frameon=True, framealpha=0.95, edgecolor="none", loc="upper left")

    k0 = S10[CK[0][0]]["res"]["0"]
    fig.suptitle(f"v5 精修器在 s10 上失败：DVLT@16（AbsRel {k0['absrel']:.4f}，ATE {k0['ate']:.4f}，rot {k0['rot']:.2f}°）之后，"
                 f"头几步大步走偏，128 步也回不到起点", fontsize=13, x=0.01, ha="left")
    os.makedirs(f"{ROOT}/out/reproj_train/figures", exist_ok=True)
    out = f"{ROOT}/out/reproj_train/figures/v5_s10.png"
    fig.savefig(out, dpi=110, bbox_inches="tight"); print(out)


if __name__ == "__main__":
    main()
