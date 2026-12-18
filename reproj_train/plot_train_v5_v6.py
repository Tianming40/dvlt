#!/usr/bin/env python3
"""Training curves of v5 (to step 10000) and v6 (no local branch + camera-token gradient, to step 8000), original runs only
(diag_original_run.jsonl, cut at those steps) + their evals.  v5's step-2000 eval file was overwritten in the requeue incident;
its K64 numbers are taken from the conversation record (val .0153 / .0498, OOD .0207 / .0902).
-> out/reproj_train/figures/train_v5_v6.png"""
import json
import os

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = [("v5", 10000, "v5（含 loc 分支）", "#2a78d6"), ("v6", 8000, "v6（无 loc + 相机 token 梯度）", "#eb6834")]
V5_2000 = {"val": dict(absrel=0.0153, ate=0.0498), "ood_bf": dict(absrel=0.0207, ate=0.0902)}
WIN = 200
plt.rcParams.update({"font.family": ["Noto Sans CJK JP", "DejaVu Sans"], "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e3", "axes.unicode_minus": False})


def roll(x, w=WIN):
    x = np.asarray(x, float)
    return np.array([np.nanmedian(x[max(0, i - w + 1):i + 1]) for i in range(len(x))])


def load(r, N):
    D = []
    for l in open(f"{ROOT}/out/reproj_train/{r}/diag_original_run.jsonl"):
        d = json.loads(l)
        if d["step"] > N:
            break
        D.append(d)
    out = dict(step=[], loss=[], ratio=[], alpha=[], dz=[], cos=[], depth=[], rot=[], trans=[], focal=[], gate_d=[], gate_r=[])
    for d in D:
        w = [x for x in d["calls"] if "L_GT" in x]
        if d["skipped"] or not w:
            continue
        out["step"].append(d["step"]); out["loss"].append(d["loss"]); out["alpha"].append(d["alpha"])
        out["ratio"].append(w[-1]["L_GT"] / d["parts"]["start"]["L_GT"])
        out["dz"].append(np.mean([abs(x["ref_alpha"]) * x["ref_m"] for x in w]))
        out["cos"].append(np.mean([np.sign(x["ref_alpha"]) * x["ref_cos_m"] for x in w]))   # of the actual update αm
        for k in ("depth", "rot", "trans", "focal"):
            out[k].append(d["parts"][k] / d["parts"]["start"][k] if d["parts"]["start"][k] > 0 else np.nan)
        out["gate_d"].append(w[-1].get("ref_cam_gate_d", np.nan)); out["gate_r"].append(w[-1].get("ref_cam_gate_r", np.nan))
    E = {}
    for s in range(2000, N + 1, 2000):
        f = f"{ROOT}/out/reproj_train/{r}/evals/step{s:06d}.json"
        if os.path.exists(f):
            E[s] = json.load(open(f))["mean"]
    return {k: np.array(v) for k, v in out.items()}, E


def main():
    R = {r: load(r, N) for r, N, _, _ in RUNS}
    fig, ax = plt.subplots(3, 4, figsize=(21, 13.5))
    fig.subplots_adjust(hspace=0.42, wspace=0.27, top=0.92)
    panels = [((0, 0), "loss", "(a) 训练损失（窗口内 8 次调用的 L_GT 均值）", None),
              ((0, 1), "ratio", "(b) 窗口末 / 窗口起点 的 L_GT（<1 = 在精修）", 1.0),
              ((0, 2), "alpha", "(c) α（每步 z ← z + α·m）", 0.0),
              ((0, 3), "dz", "(d) 每次调用的更新幅度 |α|·|m|/|z|", None),
              ((1, 0), "cos", "(e) cos(αm, −g̃)：实际更新与下降方向（已计入 α 的符号）", 0.0),
              ((1, 1), "depth", "(f) 深度损失：窗口均值 / 起点", 1.0),
              ((1, 2), "rot", "(g) 旋转损失：窗口均值 / 起点", 1.0),
              ((1, 3), "trans", "(h) 平移损失：窗口均值 / 起点", 1.0)]
    for (i, j), k, t, ref in panels:
        a = ax[i, j]
        for r, N, lab, col in RUNS:
            o = R[r][0]
            if k in ("alpha",):
                a.plot(o["step"], o[k], color=col, lw=1.6, label=lab)
            else:
                a.plot(o["step"], roll(o[k]), color=col, lw=1.6, label=lab)
        if ref is not None:
            a.axhline(ref, color="#555555", lw=1, ls=":")
        if k == "dz":
            a.set_yscale("log")
        a.set_title(t, loc="left", fontsize=10.5); a.set_xlabel("训练步数")
    ax[0, 0].legend(fontsize=9, frameon=False)
    ax[0, 1].text(0.02, 0.03, f"曲线为 {WIN} 步滑动中位数", transform=ax[0, 1].transAxes, fontsize=8.5, color="#555555")

    # (i) v6 camera-token gates
    a = ax[2, 0]; o = R["v6"][0]
    a.plot(o["step"], o["gate_d"], color="#eb6834", lw=1.6, label="v6 门（深度路径 g̃_d）")
    a.plot(o["step"], o["gate_r"], color="#eb6834", lw=1.6, ls="--", label="v6 门（射线路径 g̃_r）")
    a.axhline(0, color="#555555", lw=1, ls=":"); a.set_title("(i) v6 相机 token 梯度的两个门（零初始化）", loc="left", fontsize=10.5)
    a.set_xlabel("训练步数"); a.legend(fontsize=9, frameon=False)

    # (j-l) evals at K64
    for a, sp, k, t in ((ax[2, 1], "val", "ate", "(j) 评估 val：K64 ATE"), (ax[2, 2], "val", "absrel", "(k) 评估 val：K64 AbsRel"),
                        (ax[2, 3], "ood_bf", "ate", "(l) 评估 OOD：K64 ATE")):
        k0 = None
        for r, N, lab, col in RUNS:
            E = R[r][1]
            pts = {s: e[sp]["64"][k] for s, e in E.items()}
            if r == "v5":
                pts[2000] = V5_2000[sp][k]
            ss = sorted(pts)
            a.plot(ss, [pts[s] for s in ss], "-o", color=col, lw=1.8, ms=5, label=lab)
            if E:
                k0 = next(iter(E.values()))[sp]["0"][k]
        a.axhline(k0, color="#555555", lw=1.2, ls=":", label=f"DVLT@16（K0）{k0:.4f}")
        a.set_title(t, loc="left", fontsize=10.5); a.set_xlabel("训练步数"); a.legend(fontsize=8.5, frameon=False)

    fig.suptitle("v5（到第 10000 步）与 v6（到第 8000 步）的训练过程，仅最初那次训练的记录", fontsize=13, x=0.01, ha="left")
    out = f"{ROOT}/out/reproj_train/figures/train_v5_v6.png"
    fig.savefig(out, dpi=105, bbox_inches="tight"); print(out)


if __name__ == "__main__":
    main()
