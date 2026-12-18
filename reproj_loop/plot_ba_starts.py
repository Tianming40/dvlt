#!/usr/bin/env python3
"""Figure for explicit_ba.py --start-K {0, 64, 16} ("cams + depth", RoMa, 1500 Adam iters): can plain BA recover from DVLT's z0 /
collapsed z64?  Reads out/reproj_loop/explicit_ba_startK{K}/geometry.npz + the start/end metric lines from the slurm logs.
-> out/reproj_loop/figures/ba_starts.png"""
import os
import re

import matplotlib
import numpy as np
from matplotlib.colors import LogNorm
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SC = f"{ROOT}/out/data/gt_00777c41d4_s10"
RUNS = [(0, 2064949, "z₀ (DVLT, 0 steps)"), (64, 2064950, "z₆₄ (DVLT 64 steps, collapsed)"), (16, 2064951, "z₁₆ (DVLT 16 steps, reference)")]
W, H = 504, 336
C0, C1, CG = "#eb6834", "#2a78d6", "#222222"           # start, after BA, GT
FRAME = 13
plt.rcParams.update({"font.family": ["Noto Sans CJK JP", "DejaVu Sans"], "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e3", "axes.unicode_minus": False})


def log_metrics(job):
    txt = open(f"{ROOT}/out/slurmout/expba_{job}.out").read()
    out = {}
    for tag in ("start", "end"):
        m = re.search(rf"   {tag}\s+AbsRel ([\d.]+) .*?ATE ([\d.]+) rot ([\d.]+)deg \| residual train ([\d.]+) held-out ([\d.]+)", txt)
        out[tag] = dict(zip(("absrel", "ate", "rot", "res_train", "res_held"), map(float, m.groups())))
    out["fit"] = float(re.search(r"camera fit error ([\d.]+) px", txt).group(1))
    return out


def umeyama(c, G):
    p, q = c - c.mean(0), G - G.mean(0)
    U, S_, V = np.linalg.svd(q.T @ p)
    d = np.diag([1, 1, np.sign(np.linalg.det(U) * np.linalg.det(V))])
    R = U @ d @ V; s = (S_ * np.diag(d)).sum() / (p ** 2).sum()
    return s * p @ R.T + G.mean(0)


def roterr(R, Rg):                                     # per frame, after removing the best common rotation
    M = np.einsum("sij,skj->sik", Rg, R); U, _, V = np.linalg.svd(M.sum(0)); A = U @ np.diag([1, 1, np.linalg.det(U @ V)]) @ V
    X = np.einsum("ij,sjk->sik", A, R); t = np.einsum("sij,sij->s", X, Rg)
    return np.degrees(np.arccos(np.clip((t - 1) / 2, -1, 1)))


def main():
    names = np.load(f"{SC}/roma/meta.npz")["names"]
    img = np.asarray(Image.open(f"{SC}/probe_input/{names[FRAME]}").convert("RGB").resize((W, H), Image.BICUBIC))
    fig = plt.figure(figsize=(19, 15.5))
    gs = fig.add_gridspec(4, 5, height_ratios=[0.9, 1, 1, 1], hspace=0.42, wspace=0.42, top=0.94)

    # row 0: summary start -> end (log y), one panel per metric
    L = {K: log_metrics(j) for K, j, _ in RUNS}
    for c, (k, t) in enumerate([("absrel", "深度 AbsRel"), ("ate", "相机 ATE"), ("rot", "相对旋转误差（°）"),
                                ("res_held", "留出匹配残差中位数（px）"), ("res_train", "训练匹配残差中位数（px）")]):
        a = fig.add_subplot(gs[0, c]); x = np.arange(3)
        v0 = [L[K]["start"][k] for K, _, _ in RUNS]; v1 = [L[K]["end"][k] for K, _, _ in RUNS]
        a.bar(x - 0.2, v0, 0.38, color=C0, label="起点"); a.bar(x + 0.2, v1, 0.38, color=C1, label="BA 1500 步后")
        for xi, (p, q) in enumerate(zip(v0, v1)):
            a.text(xi - 0.2, p * 1.15, f"{p:.3g}", ha="center", fontsize=8); a.text(xi + 0.2, q * 1.15, f"{q:.3g}", ha="center", fontsize=8)
        a.set_yscale("log"); a.set_xticks(x); a.set_xticklabels(["z₀", "z₆₄", "z₁₆"]); a.set_title(t, fontsize=11, loc="left")
        a.set_ylim(top=max(v0 + v1) * 4)
        if c == 0:
            a.legend(fontsize=9, frameon=False, loc="upper right")

    for r, (K, job, lab) in enumerate(RUNS, start=1):
        g = np.load(f"{ROOT}/out/reproj_loop/explicit_ba_startK{K}/geometry.npz")
        gd, c2w = g["gd"], g["gt_c2w"]; val = gd > 0; G = c2w[:, :3, 3]
        # trajectory, top view (x-z of GT frame 0), sim(3)-aligned to GT
        a = fig.add_subplot(gs[r, 0])
        a.plot(G[:, 0], G[:, 2], "-o", color=CG, ms=3, lw=1.5, label="GT")
        for cc, col, n in (("c0", C0, "起点"), ("c1", C1, "BA 后")):
            P = umeyama(g[cc], G); a.plot(P[:, 0], P[:, 2], "-o", color=col, ms=3, lw=1.5, label=n)
        a.set_aspect("equal", "datalim"); a.set_title(f"{lab}\n轨迹俯视（Sim(3) 对齐到 GT）", fontsize=10, loc="left")
        a.set_xlabel("x"); a.set_ylabel("z")
        if r == 1:
            a.legend(fontsize=8.5, frameon=True, framealpha=0.9, loc="upper center")
        # per-frame rotation error
        a = fig.add_subplot(gs[r, 1]); x = np.arange(27)
        e0, e1 = roterr(g["R0"], c2w[:, :3, :3]), roterr(g["R1"], c2w[:, :3, :3])
        a.bar(x - 0.2, e0, 0.4, color=C0, label=f"起点 均值 {e0.mean():.2f}°"); a.bar(x + 0.2, e1, 0.4, color=C1, label=f"BA 后 均值 {e1.mean():.2f}°")
        a.set_yscale("log"); a.set_xlabel("帧"); a.set_title("逐帧旋转误差（°，对数轴）", fontsize=10, loc="left")
        a.set_ylim(top=a.get_ylim()[1] * 12); a.legend(fontsize=8.5, frameon=False, loc="upper left", ncol=2)
        # depth error maps of one frame (scale-aligned over all frames)
        for c, (zz, n) in enumerate([("z0", "起点"), ("z1", "BA 后")]):
            z = g[zz]; s = np.median(gd[val] / z[val]); e = np.where(val, np.abs(z * s - gd) / np.maximum(gd, 1e-6), np.nan)
            a = fig.add_subplot(gs[r, 2 + c]); a.axis("off")
            h = a.imshow(np.clip(e[FRAME], 3e-3, 3), cmap="viridis", norm=LogNorm(3e-3, 3))
            a.set_title(f"帧 {FRAME} 深度相对误差，{n}\n（全部帧 AbsRel {np.nanmean(e):.3f}）", fontsize=10, loc="left")
            if c == 1:
                cb = fig.colorbar(h, ax=a, fraction=0.032, pad=0.02); cb.ax.tick_params(labelsize=8)
        # held-out pair residual distribution
        a = fig.add_subplot(gs[r, 4])
        bins = np.logspace(-2, 3.3, 60)
        for rr, col, n in (("r0", C0, "起点"), ("r1", C1, "BA 后")):
            v = np.linalg.norm(g[rr], axis=1); a.hist(v, bins=bins, color=col, alpha=0.6, label=f"{n} 中位数 {np.median(v):.2f} px")
        a.set_xscale("log"); a.set_xlabel("残差（px，对数轴）")
        a.set_title(f"留出帧对 {int(g['src'][0] // (H * W))}→{int(g['tgt'])} 的残差分布", fontsize=10, loc="left"); a.legend(fontsize=8.5, frameon=False)
    fig.suptitle("显式 BA（相机 + 逐像素深度，RoMa 匹配，1500 步 Adam）从不同 DVLT 初值出发：只有 z₁₆ 能收敛到正确解",
                 fontsize=13, x=0.01, ha="left")
    os.makedirs(f"{ROOT}/out/reproj_loop/figures", exist_ok=True)
    out = f"{ROOT}/out/reproj_loop/figures/ba_starts.png"
    fig.savefig(out, dpi=110, bbox_inches="tight"); print(out)


if __name__ == "__main__":
    main()
