#!/usr/bin/env python3
"""Schematic of how one reprojection residual is computed in reproj_train ("camera head + depth"; model.reproj_residual).
Left: top view of the geometry.  Right: the steps as formulas with every symbol explained.
-> out/reproj_train/figures/residual_steps.png"""
import os

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Circle  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
A_COL, B_COL, R_COL, X_COL = "#257de0", "#f47230", "#d6407f", "#191919"
G1, G2 = "#666666", "#b5b5b5"
plt.rcParams.update({"font.family": ["Noto Sans CJK JP", "DejaVu Sans"], "mathtext.fontset": "dejavusans", "font.size": 11,
                     "axes.unicode_minus": False})


def arrow(ax, p, q, c, lw=1.8, ls="-", ms=13, z=3):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=ms, color=c, lw=lw, ls=ls, zorder=z))


def camera(ax, c, ang, f, w, col):
    d = np.array([np.sin(ang), np.cos(ang)]); n = np.array([d[1], -d[0]])
    p0, p1 = c + f * d - w * n, c + f * d + w * n
    ax.plot(*zip(c, p0), color=col, lw=1); ax.plot(*zip(c, p1), color=col, lw=1)
    ax.plot(*zip(p0, p1), color=col, lw=3.5, solid_capstyle="butt")
    ax.scatter(*c, s=70, color=col, zorder=6)
    return d, n


def hit_plane(c, d, f, p):
    """where the line c -> p crosses the image plane at distance f along d"""
    t = f / np.dot(p - c, d)
    return c + t * (p - c)


def main():
    fig = plt.figure(figsize=(17, 10.6))
    ax = fig.add_axes([0.01, 0.06, 0.40, 0.86]); ax.set_aspect("equal"); ax.axis("off")
    tx = fig.add_axes([0.43, 0.02, 0.56, 0.94]); tx.axis("off"); tx.set_xlim(0, 1); tx.set_ylim(0, 1)

    # ---------------- geometry (top view: x horizontal, depth vertical)
    ca, cb = np.array([0.0, 0.0]), np.array([3.4, 0.4])
    da, na = camera(ax, ca, 0.10, 1.0, 0.75, A_COL)
    db, nb = camera(ax, cb, -0.28, 1.0, 0.75, B_COL)
    X = np.array([1.55, 5.2])                       # point from the PREDICTED depth
    Xt = np.array([1.25, 5.45])                     # where the true surface point is
    u = hit_plane(ca, da, 1.0, X)
    up = hit_plane(cb, db, 1.0, X)
    m = hit_plane(cb, db, 1.0, Xt)
    # rays
    ax.plot(*zip(ca, X), color=A_COL, lw=1.6, ls="--", zorder=2)
    ax.plot(*zip(cb, X), color=B_COL, lw=1.6, ls="--", zorder=2)
    ax.plot(*zip(cb, Xt), color=G2, lw=1.4, ls=":", zorder=1)
    ax.scatter(*X, s=90, color=X_COL, zorder=7)
    ax.scatter(*Xt, s=70, facecolor="white", edgecolor=G1, lw=1.5, zorder=7)
    ax.scatter(*u, s=55, color=A_COL, zorder=8, edgecolor="white", lw=1.2)
    ax.scatter(*up, s=55, color=B_COL, zorder=8, edgecolor="white", lw=1.2)
    ax.scatter(*m, s=55, marker="s", color=G1, zorder=8, edgecolor="white", lw=1.2)
    # depth z along a's optical axis
    foot = ca + np.dot(X - ca, da) * da
    ax.plot(*zip(ca, foot + 0.3 * da), color=A_COL, lw=0.9, ls="-.", alpha=0.6)      # optical axis of a
    ax.text(*(ca + 2.6 * da + np.array([0.08, 0.0])), "a 的光轴", color=A_COL, fontsize=9, ha="left", va="center", alpha=0.8, rotation=84)
    off = -0.75 * np.array([da[1], -da[0]])
    p0, p1 = ca + off, foot + off
    ax.annotate("", xy=p1, xytext=p0, arrowprops=dict(arrowstyle="<->", color=A_COL, lw=1.3))
    ax.plot(*zip(foot, p1), color=A_COL, lw=0.8, ls=":"); ax.plot(*zip(X, foot), color=A_COL, lw=0.8, ls=":")
    mid = (p0 + p1) / 2
    ax.text(mid[0] - 0.12, mid[1], r"$z=d_a(\mathbf{u})$" + "\n深度头输出\n(沿光轴的 z 深度)", color=A_COL, ha="right", va="center",
            fontsize=10.5)
    # labels
    ax.text(*(ca + np.array([0, -0.32])), r"相机 a" + "\n" + r"$(\mathbf{c}_a, R_a, f^a)$", color=A_COL, ha="center", va="top", fontsize=11)
    ax.text(*(cb + np.array([0, -0.32])), r"相机 b" + "\n" + r"$(\mathbf{c}_b, R_b, f^b)$", color=B_COL, ha="center", va="top", fontsize=11)
    ax.text(*(u + np.array([-0.15, 0.12])), r"$\mathbf{u}$", color=A_COL, ha="right", fontsize=14)
    ax.text(*(X + np.array([0.18, 0.0])), r"$\mathbf{X}$" + "  预测几何给出的三维点", color=X_COL, ha="left", va="center", fontsize=11)
    ax.text(*(Xt + np.array([-0.18, 0.12])), "真实表面点 (未知)", color=G1, ha="right", va="bottom", fontsize=10)
    ax.text(*(ca + 1.0 * da - 0.78 * na + np.array([-0.05, -0.12])), "帧 a 的像平面", color=A_COL, fontsize=9.5, ha="right", va="top")
    ax.text(*(cb + 1.0 * db + 0.82 * nb + np.array([0.05, -0.05])), "帧 b 的像平面", color=B_COL, fontsize=9.5, ha="left", va="top")
    # zoom box around u' / m on b's image plane
    zc = (up + m) / 2
    ax.add_patch(Circle(zc, 0.33, fill=False, color=R_COL, lw=1.2, ls="--", zorder=9))
    zoom_at = np.array([4.25, 3.05])
    ax.plot(*zip(zc + np.array([0.24, 0.23]), zoom_at + np.array([-0.95, -0.62])), color=R_COL, lw=0.9, ls="--")
    ax.set_xlim(-2.0, 6.4); ax.set_ylim(-1.1, 6.2)
    ax.text(-1.95, 6.15, "俯视图：一条匹配 (a 中的像素 u  →  b 中的观测 m(u))", fontsize=12.5, color="#191919", va="top", weight="bold")

    # inset: image plane of b
    ins = fig.add_axes([0.245, 0.44, 0.165, 0.25]); ins.set_xlim(-3.2, 3.2); ins.set_ylim(-2.4, 2.4); ins.set_aspect("equal")
    for s in ins.spines.values():
        s.set_color(R_COL); s.set_linewidth(1.2)
    ins.set_xticks([]); ins.set_yticks([]); ins.set_facecolor("#fbfbfb")
    P, Mo = np.array([-1.3, -0.6]), np.array([1.2, 0.7])
    ins.add_patch(Circle(Mo, 2.0, fill=False, color=G2, lw=1, ls=":"))
    arrow(ins, Mo, P, R_COL, lw=2.2, ms=14)
    ins.scatter(*P, s=60, color=B_COL, zorder=5, edgecolor="white"); ins.scatter(*Mo, s=60, marker="s", color=G1, zorder=5, edgecolor="white")
    ins.text(P[0] - 0.15, P[1] - 0.25, r"$\mathbf{u}'$ 投影", color=B_COL, ha="center", va="top", fontsize=10)
    ins.text(Mo[0] + 0.1, Mo[1] + 0.3, r"$\mathbf{m}(\mathbf{u})$ 观测", color=G1, ha="center", va="bottom", fontsize=10)
    ins.text(-0.25, 0.35, r"$\mathbf{r}$", color=R_COL, fontsize=15, ha="center")
    ins.text(0, -2.3, "帧 b 像平面 (放大)；虚线圆 = Huber 拐点 δσ = 2 px", color=G1, fontsize=8.5, ha="center", va="bottom")

    # ---------------- formulas
    y = 0.985
    tx.text(0.0, y, "一条重投影残差的计算 (相机头 + 深度头；代码 model.reproj_residual)", fontsize=14.5, weight="bold", va="top")
    steps = [
        ("①", "相机头 → 每帧一个针孔相机", A_COL,
         [r"$\mathrm{pose} = [\,\mathbf{T}\ |\ \mathbf{q}\ |\ \phi_h,\ \phi_w\,]\in\mathbb{R}^9$",
          r"$\mathbf{c}=\mathbf{T},\quad R=R(\mathbf{q}),\quad f_x=\dfrac{W/2}{\tan(\phi_w/2)},\quad f_y=\dfrac{H/2}{\tan(\phi_h/2)},\quad$ 主点 $=(W/2,\,H/2)$"],
         "T 相机中心 · q 四元数 · φ_h, φ_w 视场角 · R 旋转 (相机→世界) · f_x, f_y 焦距 · W×H 图像尺寸 (378×504)"),
        ("②", "一条匹配", G1,
         [r"$(\,a,\ \mathbf{u}=(x,\,y),\ \ b,\ \ \mathbf{m}(\mathbf{u})\,)$"],
         "u 帧 a 的像素 (像素中心 = 下标 + 0.5) · m(u) u 在帧 b 中被观测到的位置 (训练: GT 匹配；s10: RoMa)"),
        ("③", "用深度把 u 反投影成三维点", A_COL,
         [r"$\mathbf{X} = \mathbf{c}_a + R_a\left[\ \dfrac{x-W/2}{f_x^a}\,z,\ \ \dfrac{y-H/2}{f_y^a}\,z,\ \ z\ \right]^{\top},\qquad z=d_a(\mathbf{u})$"],
         "d_a 深度头在帧 a 的输出 · 只有源像素的深度参与，帧 b 的深度不出现"),
        ("④", "把 X 投影到帧 b", B_COL,
         [r"$\mathbf{q} = R_b^{\top}(\mathbf{X}-\mathbf{c}_b),\qquad \mathbf{u}' = \left(f_x^b\,\dfrac{q_x}{q_z}+\dfrac{W}{2},\ \ f_y^b\,\dfrac{q_y}{q_z}+\dfrac{H}{2}\right)$"],
         "q X 在帧 b 相机坐标系下的坐标 · u' 投影到帧 b 的像素位置"),
        ("⑤", "残差与剔除", R_COL,
         [r"$\mathbf{r} = \mathbf{u}' - \mathbf{m}(\mathbf{u})\ \in\mathbb{R}^2$  (像素)",
          r"剔除：$q_z \leq 0.01\cdot\mathrm{median}(d)$ (在相机后面/太近)  或  $\|\mathbf{r}\| > 50$ px (外点)"],
         "被剔除的匹配残差置 0，不参与能量和梯度"),
        ("⑥", "鲁棒核与能量 (标量)", X_COL,
         [r"$E = \sum_{(a,\mathbf{u},b)\ \mathrm{valid}} \rho\!\left(\|\mathbf{r}\|/\sigma\right),\qquad \rho(s)=\frac{1}{2}s^2\ \ (s<\delta),\qquad \rho(s)=\delta\,(s-\frac{1}{2}\delta)\ \ (s\geq\delta)$"],
         "ρ Huber 核 · σ = 1 px · δ = 2 · 送入 U_θ 的是 E 对 log d 和 pose 的梯度 (求和形式)；日志里的 E 是平均值"),
    ]
    y -= 0.055
    for num, title, col, formulas, note in steps:
        fh = [0.062 if ("dfrac" in f_ or "left" in f_) else 0.045 for f_ in formulas]      # tall formulas need more room
        h = 0.042 + sum(fh) + 0.03
        tx.add_patch(FancyBboxPatch((0.0, y - h), 0.995, h - 0.008, boxstyle="round,pad=0.004,rounding_size=0.012",
                                    facecolor="#f7f7f7", edgecolor=G2, lw=0.8))
        tx.add_patch(FancyBboxPatch((0.0, y - h), 0.007, h - 0.008, boxstyle="square,pad=0", facecolor=col, edgecolor="none"))
        tx.text(0.02, y - 0.012, f"{num} {title}", fontsize=12.5, weight="bold", color=col, va="top")
        yy = y - 0.044
        for f_, hf in zip(formulas, fh):
            tx.text(0.04, yy, f_, fontsize=12.5, va="top", color="#191919"); yy -= hf
        tx.text(0.04, yy + 0.004, note, fontsize=9.6, color=G1, va="top")
        y -= h + 0.006
    os.makedirs(f"{ROOT}/out/reproj_train/figures", exist_ok=True)
    fig.savefig(f"{ROOT}/out/reproj_train/figures/residual_steps.png", dpi=150, facecolor="white")
    print(f"{ROOT}/out/reproj_train/figures/residual_steps.png")


if __name__ == "__main__":
    main()
