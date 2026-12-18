#!/usr/bin/env python3
"""Schematic of the two reprojection-residual forms of residual_forms.md (token_ba vs explicit_ba) + the clamp effect.
-> out/reproj_loop/figures/residual_forms.png  (env dvlt)"""
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CA, CB, CX, CR, TXT, SUB, GRID = "#257de0", "#f47230", "#5b4bc4", "#d6304f", "#222222", "#6b6b6b", "#e6e6e6"
plt.rcParams.update({"font.size": 11, "mathtext.fontset": "cm"})


def arrow(a, p, q, c, lw=2.0, ls="-", ms=13, z=4):
    a.add_patch(FancyArrowPatch(tuple(p), tuple(q), arrowstyle="-|>", mutation_scale=ms, color=c, lw=lw, ls=ls, zorder=z))


def camera(a, c, ang, f, w, col):
    d = np.array([np.sin(ang), np.cos(ang)]); n = np.array([d[1], -d[0]])
    p0, p1 = c + f * d - w * n, c + f * d + w * n
    a.fill([c[0], p0[0], p1[0]], [c[1], p0[1], p1[1]], color=col, alpha=0.08, lw=0)
    a.plot(*zip(c, p0), color=col, lw=1); a.plot(*zip(c, p1), color=col, lw=1)
    a.plot(*zip(p0, p1), color=col, lw=3.5, solid_capstyle="butt")
    return d, n


def on_plane(c, d, f, P):
    """point where the line c -> P crosses the image plane (distance f along d)"""
    return c + (P - c) * f / ((P - c) @ d)


F, FB = 1.0, 2.1


def scene(a):
    ca, cb = np.array([0.0, 0.0]), np.array([4.3, 0.0])
    Xs = np.array([1.6, 3.2]); va = Xs - ca; va = va / va[1]
    X = ca + 5.0 * va                                         # DVLT depth too large
    da, na = camera(a, ca, 0.0, F, 0.8, CA)
    db, nb = camera(a, cb, -0.6, FB, 1.45, CB)
    a.plot(*zip(ca, ca + 5.6 * va), color=CA, lw=0.8, ls=":", zorder=1)
    a.plot(*zip(ca + F * va, X), color=CA, lw=2.6, zorder=3)
    a.scatter(*Xs, s=70, facecolor="white", edgecolor=SUB, lw=1.8, zorder=6)
    a.text(Xs[0] - 0.17, Xs[1], "true point", color=SUB, ha="right", va="center", fontsize=10)
    a.scatter(*X, s=85, color=CA, zorder=7)
    a.set_xlim(-1.7, 8.0); a.set_ylim(-1.3, 5.9); a.set_aspect("equal"); a.axis("off")
    return ca, cb, Xs, X, va, da, db, nb


fig = plt.figure(figsize=(19, 10.6))
gs = fig.add_gridspec(2, 3, height_ratios=[1.35, 1.0], width_ratios=[1, 1, 0.92], hspace=0.04, wspace=0.16,
                      left=0.02, right=0.985, top=0.9, bottom=0.03)

# ======================= token form
a = fig.add_subplot(gs[0, 0])
ca, cb, Xs, X, va, da, db, nb = scene(a)
arrow(a, ca, ca + F * va, CA)
a.text(*(ca + 0.45 * va + np.array([0.12, 0])), r"$\mathbf{v}_a$", color=CA, fontsize=15)
a.text(ca[0], ca[1] - 0.22, r"$\mathbf{o}_a(\mathbf{p})$", color=CA, ha="center", va="top", fontsize=14)
a.text(*(ca + 2.6 * va + np.array([-0.14, 0])), r"$d_a\,\mathbf{v}_a$", color=CA, ha="right", fontsize=15)
a.text(X[0] - 0.18, X[1] + 0.05, r"$X=\mathbf{o}_a+d_a\mathbf{v}_a$", color=CA, ha="right", va="bottom", fontsize=15)
# b's ray map: per-pixel origins and directions
rng = np.random.default_rng(1)
for t in np.linspace(-1.3, 1.3, 7):
    o = cb + rng.normal(0, 0.04, 2); p = cb + FB * db + t * nb
    a.plot(*zip(o, o + 1.12 * (p - cb)), color=CB, lw=0.8, alpha=0.5, zorder=2)
    a.scatter(*o, s=9, color=CB, alpha=0.7, zorder=3)
ob = cb + np.array([0.03, -0.02])
u = on_plane(cb, db, FB, Xs)
a.plot(*zip(ob, Xs), color=CB, lw=0.8, ls=":", zorder=1)
arrow(a, ob, ob + 0.75 * (u - cb), CB, lw=2.8)
a.text(*(ob + 0.45 * (u - cb) + np.array([-0.15, 0.0])), r"$\bar{\mathbf{v}}$", color=CB, ha="right", fontsize=17)
a.text(cb[0] - 0.1, cb[1] - 0.25, r"$\bar{\mathbf{o}}$", color=CB, ha="right", va="top", fontsize=17)
a.text(4.9, -0.8, "ray map of b (origin + direction per pixel)\n" + r"$\bar{\mathbf{o}}=\mathrm{Bil}(\mathbf{o}_b,\mathbf{u}),\ \bar{\mathbf{v}}=\mathrm{Bil}(\mathbf{v}_b,\mathbf{u})$",
       color=CB, fontsize=12, va="center", ha="left")
arrow(a, ob, X, CX, lw=1.7, ls="--", ms=11)
a.text(3.0, 4.1, r"$\mathbf{q}_1=A_b(X-\bar{\mathbf{o}})$", color=CX, fontsize=15)
pq1 = on_plane(cb, db, FB, X)
a.scatter(*u, s=60, marker="s", color=CB, zorder=8); a.scatter(*pq1, s=60, marker="D", color=CX, zorder=8)
arrow(a, u, pq1, CR, lw=2.6, ms=12, z=9)
lab = dict(fontsize=14.5, ha="left", va="center")
a.annotate(r"$\pi(\mathbf{q}_1)$", pq1, (5.3, 3.0), color=CX, arrowprops=dict(arrowstyle="-", color=CX, lw=0.7), **lab)
a.annotate(r"$\mathbf{r}=\pi(\mathbf{q}_1)-\pi(\mathbf{q}_2)$", 0.5 * (u + pq1), (5.3, 2.3), color=CR, arrowprops=dict(arrowstyle="-", color=CR, lw=0.7), **lab)
a.annotate(r"$\pi(\mathbf{q}_2)=\pi(A_b\bar{\mathbf{v}})\approx\mathbf{u}$", u, (5.3, 1.6), color=CB, arrowprops=dict(arrowstyle="-", color=CB, lw=0.7), **lab)
a.set_title("token form  (token_ba.py)", fontsize=15, color=TXT, pad=4)

# ======================= explicit form
a = fig.add_subplot(gs[0, 1])
ca, cb, Xs, X, va, da, db, nb = scene(a)
arrow(a, ca, ca + F * va, CA)
a.text(*(ca + 0.45 * va + np.array([0.12, 0])), r"$K^{-1}\tilde{\mathbf{x}}$", color=CA, fontsize=15)
a.text(ca[0], ca[1] - 0.22, r"$\mathbf{c}_a,\ R_a$", color=CA, ha="right", va="top", fontsize=14)
a.text(*(ca + 2.6 * va + np.array([-0.14, 0])), r"$z_a$", color=CA, ha="right", fontsize=15)
a.text(X[0] - 0.18, X[1] + 0.05, r"$X=R_a\,z_a\,K^{-1}\tilde{\mathbf{x}}+\mathbf{c}_a$", color=CA, ha="right", va="bottom", fontsize=15)
for c0, dd, col in ((ca, np.array([0, 1.0]), CA), (cb, db, CB)):            # rigid camera axes
    nn = np.array([dd[1], -dd[0]])
    arrow(a, c0, c0 + 0.45 * nn, col, lw=1.3, ms=9); arrow(a, c0, c0 + 0.45 * dd, col, lw=1.3, ms=9)
a.scatter(*cb, s=50, color=CB, zorder=6)
a.text(cb[0] - 0.1, cb[1] - 0.25, r"$\mathbf{c}_b,\ R_b$", color=CB, ha="right", va="top", fontsize=15)
a.text(4.9, -0.8, "rigid pinhole camera\n(shared intrinsics K)", color=CB, fontsize=12, va="center", ha="left")
u = on_plane(cb, db, FB, Xs)
a.plot(*zip(cb, Xs), color=CB, lw=0.8, ls=":", zorder=1)
arrow(a, cb, X, CX, lw=1.7, ls="--", ms=11)
a.text(3.0, 4.1, r"$\mathbf{q}=R_b^\top(X-\mathbf{c}_b)$", color=CX, fontsize=15)
uh = on_plane(cb, db, FB, X)
a.scatter(*u, s=60, marker="s", color=SUB, zorder=8); a.scatter(*uh, s=60, marker="D", color=CX, zorder=8)
arrow(a, u, uh, CR, lw=2.6, ms=12, z=9)
lab = dict(fontsize=14.5, ha="left", va="center")
a.annotate(r"$\hat{\mathbf{u}}=K\,\pi(\mathbf{q})$", uh, (5.3, 3.0), color=CX, arrowprops=dict(arrowstyle="-", color=CX, lw=0.7), **lab)
a.annotate(r"$\mathbf{r}=\hat{\mathbf{u}}-\mathbf{u}$", 0.5 * (u + uh), (5.3, 2.3), color=CR, arrowprops=dict(arrowstyle="-", color=CR, lw=0.7), **lab)
a.annotate(r"$\mathbf{u}$  (RoMa)", u, (5.3, 1.6), color=SUB, arrowprops=dict(arrowstyle="-", color=SUB, lw=0.7), **lab)
a.set_title("explicit form  (explicit_ba.py)", fontsize=15, color=TXT, pad=4)

# ======================= clamp effect
a = fig.add_subplot(gs[0, 2])
qz = np.linspace(-0.4, 1.0, 4000); qx, fpx = 0.3, 135.0
for eps, col, lab in ((1e-6, CA, r"token:  $\varepsilon=10^{-6}$"), (1e-3, CB, r"explicit:  $\varepsilon=10^{-3}$")):
    a.plot(qz, fpx * qx / np.maximum(qz, eps), color=col, lw=2.2, label=lab)
a.axvspan(-0.4, 0, color=CR, alpha=0.07, lw=0)
a.text(-0.2, 400, "behind camera b\n$q_z\\leq 0$\n(~155 of 11.8M\nmatches)", color=CR, ha="center", va="center", fontsize=10.5)
a.set_yscale("log"); a.set_ylim(1, 1e9); a.set_xlim(-0.4, 1.0)
a.set_xlabel(r"$q_z$  (depth of $X$ in camera b)"); a.set_ylabel(r"$|\mathbf{r}|\approx f\,|q_x|\,/\max(q_z,\varepsilon)$  [px]")
a.grid(color=GRID, which="major"); a.legend(frameon=False, loc="upper right", fontsize=11.5)
for s in ("top", "right"):
    a.spines[s].set_visible(False)
a.annotate("×1000", (0.2, 3e7), color=TXT, fontsize=12, ha="center")
a.annotate("", (-0.05, 4e4), (-0.05, 4e7), arrowprops=dict(arrowstyle="<->", color=TXT, lw=1))
a.text(0.42, 150, "normal points:\nboth forms equal", color=SUB, fontsize=10.5)
a.set_title(r"the clamp in $\pi(\mathbf{q})=\mathbf{q}_{xy}/\max(q_z,\varepsilon)$", fontsize=14, color=TXT, pad=4)


# ======================= formula boxes
def box(cell, title, lines, col):
    a = fig.add_subplot(cell); a.axis("off"); a.set_xlim(0, 1); a.set_ylim(0, 1)
    a.add_patch(FancyBboxPatch((0.01, 0.02), 0.98, 0.95, boxstyle="round,pad=0.005,rounding_size=0.02", fc="#fafafa", ec=col, lw=1.3))
    a.text(0.04, 0.9, title, fontsize=13, color=col, fontweight="bold", va="center")
    y = 0.77
    for n, t in lines:
        a.text(0.04, y, n, fontsize=12.5, color=SUB, va="center")
        a.text(0.1, y, t, fontsize=13.5, color=TXT, va="center")
        y -= 0.122


box(gs[1, 0], "token form: read directly from the ray map", [
    ("①", r"$X=\mathbf{o}_a(\mathbf{p})+d_a(\mathbf{p})\,\mathbf{v}_a(\mathbf{p})$"),
    ("②", r"$A_b:\ A_b\,\hat{\mathbf{v}}_b(\mathbf{x})\propto(x,y,1)^\top$   (DLT, 8 DoF)"),
    ("③", r"$\bar{\mathbf{o}}=\mathrm{Bil}(\mathbf{o}_b,\mathbf{u}),\quad \bar{\mathbf{v}}=\mathrm{Bil}(\mathbf{v}_b,\mathbf{u})$"),
    ("④", r"$\mathbf{q}_1=A_b(X-\bar{\mathbf{o}}),\quad \mathbf{q}_2=A_b\,\bar{\mathbf{v}}$"),
    ("⑤", r"$\mathbf{r}=\pi(\mathbf{q}_1)-\pi(\mathbf{q}_2),\quad \varepsilon=10^{-6}$"),
    ("∇", r"$\partial E/\partial z^{(k)}=J_{\mathrm{dec}}^\top(\ldots)$   tokens of a AND b, coupled"),
], CA)
box(gs[1, 1], "explicit form: rigid pinhole cameras, fitted once", [
    ("0", r"$A_b\sim K R_b^\top$ (RQ),  $K=\mathrm{median}_b K_b$,  $\mathbf{c}_b=\mathrm{mean}_{\mathbf{p}}\,\mathbf{o}_b(\mathbf{p})$"),
    ("①", r"$X=R_a\,z_a(\mathbf{p})\,K^{-1}(x+\frac{1}{2},\,y+\frac{1}{2},\,1)^\top+\mathbf{c}_a$"),
    ("②", r"$\mathbf{q}=R_b^\top(X-\mathbf{c}_b)$   ($q_z$ in scene units)"),
    ("③", r"$\hat{\mathbf{u}}=\left(f_x\frac{q_x}{\max(q_z,\varepsilon)}+c_x,\ f_y\frac{q_y}{\max(q_z,\varepsilon)}+c_y\right),\ \varepsilon=10^{-3}$"),
    ("④", r"$\mathbf{r}=\hat{\mathbf{u}}-\mathbf{u}$"),
    ("∇", r"$\theta=\{\log z_{s,\mathbf{p}}\}\cup\{\boldsymbol{\omega}_s,\mathbf{t}_s\}\cup\{f_x,f_y,c_x,c_y\}$  (Adam)"),
], CB)
box(gs[1, 2], "shared energy + result (same K16 output)", [
    ("", r"$m=\Vert L^\top\mathbf{r}\Vert,\quad LL^\top=(\Sigma_{\mathrm{RoMa}}+0.2^2I)^{-1}$"),
    ("", r"$E=\frac{1}{N}\sum_i\rho(m_i),\quad \rho=\mathrm{Huber}(\delta=2)$"),
    ("", r"mean $E$:   token $\mathbf{2771}$   vs   explicit $\mathbf{14.1}$"),
    ("", r"median $|\mathbf{r}|$:   1.53  vs  1.56 px"),
    ("", r"bad ($|\mathbf{r}|>50$ px): 4161 vs 4157, same set"),
    ("", r"$\Rightarrow$ only $\varepsilon$ differs, on ~155 points"),
], CR)

fig.suptitle("Two ways to compute the same reprojection residual  (top view; DVLT's depth of the point is too large)", fontsize=16, color=TXT)
p = f"{ROOT}/out/reproj_loop/figures/residual_forms.png"; fig.savefig(p, dpi=120); print(p)
