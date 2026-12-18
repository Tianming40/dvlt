#!/usr/bin/env python3
"""Schematic of the ray-form reprojection residual used in token_ba.py (top view, x horizontal, depth z vertical).
-> out/reproj_loop/figures/residual_schematic.png"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
B, O, G, R, V = "#2a78d6", "#eb6834", "#8a8a84", "#e34948", "#6250d6"
plt.rcParams.update({"font.size": 11})


def arrow(a, p, q, c, lw=2, ls="-", txt=None, off=(0, 0), ha="left"):
    a.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=14, color=c, lw=lw, ls=ls))
    if txt:
        m = (np.array(p) + np.array(q)) / 2 + np.array(off); a.text(*m, txt, color=c, ha=ha, va="center")


def camera(a, c, ang, f, w, col, name):
    """camera centre c, viewing direction ang (rad, 0 = +z), image plane at distance f, half width w"""
    d = np.array([np.sin(ang), np.cos(ang)]); n = np.array([d[1], -d[0]])
    p0 = c + f * d - w * n; p1 = c + f * d + w * n
    a.plot(*zip(c, p0), color=col, lw=1); a.plot(*zip(c, p1), color=col, lw=1)
    a.plot(*zip(p0, p1), color=col, lw=3, solid_capstyle="butt")
    a.scatter(*c, s=60, color=col, zorder=5); a.text(c[0], c[1] - 0.35, name, color=col, ha="center", va="top")
    return d, n


def hit(c, d_cam, n, f, ray):
    """intersection of a ray from c with the image plane: returns plane coordinate s (pixel-like) and the 2-D point"""
    qz = ray @ d_cam
    return (ray @ n) / qz * f, c + ray / qz * f


fig, ax = plt.subplots(1, 2, figsize=(17, 8.2))
# ---------------- left: normal case
a = ax[0]
oa, ob = np.array([0.0, 0.0]), np.array([4.2, 0.0])
Xs = np.array([1.4, 3.0])                                  # true point
fb = 1.8                                                   # long focal length -> image plane & residual readable
da, na = camera(a, oa, 0.0, 1.0, 0.9, B, "camera a\n(origin o_a)")
db, nb = camera(a, ob, -0.45, fb, 1.3, O, "camera b\n(origin ō = Bil(o_b, u))")
va = Xs - oa; va = va / va[1]
X = oa + 6.0 * va                                          # DVLT depth too large -> estimate X
s_u, P_u = hit(ob, db, nb, fb, Xs - ob)
s_x, P_x = hit(ob, db, nb, fb, X - ob)
a.plot(*zip(oa, oa + 6.0 * va), color=B, lw=1, ls=":")
arrow(a, oa, oa + 1.0 * va, B)
a.text(*(oa + 0.55 * va + np.array([0.15, -0.05])), "v_a(p)", color=B)
a.annotate("", X, oa + 1.0 * va, arrowprops=dict(arrowstyle="-", color=B, lw=2.5))
a.text(*(oa + 4.6 * va + np.array([-0.2, 0])), "d_a(p) · v_a(p)", color=B, ha="right")
a.scatter(*X, s=80, color=B, zorder=6)
a.text(X[0] - 0.2, X[1] + 0.1, "1.  X = o_a + d_a v_a\n    (DVLT's estimate)", color=B, ha="right", va="bottom")
a.scatter(*Xs, s=80, facecolor="white", edgecolor=G, lw=2, zorder=6); a.text(Xs[0] + 0.25, Xs[1] + 0.1, "true point", color=G, ha="left", va="center")
vb = (Xs - ob) / ((Xs - ob) @ db)
a.plot(*zip(ob, Xs), color=O, lw=1, ls=":")
arrow(a, ob, ob + 0.75 * fb * vb, O, lw=2.5)
a.annotate("2.  v̄ = Bil(v_b, u)\n    b's own ray at the RoMa pixel u", ob + 0.5 * fb * vb, (1.2, -1.55), color=O,
           arrowprops=dict(arrowstyle="-", color=O, lw=0.8), ha="left", va="center")
arrow(a, ob, X, V, lw=1.8, ls="--")
a.text(*(0.6 * ob + 0.4 * X + np.array([0.2, 0.2])), "3.  q₁ = A_b (X − ō)\n     q₂ = A_b v̄", color=V)
a.scatter(*P_u, s=70, color=O, zorder=7, marker="s"); a.scatter(*P_x, s=70, color=V, zorder=7, marker="D")
a.annotate("", P_x, P_u, arrowprops=dict(arrowstyle="<->", color=R, lw=2.5, shrinkA=4, shrinkB=4))
a.annotate("π(q₂) = u  (RoMa observation)", P_u, (5.6, 1.0), color=O, fontsize=10, arrowprops=dict(arrowstyle="-", color=O, lw=0.8))
a.annotate("π(q₁)  (where X lands in b)", P_x, (5.6, 3.6), color=V, fontsize=10, arrowprops=dict(arrowstyle="-", color=V, lw=0.8))
a.annotate("4.  r = π(q₁) − π(q₂)\n    in pixels, on b's image plane", 0.5 * (P_u + P_x), (5.6, 2.4), color=R,
           arrowprops=dict(arrowstyle="-", color=R, lw=0.8), va="center")
a.set_title("normal case: X in front of camera b → residual of a few pixels", fontsize=12)
a.set_xlim(-1.8, 8.2); a.set_ylim(-2.2, 7.0); a.set_aspect("equal"); a.axis("off")
a.text(-1.7, 6.8, "top view (depth z upwards)", color=G, fontsize=10)

# ---------------- right: failure case
a = ax[1]
ob = np.array([3.0, 2.0]); oa = np.array([0.0, 0.0])
db, nb = camera(a, ob, -0.35, 1.0, 0.9, O, "camera b")
a.plot([ob[0] - 3.0 * nb[0], ob[0] + 3.0 * nb[0]], [ob[1] - 3.0 * nb[1], ob[1] + 3.0 * nb[1]], color=G, lw=1, ls="--")
a.text(*(ob + 3.0 * nb + np.array([0, 0.25])), "plane q_z = 0 through ō", color=G, fontsize=10, ha="right")
camera(a, oa, 0.0, 1.0, 0.9, B, "camera a")
for X, lab, col in ((np.array([4.6, 1.0]), "X behind b:  q_z < 0", R), (np.array([1.1, 2.6]), "X almost in the plane:  q_z ≈ 0", R)):
    a.scatter(*X, s=80, color=col, zorder=6); a.text(X[0] + (0.15 if X[0] > 3 else -0.15), X[1] - (0.2 if X[0] > 3 else 0.5), lab, color=col, va="top", ha="left" if X[0] > 3 else "center")
    arrow(a, ob, X, V, lw=1.5, ls="--")
a.text(-1.3, 5.6, "π(q) = (q_x / max(q_z, 10⁻⁶),  q_y / max(q_z, 10⁻⁶))", fontsize=12)
a.text(-1.3, 5.0, "→ q_z ≤ 10⁻⁶ is replaced by 10⁻⁶:  |r| ≈ 10⁶ · |q_x|  (10⁵ – 10⁷ px)", color=R)
a.text(-1.3, 4.4, "→ weight ≤ 1/0.2² = 25  ⇒  m = √(rᵀWr) ≤ 5|r|;  Huber 2(m−1) grows linearly", color=R)
a.text(-1.3, 3.8, "→ a few hundred such points among 10⁶ dominate the MEAN energy", color=R)
a.text(-1.3, 3.2, "→ dπ/dq ~ 1/q_z: their gradient dominates the update", color=R)
a.set_title("failure case in token_ba.py v1 (not excluded): the projection explodes", fontsize=12)
a.set_xlim(-1.5, 6.3); a.set_ylim(-1.3, 6.3); a.set_aspect("equal"); a.axis("off")
fig.suptitle("Ray-form reprojection residual (token_ba.py): 1. point of a, 2. ray of b at the RoMa pixel, 3. two directions in b's camera, 4. difference in pixels",
             fontsize=12)
fig.tight_layout(rect=(0, 0, 1, 0.95))
p = f"{ROOT}/out/reproj_loop/figures/residual_schematic.png"; fig.savefig(p, dpi=120); print(p)
