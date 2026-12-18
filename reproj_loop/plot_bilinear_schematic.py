#!/usr/bin/env python3
"""Schematic of b's patch-local camera at the RoMa pixel u (token_ba_v4.py):  o_bar = Bil(o_b, u), v_bar = Bil(v_b, u).
Left: b's image around u (pixel centres at x + 0.5, grid_sample align_corners=False), the 4 neighbouring pixels and their weights,
here straddling a patch boundary.  Right: top view of the 4 pixel rays (own origin + own direction), the interpolated ray and the
residual of a point X.   -> out/reproj_loop/figures/bilinear_local_camera.png  (env dvlt)"""
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CA, CB, CI, CR, CX, TXT, SUB = "#257de0", "#00b894", "#f47230", "#d6304f", "#6250d6", "#222222", "#6b6b6b"
plt.rcParams.update({"font.size": 11, "mathtext.fontset": "cm"})

u = np.array([13.8, 5.3])
nb = [((13.5, 4.5), "A"), ((14.5, 4.5), "B"), ((13.5, 5.5), "A"), ((14.5, 5.5), "B")]
fx, fy = u[0] - 13.5, u[1] - 4.5
w = [(1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy]

fig, ax = plt.subplots(1, 2, figsize=(18, 8.2), gridspec_kw=dict(width_ratios=[1, 1.15]))
# ---------------- left: image plane of b
a = ax[0]
for x in range(11, 17):
    for y in range(3, 8):
        col = CA if x < 14 else CB
        a.add_patch(Rectangle((x, y), 1, 1, fc=col, alpha=0.07, ec="#c8c8c8", lw=0.8))
a.axvline(14, color=TXT, lw=2.5)
a.text(12.5, 7.75, "patch A (one token):\nits pixels share ~one origin $\\mathbf{o}_A$", color=CA, ha="center", va="bottom", fontsize=10.5)
a.text(15.5, 7.75, "patch B (next token):\norigin $\\mathbf{o}_B$", color=CB, ha="center", va="bottom", fontsize=10.5)
a.text(14.06, 3.1, "patch boundary (every 14 px)", fontsize=9.5, color=TXT, va="top")
for (c, p), wi in zip(nb, w):
    col = CA if p == "A" else CB
    a.plot(*zip(u, c), color=SUB, lw=1, ls="--")
    a.scatter(*c, s=90, color=col, zorder=5, edgecolor="white", lw=1.2)
    off = np.array([-0.32 if c[0] < u[0] else 0.12, -0.22 if c[1] < u[1] else 0.3])
    a.text(c[0] + off[0], c[1] + off[1], f"$w$={wi:.2f}", fontsize=10.5, color=TXT)
    a.text(c[0] - 0.47, c[1] + 0.47, f"({c[0]:.1f}, {c[1]:.1f})", fontsize=8, color=SUB)
a.scatter(*u, s=160, marker="*", color=CI, zorder=6)
a.text(u[0] - 0.55, u[1] + 1.05, "$\\mathbf{u}$ = (13.8, 5.3)\nRoMa match in b", color=CI, fontsize=11, va="top", ha="right")
a.set_xlim(11, 17); a.set_ylim(8, 3); a.set_aspect("equal"); a.set_xticks(range(11, 18)); a.set_yticks(range(3, 9))
a.set_xlabel("x [DVLT px] (pixel centre = index + 0.5)"); a.set_ylabel("y [DVLT px]")
a.set_title("(1) b's image around u: the 4 pixel centres around u and their bilinear weights", loc="left", fontsize=12, color=TXT)
fig.text(0.04, -0.06, "$w$ = (1−f$_x$)(1−f$_y$), f$_x$(1−f$_y$), (1−f$_x$)f$_y$, f$_x$f$_y$   with  f$_x$ = 13.8−13.5 = 0.3,  f$_y$ = 5.3−4.5 = 0.8",
       fontsize=10.5, color=TXT, va="top")
fig.text(0.04, -0.02, "$\\bar{\\mathbf{o}}=\\sum_i w_i\\,\\mathbf{o}_b(i)$,    $\\bar{\\mathbf{v}}=\\sum_i w_i\\,\\mathbf{v}_b(i)$"
       "    (each pixel i of b has its own DVLT ray: origin $\\mathbf{o}_b(i)$, direction $\\mathbf{v}_b(i)$)", fontsize=12, color=TXT, va="bottom")

# ---------------- right: top view, rays
a = ax[1]
oA, oB = np.array([0.0, 0.0]), np.array([0.09, -0.05])           # origins of patch A / B (exaggerated)
dirs = {0: np.array([-0.07, 1.0]), 1: np.array([0.02, 1.0]), 2: np.array([-0.10, 1.0]), 3: np.array([-0.01, 1.0])}
for i, ((c, p), wi) in enumerate(zip(nb, w)):
    o = oA if p == "A" else oB; v = dirs[i] / np.linalg.norm(dirs[i]); col = CA if p == "A" else CB
    Ln = [3.45, 3.05, 2.65, 2.25][i]
    a.plot([o[0], o[0] + Ln * v[0]], [o[1], o[1] + Ln * v[1]], color=col, lw=1.4, alpha=0.9)
    a.text(o[0] + Ln * v[0] + (0.02 if p == "B" else -0.02), o[1] + Ln * v[1], f"pixel {c}, $w$={wi:.2f}", fontsize=8.5, color=col,
           ha="left" if p == "B" else "right", va="center")
a.scatter(*oA, s=70, color=CA, zorder=5); a.text(oA[0] - 0.03, oA[1] - 0.08, "$\\mathbf{o}_A$", color=CA, ha="right", va="top", fontsize=13)
a.scatter(*oB, s=70, color=CB, zorder=5); a.text(oB[0] + 0.03, oB[1] - 0.08, "$\\mathbf{o}_B$", color=CB, ha="left", va="top", fontsize=13)
wA = w[0] + w[2]; ob = wA * oA + (1 - wA) * oB
vb = sum(wi * dirs[i] / np.linalg.norm(dirs[i]) for i, wi in enumerate(w))
a.scatter(*ob, s=90, color=CI, zorder=6, marker="D")
a.text(ob[0] + 0.03, ob[1] + 0.05, f"$\\bar{{\\mathbf{{o}}}}$ = {wA:.2f}$\\,\\mathbf{{o}}_A$ + {1 - wA:.2f}$\\,\\mathbf{{o}}_B$", color=CI, fontsize=12)
a.add_patch(FancyArrowPatch(tuple(ob), tuple(ob + 3.4 * vb), arrowstyle="-|>", mutation_scale=16, color=CI, lw=2.4, ls="--"))
a.text(*(ob + 1.5 * vb + np.array([0.08, 0])), "$\\bar{\\mathbf{v}}$: interpolated ray of b at $\\mathbf{u}$\n= b's local camera for this match",
       color=CI, fontsize=11)
X = np.array([-0.42, 1.9])
a.scatter(*X, s=90, color=CX, zorder=6)
a.text(X[0] - 0.02, X[1] + 0.12, "$X=\\mathbf{o}_a+d_a\\mathbf{v}_a$  (point from frame a)", color=CX, ha="left", fontsize=11)
t = (X - ob) @ vb / (vb @ vb); foot = ob + t * vb
a.annotate("", foot, X, arrowprops=dict(arrowstyle="<->", color=CR, lw=2))
a.text(*((X + foot) / 2 + np.array([0, -0.18])), "distance of X to the ray\n→ $\\mathbf{r}=\\pi(A_b(X-\\bar{\\mathbf{o}}))-\\pi(A_b\\bar{\\mathbf{v}})$ [px]",
       color=CR, fontsize=10.5, ha="center", va="top")
a.add_patch(FancyArrowPatch(tuple(ob), tuple(X), arrowstyle="-|>", mutation_scale=12, color=CX, lw=1.2, ls=":"))
a.text(*((X + ob) / 2 + np.array([-0.04, 0])), "$X-\\bar{\\mathbf{o}}$", color=CX, fontsize=11, ha="right")
a.set_xlim(-0.75, 0.75); a.set_ylim(-0.3, 3.75); a.set_aspect(0.33)
a.set_xlabel("x (sideways)"); a.set_ylabel("z (viewing direction of b)")
a.set_title("(2) top view of b: each pixel has its own ray;\n     the origin jumps between patches (exaggerated)", loc="left", fontsize=12, color=TXT)
for s_ in ("top", "right"):
    a.spines[s_].set_visible(False)
a.text(-0.73, 3.72, "gradient flows into all 4 pixels' $\\mathbf{o}_b$, $\\mathbf{v}_b$ with weights $w_i$\n→ via the per-patch linear ray head into tokens A and B",
       fontsize=10.5, color=TXT, va="top")
fig.suptitle("b's patch-local camera at the RoMa pixel u:  $\\bar{\\mathbf{o}}=\\mathrm{Bil}(\\mathbf{o}_b,\\mathbf{u})$,  "
             "$\\bar{\\mathbf{v}}=\\mathrm{Bil}(\\mathbf{v}_b,\\mathbf{u})$", fontsize=15, color=TXT)
fig.tight_layout(rect=(0, 0.05, 1, 0.95))
p = f"{ROOT}/out/reproj_loop/figures/bilinear_local_camera.png"; fig.savefig(p, dpi=115, bbox_inches="tight"); print(p)
