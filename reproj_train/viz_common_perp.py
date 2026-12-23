#!/usr/bin/env python3
"""Schematic of the common-perpendicular pose correction (check_ray_joint) on a synthetic two-frame scene.
Frame A = correct; frame B's whole bundle carries a rigid pose error (rotation + translation, exaggerated for visibility).
For each matched pixel pair: ray A, ray B, common perpendicular feet P_A / P_B, gap g = P_B − P_A, n = g/‖g‖.
Equation per match (as in the program, frame A fixed + no motion of B along the baseline = gauge here):  n·(δc_B + δω_B × (P_B − c̄_B)) = −‖g‖ ; least squares over all
matches -> one rigid motion of frame B (applied exactly with Rodrigues), 3 iterations.
python reproj_train/viz_common_perp.py  -> out/reproj_train/figures/viz_common_perp.png"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CA, CB = "#2e86ab", "#e4572e"
GAP = "#c0392b"


def rot(w):
    th = np.linalg.norm(w)
    if th < 1e-12:
        return np.eye(3)
    k = w / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def perp(oa, a, ob, b):
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    w0 = oa - ob
    c, p, q = a @ b, a @ w0, b @ w0
    s = (c * q - p) / (1 - c * c)
    t = (q - c * p) / (1 - c * c)
    return oa + s * a, ob + t * b


rng = np.random.default_rng(3)
X = np.stack([rng.uniform(-0.8, 1.6, 7), rng.uniform(-0.6, 0.6, 7), rng.uniform(3.6, 4.6, 7)], 1)      # true 3D points
oA = np.zeros(3)
oB_true = np.array([1.0, 0.0, 0.25])
dA = X - oA
dB_true = X - oB_true
# rigid pose error of frame B's whole bundle (about its centre)
E_R, E_t = rot(np.deg2rad([2.5, -3.0, 4.0])), np.array([0.10, 0.22, -0.05])
oB = oB_true + E_t
dB = dB_true @ E_R.T
depB = np.linalg.norm(dB_true, axis=1)                    # B's depths (correct lengths, wrong rays)


def gaps(oB, dB):
    out = []
    for j in range(len(X)):
        PA, PB = perp(oA, dA[j], oB, dB[j])
        out.append((PA, PB))
    return out


def solve_B(oB, dB):
    rows, rhs = [], []
    for PA, PB in gaps(oB, dB):
        g = PB - PA
        n = g / np.linalg.norm(g)
        rows.append(np.concatenate([n, np.cross(PB - oB, n)]))      # n·δc + δω·((P_B − c̄)×n)
        rhs.append(-np.linalg.norm(g))
    b = (oB - oA) / np.linalg.norm(oB - oA)                          # scale gauge (as in the program): no motion of B along the baseline
    rows.append(100.0 * np.concatenate([b, np.zeros(3)])); rhs.append(0.0)
    xi = np.linalg.lstsq(np.array(rows), np.array(rhs), rcond=None)[0]
    R = rot(xi[3:])
    return oB + xi[:3], dB @ R.T


oB_fix, dB_fix = oB.copy(), dB.copy()
for _ in range(3):
    oB_fix, dB_fix = solve_B(oB_fix, dB_fix)

fig = plt.figure(figsize=(17, 6.2))
L = 5.2


def draw_scene(ax, oB_, dB_, title, show_gap=True):
    for j in range(len(X)):
        ax.plot(*np.stack([oA, oA + L * dA[j] / np.linalg.norm(dA[j])]).T, color=CA, lw=1.1, alpha=0.85)
        ax.plot(*np.stack([oB_, oB_ + L * dB_[j] / np.linalg.norm(dB_[j])]).T, color=CB, lw=1.1, alpha=0.85)
        if show_gap:
            PA, PB = perp(oA, dA[j], oB_, dB_[j])
            ax.plot(*np.stack([PA, PB]).T, color=GAP, lw=3)
    ax.scatter(*oA, color=CA, s=60, marker="s", label="frame A (origins)")
    ax.scatter(*oB_, color=CB, s=60, marker="s", label="frame B (origins)")
    ax.scatter(*X.T, color="k", s=10, label="true 3D points")
    gmean = np.mean([np.linalg.norm(PB - PA) for PA, PB in gaps(oB_, dB_)])
    ax.set_title(f"{title}\nmean gap ‖g‖ = {gmean * 100:.2f} cm", fontsize=10)
    ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z")
    ax.view_init(elev=22, azim=-62)
    ax.set_box_aspect((2.4, 1.6, 5.0))


ax1 = fig.add_subplot(1, 3, 1, projection="3d")
draw_scene(ax1, oB, dB, "(a) before: B's bundle has a rigid pose error\nmatched rays A_j, B_j are skew; red = common perpendicular g")
ax1.plot([], [], color=GAP, lw=3, label="gap g (common perpendicular)")
ax1.legend(fontsize=7.5, loc="upper left")

# (b) zoom on one pair
j = 2
PA, PB = perp(oA, dA[j], oB, dB[j])
g = PB - PA
n = g / np.linalg.norm(g)
XA = oA + dA[j]                                                       # A's own depth point (= true point here)
XB = oB + depB[j] * dB[j] / np.linalg.norm(dB[j])                     # B's own depth point on its wrong ray
ax2 = fig.add_subplot(1, 3, 2, projection="3d")
mid = (PA + PB) / 2
span = 0.12
for o_, d_, c_, nm in ((oA, dA[j], CA, "ray A"), (oB, dB[j], CB, "ray B")):
    u = d_ / np.linalg.norm(d_)
    s0 = (mid - o_) @ u
    ax2.plot(*np.stack([o_ + (s0 - span) * u, o_ + (s0 + span) * u]).T, color=c_, lw=2, label=nm)
ax2.plot(*np.stack([PA, PB]).T, color=GAP, lw=3, label=f"g = P_B − P_A  (‖g‖ = {np.linalg.norm(g) * 100:.1f} cm)")
ax2.scatter(*PA, color=CA, s=55, edgecolor="k", zorder=5); ax2.text(*(PA - 0.02 * n), "  P_A", fontsize=10)
ax2.scatter(*PB, color=CB, s=55, edgecolor="k", zorder=5); ax2.text(*(PB + 0.01 * n), "  P_B", fontsize=10)
ax2.quiver(*PB, *(0.04 * n), color="k", lw=1.5, arrow_length_ratio=0.3)
ax2.text(*(PB + 0.045 * n), " n", fontsize=11)
ax2.scatter(*XA, color=CA, marker="x", s=70, label="X_A = o_A + d_A·dir_A (depth NOT used)")
ax2.scatter(*XB, color=CB, marker="x", s=70, label="X_B = o_B + d_B·dir_B (depth NOT used)")
ax2.set_title("(b) one matched pair, zoomed\nequation: n·(δP_B − δP_A) = −‖g‖  (only the n-component closes the gap)", fontsize=10)
ax2.legend(fontsize=7.5, loc="upper left")
ax2.view_init(elev=18, azim=-40)
lim = 0.13
ax2.set_xlim(mid[0] - lim, mid[0] + lim); ax2.set_ylim(mid[1] - lim, mid[1] + lim); ax2.set_zlim(mid[2] - lim, mid[2] + lim)
ax2.set_box_aspect((1, 1, 1))

ax3 = fig.add_subplot(1, 3, 3, projection="3d")
draw_scene(ax3, oB_fix, dB_fix, "(c) after: ONE rigid motion (δc_B, δω_B) for ALL of B's rays\n(least squares over all matches, 3 iterations)")
ax3.scatter(*oB, color=CB, s=60, marker="s", alpha=0.25)
sc = np.linalg.norm(oB_fix - oA) / np.linalg.norm(oB_true - oA)          # two views: reconstruction only up to a global scale
mids = np.array([(PA_ + PB_) / 2 for PA_, PB_ in gaps(oB_fix, dB_fix)])
ax3.scatter(*mids.T, color=GAP, s=28, label="ray intersections")
ax3.scatter(*(oA + sc * (X - oA)).T, facecolor="none", edgecolor="k", s=70, label=f"true points × scale {sc:.2f} (about A)")
err = np.linalg.norm(mids - (oA + sc * (X - oA)), axis=1).mean()
ax3.text2D(0.02, 0.02, f"intersections vs scaled truth: {err * 100:.2f} cm\n(2 views fix the geometry only up to scale)", transform=ax3.transAxes, fontsize=8)
ax3.plot(*np.stack([oB, oB_fix]).T, color="k", ls="--", lw=1, label="δc_B (origin moved)")
ax3.legend(fontsize=7.5, loc="upper left")
fig.suptitle("Common-perpendicular correction: every match gives one spring along n between two rays; all rays of a frame move together "
             "as one rigid body\n(synthetic, pose error exaggerated; scale gauge: B may not move along the baseline)", fontsize=11, y=0.99)
fig.tight_layout(rect=(0, 0, 1, 0.9))
path = f"{ROOT}/out/reproj_train/figures/viz_common_perp.png"
fig.savefig(path, dpi=115)
print("saved", path)
