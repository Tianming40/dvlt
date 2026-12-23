"""Schematic (2-D top view): depth update by projecting matched partners' 3-D points onto A's NEW ray.

Step 1 (unchanged): per-frame rigid motion moves every ray of a frame (origin + direction), depth untouched.
Step 2 (proposal): d_A' = ( d_A + sum_m dir_A'.(X_Bm - o_A') ) / (1 + M)   (own point included, Jacobi)
  option OLD: X_Bm = old origin + d_Bm * old dir   (partner points before the rigid motion)
  option NEW: X_Bm = new origin + d_Bm * new dir   (partner points carried along by their frame's rigid motion)
Toy: new poses = true poses, DVLT depths carry per-frame errors.
Output: out/reproj_train/figures/viz_depth_proj_v2.png (v1 had overlapping labels)
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

P = np.array([0.0, 5.0])                                         # true 3-D point (top view)
cams_true = {"A": np.array([0.0, 0.0]), "B1": np.array([-2.2, 0.6]), "B2": np.array([2.0, 0.3])}
d_err = {"A": 0.55, "B1": -0.35, "B2": 0.25}                       # DVLT depth error (along own ray)
pose_err = {"A": (np.array([0.35, -0.15]), np.deg2rad(4.0)),      # DVLT pose error (translation, rotation)
            "B1": (np.array([-0.3, 0.25]), np.deg2rad(-5.0)),
            "B2": (np.array([0.25, 0.3]), np.deg2rad(6.0))}
col = {"A": "#1f5fbf", "B1": "#d9730d", "B2": "#2e9e44"}


def rot(a):
    return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])


new, old = {}, {}
for k, c in cams_true.items():
    v = P - c
    d = np.linalg.norm(v) + d_err[k]                               # same DVLT depth before / after
    dn = v / np.linalg.norm(v)
    new[k] = dict(o=c, dir=dn, d=d, X=c + d * dn)                  # after rigid motion (= true pose here)
    t, a = pose_err[k]
    co = c + t                                                     # before: rigidly displaced frame
    do = rot(a) @ dn
    old[k] = dict(o=co, dir=do, d=d, X=co + d * do)


def proj(X, ray):
    return float(ray["dir"] @ (X - ray["o"]))


def panel(ax, title):
    ax.set_title(title, fontsize=10)
    ax.set_aspect("equal")
    ax.set_xlim(-3.4, 3.4)
    ax.set_ylim(-0.6, 7.0)
    ax.plot(*P, "k*", ms=13, zorder=6)
    ax.annotate("true point", P, (P[0] + 0.25, P[1] + 0.45), fontsize=8)
    ax.grid(alpha=0.15)


def draw_ray(ax, r, c, ls, lw=1.6, L=7.2, alpha=1.0, label=None):
    e = r["o"] + L * r["dir"]
    ax.plot([r["o"][0], e[0]], [r["o"][1], e[1]], ls, color=c, lw=lw, alpha=alpha, label=label)
    ax.plot(*r["o"], "s", color=c, ms=6, alpha=alpha)


fig, axs = plt.subplots(1, 3, figsize=(19, 7.8), gridspec_kw=dict(width_ratios=[1.0, 1.15, 1.15]))

# (a) step 1: rigid motion (full view)
ax = axs[0]
ax.set_title("(a) step 1 (unchanged): per-frame rigid motion\nrays move with their frame, depth d untouched", fontsize=10)
ax.set_aspect("equal"); ax.set_xlim(-3.6, 3.6); ax.set_ylim(-1.0, 7.4); ax.grid(alpha=0.15)
for k in new:
    draw_ray(ax, old[k], col[k], "--", alpha=0.45)
    draw_ray(ax, new[k], col[k], "-")
    ax.plot(*old[k]["X"], "o", mfc="none", mec=col[k], ms=8, alpha=0.7)
    ax.plot(*new[k]["X"], "o", color=col[k], ms=7)
    ax.annotate("", new[k]["o"], old[k]["o"], arrowprops=dict(arrowstyle="->", color=col[k], lw=1.3))
    ax.text(new[k]["o"][0], new[k]["o"][1] - 0.55, k, color=col[k], ha="center", fontsize=11, weight="bold")
ax.plot(*P, "k*", ms=13, zorder=6)
ax.add_patch(plt.Rectangle((-1.1, 4.2), 2.2, 1.8, fill=False, ec="gray", ls="-.", lw=1))
ax.text(1.15, 6.05, "zoom in (b),(c)", fontsize=8, color="gray")
ax.plot([], [], "k--", alpha=0.45, label="old ray (DVLT@16)")
ax.plot([], [], "k-", label="new ray (after rigid motion)")
ax.plot([], [], "ko", mfc="none", label="old point  o + d·dir")
ax.plot([], [], "ko", label="new point  o' + d·dir'  (same d)")
ax.plot([], [], "k*", ms=10, ls="none", label="true point")
ax.legend(fontsize=8, loc="upper left", framealpha=0.95)

# (b), (c): zoomed projection onto A's new ray
d_true_A = np.linalg.norm(P - new["A"]["o"])
for ax, which, tag in [(axs[1], old, "(b) option OLD B: partner points BEFORE the rigid motion"),
                       (axs[2], new, "(c) option NEW B: partner points AFTER the rigid motion (same d)")]:
    ax.set_title(tag + "\nprojected onto A's NEW ray, averaged with A's own depth", fontsize=10)
    ax.set_aspect("equal"); ax.set_xlim(-1.1, 1.1); ax.set_ylim(4.2, 6.0); ax.grid(alpha=0.15)
    A = new["A"]
    draw_ray(ax, A, col["A"], "-", lw=2.2)
    ts = [A["d"]]
    ax.plot(*A["X"], "o", color=col["A"], ms=9, zorder=5)
    lines = [f"own X_A:  t = d_A = {A['d']:.2f}"]
    for k in ["B1", "B2"]:
        r = which[k]
        draw_ray(ax, r, col[k], "-" if which is new else "--", alpha=0.85 if which is new else 0.6)
        X = r["X"]; t = proj(X, A); ts.append(t)
        foot = A["o"] + t * A["dir"]
        ax.plot(*X, "o", color=col[k], ms=9, mfc=col[k] if which is new else "white", mew=2, zorder=5)
        ax.plot([X[0], foot[0]], [X[1], foot[1]], ":", color=col[k], lw=1.8)
        ax.plot(*foot, "_", color=col[k], ms=22, mew=3, zorder=5)
        lines.append(f"X_{k} → t = {t:.2f}")
    dA = np.mean(ts)
    fa = A["o"] + dA * A["dir"]
    ax.plot(*fa, "D", color="crimson", ms=10, zorder=7)
    ax.plot(*P, "k*", ms=14, zorder=8)
    lines += [f"d_A' = mean = {dA:.2f}", f"true {d_true_A:.2f}:  |err| {abs(A['d'] - d_true_A):.2f} → {abs(dA - d_true_A):.2f}"]
    ax.text(0.98, 0.02, "\n".join(lines), transform=ax.transAxes, ha="right", va="bottom", fontsize=9,
            bbox=dict(fc="white", ec="0.7", alpha=0.95), family="monospace")
    ax.plot([], [], "D", color="crimson", ls="none", label="new depth d_A' on A's new ray")
    ax.plot([], [], "_", color="k", ms=14, mew=3, ls="none", label="projection foot on A's ray")
    ax.plot([], [], "k*", ms=10, ls="none", label="true point")
    ax.legend(fontsize=8, loc="upper left", framealpha=0.95)

fig.suptitle("Depth update: own point + matched partners' 3-D points projected onto A's NEW ray, averaged "
             "(Jacobi: everyone uses last-iteration depths)", fontsize=12)
fig.tight_layout(rect=(0, 0, 1, 0.95))
out = "out/reproj_train/figures/viz_depth_proj_v2.png"
os.makedirs(os.path.dirname(out), exist_ok=True)
assert not os.path.exists(out), out
fig.savefig(out, dpi=130)
print(out)
