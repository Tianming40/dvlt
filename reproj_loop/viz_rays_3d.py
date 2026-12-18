#!/usr/bin/env python3
"""3-D picture of DVLT's decoded rays vs an ideal pinhole camera (frame 13, K16 without injection, rays from token_ba_v2.py).
One ray per patch (every 3rd patch).  Deviations from the best pinhole (common point c*, DLT directions) are EXAGGERATED
by --gain in panels b/c so that they become visible; panel d is true scale, zoomed to the camera centre.
  -> out/reproj_loop/figures/dvlt_rays_3d.png   (env dvlt, CPU only)"""
import argparse
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from reproj_loop.viz_rays import analyse, dlt, H, W, PS, F  # noqa: E402

TXT = "#222222"


def local(R, P):
    """world -> camera frame (x right, y down, z forward) -> plotting axes (x, z, -y)"""
    q = P @ R["R"].T
    return np.stack([q[..., 0], q[..., 2], -q[..., 1]], -1)


def rays_of(r, step=6):
    R = analyse(r)
    A = dlt(r[..., :3].astype(np.float64))
    ys, xs = np.meshgrid(np.arange(PS // 2, H, PS * step), np.arange(PS // 2, W, PS * step), indexing="ij")
    pin = np.stack([xs + 0.5, ys + 0.5, np.ones_like(xs, dtype=float)], -1) @ np.linalg.inv(A).T
    pin /= np.linalg.norm(pin, axis=-1, keepdims=True)
    vh = R["vh"][ys, xs]
    pin *= np.sign((pin * vh).sum(-1, keepdims=True))
    o = R["o"][ys, xs] - R["cstar"]
    return R, xs, ys, o, vh, pin


def draw(a, origins, dirs, cols, L, title):
    for o, v, c in zip(origins.reshape(-1, 3), dirs.reshape(-1, 3), cols.reshape(-1, 4)):
        a.plot([o[0], o[0] + L * v[0]], [o[1], o[1] + L * v[1]], [o[2], o[2] + L * v[2]], color=c, lw=1.2)
        a.plot([o[0], o[0] - 0.12 * v[0]], [o[1], o[1] - 0.12 * v[1]], [o[2], o[2] - 0.12 * v[2]], color=c, lw=0.8, ls=":")
        a.scatter(*o, color=c, s=22, depthshade=False)
    a.scatter(0, 0, 0, marker="x", color=TXT, s=50)
    a.set_title(title, fontsize=11, color=TXT, loc="left")
    a.set_xlabel("x (right)"); a.set_ylabel("z (forward)"); a.set_zlabel("up")
    a.view_init(elev=14, azim=-58)
    a.set_xlim(-0.3, 0.3); a.set_ylim(-0.12, 0.5); a.set_zlim(-0.2, 0.2); a.set_box_aspect((0.6, 0.62, 0.4))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gain", type=float, default=10.0)
    a_ = ap.parse_args()
    G = a_.gain
    z = np.load(f"{ROOT}/out/reproj_loop/token_ba_v2/K16/maps_none.npz")
    fig = plt.figure(figsize=(17, 13))
    L = 0.5
    data = {k: rays_of(z[f"before_{k}_rays"][F]) for k in (4, 16)}
    R4, xs, ys, _, _, _ = data[4]
    cmap = plt.get_cmap("viridis")
    cols = cmap((xs / W) * 0.85 + (ys / H) * 0.15)

    # (a) ideal pinhole
    a = fig.add_subplot(2, 2, 1, projection="3d")
    _, _, _, o, vh, pin = data[4]
    draw(a, local(R4, np.zeros_like(o)), local(R4, pin), cols, L,
         "(a) ideal pinhole camera (fitted to the same frame):\nall rays start at ONE point ×")
    for p in ([0, 0], [W, 0], [W, H], [0, H], [0, 0]):
        pass
    # (b), (c) DVLT, exaggerated
    for i, k in enumerate((4, 16)):
        Rk, _, _, o, vh, pin = data[k]
        ov = o * G
        dv = vh                                                          # directions: true
        a = fig.add_subplot(2, 2, 2 + i, projection="3d")
        med_o = float(np.median(np.linalg.norm(o, axis=-1)))
        draw(a, local(Rk, ov), local(Rk, dv), cols, L,
             f"({'bc'[i]}) DVLT step {k}: start points ×{G:.0f} (directions true)\neach patch starts somewhere else; extended backwards (dotted)\nthe rays do not meet in the common point ×\n"
             f"(true median origin offset {med_o:.4f}, line offset {np.median(Rk['line']):.4f} scene units)")
    # (d) true scale, zoom at the camera centre, step 4, every patch
    a = fig.add_subplot(2, 2, 4, projection="3d")
    R4b = analyse(z["before_4_rays"][F])
    ys2, xs2 = np.meshgrid(np.arange(PS // 2, H, PS), np.arange(PS // 2, W, PS), indexing="ij")
    o2 = local(R4b, R4b["o"][ys2, xs2] - R4b["cstar"]); v2 = local(R4b, R4b["vh"][ys2, xs2])
    c2 = cmap((xs2 / W) * 0.85 + (ys2 / H) * 0.15)
    a.scatter(o2[..., 0].ravel(), o2[..., 1].ravel(), o2[..., 2].ravel(), c=c2.reshape(-1, 4), s=6)
    for j in range(0, o2.shape[0], 4):
        for i in range(0, o2.shape[1], 6):
            o, v = o2[j, i], v2[j, i]
            a.plot([o[0], o[0] + 0.04 * v[0]], [o[1], o[1] + 0.04 * v[1]], [o[2], o[2] + 0.04 * v[2]], color=c2[j, i], lw=0.8)
    a.scatter(0, 0, 0, marker="x", color=TXT, s=60)
    a.set_xlim(-0.04, 0.04); a.set_ylim(-0.03, 0.05); a.set_zlim(-0.04, 0.04)
    a.set_title("(d) DVLT step 4, TRUE scale, zoom to ±0.04 around c*:\nthe start points of all 864 patches (dots) form a small cloud, not a point",
                fontsize=11, color=TXT, loc="left")
    a.set_xlabel("x (right)"); a.set_ylabel("z (forward)"); a.set_zlabel("up"); a.view_init(elev=18, azim=-62)
    fig.suptitle(f"DVLT's decoded rays in 3-D (frame {F}, K16 without injection); colour = position in the image (left→right); "
                 f"one ray per patch (every 6th patch in a–c); median depth ≈ 0.6", fontsize=12.5, color=TXT)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    p = f"{ROOT}/out/reproj_loop/figures/dvlt_rays_3d.png"; fig.savefig(p, dpi=110); print(p)


if __name__ == "__main__":
    main()
