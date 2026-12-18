#!/usr/bin/env python3
"""3-D rays of frame 13 after the token update at step 16: before / v2 after / v3 after (env dvlt, CPU only).
Top: one ray per 6th patch, start points ×10 (directions true).  Bottom: TRUE scale, start points of all 864 patches.
  -> out/reproj_loop/token_ba_v3/K16_start16_login/rays_3d_v3.png"""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from reproj_loop.viz_rays import analyse, F, PS, H, W  # noqa: E402
from reproj_loop.viz_rays_3d import local, rays_of, draw  # noqa: E402

TXT = "#222222"
D2 = f"{ROOT}/out/reproj_loop/token_ba_v2/K16_start16"
D3 = f"{ROOT}/out/reproj_loop/token_ba_v3/K16_start16_login"


def main():
    G = 10.0
    m2, m3 = np.load(f"{D2}/maps_roma.npz"), np.load(f"{D3}/maps_roma.npz")
    src = [("before (DVLT@16)", m3["before_16_rays"][F]), ("v2 after (reprojection only)", m2["after_16_rays"][F]),
           ("v3 after (+ origin & direction terms)", m3["after_16_rays"][F])]
    cmap = plt.get_cmap("viridis")
    fig = plt.figure(figsize=(20, 13))
    for i, (name, r) in enumerate(src):
        Rk, xs, ys, o, vh, pin = rays_of(r.astype(np.float32))
        cols = cmap((xs / W) * 0.85 + (ys / H) * 0.15)
        a = fig.add_subplot(2, 3, i + 1, projection="3d")
        draw(a, local(Rk, o * G), local(Rk, vh), cols, 0.5,
             f"{name}\nstart points ×{G:.0f}, directions true\nline offset to c* median {np.median(Rk['line']):.4f}, "
             f"direction vs pinhole {np.median(Rk['err']):.2f} px")
        # bottom: true scale, all patches
        R = analyse(r.astype(np.float32))
        ys2, xs2 = np.meshgrid(np.arange(PS // 2, H, PS), np.arange(PS // 2, W, PS), indexing="ij")
        o2 = local(R, R["o"][ys2, xs2] - R["cstar"])
        c2 = cmap((xs2 / W) * 0.85 + (ys2 / H) * 0.15)
        a = fig.add_subplot(2, 3, i + 4, projection="3d")
        a.scatter(o2[..., 0].ravel(), o2[..., 1].ravel(), o2[..., 2].ravel(), c=c2.reshape(-1, 4), s=6, depthshade=False)
        a.scatter(0, 0, 0, marker="x", color=TXT, s=60)
        a.set_xlim(-0.015, 0.015); a.set_ylim(-0.015, 0.015); a.set_zlim(-0.015, 0.015)
        a.set_xlabel("x (right)"); a.set_ylabel("z (forward)"); a.set_zlabel("up"); a.view_init(elev=14, azim=-58)
        a.set_title(f"{name}: TRUE scale, start points of all 864 patches\n(zoom ±0.015 around c*), median |o − mean o| "
                    f"{np.median(R['off']):.4f}", fontsize=11, color=TXT, loc="left")
    fig.suptitle(f"Rays of frame {F} after the token update at loop step 16 (K16, RoMa); colour = position in the image (left→right)",
                 fontsize=13, color=TXT)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    p = f"{D3}/rays_3d_v3.png"; fig.savefig(p, dpi=100); print(p)


if __name__ == "__main__":
    main()
