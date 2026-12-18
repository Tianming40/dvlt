#!/usr/bin/env python3
"""What do DVLT's decoded rays look like?  One frame, loop step 4 vs 16 (K16, no injection; rays saved by token_ba_v2.py).
Per pixel DVLT outputs an origin o(p) and a direction v(p) (world frame).  A pinhole camera would have ONE centre that all
rays pass through and directions exactly K^-1 (x, y, 1) rotated.  Shown:
  top view  : rays of the middle image row near the camera (fitted camera frame), origins as dots
  |o - c̄|   : distance of each pixel's origin from the frame's mean origin (where DVLT puts the ray start)
  line → c* : distance of each ray LINE from the least-squares intersection point c* (does the bundle meet in one point?)
  DLT error : direction vs the best pinhole (DLT fit of the directions, as in fit_cameras) in px
  -> out/reproj_loop/figures/dvlt_rays.png   (env dvlt, CPU only)"""
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
H, W, PS = 336, 504, 14
F = 13                                                     # frame shown
TXT, SUB = "#222222", "#6b6b6b"


def dlt(dirs, st=6):
    """best pinhole for the directions (same as energy_check.fit_cameras) -> A with A v ~ (x, y, 1)"""
    yy, xx = np.meshgrid(np.arange(0, H, st) + 0.5, np.arange(0, W, st) + 0.5, indexing="ij")
    d = dirs[::st, ::st].reshape(-1, 3).astype(np.float64); d /= np.linalg.norm(d, axis=-1, keepdims=True)
    un, vn = (xx.ravel() * 2 / W - 1)[:, None], (yy.ravel() * 2 / H - 1)[:, None]
    z = np.zeros_like(d)
    M = np.concatenate([np.concatenate([d, z, -un * d], 1), np.concatenate([z, d, -vn * d], 1)], 0)
    V = np.linalg.eigh(M.T @ M)[1][:, 0].reshape(3, 3)
    A = np.array([[W / 2, 0, W / 2], [0, H / 2, H / 2], [0, 0, 1.0]]) @ V
    return A * np.sign(np.median(d @ A[2]))


def analyse(r):
    o, v = r[..., 3:].astype(np.float64), r[..., :3].astype(np.float64)
    vh = v / np.linalg.norm(v, axis=-1, keepdims=True)
    P = np.eye(3) - vh[..., :, None] * vh[..., None, :]                 # projector orthogonal to each ray
    cstar = np.linalg.solve(P.reshape(-1, 3, 3).sum(0), np.einsum("nij,nj->i", P.reshape(-1, 3, 3), o.reshape(-1, 3)))
    line = np.linalg.norm(np.einsum("hwij,hwj->hwi", P, cstar - o), axis=-1)
    off = np.linalg.norm(o - o.reshape(-1, 3).mean(0), axis=-1)
    A = dlt(v)
    yy, xx = np.meshgrid(np.arange(H) + 0.5, np.arange(W) + 0.5, indexing="ij")
    q = vh @ A.T
    err = np.hypot(q[..., 0] / q[..., 2] - xx, q[..., 1] / q[..., 2] - yy)
    # camera frame: z = mean viewing direction, x = image-right
    ez = vh.reshape(-1, 3).mean(0); ez /= np.linalg.norm(ez)
    ex = vh[H // 2, -1] - vh[H // 2, 0]; ex -= ex @ ez * ez; ex /= np.linalg.norm(ex)
    return dict(o=o, vh=vh, cstar=cstar, line=line, off=off, err=err, R=np.stack([ex, np.cross(ez, ex), ez]))


def main():
    z = np.load(f"{ROOT}/out/reproj_loop/token_ba_v2/K16/maps_none.npz")
    img = plt.imread(sorted(os.path.join(dp, f) for dp, _, fs in os.walk(f"{ROOT}/out/data/gt_00777c41d4_s10/probe_input") for f in fs)[F])
    res = {k: analyse(z[f"before_{k}_rays"][F]) for k in (4, 16)}
    dep = {k: float(np.median(z[f"before_{k}_depth"][F].astype(np.float32))) for k in (4, 16)}

    fig = plt.figure(figsize=(19, 9.6))
    gs = fig.add_gridspec(2, 4, width_ratios=[1.05, 1, 1, 1], hspace=0.28, wspace=0.25)
    vmax = dict(off=max(np.percentile(r["off"], 99) for r in res.values()), line=max(np.percentile(r["line"], 99) for r in res.values()),
                err=max(np.percentile(r["err"], 99) for r in res.values()))
    for i, k in enumerate((4, 16)):
        R = res[k]
        # --- top view of the middle row
        a = fig.add_subplot(gs[i, 0])
        cols = np.arange(4, W, 24)
        cmap = plt.get_cmap("viridis")
        for j, c in enumerate(cols):
            o = (R["o"][H // 2, c] - R["cstar"]) @ R["R"].T; v = R["vh"][H // 2, c] @ R["R"].T
            s = np.linspace(-0.03, 0.09, 2)
            a.plot(o[0] + s * v[0], o[2] + s * v[2], color=cmap(j / len(cols)), lw=0.9)
            a.scatter(o[0], o[2], s=14, color=cmap(j / len(cols)), zorder=3)
        a.scatter(0, 0, marker="x", s=60, color=TXT, zorder=4)
        a.text(0.002, -0.004, "c* (best common point)", fontsize=9, color=TXT)
        a.set_xlim(-0.035, 0.035); a.set_ylim(-0.02, 0.06); a.set_aspect("equal")
        a.set_xlabel("x (image right) [scene units]"); a.set_ylabel("z (viewing direction)")
        a.set_title(f"step {k}: rays of the middle image row (top view)\ndots = DVLT origins o(p), colour = image column",
                    loc="left", fontsize=10.5, color=TXT)
        for s_ in ("top", "right"):
            a.spines[s_].set_visible(False)
        # --- maps
        for jj, (key, lab, unit, cm) in enumerate((("off", "origin offset |o(p) − mean o|", "scene units", "magma"),
                                                   ("line", "distance of ray LINE to c*", "scene units", "magma"),
                                                   ("err", "direction vs best pinhole (DLT)", "px", "magma"))):
            a = fig.add_subplot(gs[i, jj + 1])
            im = a.imshow(R[key], cmap=cm, vmin=0, vmax=vmax[key])
            if key != "err" or True:
                for x in range(0, W, PS * 6):
                    a.axvline(x, color="white", lw=0.3, alpha=0.4)
                for y in range(0, H, PS * 6):
                    a.axhline(y, color="white", lw=0.3, alpha=0.4)
            a.set_xticks([]); a.set_yticks([])
            med = float(np.median(R[key])); p95 = float(np.percentile(R[key], 95))
            extra = f" ({med / dep[k]:.2%} of depth)" if unit == "scene units" else ""
            a.set_title(f"step {k}: {lab}\nmedian {med:.4f} {unit}{extra}\np95 {p95:.4f} {unit}", loc="left", fontsize=10, color=TXT)
            cb = fig.colorbar(im, ax=a, fraction=0.035, pad=0.02); cb.ax.tick_params(labelsize=8)
    ax_img = fig.add_axes([0.0, 0.42, 0.11, 0.11]); ax_img.imshow(img); ax_img.axis("off")
    fig.suptitle(f"DVLT's decoded rays are NOT a pinhole camera: frame {F} of the s10 scene, K16 without injection "
                 f"(grid lines every 6 patches = 84 px; median depth {dep[16]:.2f})", fontsize=12.5, color=TXT)
    p = f"{ROOT}/out/reproj_loop/figures/dvlt_rays.png"; fig.savefig(p, dpi=115, bbox_inches="tight"); print(p)


if __name__ == "__main__":
    main()
