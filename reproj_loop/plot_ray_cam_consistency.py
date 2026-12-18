#!/usr/bin/env python3
"""Figure for reproj_loop/ray_cam_consistency.py: self-reprojection offset of DVLT's point map on s10 (CPU, step_decode dumps).
  -> out/reproj_train/figures/ray_cam_consistency.png"""
import os
import sys

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, f"{ROOT}/src")
from dvlt.common.rays import rays_to_pose  # noqa: E402
from reproj_loop.camhead_vs_rays import quat_to_mat  # noqa: E402
from reproj_loop.ray_cam_consistency import project  # noqa: E402

FIG = f"{ROOT}/out/reproj_train/figures/ray_cam_consistency.png"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#1a1a1a", "#6b6b6b", "#e6e6e6"
SEQ = LinearSegmentedColormap.from_list("blue", ["#f4f8fe", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0f4a96"])


def fields(K):
    z = np.load(f"{ROOT}/out/stage1_2_collapse/stepdecode_s10_K{K}/step_{K - 1:02d}.npz")
    d = torch.from_numpy(z["depth"][..., 0].astype(np.float32))
    rays = torch.from_numpy(z["rays"].astype(np.float32))
    pe = torch.from_numpy(z["pose_enc"].astype(np.float64)).float()
    S, H, W = d.shape
    X = rays[..., 3:] + d[..., None] * rays[..., :3]
    ys, xs = torch.meshgrid(torch.arange(H).float() + 0.5, torch.arange(W).float() + 0.5, indexing="ij")
    c2w, Kc = rays_to_pose(rays[None], torch.ones(1, S, H, W), H, W, 14)
    R, T, Ki = c2w[0, :, :3, :3], c2w[0, :, :3, 3], Kc[0]
    u, v, _ = project(X, R, T, Ki[:, 0, 0], Ki[:, 1, 1], Ki[:, 0, 2], Ki[:, 1, 2])
    off = dict(du=(u - xs).numpy(), dv=(v - ys).numpy())
    Rh = torch.from_numpy(quat_to_mat(pe[:, 3:7].double().numpy())).float()
    fxh, fyh = (W / 2) / torch.tan(pe[:, 8] / 2), (H / 2) / torch.tan(pe[:, 7] / 2)
    uh, vh, _ = project(X, Rh, pe[:, :3], fxh, fyh, torch.full((S,), W / 2), torch.full((S,), H / 2))
    off["head"] = torch.hypot(uh - xs, vh - ys).numpy()
    off["off"] = np.hypot(off["du"], off["dv"])
    off["r"] = (torch.hypot(xs - W / 2, ys - H / 2) / np.hypot(W / 2, H / 2)).numpy()
    return off


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)


def main():
    a16, a32 = fields(16), fields(32)
    S, H, W = a16["off"].shape
    med16 = np.array([np.median(a16["off"][f]) for f in range(S)])
    med32 = np.array([np.median(a32["off"][f]) for f in range(S)])
    order = np.argsort(med16)
    pick = [order[0], order[S // 2], order[-1]]

    fig = plt.figure(figsize=(15, 8.6), facecolor="white")
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 0.95], hspace=0.38, wspace=0.22)
    vmax = 8.0
    for i, f in enumerate(pick):
        ax = fig.add_subplot(gs[0, i])
        im = ax.imshow(np.clip(a16["off"][f], 0, vmax), cmap=SEQ, vmin=0, vmax=vmax)
        st = 28
        yy, xx = np.mgrid[st // 2:H:st, st // 2:W:st]
        ax.quiver(xx, yy, a16["du"][f][yy, xx], a16["dv"][f][yy, xx], color=ORANGE, angles="xy", scale_units="xy", scale=0.25,
                  width=0.004, headwidth=3)
        lab = ["best", "median", "worst"][i]
        ax.set_title(f"frame {f} ({lab}): median {med16[f]:.2f} px", fontsize=10, color=INK, loc="left")
        ax.set_xticks([]); ax.set_yticks([])
    cb = fig.colorbar(im, ax=fig.axes[:3], fraction=0.015, pad=0.01)
    cb.set_label("offset [px] (clipped at 8)", fontsize=8, color=INK2); cb.ax.tick_params(labelsize=8, colors=INK2)
    fig.text(0.125, 0.93, "DVLT@16 on s10: point X = o + d·r re-projected into its own frame with the official camera (RANSAC) — "
             "colour = offset, arrows = offset direction ×4", fontsize=11, color=INK)

    # CDF
    ax = fig.add_subplot(gs[1, 0]); style(ax)
    for e, c, lab in ((a16["off"], BLUE, "K16 official camera"), (a16["head"], ORANGE, "K16 camera head"),
                      (a32["off"], AQUA, "K32 official camera")):
        s = np.sort(e.ravel()[::7]); ax.plot(s, np.linspace(0, 1, len(s)), color=c, lw=2, label=f"{lab} (median {np.median(e):.2f} px)")
    ax.axhline(0.5, color=INK2, lw=0.6, ls=":")
    ax.set_xlim(0, 15); ax.set_xlabel("offset [px]", fontsize=9, color=INK2); ax.set_ylabel("fraction of pixels", fontsize=9, color=INK2)
    ax.set_title("Cumulative distribution of the offset", fontsize=10, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="lower right")

    # per frame
    ax = fig.add_subplot(gs[1, 1]); style(ax)
    xi = np.arange(S); w = 0.4
    ax.bar(xi - w / 2, med16, w - 0.04, color=BLUE, label="K16", edgecolor="white", linewidth=0.5)
    ax.bar(xi + w / 2, med32, w - 0.04, color=AQUA, label="K32", edgecolor="white", linewidth=0.5)
    ax.set_xticks(xi[::3]); ax.set_xlabel("frame", fontsize=9, color=INK2); ax.set_ylabel("median offset [px]", fontsize=9, color=INK2)
    ax.set_title("Per-frame median offset (official camera)", fontsize=10, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="upper left")

    # vs radius
    ax = fig.add_subplot(gs[1, 2]); style(ax)
    bins = np.linspace(0, 1, 13); cen = (bins[1:] + bins[:-1]) / 2
    for e, c, lab in ((a16["off"], BLUE, "K16 official camera"), (a16["head"], ORANGE, "K16 camera head"),
                      (a32["off"], AQUA, "K32 official camera")):
        r = np.broadcast_to(a16["r"], e.shape).ravel()[::5]; ev = e.ravel()[::5]
        idx = np.digitize(r, bins) - 1
        ax.plot(cen, [np.median(ev[idx == b]) for b in range(len(cen))], color=c, lw=2, marker="o", ms=4, label=lab)
    ax.set_xlabel("distance from image centre (0 = centre, 1 = corner)", fontsize=9, color=INK2)
    ax.set_ylabel("median offset [px]", fontsize=9, color=INK2)
    ax.set_title("Offset vs radius", fontsize=10, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    os.makedirs(os.path.dirname(FIG), exist_ok=True)
    fig.savefig(FIG, dpi=130, bbox_inches="tight")
    print(FIG, "frames", pick, "medians", med16[pick])


if __name__ == "__main__":
    main()
