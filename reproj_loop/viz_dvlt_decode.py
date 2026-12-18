#!/usr/bin/env python3
"""What DVLT@16 actually decodes on s10 (stage-1 step_decode dump, fp16, CPU, no model run):
  - per-pixel ray SEGMENTS o_px -> X = o_px + d_px · r_px for a few frames (one per patch centre), coloured by depth confidence
  - the point map X of all frames (subsampled), coloured by depth confidence (log scale)
  - cameras: official (rays_to_pose: RANSAC on ray directions, centre = mean ray origin), camera head (pose_enc), GT (Sim3-aligned
    to the official centres) as frusta + trajectories
  -> out/reproj_train/figures/dvlt_decode_3d.html (interactive) and dvlt_decode_3d.png (static views)"""
import argparse
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, f"{ROOT}/src")
from dvlt.common.rays import rays_to_pose  # noqa: E402
from reproj_loop.camhead_vs_rays import quat_to_mat  # noqa: E402
from reproj_train.model import umeyama  # noqa: E402

FIGDIR = f"{ROOT}/out/reproj_train/figures"
OFFICIAL, HEAD, GT = "#257de0", "#f47230", "#1a1a1a"


def load(K):
    z = np.load(f"{ROOT}/out/stage1_2_collapse/stepdecode_s10_K{K}/step_{K - 1:02d}.npz")
    meta = np.load(f"{ROOT}/out/stage1_2_collapse/stepdecode_s10_K{K}/meta.npz", allow_pickle=True)
    d = z["depth"][..., 0].astype(np.float32); rays = z["rays"].astype(np.float32)
    conf = z["depth_conf"].astype(np.float32); pe = z["pose_enc"].astype(np.float64)
    S, H, W = d.shape
    X = rays[..., 3:] + d[..., None] * rays[..., :3]
    c2w, Kc = rays_to_pose(torch.from_numpy(rays)[None], torch.ones(1, S, H, W), H, W, 14)
    off = dict(R=c2w[0, :, :3, :3].numpy().astype(np.float64), c=c2w[0, :, :3, 3].numpy().astype(np.float64), K=Kc[0].numpy())
    fxh, fyh = (W / 2) / np.tan(pe[:, 8] / 2), (H / 2) / np.tan(pe[:, 7] / 2)
    Kh = np.zeros((S, 3, 3)); Kh[:, 0, 0], Kh[:, 1, 1], Kh[:, 0, 2], Kh[:, 1, 2], Kh[:, 2, 2] = fxh, fyh, W / 2, H / 2, 1
    head = dict(R=quat_to_mat(pe[:, 3:7]), c=pe[:, :3], K=Kh)
    g = meta["gt_c2w"].astype(np.float64); g = np.linalg.inv(g[0])[None] @ g
    s, Ra, t = umeyama(torch.from_numpy(g[:, :3, 3]), torch.from_numpy(off["c"]))
    s, Ra, t = float(s), Ra.numpy(), t.numpy()
    Kg = meta["gt_intrinsics"].astype(np.float64).copy(); Kg[:2] *= W / (2 * Kg[0, 2])
    gt = dict(R=Ra[None] @ g[:, :3, :3], c=(s * g[:, :3, 3] @ Ra.T + t), K=np.broadcast_to(Kg, (S, 3, 3)))
    return dict(d=d, rays=rays, conf=conf, X=X, off=off, head=head, gt=gt, S=S, H=H, W=W)


def frustum(cam, f, H, W, s):
    """5 corner points (centre + 4 image corners at depth s) -> line list"""
    Ki = np.linalg.inv(cam["K"][f])
    pts = [cam["c"][f]]
    for u, v in ((0, 0), (W, 0), (W, H), (0, H)):
        dirc = Ki @ np.array([u, v, 1.0])
        pts.append(cam["c"][f] + cam["R"][f] @ dirc * s)
    c, a, b, e, g = pts
    return [c, a, None, c, b, None, c, e, None, c, g, None, a, b, e, g, a, None]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--K", type=int, default=16)
    ap.add_argument("--frames", type=int, nargs="+", default=[3, 8, 18, 26])
    ap.add_argument("--ray-step", type=int, default=28, help="one ray every N px (14 = every patch centre)")
    ap.add_argument("--pt-step", type=int, default=6)
    a = ap.parse_args()
    import plotly.graph_objects as go
    D = load(a.K)
    S, H, W = D["S"], D["H"], D["W"]
    lc = np.log(D["conf"])
    cmin, cmax = np.percentile(lc, 1), np.percentile(lc, 99)
    radius = np.linalg.norm(D["off"]["c"] - D["off"]["c"].mean(0), axis=1).mean()
    fs = 0.25 * radius
    tick = np.array([3, 5, 10, 20, 40, 80])
    cbar = dict(title="depth conf", tickvals=np.log(tick).tolist(), ticktext=[str(t) for t in tick], len=0.6)
    traces = []
    # point map of all frames
    sl = (slice(None), slice(a.pt_step // 2, None, a.pt_step), slice(a.pt_step // 2, None, a.pt_step))
    P_ = D["X"][sl].reshape(-1, 3); C_ = lc[sl].ravel()
    traces.append(go.Scatter3d(x=P_[:, 0], y=P_[:, 1], z=P_[:, 2], mode="markers", name=f"points, all {S} frames",
                               marker=dict(size=1.2, color=C_, colorscale="Viridis", cmin=cmin, cmax=cmax, colorbar=cbar, opacity=0.6)))
    # ray segments of the chosen frames
    st = a.ray_step
    for f in a.frames:
        ys, xs = np.mgrid[st // 2:H:st, st // 2:W:st]
        o = D["rays"][f, ys, xs, 3:].reshape(-1, 3); X = D["X"][f, ys, xs].reshape(-1, 3); c = lc[f, ys, xs].ravel()
        xyz, col = [], []
        for i in range(len(o)):
            xyz += [o[i], X[i], [np.nan] * 3]; col += [c[i], c[i], c[i]]
        xyz = np.array(xyz)
        traces.append(go.Scatter3d(x=xyz[:, 0], y=xyz[:, 1], z=xyz[:, 2], mode="lines", name=f"rays frame {f}",
                                   line=dict(width=2, color=col, colorscale="Viridis", cmin=cmin, cmax=cmax)))
        oa = D["rays"][f, ::7, ::7, 3:].reshape(-1, 3)
        traces.append(go.Scatter3d(x=oa[:, 0], y=oa[:, 1], z=oa[:, 2], mode="markers", name=f"ray origins frame {f}",
                                   marker=dict(size=1.5, color="#ec4647")))
    # cameras
    for key, colr, lab in (("off", OFFICIAL, "official camera (rays_to_pose)"), ("head", HEAD, "camera head"), ("gt", GT, "GT (Sim3-aligned)")):
        cam = D[key]
        L = []
        for f in range(S):
            L += frustum(cam, f, H, W, fs)
        L = np.array([p if p is not None else [np.nan] * 3 for p in L])
        traces.append(go.Scatter3d(x=L[:, 0], y=L[:, 1], z=L[:, 2], mode="lines", name=lab, line=dict(width=3, color=colr),
                                   legendgroup=key))
        traces.append(go.Scatter3d(x=cam["c"][:, 0], y=cam["c"][:, 1], z=cam["c"][:, 2], mode="lines+markers", legendgroup=key,
                                   showlegend=False, line=dict(width=2, color=colr, dash="dot"), marker=dict(size=3, color=colr),
                                   text=[f"{lab} frame {f}" for f in range(S)], hoverinfo="text"))
    fig = go.Figure(traces)
    fig.update_layout(title=f"DVLT@{a.K} decode on s10: rays (frames {a.frames}), point map and cameras; colour = depth confidence",
                      scene=dict(aspectmode="data", xaxis_title="x", yaxis_title="y", zaxis_title="z",
                                 camera=dict(up=dict(x=0, y=-1, z=0), eye=dict(x=0.0, y=-0.6, z=-1.8))),
                      legend=dict(itemsizing="constant"), margin=dict(l=0, r=0, t=40, b=0), template="plotly_white")
    os.makedirs(FIGDIR, exist_ok=True)
    out = f"{FIGDIR}/dvlt_decode_3d_K{a.K}.html"
    fig.write_html(out, include_plotlyjs="cdn")
    print(out)

    # static PNG: top view + side view + confidence maps of the chosen frames
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(16, 9.5), facecolor="white")
    gs = fig.add_gridspec(2, 4, height_ratios=[1.35, 1], hspace=0.25, wspace=0.18)
    for j, (ia, ib, name) in enumerate(((0, 2, "top view (x–z)"), (0, 1, "front view (x–y)"))):
        ax = fig.add_subplot(gs[0, 2 * j:2 * j + 2])
        sc = ax.scatter(P_[:, ia], P_[:, ib], c=C_, s=0.3, cmap="viridis", vmin=cmin, vmax=cmax, alpha=0.5, linewidths=0)
        for f in a.frames:
            ys, xs = np.mgrid[st // 2:H:st * 2, st // 2:W:st * 2]
            o = D["rays"][f, ys, xs, 3:].reshape(-1, 3); X = D["X"][f, ys, xs].reshape(-1, 3)
            for i in range(len(o)):
                ax.plot([o[i, ia], X[i, ia]], [o[i, ib], X[i, ib]], color="#6b6b6b", lw=0.3, alpha=0.6)
        for key, colr, lab in (("gt", GT, "GT (Sim3-aligned)"), ("off", OFFICIAL, "official camera"), ("head", HEAD, "camera head")):
            c = D[key]["c"]
            ax.plot(c[:, ia], c[:, ib], "-o", color=colr, ms=3, lw=1.2, label=lab)
            for f in range(S):
                ax_ = D[key]["R"][f][:, 2] * fs
                ax.plot([c[f, ia], c[f, ia] + ax_[ia]], [c[f, ib], c[f, ib] + ax_[ib]], color=colr, lw=0.8)
        ax.set_aspect("equal"); ax.set_title(name, loc="left", fontsize=10)
        if ib == 1:
            ax.invert_yaxis()
        ax.legend(frameon=False, fontsize=8, loc="best")
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
        ax.tick_params(labelsize=7)
    for j, f in enumerate(a.frames[:4]):
        ax = fig.add_subplot(gs[1, j])
        im = ax.imshow(lc[f], cmap="viridis", vmin=cmin, vmax=cmax)
        ax.set_title(f"frame {f}: depth confidence", fontsize=9, loc="left"); ax.set_xticks([]); ax.set_yticks([])
    cb = fig.colorbar(im, ax=fig.axes[2:], fraction=0.012, pad=0.01, ticks=np.log(tick))
    cb.ax.set_yticklabels([str(t) for t in tick]); cb.set_label("depth conf (log)", fontsize=8)
    fig.suptitle(f"DVLT@{a.K} on s10: point map (colour = depth confidence), grey = ray segments origin→point of frames {a.frames}, "
                 f"cameras with optical axes", fontsize=11, x=0.02, ha="left")
    png = f"{FIGDIR}/dvlt_decode_3d_K{a.K}.png"
    fig.savefig(png, dpi=130, bbox_inches="tight")
    print(png)


if __name__ == "__main__":
    main()
