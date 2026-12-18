#!/usr/bin/env python3
"""Visualise stored RoMa v2 matches (compute_matches.py) for a few frame pairs of the s10 scene (env `dvlt`).
Top: random matches with overlap > 0.5, colour = distance to the GT match (grey: not GT-visible).
Bottom (frame a grid): overlap, frame b warped into a, error to GT, spread (edge flag).

  python reproj_loop/viz_matches.py            # one pair per overlap level -> out/reproj_loop/match_viz/
  python reproj_loop/viz_matches.py --pairs 0-1 3-9
"""
import argparse
import os

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SC = f"{ROOT}/out/data/gt_00777c41d4_s10"
W, H = 504, 336
COL = {"< 1 px": "#0ca30c", "1-3 px": "#eda100", "> 3 px": "#e34948", "not GT-visible": "#b5b5b0"}


def show(i, j, n, out, rng):
    q = np.load(f"{SC}/roma/pair_{i:03d}_{j:03d}.npz")
    names = np.load(f"{SC}/roma/meta.npz")["names"]
    A, B = (np.asarray(Image.open(f"{SC}/probe_input/{names[k]}").convert("RGB").resize((W, H), Image.BICUBIC)) for k in (i, j))
    u, ov, vis, ug, sp = q["u_ab"], q["ov_ab"].astype(float), q["vis_ab"], q["ugt_ab"], q["spread_ab"].astype(float)
    err = np.linalg.norm(u - ug, axis=-1)
    ok = ov > 0.5
    fig = plt.figure(figsize=(15, 10.6))
    gs = fig.add_gridspec(2, 4, height_ratios=[2.0, 1])
    a = fig.add_subplot(gs[0, :])
    gap = 12
    a.imshow(np.concatenate([A, np.full((H, gap, 3), 255, np.uint8), B], 1))
    ys, xs = np.nonzero(ok)
    if len(ys):
        # spread over the image: one random match per cell of a coarse grid, then subsample
        perm = rng.permutation(len(ys)); cell = (ys[perm] // 24) * 100 + xs[perm] // 24
        _, first = np.unique(cell, return_index=True)
        idx = perm[first]; idx = rng.permutation(idx)[:n]
        for lab, sel in [("not GT-visible", ~vis[ys, xs]), ("< 1 px", vis[ys, xs] & (err[ys, xs] < 1)),
                         ("1-3 px", vis[ys, xs] & (err[ys, xs] >= 1) & (err[ys, xs] < 3)), ("> 3 px", vis[ys, xs] & (err[ys, xs] >= 3))]:
            k = idx[sel[idx]]
            p0 = np.stack([xs[k], ys[k]], -1).astype(float)                       # imshow puts pixel centres at integers
            p1 = u[ys[k], xs[k]] - 0.5 + np.array([W + gap, 0])
            a.add_collection(LineCollection(np.stack([p0, p1], 1), colors=COL[lab], linewidths=0.8, alpha=0.75))
            for p in (p0, p1):
                a.scatter(p[:, 0], p[:, 1], s=9, color=COL[lab], edgecolors="white", linewidths=0.3, zorder=3)
    a.set_xlim(-0.5, 2 * W + gap - 0.5); a.set_ylim(H - 0.5, -0.5); a.axis("off")
    m = ok & vis
    med = np.median(err[m]) if m.any() else float("nan")
    a.set_title(f"frame {i} -> frame {j}   |   overlap > 0.5: {ok.mean():.0%}, GT-visible: {vis.mean():.0%}   |   "
                f"error median {med:.2f} px, < 1 px {np.mean(err[m] < 1) if m.any() else float('nan'):.0%}   |   "
                f"overlap > 0.5 but not GT-visible: {(ok & ~vis).sum() / max(ok.sum(), 1):.0%}", fontsize=11)
    a.legend(handles=[Line2D([], [], color=c, lw=2, label=l) for l, c in COL.items()], loc="lower center", ncol=4,
             bbox_to_anchor=(0.5, -0.09), frameon=False)
    g = torch.from_numpy(u / np.array([W, H]) * 2 - 1).float()[None]
    wb = F.grid_sample(torch.from_numpy(B.copy()).permute(2, 0, 1).float()[None] / 255, g, align_corners=False, padding_mode="zeros")[0].permute(1, 2, 0).numpy()
    wb = np.where(ok[..., None], wb, 1.0)
    for c, (im, t, kw) in enumerate([
            (ov, "overlap probability", dict(cmap="Blues", vmin=0, vmax=1)),
            (wb, f"frame {j} warped into frame {i} (overlap > 0.5)", {}),
            (np.where(m, err, np.nan), "distance to GT match [px]", dict(cmap="viridis", vmin=0, vmax=3)),
            (np.where(ok, sp, np.nan), "spread of the 4 cells [px]", dict(cmap="viridis", vmin=0, vmax=5))]):
        b = fig.add_subplot(gs[1, c])
        if kw and kw["cmap"] == "viridis":
            b.imshow(A, alpha=0.35)
        h = b.imshow(im, **kw); b.axis("off"); b.set_title(t, fontsize=10)
        if kw:
            fig.colorbar(h, ax=b, fraction=0.032, pad=0.02)
    fig.tight_layout()
    f = f"{out}/pair_{i:03d}_{j:03d}.png"
    fig.savefig(f, dpi=110); plt.close(fig)
    print(f, f"ok {ok.mean():.2f} vis {vis.mean():.2f} med {med:.2f} ok&~vis {(ok & ~vis).sum() / max(ok.sum(), 1):.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", nargs="*", default=None)
    ap.add_argument("--n", type=int, default=90)
    ap.add_argument("--out", default=f"{ROOT}/out/reproj_loop/match_viz")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(0)
    if a.pairs:
        pairs = [tuple(int(x) for x in p.split("-")) for p in a.pairs]
    else:                                   # the pair whose error is the MEDIAN of its visibility level (not hand-picked)
        s = np.load(f"{SC}/roma/summary.npz"); V, E = s["vis_frac"], s["epe_med"]
        pairs = []
        for lo, hi in [(.6, 1.01), (.4, .6), (.2, .4), (.05, .2), (0, .05)]:
            c = [(E[i, j], i, j) for i in range(27) for j in range(i + 1, 27) if lo <= V[i, j] < hi and np.isfinite(E[i, j])]
            c.sort(); pairs.append(c[len(c) // 2][1:])
    for i, j in pairs:
        show(i, j, a.n, a.out, rng)


if __name__ == "__main__":
    main()
