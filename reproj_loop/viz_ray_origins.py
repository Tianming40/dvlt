#!/usr/bin/env python3
"""Per-pixel ray ORIGINS o_px vs the single camera centre DVLT finally reports (s10, DVLT@K step_decode dump, CPU):
  official centre c = mean of o_px (rays_to_pose), camera-head centre, GT centre (Sim3-aligned to the official centres).
  Offsets o_px − c expressed in the official camera frame (x right, y down, z forward), divided by the frame's median depth
  (dimensionless; × f ≈ px shift of a point at that depth for a sideways offset).
  -> out/reproj_train/figures/ray_origins_K{K}.png and ray_origins_K{K}.html (3-D, zoom on the camera centres)"""
import argparse
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from reproj_loop.viz_dvlt_decode import FIGDIR, GT, HEAD, OFFICIAL, load  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--K", type=int, default=16)
    ap.add_argument("--frames", type=int, nargs="+", default=[3, 8, 18, 26])
    a = ap.parse_args()
    D = load(a.K)
    S, H, W = D["S"], D["H"], D["W"]
    f_px = float(D["off"]["K"][:, 0, 0].mean())
    ys, xs = np.mgrid[0:H, 0:W]
    rad = np.hypot(xs + 0.5 - W / 2, ys + 0.5 - H / 2) / np.hypot(W / 2, H / 2)

    def rel(f, p):
        """world point(s) p -> official camera frame of f, / median depth"""
        R, c = D["off"]["R"][f], D["off"]["c"][f]
        return ((p - c) @ R) / np.median(D["d"][f])

    # per-frame summary over all frames
    stats = []
    for f in range(S):
        o = D["rays"][f, ..., 3:].reshape(-1, 3).astype(np.float64)
        e = np.linalg.norm(rel(f, o), axis=-1)
        stats.append(dict(spread_med=np.median(e), spread_p90=np.percentile(e, 90),
                          head=np.linalg.norm(rel(f, D["head"]["c"][f])), gt=np.linalg.norm(rel(f, D["gt"]["c"][f]))))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    nf = len(a.frames)
    fig = plt.figure(figsize=(4.2 * nf, 12.5), facecolor="white")
    gs = fig.add_gridspec(4, nf, height_ratios=[1, 1, 0.75, 0.85], hspace=0.42, wspace=0.28)
    for j, f in enumerate(a.frames):
        o = rel(f, D["rays"][f, ..., 3:].reshape(-1, 3).astype(np.float64))
        sub = slice(None, None, 3)
        ch, cg = rel(f, D["head"]["c"][f]), rel(f, D["gt"]["c"][f])
        for row, (ia, ib, lab) in enumerate(((0, 1, ("x (right)", "y (down)")), (0, 2, ("x (right)", "z (forward)")))):
            ax = fig.add_subplot(gs[row, j])
            sc = ax.scatter(o[sub, ia], o[sub, ib], c=rad.ravel()[sub], s=0.4, cmap="viridis", vmin=0, vmax=1, linewidths=0, alpha=0.7)
            ax.plot(0, 0, "o", color=OFFICIAL, ms=8, mfc="none", mew=2, label="official centre = mean origin")
            ax.plot(ch[ia], ch[ib], "s", color=HEAD, ms=7, label="camera head centre")
            ax.plot(cg[ia], cg[ib], "*", color=GT, ms=11, label="GT centre (Sim3)")
            ax.set_xlabel(lab[0] + " / median depth", fontsize=8); ax.set_ylabel(lab[1] + " / median depth", fontsize=8)
            ax.set_aspect("equal", adjustable="datalim"); ax.tick_params(labelsize=7)
            ax.grid(True, color="#e6e6e6", lw=0.6); ax.set_axisbelow(True)
            for s_ in ("top", "right"):
                ax.spines[s_].set_visible(False)
            if ib == 1:
                ax.invert_yaxis()
            if row == 0:
                ax.set_title(f"frame {f}: origins (front view)\nspread median {stats[f]['spread_med']:.4f} "
                             f"(≈{stats[f]['spread_med'] * f_px:.2f} px)", fontsize=9, loc="left")
            else:
                ax.set_title(f"frame {f}: origins (top view)", fontsize=9, loc="left")
            if j == 0 and row == 0:
                ax.legend(frameon=False, fontsize=7, loc="upper left", markerscale=0.8)
        ax = fig.add_subplot(gs[2, j])
        e = np.linalg.norm(rel(f, D["rays"][f, ..., 3:].reshape(-1, 3).astype(np.float64)), axis=-1).reshape(H, W)
        im = ax.imshow(e, cmap="Blues", vmin=0, vmax=np.percentile(e, 99))
        ax.set_title(f"frame {f}: |o_px − c| / median depth", fontsize=9, loc="left"); ax.set_xticks([]); ax.set_yticks([])
        fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02).ax.tick_params(labelsize=7)
    cax = fig.add_axes([0.915, 0.52, 0.008, 0.33])
    cb = fig.colorbar(sc, cax=cax)
    cb.set_label("pixel distance from image centre (0 centre, 1 corner)", fontsize=8)
    # all frames summary
    ax = fig.add_subplot(gs[3, :])
    xi = np.arange(S); w = 0.27
    ax.bar(xi - w, [s["spread_med"] for s in stats], w * 0.92, color="#84b9f3", label="origin spread, median |o_px − c|")
    ax.bar(xi, [s["head"] for s in stats], w * 0.92, color=HEAD, label="|camera-head centre − c|")
    ax.bar(xi + w, [s["gt"] for s in stats], w * 0.92, color=GT, label="|GT centre (Sim3) − c|")
    ax.set_xticks(xi); ax.tick_params(labelsize=7)
    ax.set_xlabel("frame", fontsize=8); ax.set_ylabel("/ median depth of the frame", fontsize=8)
    ax.set_title("All frames: how far the ray origins scatter around the official centre, vs where the head and GT put the centre",
                 fontsize=9, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    ax.grid(True, axis="y", color="#e6e6e6", lw=0.6); ax.set_axisbelow(True)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    fig.suptitle(f"DVLT@{a.K} on s10: per-pixel ray origins vs the single camera centre (official c = mean origin), in the official "
                 f"camera frame, / median depth (× f ≈ {f_px:.0f} px)", fontsize=11, x=0.01, ha="left")
    png = f"{FIGDIR}/ray_origins_K{a.K}.png"
    fig.savefig(png, dpi=125, bbox_inches="tight")
    print(png)
    print("median over frames: spread", np.median([s["spread_med"] for s in stats]), "head", np.median([s["head"] for s in stats]),
          "gt", np.median([s["gt"] for s in stats]))

    # 3-D zoom (world frame) on the chosen frames' origins
    import plotly.graph_objects as go
    tr = []
    for f in a.frames:
        o = D["rays"][f, ::4, ::4, 3:].reshape(-1, 3)
        tr.append(go.Scatter3d(x=o[:, 0], y=o[:, 1], z=o[:, 2], mode="markers", name=f"origins frame {f}",
                               marker=dict(size=1.5, color=rad[::4, ::4].ravel(), colorscale="Viridis", cmin=0, cmax=1)))
        for key, colr, sym, lab in (("off", OFFICIAL, "circle-open", "official"), ("head", HEAD, "square", "head"), ("gt", GT, "diamond", "GT")):
            c = D[key]["c"][f]
            tr.append(go.Scatter3d(x=[c[0]], y=[c[1]], z=[c[2]], mode="markers", name=f"{lab} centre frame {f}",
                                   marker=dict(size=6, color=colr, symbol=sym)))
    fig3 = go.Figure(tr)
    fig3.update_layout(title=f"DVLT@{a.K} s10: ray origins (colour = pixel distance from image centre) and camera centres; zoom per frame",
                       scene=dict(aspectmode="data"), template="plotly_white", margin=dict(l=0, r=0, t=40, b=0))
    html = f"{FIGDIR}/ray_origins_K{a.K}.html"
    fig3.write_html(html, include_plotlyjs="cdn")
    print(html)


if __name__ == "__main__":
    main()
