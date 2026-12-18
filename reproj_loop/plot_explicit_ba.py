#!/usr/bin/env python3
"""Figures for explicit_ba.py (env dvlt): curves.png (all configurations) and before_after.png (cams + depth)."""
import json
import os
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D, SC = f"{ROOT}/out/reproj_loop/explicit_ba", f"{ROOT}/out/data/gt_00777c41d4_s10"
W, H = 504, 336
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e3", "legend.frameon": False})
B, O = "#2a78d6", "#eb6834"
T = json.load(open(f"{D}/traj.json"))
show = {"cams only": ("#1baf7a", "-"), "cams only, GT intrinsics fixed": ("#1baf7a", "--"), "depth only": ("#eda100", "-"), "cams + depth": (B, "-"), "cams + depth, GT intrinsics fixed": ("#6250d6", "--"), "cams + depth, GT matches": ("#8a8a84", ":")}
fig, ax = plt.subplots(2, 3, figsize=(16, 8.5))
for a, (k, t) in zip(ax.flat, [("test_med", "held-out pairs: residual to RoMa [px]"), ("ate", "camera ATE"), ("rot", "relative rotation error [deg]"),
                               ("absrel", "depth AbsRel, all pixels"), ("absrel_con", "depth AbsRel, pixels with a match (75 %)"), ("absrel_unc", "depth AbsRel, pixels without a match (25 %)")]):
    for n, (c, ls) in show.items():
        a.plot([m["it"] for m in T[n]], [m[k] for m in T[n]], color=c, ls=ls, lw=2, label=n + (" (upper bound)" if "GT m" in n else ""))
    a.set_title(t); a.set_xlabel("iteration"); a.set_ylim(bottom=0)
ax[0, 0].legend(fontsize=9)
fig.suptitle("Explicit BA from DVLT K16 with RoMa matches (no tokens, no loop)"); fig.tight_layout(); fig.savefig(f"{D}/curves.png", dpi=120); plt.close(fig)

g = np.load(f"{D}/geometry.npz"); gd, c2w = g["gd"], g["gt_c2w"]; val = gd > 0
names = np.load(f"{SC}/roma/meta.npz")["names"]
img = lambda i: np.asarray(Image.open(f"{SC}/probe_input/{names[i]}").convert("RGB").resize((W, H), Image.BICUBIC))
def err(z):
    s = np.median(gd[val] / z[val]); return np.where(val, np.abs(z * s - gd) / np.maximum(gd, 1e-6), np.nan)
e0, e1 = err(g["z0"]), err(g["z1"])
def align(c):                                            # Umeyama onto GT -> residual per frame
    G = c2w[:, :3, 3]; p, q = c - c.mean(0), G - G.mean(0); U, S_, V = np.linalg.svd(q.T @ p)
    d = np.diag([1, 1, np.sign(np.linalg.det(U) * np.linalg.det(V))]); R = U @ d @ V; s = (S_ * np.diag(d)).sum() / (p ** 2).sum()
    return np.linalg.norm(s * p @ R.T - q, axis=1) * 100, R
def roterr(R):                                           # after removing the best common rotation
    M = np.einsum("sij,skj->sik", c2w[:, :3, :3], R); U, _, V = np.linalg.svd(M.sum(0)); A = U @ np.diag([1, 1, np.linalg.det(U @ V)]) @ V
    X = np.einsum("ij,sjk->sik", A, R); t = np.einsum("sij,sij->s", X, c2w[:, :3, :3]); return np.degrees(np.arccos(np.clip((t - 1) / 2, -1, 1)))
fig = plt.figure(figsize=(17, 15.5)); gs = fig.add_gridspec(4, 4, height_ratios=[1, 1, 1, 1.05])
gain = np.array([np.nanmean(e0[i]) - np.nanmean(e1[i]) for i in range(27)]); o = np.argsort(gain)
for r, i in enumerate([o[-1], o[13], o[0]]):             # best / median / worst frame
    tag = ["largest gain", "median gain", "smallest gain"][r]
    for c, (im, t, kw) in enumerate([(img(i), f"frame {i} ({tag})", {}), (e0[i], f"depth error before: {np.nanmean(e0[i]):.4f}", 1), (e1[i], f"after: {np.nanmean(e1[i]):.4f}", 1),
                                     (np.where(g["nsrc"][i] > 0, 1.0, np.nan), "pixels with a match (blue)", 2)]):
        a = fig.add_subplot(gs[r, c]); a.axis("off"); a.set_title(t, fontsize=10)
        if kw == 1: h = a.imshow(im, cmap="viridis", vmin=0, vmax=0.1); fig.colorbar(h, ax=a, fraction=0.032, pad=0.02, extend="max")
        elif kw == 2: a.imshow(img(i), alpha=0.35); a.imshow(im, cmap="Blues", vmin=0, vmax=1.4, alpha=0.6)
        else: a.imshow(im)
p0, p1 = align(g["c0"])[0], align(g["c1"])[0]; r0, r1 = roterr(g["R0"]), roterr(g["R1"]); x = np.arange(27)
for c, (v0, v1, t) in enumerate([(p0, p1, "camera position error per frame [cm]"), (r0, r1, "camera rotation error per frame [deg]")]):
    a = fig.add_subplot(gs[3, c]); a.bar(x - .2, v0, .4, color=O, label=f"before (mean {v0.mean():.2f})"); a.bar(x + .2, v1, .4, color=B, label=f"after (mean {v1.mean():.2f})"); a.set_title(t, fontsize=10); a.set_xlabel("frame"); a.legend(fontsize=9)
s, t = int(g["src"][0] // (H * W)), int(g["tgt"]); k = np.random.default_rng(0).permutation(len(g["u"]))[:250]
for c, (rr, n) in enumerate([(g["r0"], "before"), (g["r1"], "after")]):
    a = fig.add_subplot(gs[3, 2 + c]); a.imshow(img(t), alpha=0.75); a.axis("off"); u = g["u"][k] - 0.5
    a.quiver(u[:, 0], u[:, 1], rr[k, 0], rr[k, 1], angles="xy", scale_units="xy", scale=0.1, color=[O, B][c], width=0.003)
    a.set_title(f"held-out pair {s}->{t}, residual x10, {n}: median {np.median(np.linalg.norm(rr, axis=1)):.2f} px", fontsize=10)
fig.tight_layout(); fig.savefig(f"{D}/before_after.png", dpi=100)
print("pos cm", p0.mean(), p1.mean(), "rot", r0.mean(), r1.mean(), "frames improved depth", (gain > 0).sum(), "pos", (p1 < p0).sum(), "rot", (r1 < r0).sum())
