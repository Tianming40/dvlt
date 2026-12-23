#!/usr/bin/env python3
"""Simplified architecture diagram of opt_train / prop_v1 -> out/opt_train/figures/arch_prop_v1_simple.png (unique: _v2, ...).
python opt_train/plot_arch_simple.py"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STY = dict(frozen=("#dfe7f2", "#4a6fa5"), nograd=("#fdf0d5", "#c08a1e"), train=("#d8f0df", "#2e8b57"), loss=("#f9dcdc", "#c0392b"))

fig = plt.figure(figsize=(18, 7.2))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 180); ax.set_ylim(0, 72); ax.axis("off")


def box(x, y, w, h, title, sub, kind, tfs=13, fs=10.5):
    fc, ec = STY[kind]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.5", fc=fc, ec=ec, lw=2))
    ax.text(x + w / 2, y + h * 0.66, title, ha="center", va="center", fontsize=tfs, weight="bold")
    ax.text(x + w / 2, y + h * 0.3, sub, ha="center", va="center", fontsize=fs, linespacing=1.4)


def arrow(p0, p1, text=None, color="#333333", ls="-", rad=0.0, tp=None):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=18, color=color, lw=1.9, ls=ls,
                                 connectionstyle=f"arc3,rad={rad}"))
    if text:
        x, y = tp if tp else ((p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2 + 2.2)
        ax.text(x, y, text, ha="center", va="center", fontsize=10.5, color=color)


ax.text(90, 69, "prop_v1: residual-driven propagator on frozen DVLT", ha="center", va="center", fontsize=16, weight="bold")

# main row
box(2, 30, 18, 16, "z16", "DVLT, 16 steps\n(frozen)", "frozen")
box(27, 30, 22, 16, "decode", "rays, depth,\ncamera head", "frozen")
box(56, 30, 26, 16, "residual", "common perpendicular\n→ 8-dim per pixel", "nograd")
ax.add_patch(FancyBboxPatch((89, 24), 56, 28, boxstyle="round,pad=0.4,rounding_size=1.5", fc="#f3fbf5", ec="#2e8b57", lw=2.4))
ax.text(117, 49.3, "propagator (trainable, 5.2 M)", ha="center", fontsize=12.5, weight="bold", color="#1d5e3a")
for i, (t, s) in enumerate([("embed", "Conv 7→768"), ("frame\nattention", "V = corr"), ("global\nattention", "V = a₁"), ("W_o", "zero-init")]):
    x = 91.5 + i * 13.4
    ax.add_patch(FancyBboxPatch((x, 28), 11, 16, boxstyle="round,pad=0.3,rounding_size=1", fc=STY["train"][0], ec=STY["train"][1], lw=1.6))
    ax.text(x + 5.5, 38.5, t, ha="center", va="center", fontsize=10.5, weight="bold", linespacing=1.1)
    ax.text(x + 5.5, 31.3, s, ha="center", va="center", fontsize=9)
    if i:
        arrow((x - 2.3, 36), (x - 0.1, 36))
box(152, 30, 26, 16, "DVLT loss vs GT", "pmap · depth · ray · cam\n(L_k / K).backward()", "loss", tfs=12)

arrow((20.4, 38), (26.6, 38))
arrow((49.4, 38), (55.6, 38), "rays, d", tp=(52.5, 41.5))
arrow((82.4, 38), (88.6, 38), "corr", tp=(85.5, 41.5))
arrow((145.4, 38), (151.6, 38), "z_k", tp=(148.5, 41.5))

# Q/K from z
ax.text(117, 20.3, "Q, K from the current state z_{k−1}  ·  mask → key bias  ·  z_k = z_{k−1} + W_o·a₂", ha="center", fontsize=10.5, color="#1d5e3a")

# loop back
ax.plot([165, 165, 38], [29.6, 10, 10], color="#c0392b", lw=1.9, ls="--")
arrow((38, 10), (38, 29.6), color="#c0392b", ls="--")
ax.text(101, 7.2, "repeat k = 1 … K  (K ~ U{16..32});  z_k detached → next step (no BPTT);  one AdamW step after K steps",
        ha="center", fontsize=11, color="#c0392b")

# legend
for i, (k, lab) in enumerate([("frozen", "frozen DVLT"), ("nograd", "no-grad geometry"), ("train", "trainable"), ("loss", "loss")]):
    ax.add_patch(FancyBboxPatch((40 + i * 30, 60), 4, 2.6, boxstyle="round,pad=0.2", fc=STY[k][0], ec=STY[k][1]))
    ax.text(46 + i * 30, 61.3, lab, va="center", fontsize=10.5)

os.makedirs(f"{ROOT}/out/opt_train/figures", exist_ok=True)
base = f"{ROOT}/out/opt_train/figures/arch_prop_v1_simple"
path, v = f"{base}.png", 2
while os.path.exists(path):
    path, v = f"{base}_v{v}.png", v + 1
fig.savefig(path, dpi=120)
print("saved", path)
