#!/usr/bin/env python3
"""Illustration of the BA Jacobian J and the Gauss–Newton matrix H = JᵀJ on a tiny real problem: 3 val frames, up to 8 GT matches per
ordered frame pair (N matches -> 2N residual rows); variables = log-depth of each match's source pixel (48) + 6-DOF pose per frame
(axis-angle 3 + translation 3).  Geometry = GT with a small pose perturbation.  -> out/reproj_train/figures/H_structure.png"""
import glob
import os
import sys

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from reproj_train.model import gt_matches  # noqa: E402
from reproj_train.train import load_clip  # noqa: E402


def rodrigues(w):
    th = w.norm() + 1e-12
    k = w / th
    Kx = torch.stack([torch.stack([0 * th, -k[2], k[1]]), torch.stack([k[2], 0 * th, -k[0]]), torch.stack([-k[1], k[0], 0 * th])])
    return torch.eye(3, dtype=w.dtype) + torch.sin(th) * Kx + (1 - torch.cos(th)) * Kx @ Kx


def main():
    torch.manual_seed(0)
    c = load_clip(sorted(glob.glob("/storage/user/zhtia/reproj_train_cache/val/*.npz"))[0], "cpu")
    S = 3
    gd, K, c2w = c["gt"]["depth"][:S].double(), c["gt"]["K"].double(), c["gt"]["c2w"][:S].double()
    H_, W_ = gd.shape[1:]
    mt = gt_matches(gd.float(), K.float(), c2w.float(), 8, torch.Generator().manual_seed(0))
    order = torch.argsort(mt["src"] // (H_ * W_) * S + mt["tgt"], stable=True)       # rows grouped by (a, b)
    src, tgt, u = mt["src"][order], mt["tgt"][order], mt["u"][order].double()
    fs, pix = src // (H_ * W_), src % (H_ * W_)
    N = len(src)
    x, y = (pix % W_).double() + 0.5, (pix // W_).double() + 0.5
    l0 = torch.log(gd.reshape(-1)[src])
    Kinv = torch.linalg.inv(K)

    def resid(v):
        l, cam = v[:N], v[N:].reshape(S, 6)
        Rs = torch.stack([c2w[s, :3, :3] @ rodrigues(cam[s, :3]) for s in range(S)])
        ts = c2w[:, :3, 3] + cam[:, 3:]
        Xc = (torch.stack([x, y, torch.ones_like(x)], -1) @ Kinv.T) * torch.exp(l)[:, None]
        Xw = torch.einsum("nij,nj->ni", Rs[fs], Xc) + ts[fs]
        q = torch.einsum("nji,nj->ni", Rs[tgt], Xw - ts[tgt])
        p = q @ K.T
        return (p[:, :2] / p[:, 2:] - u).reshape(-1)

    v0 = torch.cat([l0, (0.01 * torch.randn(S * 6, dtype=torch.float64))])
    J = torch.autograd.functional.jacobian(resid, v0)                                  # (2N, N + 6S)
    H = J.T @ J
    print("J", tuple(J.shape), "H", tuple(H.shape), "N", N)

    fig, ax = plt.subplots(1, 2, figsize=(13, 6.2), gridspec_kw=dict(width_ratios=[1.05, 1]))
    def show(a, M, title):
        A = np.log10(np.abs(M.numpy()) + 1e-6)
        im = a.imshow(np.where(np.abs(M.numpy()) > 1e-9, A, np.nan), cmap="viridis", interpolation="nearest", aspect="auto")
        a.set_title(title, fontsize=12)
        return im
    im0 = show(ax[0], J, "J = ∂r / ∂(变量)    行 = 残差 (2 per match)，列 = 变量")
    im1 = show(ax[1], H, "H = J^T J    行、列 = 变量")
    for a, M in ((ax[0], J), (ax[1], H)):
        a.axvline(N - 0.5, color="w", lw=1.5)
        for s in range(1, S):
            a.axvline(N + 6 * s - 0.5, color="w", lw=0.8, ls="--")
        a.set_xticks([N / 2, N + 3, N + 9, N + 15]); a.set_xticklabels([f"每条匹配的深度\n({N})", "相机0", "相机1", "相机2"], fontsize=9)
    ax[1].axhline(N - 0.5, color="w", lw=1.5)
    for s in range(1, S):
        ax[1].axhline(N + 6 * s - 0.5, color="w", lw=0.8, ls="--")
    ax[1].set_yticks([N / 2, N + 3, N + 9, N + 15]); ax[1].set_yticklabels(["深度", "相机0", "相机1", "相机2"], fontsize=9)
    key = (fs * S + tgt).numpy()
    starts = [0] + [i for i in range(1, N) if key[i] != key[i - 1]] + [N]
    ax[0].set_yticks([starts[i] + starts[i + 1] for i in range(len(starts) - 1)])           # rows = 2 per match
    ax[0].set_yticklabels([f"匹配 {key[starts[i]] // S}→{key[starts[i]] % S}（{starts[i+1]-starts[i]} 条）" for i in range(len(starts) - 1)], fontsize=9)
    for st in starts[1:-1]:
        ax[0].axhline(2 * st - 0.5, color="w", lw=0.6)
    bb = dict(boxstyle="round,pad=0.3", fc="white", ec="0.6", alpha=0.9)
    ax[1].text(N * 0.62, N * 0.25, "深度–深度：只有对角线\n（每个深度只和自己有关）", color="k", ha="center", va="center", fontsize=9, bbox=bb)
    ax[1].text(N + 9, N * 0.5, "深度–相机\n耦合", color="k", ha="center", va="center", fontsize=9, bbox=bb)
    ax[1].text(N + 9, N + 9, "相机–相机\n（共享匹配）", color="k", ha="center", va="center", fontsize=9, bbox=bb)
    cb = fig.colorbar(im1, ax=ax, shrink=0.8); cb.set_label("log10 |值|（空白 = 0）")
    plt.rcParams["font.family"] = ["Noto Sans CJK JP"]
    for a in ax:
        for t in a.get_xticklabels() + a.get_yticklabels():
            t.set_fontfamily("Noto Sans CJK JP")
        a.title.set_fontfamily("Noto Sans CJK JP")
    for tx in ax[1].texts:
        tx.set_fontfamily("Noto Sans CJK JP")
    cb.ax.yaxis.label.set_fontfamily("Noto Sans CJK JP")
    out = f"{ROOT}/out/reproj_train/figures/H_structure.png"
    fig.savefig(out, dpi=140, bbox_inches="tight"); print(out)


if __name__ == "__main__":
    main()
