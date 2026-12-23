#!/usr/bin/env python3
"""Training visualisation of an opt_train run from out/opt_train/<run>/diag.jsonl.
All loss values are ratios to the z16 loss of the same clip (1 = DVLT@16 baseline, < 1 = better).
Panels: (a) heat map median L_k/L_z16 over (training step bin, correction step k); (b) step 1 / step K / best-in-trajectory vs
training step; (c) correction step where the trajectory is best; (d) % of clips better than z16 at step K and at the best step;
(e) |Δz|/|z| vs k (per training-phase); (f) loss terms at step K / z16; (g) residual gap and |δd/d| at the last step / first step;
(h) grad norm + lr.
Output: out/opt_train/figures/train_<run>_step<last>.png  (unique: never overwrites; _v2, _v3 ... if it exists)
python opt_train/plot_train.py --run prop_v1 [--bin 250]"""
import argparse
import json
import os

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
C = dict(s1="#2a6fdb", sK="#e4572e", best="#1b998b", base="0.25")


def binned(steps, vals, edges, fn=np.median):
    out = []
    for a, b in zip(edges[:-1], edges[1:]):
        v = [x for s, x in zip(steps, vals) if a < s <= b and np.isfinite(x)]
        out.append(fn(v) if v else np.nan)
    return np.array(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="prop_v1")
    ap.add_argument("--bin", type=int, default=250, help="training steps per bin")
    a = ap.parse_args()
    R = [json.loads(l) for l in open(f"{ROOT}/out/opt_train/{a.run}/diag.jsonl")]
    R = [r for r in R if not r["skipped"] and r["l_steps"]]
    last = max(r["step"] for r in R)
    st = np.array([r["step"] for r in R])
    edges = np.arange(0, last + a.bin, a.bin)
    mids = 0.5 * (edges[:-1] + edges[1:])
    kmax = max(len(r["l_steps"]) for r in R)

    ratio = [np.array(r["l_steps"]) / r["l0"] for r in R]
    r1 = [x[0] for x in ratio]
    rK = [x[-1] for x in ratio]
    rb = [x.min() for x in ratio]
    kb = [int(np.argmin(x)) + 1 for x in ratio]

    fig, ax = plt.subplots(2, 4, figsize=(22, 9.5))
    # (a) heat map
    H = np.full((len(mids), kmax), np.nan)
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        sel = [x for s, x in zip(st, ratio) if lo < s <= hi]
        for k in range(kmax):
            v = [x[k] for x in sel if len(x) > k]
            if len(v) >= 3:
                H[i, k] = np.median(v)
    q = ax[0, 0]
    lim = np.nanmax(np.abs(np.log(H))) if np.isfinite(H).any() else 0.05
    im = q.imshow(np.log(H).T, aspect="auto", origin="lower", cmap="RdBu_r", vmin=-lim, vmax=lim,
                  extent=[edges[0], edges[-1], 0.5, kmax + 0.5])
    cb = fig.colorbar(im, ax=q)
    cb.set_label("log(L_k / L_z16)   (blue = better than DVLT@16)", fontsize=8)
    q.set_xlabel("training step"); q.set_ylabel("correction step k")
    q.set_title("(a) median L_k / L_z16 per training bin and step k", fontsize=10)

    # (b) step 1 / step K / best
    q = ax[0, 1]
    for vals, key, lab in [(r1, "s1", "step 1"), (rK, "sK", "step K (last)"), (rb, "best", "best step in trajectory")]:
        q.plot(mids, binned(st, vals, edges), color=C[key], lw=2.2, label=lab)
    q.axhline(1, color=C["base"], ls="--", lw=1.3, label="DVLT@16 baseline")
    q.set_xlabel("training step"); q.set_ylabel("loss / z16 loss (median)")
    q.set_title("(b) loss relative to DVLT@16", fontsize=10); q.legend(fontsize=8); q.grid(alpha=0.25)

    # (c) best k
    q = ax[0, 2]
    q.plot(mids, binned(st, kb, edges), color=C["best"], lw=2.2, label="median best k")
    q.plot(mids, binned(st, [len(x) for x in ratio], edges), color="0.55", lw=1.5, ls=":", label="median K (rollout length)")
    q.set_xlabel("training step"); q.set_ylabel("correction step")
    q.set_title("(c) where in the trajectory the loss is lowest", fontsize=10); q.legend(fontsize=8); q.grid(alpha=0.25)

    # (d) % better
    q = ax[0, 3]
    q.plot(mids, 100 * binned(st, [float(x < 1) for x in rK], edges, np.mean), color=C["sK"], lw=2.2, label="step K better than z16")
    q.plot(mids, 100 * binned(st, [float(x < 1) for x in rb], edges, np.mean), color=C["best"], lw=2.2, label="best step better than z16")
    q.axhline(50, color=C["base"], ls="--", lw=1.0)
    q.set_ylim(0, 100); q.set_xlabel("training step"); q.set_ylabel("% of clips")
    q.set_title("(d) share of clips improved", fontsize=10); q.legend(fontsize=8); q.grid(alpha=0.25)

    # (e) |dz|/|z| vs k, per training phase
    q = ax[1, 0]
    phases = np.linspace(0, last, 5).astype(int)
    cmap = plt.get_cmap("viridis")
    for i, (lo, hi) in enumerate(zip(phases[:-1], phases[1:])):
        sel = [r for r in R if lo < r["step"] <= hi]
        y = [np.median([r["corr"][k]["dz"] for r in sel if len(r["corr"]) > k]) if any(len(r["corr"]) > k for r in sel) else np.nan
             for k in range(kmax)]
        q.plot(np.arange(1, kmax + 1), y, color=cmap(i / 3), lw=2, label=f"train steps {lo}–{hi}")
    q.set_yscale("log"); q.set_xlabel("correction step k"); q.set_ylabel("|Δz| / |z| (median)")
    q.set_title("(e) size of the update per step k", fontsize=10); q.legend(fontsize=8); q.grid(alpha=0.25, which="both")

    # (f) loss terms at step K / z16
    q = ax[1, 1]
    terms = [("loss_pmap", "pmap"), ("loss_depth", "depth"), ("loss_ray", "ray"), ("loss_cam", "cam")]
    cols = ["#2a6fdb", "#e4572e", "#1b998b", "#8e5ea2"]
    for (k_, lab), c_ in zip(terms, cols):
        v = [r["parts_end"][k_] / r["parts0"][k_] if r["parts0"].get(k_) else np.nan for r in R]
        q.plot(mids, binned(st, v, edges), color=c_, lw=2, label=lab)
    q.axhline(1, color=C["base"], ls="--", lw=1.3, label="DVLT@16 baseline")
    q.set_xlabel("training step"); q.set_ylabel("term at step K / term at z16 (median)")
    q.set_title("(f) DVLT loss terms at the last step", fontsize=10); q.legend(fontsize=8); q.grid(alpha=0.25)

    # (g) residual signal: last / first
    q = ax[1, 2]
    g = [r["corr"][-1]["gap"] / r["corr"][0]["gap"] if r["corr"][0]["gap"] > 0 else np.nan for r in R]
    dd = [r["corr"][-1]["dd"] / r["corr"][0]["dd"] if r["corr"][0]["dd"] > 0 else np.nan for r in R]
    q.plot(mids, binned(st, g, edges), color="#2a6fdb", lw=2.2, label="ray gap (median °)")
    q.plot(mids, binned(st, dd, edges), color="#e4572e", lw=2.2, label="|δd/d| of matched pixels")
    q.axhline(1, color=C["base"], ls="--", lw=1.3, label="unchanged (= at z16)")
    q.set_xlabel("training step"); q.set_ylabel("at step K / at z16 (median)")
    q.set_title("(g) residual signal shrinks along the trajectory?", fontsize=10); q.legend(fontsize=8); q.grid(alpha=0.25)

    # (h) grad + lr
    q = ax[1, 3]
    q.plot(mids, binned(st, [r["grad"] for r in R], edges), color="0.2", lw=2, label="grad norm (before clip)")
    q.set_yscale("log"); q.set_xlabel("training step"); q.set_ylabel("grad norm"); q.grid(alpha=0.25, which="both")
    q2 = q.twinx()
    q2.plot(st, [r["lr"] for r in R], color="#8e5ea2", lw=1.2, alpha=0.8, label="lr")
    q2.set_ylabel("lr", color="#8e5ea2")
    q.set_title("(h) optimisation", fontsize=10)
    h1, l1 = q.get_legend_handles_labels(); h2, l2 = q2.get_legend_handles_labels(); q.legend(h1 + h2, l1 + l2, fontsize=8)

    fig.suptitle(f"opt_train run '{a.run}' — training up to step {last} ({len(R)} clips, bins of {a.bin} steps); "
                 f"all losses relative to the same clip's DVLT@16 (z16)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    os.makedirs(f"{ROOT}/out/opt_train/figures", exist_ok=True)
    base = f"{ROOT}/out/opt_train/figures/train_{a.run}_step{last:06d}"
    path, v = f"{base}.png", 2
    while os.path.exists(path):
        path, v = f"{base}_v{v}.png", v + 1
    fig.savefig(path, dpi=110)
    print("saved", path)


if __name__ == "__main__":
    main()
