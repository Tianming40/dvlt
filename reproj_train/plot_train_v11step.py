#!/usr/bin/env python3
"""Training visualisation of a step-wise supervised run (e.g. v11step: z16 -> b ~ U{1..32} detached calls, GT loss after each call).
Reads out/reproj_train/<run>/diag.jsonl (last record per step wins, i.e. requeue duplicates removed) and writes ONE figure
out/reproj_train/figures/train_<run>.png (name = run + content, so it never collides with other runs / figures).
Panels: (a) per-call loss change vs z16 over training (heat map), (b) same, curves per training phase, (c) share of calls that lower
the loss w.r.t. the previous call, (d) mean reprojection residual r̄ of the state entering call j, (e) relative update |Δz|/|z| of
call j, (f) clipped gradient norms per parameter group.
python reproj_train/plot_train_v11step.py --run v11step"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import TwoSlopeNorm  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load(run):
    rec = {}
    for line in open(f"{ROOT}/out/reproj_train/{run}/diag.jsonl"):
        d = json.loads(line)
        rec[d["step"]] = d
    return [rec[k] for k in sorted(rec)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="v11step")
    ap.add_argument("--bin", type=int, default=500, help="training steps per heat-map column")
    ap.add_argument("--phases", type=int, nargs="+", default=[1, 1000, 2000, 4000, 6000], help="phase starts (steps)")
    a = ap.parse_args()
    D = load(a.run)
    nmax = max(d["b"] for d in D)
    steps = np.array([d["step"] for d in D])
    last = steps.max()
    out_dir = f"{ROOT}/out/reproj_train/figures"
    os.makedirs(out_dir, exist_ok=True)
    path = f"{out_dir}/train_{a.run}.png"

    # per-call log loss ratio vs the start state, and vs the previous call
    lr_start = np.full((len(D), nmax), np.nan)
    better_prev = np.full((len(D), nmax), np.nan)
    for i, d in enumerate(D):
        lw = np.array(d["l_win"])
        lr_start[i, :len(lw)] = np.log(lw / d["l_start"])
        prev = np.concatenate([[d["l_start"]], lw[:-1]])
        better_prev[i, :len(lw)] = (lw < prev).astype(float)

    edges = np.arange(1, last + a.bin, a.bin)
    H = np.full((nmax, len(edges) - 1), np.nan)
    for c in range(len(edges) - 1):
        m = (steps >= edges[c]) & (steps < edges[c + 1])
        with np.errstate(all="ignore"):
            H[:, c] = np.nanmean(lr_start[m], 0)
    pct = lambda x: 100 * (np.exp(x) - 1)

    phases = a.phases + [last + 1]
    cols = plt.cm.Blues(np.linspace(0.35, 1.0, len(phases) - 1))
    j = np.arange(1, nmax + 1)
    fig, ax = plt.subplots(2, 3, figsize=(17, 9.4))
    plt.rcParams.update({"font.size": 9})

    v = np.nanmax(np.abs(pct(H)))
    im = ax[0, 0].imshow(pct(H), aspect="auto", origin="lower", cmap="RdBu_r", norm=TwoSlopeNorm(0, -min(v, 60), min(v, 200)),
                         extent=[edges[0], edges[-1], 0.5, nmax + 0.5])
    fig.colorbar(im, ax=ax[0, 0], label="loss change vs DVLT@16 (= z16) [%]")
    ax[0, 0].set_xlabel("training step"); ax[0, 0].set_ylabel("call j after z16")
    ax[0, 0].set_title("(a) GT loss after call j vs DVLT@16 (0 = DVLT@16, blue = better)")

    for p in range(len(phases) - 1):
        m = (steps >= phases[p]) & (steps < phases[p + 1])
        with np.errstate(all="ignore"):
            ax[0, 1].plot(j, pct(np.nanmean(lr_start[m], 0)), color=cols[p], lw=1.8, label=f"steps {phases[p]}–{phases[p + 1] - 1}")
            ax[0, 2].plot(j, 100 * np.nanmean(better_prev[m], 0), color=cols[p], lw=1.8, label=f"steps {phases[p]}–{phases[p + 1] - 1}")
    ax[0, 1].axhline(0, color="k", lw=1.4, ls="--", label="DVLT@16 (z16) baseline", zorder=0)
    ax[0, 1].set_xlabel("call j after z16"); ax[0, 1].set_ylabel("loss change vs DVLT@16 [%]")
    ax[0, 1].set_title("(b) per training phase (geometric mean over samples)"); ax[0, 1].legend(fontsize=8)
    ax[0, 1].set_ylim(-45, max(60, np.nanmin([200, ax[0, 1].get_ylim()[1]])))
    ax[0, 2].axhline(50, color="k", lw=0.8, ls=":")
    ax[0, 2].set_xlabel("call j after z16"); ax[0, 2].set_ylabel("% samples with L_j < L_(j−1)")
    ax[0, 2].set_title("(c) does call j improve on call j−1?"); ax[0, 2].set_ylim(0, 100)

    # r̄ entering call j and |Δz|/|z| of call j: logged for the LAST call of each sample -> samples with b = j
    lastp = (steps >= phases[-2])
    for p in range(len(phases) - 1):
        m = (steps >= phases[p]) & (steps < phases[p + 1])
        rb, dzb = [], []
        for jj in j:
            sel = [d for d, mm in zip(D, m) if mm and d["b"] == jj]
            rb.append(np.median([d["c"]["r_mean"] for d in sel]) if sel else np.nan)
            dzb.append(np.median([d["dz_rel"] for d in sel]) if sel else np.nan)
        ax[1, 0].plot(j, rb, color=cols[p], lw=1.5, marker=".", ms=3, label=f"steps {phases[p]}–{phases[p + 1] - 1}")
        ax[1, 1].plot(j, dzb, color=cols[p], lw=1.5, marker=".", ms=3, label=f"steps {phases[p]}–{phases[p + 1] - 1}")
    r0 = np.median([d["c"]["r_mean_first"] for d, mm in zip(D, lastp) if mm])
    ax[1, 0].axhline(r0, color="k", lw=1.4, ls="--", label=f"DVLT@16 (z16), steps {phases[-2]}+: {r0:.2f}px")
    ax[1, 0].set_xlabel("call j after z16"); ax[1, 0].set_ylabel("median r̄ entering call j [px]"); ax[1, 0].set_yscale("log")
    ax[1, 0].set_title("(d) reprojection residual of the state z_(16+j−1)"); ax[1, 0].legend(fontsize=8, loc="upper left")
    ax[1, 1].set_xlabel("call j after z16"); ax[1, 1].set_ylabel("median |Δz|/|z| of call j (patch tokens)"); ax[1, 1].set_yscale("log")
    ax[1, 1].set_title("(e) update size per call (no decay = no stopping)")

    w = 50
    for g, c in zip(["block", "gates", "embed"], ["#2e86ab", "#e4572e", "#3d9a3d"]):
        y = np.array([d["grad"].get(g, np.nan) for d in D])
        ys = np.convolve(np.nan_to_num(y), np.ones(w) / w, mode="valid")
        ax[1, 2].plot(steps[w - 1:], ys, color=c, lw=1.2, label=g)
    ax[1, 2].set_yscale("log"); ax[1, 2].set_xlabel("training step"); ax[1, 2].set_ylabel(f"grad norm (pre-clip, {w}-step mean)")
    ax[1, 2].set_title("(f) gradient norms"); ax[1, 2].legend(fontsize=8)
    for q in ax.flat:
        q.grid(alpha=0.25)
    ax[0, 0].grid(False)
    n_skip = sum(bool(d.get("skipped")) for d in D)
    fig.suptitle(f"{a.run}: step-wise supervised calls from z16 (detached, GT MultiTaskLoss after every call) — "
                 f"{len(D)} steps, {n_skip} skipped; training-stream values (online weights), not evaluation", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    print("saved", path)


if __name__ == "__main__":
    main()
