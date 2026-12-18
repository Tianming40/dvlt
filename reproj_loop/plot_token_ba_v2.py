#!/usr/bin/env python3
"""Figures for token_ba_v2.py (env dvlt):
  out/reproj_loop/token_ba_v2/K16/curves.png  - K16, modes none/roma/gtm/random (start 4) + roma start 16, explicit BA reference
  out/reproj_loop/token_ba_v2/K64/curves.png  - K64, none/roma (whatever steps are logged so far)"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = f"{ROOT}/out/reproj_loop/token_ba_v2"
COL = dict(none="#6b6b6b", roma="#257de0", gtm="#f47230", random="#00b894")
LS = dict(none="-", roma="-", gtm="--", random=":")
TXT, SUB, GRID = "#222222", "#6b6b6b", "#e6e6e6"
plt.rcParams.update({"font.size": 10.5, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#bdbdbd",
                     "xtick.color": SUB, "ytick.color": SUB})
MET = [("train_med", "residual on TRAINING pairs [px]", True), ("test_med", "residual on HELD-OUT pairs [px]", True),
       ("true_med", "true error on held-out (vs GT projection) [px]", True), ("absrel", "depth AbsRel", True),
       ("ate", "ATE (camera centres)", True), ("rot", "relative rotation error [deg]", True)]
EXPL = dict(test_med=0.19, true_med=0.26, ate=0.0025, rot=0.065)        # explicit BA (cams + depth) end values, summary.txt


def series(log, key):
    """sawtooth: (k, before) -> (k + 0.45, after) for injected steps"""
    xs, ys = [], []
    for r in log:
        xs.append(r["step"]); ys.append(r["before"][key])
        if "after" in r:
            xs.append(r["step"] + 0.45); ys.append(r["after"][key])
    return xs, ys


def curves(axs, res, start16=None, expl=False):
    for i, (key, lab, logy) in enumerate(MET):
        a = axs[i]
        for m, log in res.items():
            xs, ys = series(log, key)
            a.plot(xs, ys, color=COL[m], ls=LS[m], lw=1.8 if m != "none" else 2.4, label=m, zorder=3 if m != "none" else 2)
        if start16:
            r = start16[-1]
            a.annotate("", (r["step"] + 0.45, r["after"][key]), (r["step"], r["before"][key]),
                       arrowprops=dict(arrowstyle="-|>", color=TXT, lw=1.6), zorder=6)
            a.scatter([r["step"] + 0.45], [r["after"][key]], marker="*", s=130, color=TXT, zorder=7, label="roma, only after step 16")
        if expl and key in EXPL:
            a.axhline(EXPL[key], color=TXT, ls=(0, (2, 3)), lw=1)
            a.text(1, EXPL[key], "explicit BA end", color=SUB, fontsize=9, va="bottom")
        if logy:
            a.set_yscale("log")
        a.set_title(lab, loc="left", fontsize=11, color=TXT); a.grid(color=GRID, which="both", lw=0.6); a.set_xlabel("loop step")


def main():
    # ---------------- K16
    L = json.load(open(f"{D}/K16/log.json"))["res"]
    s16 = json.load(open(f"{D}/K16_start16/log.json"))["res"]["roma"]
    fig = plt.figure(figsize=(17, 12.5))
    gs = fig.add_gridspec(3, 3, height_ratios=[1, 1, 1.05], hspace=0.42, wspace=0.22)
    axs = [fig.add_subplot(gs[i // 3, i % 3]) for i in range(6)]
    curves(axs, L, s16, expl=True)
    axs[0].legend(frameon=False, fontsize=9.5, loc="upper right")
    # (g) final train / held-out residual
    a = fig.add_subplot(gs[2, :2])
    rows = [("none", L["none"][-1]["before"], COL["none"]), ("roma\n(from step 4)", L["roma"][-1]["after"], COL["roma"]),
            ("gtm\n(from step 4)", L["gtm"][-1]["after"], COL["gtm"]), ("random\n(from step 4)", L["random"][-1]["after"], COL["random"]),
            ("roma\n(only after 16)", s16[-1]["after"], TXT)]
    w = 0.38
    for i, (n, m, c) in enumerate(rows):
        for j, (k, hatch) in enumerate((("train_med", None), ("test_med", "//"))):
            x = i + (j - 0.5) * w
            a.bar(x, m[k], w - 0.04, color=c if j == 0 else "white", edgecolor=c, hatch=hatch, lw=1.5, zorder=3)
            a.text(x, m[k] + 0.03, f"{m[k]:.2f}", ha="center", va="bottom", fontsize=9.5, color=TXT)
    x = len(rows)
    a.bar(x - w / 2, 0.12, w - 0.04, color=SUB, zorder=3); a.bar(x + w / 2, 0.19, w - 0.04, color="white", edgecolor=SUB, hatch="//", lw=1.5, zorder=3)
    a.text(x - w / 2, 0.15, "0.12", ha="center", fontsize=9.5); a.text(x + w / 2, 0.22, "0.19", ha="center", fontsize=9.5)
    a.axhline(rows[0][1]["test_med"], color=COL["none"], ls=(0, (2, 3)), lw=1)
    a.set_xticks(range(len(rows) + 1), [r[0] for r in rows] + ["explicit BA\n(cams + depth)"])
    a.set_ylim(0, 2.35); a.grid(axis="y", color=GRID, zorder=0); a.set_ylabel("median residual at the end [px]")
    a.bar(0, 0, color="#999999", label="training pairs (used in E)"); a.bar(0, 0, color="white", edgecolor="#999999", hatch="//", label="held-out pairs (never used)")
    a.legend(frameon=False, loc="upper center", ncol=2)
    a.set_title("(g) end of K16: token updates lower the TRAINING residual but RAISE the held-out one; explicit BA lowers both",
                loc="left", fontsize=11, color=TXT)
    # (h) gradient check
    a = fig.add_subplot(gs[2, 2])
    chk = [("K16 step 4\n(roma)", L["roma"]), ("K16 step 16\n(only after 16)", s16)]
    K64 = json.load(open(f"{D}/K64/log.json"))["res"] if os.path.exists(f"{D}/K64/log.json") else None
    if K64 and "roma" in K64:
        chk.append(("K64 step 4\n(roma)", K64["roma"]))
    for i, (n, log) in enumerate(chk):
        gc = next(r["grad_check"] for r in log if "grad_check" in r)
        for j, (k, c) in enumerate((("random_h0.001", "#9dc8f7"), ("gradient_h0.001", COL["roma"]))):
            v = gc[k]["fd"] / gc[k]["analytic"]
            a.bar(i + (j - 0.5) * 0.36, v, 0.32, color=c, zorder=3, label=("random direction" if j == 0 else "gradient direction") if i == 0 else None)
            a.text(i + (j - 0.5) * 0.36, v + 0.02, f"{v:.2f}", ha="center", fontsize=9.5)
    a.axhline(1, color=TXT, lw=1, ls=(0, (2, 3)))
    a.set_xticks(range(len(chk)), [c[0] for c in chk]); a.set_ylim(0, 1.5); a.grid(axis="y", color=GRID, zorder=0)
    a.set_ylabel("finite difference / analytic (h = 1e-3 |z|)"); a.legend(frameon=False, loc="upper left", ncol=2, fontsize=9.5)
    a.set_title("(h) gradient check (1 = linear model holds)", loc="left", fontsize=11, color=TXT)
    fig.suptitle("Token BA v2 (K16): clean energy, cameras fitted as in explicit BA, q_z ≤ 0.01 excluded — sawtooth = before → after the token update at each step",
                 fontsize=12.5, color=TXT, y=0.935)
    p = f"{D}/K16/curves.png"; fig.savefig(p, dpi=110, bbox_inches="tight"); plt.close(fig); print(p)

    # ---------------- K64
    if K64:
        fig, ax = plt.subplots(2, 3, figsize=(17, 8.5))
        curves(ax.ravel(), K64)
        ax[0, 0].legend(frameon=False, fontsize=9.5)
        last = max(r["step"] for r in K64[list(K64)[-1]])
        fig.suptitle(f"Token BA v2 (K64, logged up to step {last}): none vs roma (from step 4)", fontsize=12.5, color=TXT)
        fig.tight_layout(rect=(0, 0, 1, 0.96))
        p = f"{D}/K64/curves.png"; fig.savefig(p, dpi=110); plt.close(fig); print(p)


if __name__ == "__main__":
    main()
