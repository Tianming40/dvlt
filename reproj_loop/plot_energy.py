#!/usr/bin/env python3
"""Figure for energy_check.py (env dvlt): out/reproj_loop/energy_check/energy.png"""
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = f"{ROOT}/out/reproj_loop/energy_check"
d = json.load(open(f"{D}/energy.json"))
B, O, G = "#2a78d6", "#eb6834", "#8a8a84"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e3", "legend.frameon": False})
col = lambda R, c=0, f="ray": np.array([s[c] if s else np.nan for s in R["scores"][f]])
med = lambda R, c=0: float(np.nanmedian(col(R, c)))
fig, ax = plt.subplots(2, 3, figsize=(16, 9))
a = ax[0, 0]
names = ["GT", "K16 depth + GT cams", "GT depth + K16 cams", "DVLT K16", "DVLT K8", "DVLT K32", "DVLT K64"]
v = [med(d["res"][n]) for n in names]
a.barh(range(len(names))[::-1], v, color=[G, B, B, B, B, B, O], height=0.6)
for y, x in zip(range(len(names))[::-1], v):
    a.text(x * 1.08, y, f"{x:.2f}", va="center")
a.set_yticks(range(len(names))[::-1]); a.set_yticklabels(names); a.set_xscale("log"); a.set_xlim(0.2, 600)
a.set_xlabel("median residual [px], median over pairs"); a.set_title("score of each geometry (log scale)")
a = ax[0, 1]
g, k = col(d["res"]["GT"]), col(d["res"]["DVLT K16"])
a.scatter(k, g, s=14, color=B, edgecolor="white", linewidth=0.4)
lim = [0.1, 8]; a.plot(lim, lim, "--", color=G, lw=1); a.set_xscale("log"); a.set_yscale("log"); a.set_xlim(lim); a.set_ylim(lim)
a.set_xlabel("DVLT K16 [px]"); a.set_ylabel("GT [px]"); a.set_title(f"one dot = one directed pair: GT lower on {np.mean(g < k):.0%}")
a = ax[0, 2]
for n, c in (("K16", B), ("K64", O)):
    T = d["track"][n]; a.plot([t[0] for t in T], [med(t[1]) for t in T], "-o", color=c, ms=4, label=f"{n} schedule")
a.axhline(med(d["res"]["GT"]), color=G, ls="--", label="GT floor"); a.set_yscale("log"); a.set_xscale("log", base=2)
a.set_xlabel("loop step"); a.set_ylabel("median residual [px]"); a.set_title("energy along the loop"); a.legend()
for i, (key, lab) in enumerate((("absrel", "depth AbsRel"), ("ate", "camera ATE"))):
    a = ax[1, i]
    for n, c in (("K16", B), ("K64", O)):
        T = d["track"][n]; a.plot([med(t[1]) for t in T], [t[1]["acc"][key] for t in T], "-o", color=c, ms=4, label=f"{n} schedule")
        for t in T:
            if t[0] in (1, 4, 6, 16, 64): a.annotate(str(t[0]), (med(t[1]), t[1]["acc"][key]), textcoords="offset points", xytext=(4, 4), fontsize=8)
    a.set_xscale("log"); a.set_yscale("log"); a.set_xlabel("median residual [px]"); a.set_ylabel(lab); a.set_title(f"energy vs true error: {lab} (numbers = step)"); a.legend()
a = ax[1, 2]
T = d["track"]["K64"]; st = [t[0] for t in T if t[0] <= 24]
for f, lab, c in ((lambda t: med(t[1]), "energy", B), (lambda t: t[1]["acc"]["absrel"], "AbsRel", O), (lambda t: t[1]["acc"]["ate"], "ATE", "#1baf7a")):
    y = np.array([f(t) for t in T if t[0] <= 24]); a.plot(st, y / y.min(), "-o", ms=4, color=c, label=f"{lab} (min at step {st[int(y.argmin())]})")
a.set_yscale("log"); a.set_xlabel("loop step (K64)"); a.set_ylabel("value / its minimum"); a.set_title("K64: the energy turns where the true error turns"); a.legend()
fig.tight_layout(); fig.savefig(f"{D}/energy.png", dpi=120); print(f"{D}/energy.png")
