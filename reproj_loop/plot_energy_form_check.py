#!/usr/bin/env python3
"""Figure for energy_form_check.py -> out/reproj_loop/energy_form_check/energy_form_check.png (env dvlt)."""
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = f"{ROOT}/out/reproj_loop/energy_form_check"
r = json.load(open(f"{D}/result.json")); tk, ex, tr = r["part1"]["token"], r["part1"]["explicit"], r["part2"]
CT, CE, TXT, SUB, GRID = "#257de0", "#f47230", "#222222", "#6b6b6b", "#e6e6e6"
plt.rcParams.update({"font.size": 10.5, "axes.edgecolor": "#bdbdbd", "axes.labelcolor": TXT, "xtick.color": SUB, "ytick.color": SUB,
                     "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(2, 2, figsize=(14, 9.5))

# (a) energies, log scale
a = ax[0, 0]
keys = [("E_mean", "mean E"), ("E_mean_without_bad", "mean E\nwithout bad matches"), ("E_median", "median E")]
w = 0.36
for i, (k, _) in enumerate(keys):
    for j, (s, c, n) in enumerate(((tk, CT, "token form"), (ex, CE, "explicit form"))):
        x = i + (j - 0.5) * w
        a.bar(x, s[k], w - 0.03, color=c, label=n if i == 0 else None, zorder=3)
        a.text(x, s[k] * 1.15, (f"{s[k]:.0f}" if s[k] > 100 else f"{s[k]:.3g}"), ha="center", va="bottom", color=TXT, fontsize=10)
a.set_yscale("log"); a.set_ylim(1, 2e4); a.set_xticks(range(3), [l for _, l in keys])
a.grid(axis="y", color=GRID, zorder=0); a.legend(frameon=False, loc="upper right")
a.set_title("(a) same geometry, same matches:\n     only the MEAN differs (×200)", loc="left", color=TXT)
a.set_ylabel("energy (Huber, log scale)")

# (b) share of matches vs share of energy
a = ax[0, 1]
rows = [("token form", tk, CT), ("explicit form", ex, CE)]
for i, (n, s, c) in enumerate(rows):
    y = 1 - i
    a.barh(y - 0.17, s["E_share_bad"] * 100, 0.3, color=c, zorder=3)
    a.text(s["frac_bad"] * 100 + 1.5, y + 0.17, f"{s['frac_bad'] * 100:.3f} % of matches ({s['n_bad']})", va="center", color=TXT)
    a.text(s["E_share_bad"] * 100 + 1.5 if s["E_share_bad"] < 0.8 else s["E_share_bad"] * 100 - 1.5, y - 0.17,
           f"{s['E_share_bad'] * 100:.0f} % of the energy", va="center", ha="left" if s["E_share_bad"] < 0.8 else "right",
           color=TXT if s["E_share_bad"] < 0.8 else "white", fontweight="bold")
a.set_yticks([1, 0], [n for n, _, _ in rows]); a.set_xlim(0, 105); a.set_xlabel("%")
a.grid(axis="x", color=GRID, zorder=0)
a.set_title("(b) bad matches (|r| > 50 px): same ones in both forms,\n     but they carry 100 % vs 32 % of E", loc="left", color=TXT)
a.text(0, -0.75, f"q_z ≤ 0 (behind camera b): {tk['frac_qz_le0'] * 100:.4f} % in both forms (~155 matches)\nmax |r|: token {tk['r_max']:.1e} px vs explicit {ex['r_max']:.1e} px (clamp 1e-6 vs 1e-3)", color=SUB, fontsize=9.5)
a.set_ylim(-0.9, 1.5)

# (c) explicit BA: energy over iterations
it = [t["it"] for t in tr]
a = ax[1, 0]
a.plot(it, [t["E_mean"] for t in tr], color=CE, lw=2, label="mean E")
a.plot(it, [t["r_median"] * 10 for t in tr], color=CE, lw=2, ls="--", label="median |r| × 10 (px)")
a.set_ylim(0, 16); a.grid(color=GRID); a.set_xlabel("explicit BA iteration (cams + depth)"); a.legend(frameon=False)
a.set_title("(c) explicit BA: the mean energy falls\n     although it is bad-match dominated (d)", loc="left", color=TXT)

# (d) explicit BA: bad matches over iterations
a = ax[1, 1]
a.plot(it, [t["E_share_bad"] * 100 for t in tr], color=CE, lw=2, label="share of E carried by bad matches")
a.plot(it, [t["still_bad_of_initial"] * 100 for t in tr], color=SUB, lw=2, label="initially bad matches still bad")
a.set_ylim(0, 105); a.set_ylabel("%"); a.grid(color=GRID); a.set_xlabel("explicit BA iteration (cams + depth)"); a.legend(frameon=False, loc="lower left")
for y, t in ((tr[0], "start"), (tr[-1], "it 300")):
    a.annotate(f"{y['E_share_bad'] * 100:.0f} %", (y["it"], y["E_share_bad"] * 100), (6, 6) if y["it"] == 0 else (-30, 8), textcoords="offset points", color=TXT)
    a.annotate(f"{y['still_bad_of_initial'] * 100:.0f} %", (y["it"], y["still_bad_of_initial"] * 100), (6, -14) if y["it"] == 0 else (-30, -16), textcoords="offset points", color=TXT)
a.set_title("(d) explicit BA: bad matches dominate E and disappear slowly,\n     yet it works (Huber gradient per match bounded, clamp 1e-3)", loc="left", color=TXT)

fig.suptitle("energy_form_check: token-form vs explicit-form reprojection residual on the same DVLT K16 output (11.8M training matches)",
             fontsize=12.5, color=TXT)
fig.tight_layout(rect=(0, 0, 1, 0.96))
p = f"{D}/energy_form_check.png"; fig.savefig(p, dpi=120); print(p)
