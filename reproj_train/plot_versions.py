"""Version-comparison figures from EXISTING result files only (no new runs) -> out/reproj_train/figures/versions/
  1_v1_v4.png      loop from x0 (v1 LoRA, v2, v3, v4): val / ood_bf / s10 vs K
  2_v5_v9.png      refiner from DVLT@16 (best snapshots): val / ood_bf / s10 vs refiner calls
  3_v10.png        explicit LM + write-back: final eval per call + training-time geometry eval
  4_v11.png        v11 / v11nd / v11s1: training logs + v11s1 residual decomposition + held-out eval (val / ood_bf / s10)
  5_v12.png        v12 training + eval vs v10 net
  6_all.png        all versions: relative change vs DVLT@16 on val at each version's best evaluated K / call
  7_all_curves.png all versions as curves in one figure: metric / own DVLT@16 baseline vs calls after DVLT@16 (val, ood_bf)
python reproj_train/plot_versions.py"""
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
from matplotlib.lines import Line2D

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = f"{ROOT}/out/reproj_train"
OUT = f"{R}/figures/versions"
os.makedirs(OUT, exist_ok=True)
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]   # categorical slots, fixed order
INK, MUTED, GRID = "#1f2328", "#6b7280", "#e5e7eb"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.titlecolor": INK, "axes.titlesize": 10})
J = lambda p: json.load(open(f"{R}/{p}"))
MET = [("absrel", "AbsRel"), ("ate", "ATE"), ("rot", "rot error (°)")]


def style(ax, ylabel=None, title=None):
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=9)
    if title:
        ax.set_title(title)


def hline(ax, y, lab="DVLT@16"):
    ax.axhline(y, color=MUTED, lw=1, ls=(0, (2, 2)), zorder=1, label=lab)


def kaxis(ax, ticks):
    ax.set_xscale("symlog", base=2, linthresh=4)
    ax.set_xticks(ticks); ax.set_xticklabels([str(t) for t in ticks])
    ax.minorticks_off()


def line(ax, x, y, col, lab, ls="-", mk="o"):
    ax.plot(x, y, color=col, lw=2, ls=ls, marker=mk, ms=4.5, markeredgecolor="white", markeredgewidth=0.8, label=lab, zorder=3)


def roll(v, w):
    v = np.asarray(v, float)
    v = np.where(np.isfinite(v), v, np.nanmean(v))
    return np.convolve(v, np.ones(w) / w, mode="valid")


def diag(p):
    rec = {}
    for l in open(f"{R}/{p}"):
        r = json.loads(l)
        rec[r["step"]] = r
    st = np.array(sorted(rec))
    return st, [rec[s] for s in st]


def legend_top(fig, axs, ncol, y=0.965, extra=None):
    h, l = [], []
    for ax in np.ravel(axs):
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in l:
                h.append(hh); l.append(ll)
    if extra:
        for hh, ll in extra:
            h.append(hh); l.append(ll)
    fig.legend(h, l, loc="upper center", ncol=ncol, frameon=False, fontsize=9, bbox_to_anchor=(0.5, y))


# ============================================================================ 1: v1 - v4
def fig1():
    ev, v2r, v2n, v4, v4s = J("eval/eval.json"), J("v2_res/log.json"), J("v2_nores/log.json"), J("v4/log.json"), J("eval_v4_s10/result.json")
    v3 = J("v3_res/eval_step001000.json")
    Ks = [4, 8, 16, 24, 32, 64]
    fig, axs = plt.subplots(3, 3, figsize=(15, 11))
    rows = [("val", "val (20 clips)"), ("ood_bf", "ood_bf (32 clips)"), ("s10_roma", "s10 (27 frames, RoMa)")]
    for i, (sp, stitle) in enumerate(rows):
        for j, (mk, mt) in enumerate(MET):
            ax = axs[i, j]
            rk = {"absrel": "absrel", "ate": "ate_rays", "rot": "rot_rays"}[mk]          # v1: ray-fitted (DLT) cameras
            hline(ax, ev[sp]["dvlt_K16"][rk])
            line(ax, Ks, [ev[sp]["lora_res"][str(k)][rk] for k in Ks], C[0], "v1 LoRA, with residual")
            line(ax, Ks, [ev[sp]["lora_res" if False else "lora_nores"][str(k)][rk] for k in Ks], C[0], "v1 LoRA, no residual (control)",
                 ls=(0, (4, 2)), mk="s")
            if sp != "s10_roma":
                e2, e2n = v2r["log"][-1], v2n["log"][-1]
                line(ax, Ks, [e2["eval"][sp][str(k)][mk] for k in Ks], C[1], f"v2 with residual (step {e2['step']}, diverged ~1100; cam head)")
                line(ax, Ks, [e2n["eval"][sp][str(k)][mk] for k in Ks], C[1], f"v2 no residual (step {e2n['step']}; cam head)",
                     ls=(0, (4, 2)), mk="s")
                line(ax, Ks, [v3["eval"][sp][str(k)][mk] for k in Ks], C[3], f"v3 (step {v3['step']} EMA, post-hoc eval; cam head)")
                e4 = v4["log"][-1]
                line(ax, Ks, [e4["eval"][sp][str(k)][mk] for k in Ks], C[2], f"v4 (step {e4['step']}, official rays_to_pose)")
            else:
                K4 = v4s["Ks"]
                line(ax, K4, [v4s["res"]["v4"][str(k)][mk] for k in K4], C[2], "v4 (step 2000, official rays_to_pose)")
                line(ax, K4, [v4s["res"]["dvlt"][str(k)][mk] for k in K4], MUTED, "DVLT@K (own schedule; s10 only)", mk="^")
            ax.set_yscale("log")
            kaxis(ax, [4, 8, 16, 32, 64, 128] if sp == "s10_roma" else [4, 8, 16, 32, 64])
            style(ax, stitle if j == 0 else None, mt if i == 0 else None)
            if i == 2:
                ax.set_xlabel("loop calls K (from x0)")
    legend_top(fig, axs, 3)
    fig.suptitle("Stage 1 (v1–v4): learned update inside the loop, started from the encoder output x0.  v3: step 1000 EMA, evaluated post hoc "
                 "(run stopped at ~1210).\n  Log y-axis.  v1: ray-fitted (DLT) cameras; v2: camera head; v4: official rays_to_pose", y=0.998, fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, 0.915))
    fig.savefig(f"{OUT}/1_v1_v4.png", dpi=130); plt.close(fig)


# ============================================================================ 2: v5 - v9
BEST = [("v5", 12000), ("v6", 14000), ("v7", 16000), ("v8", 6000), ("v9", 2000)]


def fig2():
    s10_57 = {v: J(f"eval_v5_s10/{v}_step{st:06d}/result.json") for v, st in BEST[:3]}
    s10_89 = J("v10_eval/s10.json")["clips"]["s10"]
    fig, axs = plt.subplots(3, 3, figsize=(15, 11))
    rows = [("val", "val (20 clips)"), ("ood_bf", "ood_bf (32 clips)"), ("s10", "s10 (27 frames, RoMa)")]
    for i, (sp, stitle) in enumerate(rows):
        for j, (mk, mt) in enumerate(MET):
            ax = axs[i, j]
            for c, (v, st) in enumerate(BEST):
                if sp != "s10":
                    d = J(f"{v}/evals/step{st:06d}.json")
                    Ks = d["Ks"]
                    line(ax, Ks, [d["mean"][sp][str(k)][mk] for k in Ks], C[c], f"{v} (step {st}, EMA)")
                    if c == 0:
                        hline(ax, d["mean"][sp]["0"][mk])
                elif v in s10_57:
                    d = s10_57[v]
                    Ks = d["Ks"]
                    line(ax, Ks, [d["res"][str(k)][mk] for k in Ks], C[c], f"{v} (step {st}, EMA)")
                    if c == 0:
                        hline(ax, d["res"]["0"][mk])
                else:
                    o = s10_89[v]
                    line(ax, [0, 16, 32], [s10_89["dvlt16"][mk]] + [o[k][mk] for k in ("16", "32")], C[c], f"{v} (step {st}, EMA)")
            kaxis(ax, [0, 4, 8, 16, 32, 64, 128, 256] if sp != "s10" else [0, 16, 32, 64, 128])
            style(ax, stitle if j == 0 else None, mt if i == 0 else None)
            if i == 2:
                ax.set_xlabel("refiner calls K after DVLT@16 (0 = DVLT@16)")
    legend_top(fig, axs, 6)
    fig.suptitle("Stage 2 (v5–v9): refiner started from DVLT@16, best snapshot of each run; official rays_to_pose.  val / ood_bf: "
                 "sparse clean GT matches; s10: RoMa (v8 / v9: 150k subset, K 16 / 32 only)", y=0.995, fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(f"{OUT}/2_v5_v9.png", dpi=130); plt.close(fig)


# ============================================================================ 3: v10 / v10b
def fig3():
    M3 = [("absrel", "AbsRel (all px)"), ("absrel_unc", "AbsRel (unmatched px)"), ("ate", "ATE"), ("rot", "rot error (°)")]
    METH = [("net", "v10b net (explicit LM + PropNet)", C[0]), ("harm", "explicit LM + harmonic fill", C[1]),
            ("explicit", "explicit LM only", C[2])]
    fig, axs = plt.subplots(3, 4, figsize=(18, 11))
    for i, (sp, stitle) in enumerate([("val", "val (20 clips)"), ("ood_bf", "ood_bf (32 clips)")]):
        r = J(f"v10_eval/{sp}.json")["mean"]
        for j, (mk, mt) in enumerate(M3):
            ax = axs[i, j]
            hline(ax, r["dvlt16"][mk])
            for meth, lab, col in METH:
                line(ax, [0, 1, 2, 3], [r["dvlt16"][mk]] + [t["dec"][mk] for t in r[meth]], col, lab)
            ax.set_xticks([0, 1, 2, 3]); ax.set_xticklabels(["DVLT@16", "c1", "c2", "c3"])
            style(ax, f"final eval, {stitle}" if j == 0 else None, mt if i == 0 else None)
    # training-time geometry-only eval (no write-back)
    tr = {}
    for run in ("v10", "v10b"):
        fs = sorted(glob.glob(f"{R}/{run}/evals/step*.json"))
        tr[run] = [(int(os.path.basename(f)[4:10]), json.load(open(f))["mean"]) for f in fs]
    for j, (sp, key, tt) in enumerate([("val", "absrel_unc", "val: AbsRel unmatched px"), ("ood_bf", "absrel_unc", "ood_bf: AbsRel unmatched px"),
                                       ("val", "absrel", "val: AbsRel all px"), ("ood_bf", "absrel", "ood_bf: AbsRel all px")]):
        ax = axs[2, j]
        hline(ax, tr["v10b"][0][1][sp][f"dvlt_{key}"])
        for run, ls, mk in (("v10b", "-", "o"), ("v10", (0, (4, 2)), "s")):
            st = [s for s, _ in tr[run]]
            for pre, lab, col in (("net", "net", C[0]), ("harm", "harmonic", C[1]), ("lm", "LM", C[2])):
                ys = [m[sp].get(f"{pre}_{key}", np.nan) for _, m in tr[run]]
                ys = [y if (y is not None and np.isfinite(y)) else np.nan for y in ys]
                if np.all(np.isnan(ys)):
                    continue
                line(ax, st, ys, col, f"training eval: {run} {lab}" + (" (no depth prior, crashed at 2306)" if run == "v10" else ""), ls=ls, mk=mk)
        style(ax, "training-time eval\n(geometry, no write-back)" if j == 0 else None, tt)
        ax.set_xlabel("training step")
    legend_top(fig, axs, 4, y=0.97)
    fig.suptitle("Stage 3 (v10 / v10b): explicit LM step (Schur) + CGLS write-back into the tokens; the network only propagates depth "
                 "corrections to unmatched pixels.  Dense GT matches (σ 0.5 px)", y=0.998, fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(f"{OUT}/3_v10.png", dpi=130); plt.close(fig)


# ============================================================================ 4: v11 family
def fig4():
    fig, axs = plt.subplots(4, 5, figsize=(24, 17.5))
    tr = axs[0]
    W = {"v11": 50, "v11nd": 250}
    for c, run in enumerate(("v11", "v11nd")):
        st, rs = diag(f"{run}/diag.jsonl")
        w = W[run]
        lab = "train: v11 (difference form, diverged)" if run == "v11" else "train / eval: v11nd (no difference form)"
        tr[0].plot(st[w - 1:], roll([r["l_win"][-1] / r["l_A"] for r in rs], w), color=C[c], lw=2, label=lab)
        tr[1].plot(st[w - 1:], roll([r["l_win"][-1] / r["l_start"] for r in rs], w), color=C[c], lw=2, label=lab)
    for ax, t in ((tr[0], "train: window end / A(z_K)  (GT loss)"), (tr[1], "train: window end / window start  (GT loss)")):
        ax.axhline(1, color=MUTED, lw=1, ls=(0, (2, 2))); style(ax, None, t); ax.set_xlabel("training step")
    tr[0].set_ylim(0.6, 2.6)
    st, rs = diag("v11s1/diag.jsonl")
    w = 250
    for key, lab, col in (("cos", "cos(realised, requested)", C[2]), ("gain", "gain (realised along requested)", C[3])):
        tr[2].plot(st[w - 1:], roll([r[key] for r in rs], w), color=col, lw=2, label=f"train: v11s1 {lab}")
    style(tr[2], None, "train: v11s1 (embedding only), alignment"); tr[2].set_xlabel("training step")
    for key, lab, col in (("gt", "GT loss after / before", C[4]), ("r", "residual after / before", C[5])):
        tr[3].plot(st[w - 1:], roll([r[f"{key}_after"] / r[f"{key}_before"] for r in rs], w), color=col, lw=2, label=f"train: v11s1 {lab}")
    tr[3].axhline(1, color=MUTED, lw=1, ls=(0, (2, 2)))
    style(tr[3], None, "train: v11s1, effect of one call"); tr[3].set_xlabel("training step")
    rows = J("v11s1_diag/diag.json")["rows"]
    keys = [("before", "before"), ("after", "after"), ("points_only", "points\nonly"), ("cams_only", "cams\nonly"),
            ("aligned", "aligned\npart"), ("orthogonal", "orthog.\npart"), ("requested", "requested\nΔ")]
    x = np.arange(len(keys))
    for c, n0 in enumerate(sorted({r["n0"] for r in rows})):
        vals = [np.mean([r[k] for r in rows if r["n0"] == n0]) for k, _ in keys]
        tr[4].bar(x + (c - 0.5) * 0.38, vals, 0.36, color=["#8f8f8f", "#3d3d3d"][c], label=f"v11s1 decomposition, n0 = {n0}")
    tr[4].set_xticks(x); tr[4].set_xticklabels([l for _, l in keys], fontsize=8)
    style(tr[4], None, "v11s1 diag: where the residual change comes from (px)")

    # ---- held-out eval (eval_v11.py; same clips / matches / metrics as v10 / v12)
    CALLS = [0, 1, 2, 3, 5, 10, 20, 32]
    pos = {c: i for i, c in enumerate(CALLS)}
    M5 = [("absrel", "AbsRel (all px)"), ("absrel_unc", "AbsRel (unmatched px)"), ("ate", "ATE"), ("rot", "rot error (°)"),
          ("held", "held-out reprojection (px)")]
    SPN = {"val": "val (20 clips)", "ood_bf": "ood_bf (32 clips)", "s10": "s10 (27 frames, RoMa)"}
    for i, sp in enumerate(("val", "ood_bf", "s10")):
        nd, s1 = J(f"v11nd_eval/{sp}.json")["mean"], J(f"v11s1_eval/{sp}.json")["mean"]
        r12, r10 = J(f"v12_eval/{sp}.json")["mean"], J(f"v10_eval/{sp}.json")["mean"]
        for j, (mk, mt) in enumerate(M5):
            ax = axs[i + 1, j]
            hline(ax, nd["dvlt16"][mk])
            for d, key, col, lab in ((nd, "net", C[1], "train / eval: v11nd (no difference form)"),
                                     (s1, "net", C[6], "eval: v11s1 (embedding only)")):
                line(ax, [0] + [pos[t["call"]] for t in d[key]], [d["dvlt16"][mk]] + [t["dec"][mk] for t in d[key]], col, lab)
            line(ax, [0] + [pos[t["call"]] for t in r12["v12"]], [r12["dvlt16"][mk]] + [t["dec"][mk] for t in r12["v12"]], C[4],
                 "eval: v12 (reference)", ls=(0, (4, 2)), mk="s")
            line(ax, [0, 1, 2, 3], [r10["dvlt16"][mk]] + [t["dec"][mk] for t in r10["net"]], C[2], "eval: v10b net (reference)",
                 ls=(0, (4, 2)), mk="s")
            ax.set_yscale("log"); ax.minorticks_off()
            ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(subs=(1, 2, 5)))
            ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
            ax.set_xticks(range(len(CALLS))); ax.set_xticklabels(["DVLT"] + [f"c{c}" for c in CALLS[1:]])
            style(ax, f"eval, {SPN[sp]}" if j == 0 else None, mt if i == 0 else None)
            if i == 2:
                ax.set_xlabel("calls after DVLT@16 (no line search)")
    legend_top(fig, axs, 4, y=0.975)
    fig.suptitle("Stage 4 (v11 family): DVLT block B fine-tuned (v11 / v11nd) or residual embedding only (v11s1).  Row 1: training logs "
                 "(rolling means); rows 2–4: held-out eval (eval_v11.py, same clips / matches / metrics as v10 / v12; log y-axis).  "
                 "v11 not evaluated (diverged at step 350)", y=0.998, fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, 0.935))
    fig.savefig(f"{OUT}/4_v11.png", dpi=130); plt.close(fig)


# ============================================================================ 5: v12
def fig5():
    fig, axs = plt.subplots(3, 4, figsize=(19, 11.5))
    st, rs = diag("v12/diag.jsonl")
    w = 250
    x = st[w - 1:]
    al = [r["alpha_n0"] + r["alpha_win"] for r in rs]
    axs[0, 0].plot(x, roll([r["l_end"] / r["l_A"] for r in rs], w), color=C[0], lw=2, label="train: accepted end / A(z_K)")
    axs[0, 0].plot(x, roll([r["l_prop"][0] / r["l_start"] for r in rs], w), color=C[1], lw=2, label="train: first proposal / window start")
    axs[0, 1].plot(x, roll([r["E_end"] / r["E_first"] for r in rs], w), color=C[2], lw=2, label="train: energy E end / first")
    axs[0, 2].plot(x, roll([np.mean([a > 0 for a in q]) if q else np.nan for q in al], w), color=C[3], lw=2, label="train: accept rate")
    axs[0, 3].plot(x, roll([r["dz_rel"] for r in rs], w), color=C[4], lw=2, label="train: |Δz| / |z|")
    for ax, t in zip(axs[0], ("GT loss ratio", "reprojection energy ratio", "line-search accept rate", "update size")):
        style(ax, None, t); ax.set_xlabel("training step")
    axs[0, 0].axhline(1, color=MUTED, lw=1, ls=(0, (2, 2))); axs[0, 1].axhline(1, color=MUTED, lw=1, ls=(0, (2, 2)))
    CALLS = [0, 1, 2, 3, 5, 10, 20, 32]
    pos = {c: i for i, c in enumerate(CALLS)}
    M4 = [("absrel", "AbsRel"), ("ate", "ATE"), ("rot", "rot error (°)"), ("held", "held-out reprojection (px)")]
    for i, sp in enumerate(("val", "ood_bf")):
        r12, r10 = J(f"v12_eval/{sp}.json")["mean"], J(f"v10_eval/{sp}.json")["mean"]
        for j, (mk, mt) in enumerate(M4):
            ax = axs[i + 1, j]
            hline(ax, r12["dvlt16"][mk])
            line(ax, [0] + [pos[t["call"]] for t in r12["v12"]], [r12["dvlt16"][mk]] + [t["dec"][mk] for t in r12["v12"]], C[0],
                 "eval: v12 (line search, stops at first rejection)")
            line(ax, [0, 1, 2, 3], [r10["dvlt16"][mk]] + [t["dec"][mk] for t in r10["net"]], C[1], "eval: v10b net (explicit LM)")
            ax.set_xticks(range(len(CALLS))); ax.set_xticklabels(["DVLT"] + [f"c{c}" for c in CALLS[1:]])
            style(ax, f"eval, {sp}" if j == 0 else None, mt)
    legend_top(fig, axs, 4, y=0.975)
    fig.suptitle("Stage 5 (v12): DVLT frozen; side module attends over residual tokens only (q/k from the state), linear in g, damping + "
                 "energy line search.  Top: training (rolling 250 steps); bottom: same-protocol eval vs v10b", y=0.998, fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(f"{OUT}/5_v12.png", dpi=130); plt.close(fig)


# ============================================================================ 6: all versions
def fig6():
    rows = []      # (label, stage, {metric: rel %} or None, note)

    def pick(cands, base):
        """cands: list of (tag, {absrel, ate, rot}); best by absrel/a0 + ate/t0"""
        tag, m = min(cands, key=lambda c: c[1]["absrel"] / base["absrel"] + c[1]["ate"] / base["ate"])
        return tag, {k: 100 * (m[k] / base[k] - 1) for k in ("absrel", "ate", "rot")}

    ev = J("eval/eval.json")["val"]
    rk = lambda d: {"absrel": d["absrel"], "ate": d["ate_rays"], "rot": d["rot_rays"]}
    t, m = pick([(f"K{k}", rk(v)) for k, v in ev["lora_res"].items()], rk(ev["dvlt_K16"]))
    rows.append((f"v1 LoRA ({t})", 0, m, "from x0; DLT cams"))
    e = J("v2_res/log.json")
    t, m = pick([(f"K{k}", v) for k, v in e["log"][-1]["eval"]["val"].items()], e["baseline"]["val"]["dvlt_K16"])
    rows.append((f"v2 ({t})", 0, m, "diverged; cam head"))
    e = J("v3_res/eval_step001000.json")
    t, m = pick([(f"K{k}", v) for k, v in e["eval"]["val"].items()], e["baseline"]["val"])
    rows.append((f"v3 ({t})", 0, m, "step 1000; cam head"))
    e = J("v4/log.json")
    t, m = pick([(f"K{k}", v) for k, v in e["log"][-1]["eval"]["val"].items()], e["baseline"]["val"]["dvlt_K16"])
    rows.append((f"v4 ({t})", 0, m, "from x0"))
    for v, st in BEST:
        d = J(f"{v}/evals/step{st:06d}.json")["mean"]["val"]
        t, m = pick([(f"K{k}", q) for k, q in d.items() if k != "0"], d["0"])
        rows.append((f"{v} ({t})", 1, m, "sparse clean GT"))
    d = J("v10_eval/val.json")["mean"]
    t, m = pick([(f"c{j + 1}", q["dec"]) for j, q in enumerate(d["net"])], d["dvlt16"])
    rows.append((f"v10b net ({t})", 2, m, "dense noisy GT"))
    rows.append(("v11", 3, None, "not evaluated (diverged at step 350)"))
    for v in ("v11nd", "v11s1"):
        d = J(f"{v}_eval/val.json")["mean"]
        t, m = pick([(f"c{q['call']}", q["dec"]) for q in d["net"]], d["dvlt16"])
        rows.append((f"{v} ({t})", 3, m, "dense noisy GT"))
    d = J("v12_eval/val.json")["mean"]
    t, m = pick([(f"c{q['call']}", q["dec"]) for q in d["v12"]], d["dvlt16"])
    rows.append((f"v12 ({t})", 4, m, "dense noisy GT"))

    STAGE = ["stage 1: loop from x0 (v1–v4)", "stage 2: refiner from DVLT@16 (v5–v9)", "stage 3: explicit LM + write-back (v10)",
             "stage 4: fine-tuned DVLT block (v11)", "stage 5: residual side module (v12)"]
    LIM = (-90, 60)
    fig, axs = plt.subplots(1, 3, figsize=(17, 7.5), sharey=True)
    y = np.arange(len(rows))[::-1]
    for j, (mk, mt) in enumerate(MET):
        ax = axs[j]
        ax.axvline(0, color=MUTED, lw=1, ls=(0, (2, 2)))
        for yy, (lab, sg, m, note) in zip(y, rows):
            if m is None:
                ax.text(0, yy, note, ha="center", va="center", fontsize=8, color=MUTED, style="italic")
                continue
            v = m[mk]
            vc = float(np.clip(v, LIM[0] + 2, LIM[1] - 2))
            ax.plot([0, vc], [yy, yy], color=C[sg], lw=2, alpha=0.35, zorder=2)
            ax.plot(vc, yy, "o", ms=8, color=C[sg], markeredgecolor="white", markeredgewidth=1.2, zorder=3)
            txt = f"{v:+.0f}%" if abs(v) < 1000 else f"{v:+.0e}%"
            off = 4 if vc >= 0 else -4
            if v > LIM[1] - 2:
                txt += " ▶"
            ax.text(vc + off, yy, txt, va="center", ha="left" if vc >= 0 else "right", fontsize=8, color=INK)
        ax.set_xlim(*LIM)
        ax.set_title(f"{mt}: change vs DVLT@16 (%)")
        ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axs[0].set_yticks(y); axs[0].set_yticklabels([r[0] for r in rows], fontsize=9.5)
    h = [Line2D([], [], marker="o", ls="", ms=8, color=C[i], label=s) for i, s in enumerate(STAGE)]
    fig.legend(handles=h, loc="upper center", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.955))
    fig.suptitle("All versions on val (20 ScanNet clips): relative change vs DVLT@16 (left of 0 = better), each at its best evaluated K / "
                 "\ncall (min AbsRel/AbsRel₀ + ATE/ATE₀)", y=0.995, fontsize=10.5)
    fig.text(0.5, 0.01, "Not one protocol: v1 DLT cameras, v2 camera head, v4–v12 official rays_to_pose; v1–v9 sparse clean GT "
             "matches, v10 / v11 / v12 dense GT matches with 0.5 px noise;\nv1–v4 run the whole loop from x0, v5–v12 start from DVLT@16.  "
             "Each change is relative to the DVLT@16 baseline of the same eval file.", ha="center", fontsize=8.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.05, 1, 0.9))
    fig.savefig(f"{OUT}/6_all.png", dpi=130); plt.close(fig)
    return rows


# ============================================================================ 7: all versions, curves
STAGE_SHADES = {0: ["#0b4f9c", "#257de0", "#6fb0f2", "#a9cff7"],                    # stage 1 blues (v1..v4)
                1: ["#7a2e05", "#f47230", "#f7a072", "#d9a400", "#b8860b"],          # stage 2 warm (v5..v9)
                2: ["#00b894"], 3: ["#6a4ce2", "#a897f0"], 4: ["#ee3f8a"]}
MARK = ["o", "s", "^", "D", "v"]


def fig7():
    """y = metric / the DVLT@16 baseline of the SAME eval file (protocols differ, ratios are comparable); x = updates after DVLT@16
    (stage 1 runs the whole loop from x0: plotted at K − 16, K < 16 omitted)"""
    series = []     # (label, stage, idx_in_stage, {sp: (x list, {metric: ratio list})}, linestyle)

    def add(lab, sg, ix, per_sp, ls="-"):
        series.append((lab, sg, ix, per_sp, ls))

    def ratio(pts, base):
        xs = [x for x, _ in pts]
        return xs, {mk: [m[mk] / base[mk] for _, m in pts] for mk, _ in MET}

    SPL = ("val", "ood_bf")
    ev = J("eval/eval.json")
    rk = lambda d: {"absrel": d["absrel"], "ate": d["ate_rays"], "rot": d["rot_rays"]}
    add("v1 LoRA (from x0, DLT cams)", 0, 0, {sp: ratio([(int(k) - 16, rk(v)) for k, v in ev[sp]["lora_res"].items() if int(k) >= 16],
                                                        rk(ev[sp]["dvlt_K16"])) for sp in SPL}, "--")
    for lab, path, ix in (("v2 (from x0, cam head; diverged)", "v2_res/log.json", 1), ("v4 (from x0)", "v4/log.json", 3)):
        e = J(path)
        add(lab, 0, ix, {sp: ratio([(int(k) - 16, v) for k, v in e["log"][-1]["eval"][sp].items() if int(k) >= 16],
                                   e["baseline"][sp]["dvlt_K16"]) for sp in SPL}, "--")
    e = J("v3_res/eval_step001000.json")
    add("v3 (from x0, step 1000)", 0, 2, {sp: ratio([(int(k) - 16, v) for k, v in e["eval"][sp].items() if int(k) >= 16],
                                                    e["baseline"][sp]) for sp in SPL}, "--")
    series.sort(key=lambda q: q[2])
    for ix, (v, st) in enumerate(BEST):
        d = J(f"{v}/evals/step{st:06d}.json")["mean"]
        add(f"{v} (step {st})", 1, ix, {sp: ratio([(int(k), q) for k, q in d[sp].items()], d[sp]["0"]) for sp in SPL})
    per = {}
    for sp in SPL:
        d = J(f"v10_eval/{sp}.json")["mean"]
        per[sp] = ratio([(0, d["dvlt16"])] + [(j + 1, q["dec"]) for j, q in enumerate(d["net"])], d["dvlt16"])
    add("v10b net (explicit LM)", 2, 0, per)
    for ix, v in enumerate(("v11nd", "v11s1")):
        per = {}
        for sp in SPL:
            f = f"{R}/{v}_eval/{sp}.json"
            if os.path.exists(f) and "mean" in json.load(open(f)):
                d = J(f"{v}_eval/{sp}.json")["mean"]
                per[sp] = ratio([(0, d["dvlt16"])] + [(q["call"], q["dec"]) for q in d["net"]], d["dvlt16"])
        if per:
            add(f"{v} (no line search)", 3, ix, per)
    per = {}
    for sp in SPL:
        d = J(f"v12_eval/{sp}.json")["mean"]
        per[sp] = ratio([(0, d["dvlt16"])] + [(q["call"], q["dec"]) for q in d["v12"]], d["dvlt16"])
    add("v12 (line search)", 4, 0, per)

    YLIM = (0.22, 3.0)
    fig, axs = plt.subplots(2, 3, figsize=(18, 11), sharex=True)
    for i, sp in enumerate(SPL):
        for j, (mk, mt) in enumerate(MET):
            ax = axs[i, j]
            ax.axhline(1.0, color=INK, lw=1.4, ls=(0, (3, 2)), zorder=2, label="DVLT@16 baseline (= 1)")
            for lab, sg, ix, per, ls in series:
                if sp not in per:
                    continue
                xs, ys = per[sp]
                y = np.asarray(ys[mk], float)
                off = y > YLIM[1]
                yc = np.minimum(y, YLIM[1] * 0.97)
                col = STAGE_SHADES[sg][ix]
                ax.plot(xs, yc, color=col, lw=2 if sg >= 2 else 1.6, ls=ls, marker=MARK[ix], ms=4.5, markeredgecolor="white",
                        markeredgewidth=0.7, label=lab, zorder=4 if sg in (2, 4) else 3)
                if off.any():
                    ax.plot(np.asarray(xs)[off], yc[off], ls="", marker="^", ms=7, color=col, markeredgecolor="white",
                            markeredgewidth=0.7, zorder=5)
            ax.set_yscale("log")
            ax.set_ylim(*YLIM)
            yt = [0.25, 0.5, 0.75, 1, 1.5, 2, 3]
            ax.set_yticks(yt); ax.set_yticklabels([f"×{t:g}" for t in yt]); ax.minorticks_off()
            ax.set_xscale("symlog", base=2, linthresh=1)
            xt = [0, 1, 2, 4, 8, 16, 32, 64, 128, 256]
            ax.set_xticks(xt); ax.set_xticklabels([str(t) for t in xt])
            ax.set_xlim(-0.15, 300)
            style(ax, f"{sp}: metric / DVLT@16" if j == 0 else None, mt if i == 0 else None)
            ax.grid(axis="x", color=GRID, lw=0.6)
            if i == 1:
                ax.set_xlabel("updates after DVLT@16 (stage 1: K − 16)")
    legend_top(fig, axs, 5, y=0.955)
    fig.suptitle("All versions, all evaluated points: each metric divided by the DVLT@16 baseline of its own eval file (below the black "
                 "line = better than DVLT@16)", y=0.995, fontsize=11)
    fig.text(0.5, 0.008, "Stage 1 (dashed, blue) runs the whole loop from x0; drawn at K − 16, K < 16 omitted.  v11 not evaluated "
             "(diverged at step 350).  ▲ on the top edge = value above ×3, clipped (v2 ×10–30 everywhere).  Protocols differ (camera read-out, match density / noise),\nso compare ratios, not absolute "
             "values; strictly same protocol only v10b / v11nd / v11s1 / v12.  Log y-axis; x-axis symlog base 2.",
             ha="center", fontsize=8.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 0.885))
    fig.savefig(f"{OUT}/7_all_curves.png", dpi=130); plt.close(fig)


if __name__ == "__main__":
    fig1(); fig2(); fig3(); fig4(); fig5()
    rows = fig6()
    for r in rows:
        print(r[0], r[3], {k: round(v, 1) for k, v in r[2].items()} if r[2] else "-")
    fig7()
    print(OUT)
