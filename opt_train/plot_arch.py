#!/usr/bin/env python3
"""Architecture diagram of the opt_train residual-driven propagator (run prop_v1) -> out/opt_train/figures/arch_prop_v1.png
(unique name: _v2, _v3 ... if it exists).  python opt_train/plot_arch.py"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FROZEN, NOGRAD, TRAIN, LOSS, DATA = "#dfe7f2", "#fdf0d5", "#d8f0df", "#f9dcdc", "#eeeeee"
EDGE = dict(FROZEN="#4a6fa5", NOGRAD="#c08a1e", TRAIN="#2e8b57", LOSS="#c0392b", DATA="#777777")

fig = plt.figure(figsize=(24, 15.5))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 240); ax.set_ylim(0, 155); ax.axis("off")


def box(x, y, w, h, title, lines=(), fc=FROZEN, ec="#4a6fa5", fs=10.5, tfs=11.5, lw=1.6, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fc, ec=ec, lw=lw, ls=ls))
    ax.text(x + w / 2, y + h - 2.2, title, ha="center", va="top", fontsize=tfs, weight="bold")
    for i, t in enumerate(lines):
        ax.text(x + 1.6, y + h - 6.6 - i * 3.25, t, ha="left", va="top", fontsize=fs, family="DejaVu Sans")


def arrow(x0, y0, x1, y1, text=None, color="#333333", tx=None, ty=None, rad=0.0, fs=9.5, lw=1.7, ls="-"):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=16, color=color, lw=lw, ls=ls,
                                 connectionstyle=f"arc3,rad={rad}"))
    if text:
        ax.text(tx if tx is not None else (x0 + x1) / 2, ty if ty is not None else (y0 + y1) / 2, text, fontsize=fs, color=color,
                ha="center", va="center", bbox=dict(fc="white", ec="none", alpha=0.9, pad=1.0))


def path(pts, color="#333333", ls="-", lw=1.7):
    xs, ys = zip(*pts[:-1])
    ax.plot(list(xs) + [pts[-2][0]], list(ys) + [pts[-2][1]], color=color, ls=ls, lw=lw)
    arrow(pts[-2][0], pts[-2][1], pts[-1][0], pts[-1][1], color=color, ls=ls, lw=lw)


ax.text(120, 152.5, "opt_train / prop_v1 — residual-driven propagator on frozen DVLT (one training clip = one K-step optimisation run)",
        ha="center", va="top", fontsize=16, weight="bold")

# ---------------------------------------------------------------- left: input + DVLT
box(3, 128, 40, 18, "Input clip", ["S frames (S ∈ 4..16), 378 × 504 px", "GT: depth, K, c2w (frame-0 coords)",
                                   "GT matches: stride-2 grid, σ 0.5 px,", "all ordered frame pairs (≈19% px)"], fc=DATA, ec=EDGE["DATA"])
box(3, 96, 40, 27, "DVLT encoder + 16 loop steps", ["frozen, no grad, own schedule t: 0 → 1",
                                                       "per frame 977 tokens × 768:", "  [0]    camera token", "  [1–4]  4 register tokens",
                                                       "  [5–976] 27 × 36 = 972 patch tokens", "RoPE pos: specials (0,0), patch (y+1,x+1)"],
    fc=FROZEN, ec=EDGE["FROZEN"])
arrow(23, 128, 23, 123.6)
box(8, 83, 30, 9, "z₀ = z16", ["(S, 977, 768)  start state"], fc=FROZEN, ec=EDGE["FROZEN"], tfs=12.5)
arrow(23, 96, 23, 92.6)

# ---------------------------------------------------------------- loop frame
ax.add_patch(FancyBboxPatch((50, 6), 186, 139, boxstyle="round,pad=0.5,rounding_size=2", fc="none", ec="#555555", lw=2.2, ls="--"))
ax.text(53, 143.2, "repeat k = 1 … K,  K ~ U{16..32}   (same parameters every step;  input state z_{k−1} DETACHED → no BPTT)",
        fontsize=12.5, weight="bold", va="top")
ax.plot([38, 76], [87.5, 87.5], color="#333333", lw=1.7)
ax.text(52, 90, "z₀ (k = 1)", fontsize=9.5, ha="center")

# 1. decode
box(56, 105, 46, 33, "① DVLT decode (frozen)", ["ray decoder  → rays (S,H,W,6) = [dir, o]",
                                                  "   dir unnormalised (z = 1 in camera)", "depth decoder → depth d (S,H,W), z-depth",
                                                  "camera head (MLP on the ray-decoder", "   output of the camera token) → pose_enc",
                                                  "   (S, 9) = [T, quat, fov_h, fov_w]", "reads all 977 tokens per frame"],
    fc=FROZEN, ec=EDGE["FROZEN"])
arrow(76, 87.5, 76, 104.6, "z_{k−1}", tx=70, ty=97)

# 2. ray residual
box(108, 87, 62, 51, "② ray_residual.correction_step  (no grad)", [
    "per match: common perpendicular of A's ray and B's ray (B bilinear at u)",
    "   feet P_A, P_B, gap g = P_B − P_A, perpendicular to both rays (depth-free)",
    "frame solve (linear LS, one scalar eq. per match):",
    "   n·(δP_B − δP_A) = −‖g‖,  δP = δc_f + δω_f×(P − c̄_f) + t B_φ δφ",
    "   unknowns: (δc_f, δω_f) per frame + ONE shared focal δφ",
    "   gauge: frame 0 fixed (δc₀ = δω₀ = 0), scale fixed",
    "apply to ALL rays of each frame:",
    "   δo = δc_f + δω_f×(o − c̄_f),   δdir = δω_f×dir + B_φ δφ",
    "depth (matched pixels only, Jacobi):",
    "   t_m = dir'·(X_B' − o')/‖dir'‖²,  X_B' = partner point, NEW ray",
    "   δd = 0.5·(mean_m t_m − d)          (own depth 50 %)",
    "→ per pixel 8-dim  [δo(3), δdir(3), δd(1), mask(1)]"], fc=NOGRAD, ec=EDGE["NOGRAD"], fs=10)
arrow(102, 121, 107.6, 121, "rays, d", tx=105, ty=124.5)
ax.text(166, 141.2, "GT matches", fontsize=10, color=EDGE["DATA"], ha="left", va="center")
arrow(166, 140.2, 160, 138.6, color=EDGE["DATA"], ls="--")

# 3. propagator
ax.add_patch(FancyBboxPatch((56, 10), 176, 71, boxstyle="round,pad=0.5,rounding_size=2", fc="#f3fbf5", ec=EDGE["TRAIN"], lw=2.4))
ax.text(58, 79.5, "③ CorrectionPropagator  (TRAINABLE, 5.19 M, random init: trunc-normal 0.02, W_o = 0)   opt_train/propagator.py",
        fontsize=12.5, weight="bold", va="top", color="#1d5e3a")

box(60, 47, 44, 26, "Embed  (1.05 M)", ["Conv2d(7 → 768, 14×14, stride 14)", "NO bias;  input δo, δdir, δd only",
                                          "  (× in_scale buffer, = 1)", "→ patch correction tokens (S,972,768)",
                                          "+ 5 ZERO tokens per frame", "→ c (S, 977, 768)"], fc=TRAIN, ec=EDGE["TRAIN"])
box(60, 16, 44, 26, "Key bias from mask", ["patch match fraction f_j", "  = avg-pool 14×14 of mask channel",
                                             "bias_j = log(f_j + 1e-3)", "  specials: f = 0 → −6.9",
                                             "added to attention logits of key j", "(mask never enters V)"], fc=TRAIN, ec=EDGE["TRAIN"])
arrow(139, 87, 82, 73.4, "8-dim corr", tx=118, ty=82.5, rad=0.08)
arrow(82, 47, 82, 42.4, color="#777777", ls="--")
ax.text(84, 44.7, "mask (ch. 7)", fontsize=9.5, color="#777777", va="center")

box(112, 41, 52, 32, "Frame attention  (1.77 M)", ["within each frame: 977 tokens, 12 heads × 64",
                                                     "Q, K = W_qk · LN(z)   (768 → 1536, + bias)", "   qk_norm (LayerNorm per head)",
                                                     "   2-D RoPE (as DVLT)", "V = W_v1 · c          (no bias, no norm)",
                                                     "logits + key bias  → softmax", "→ a₁ (S, 977, 768)"], fc=TRAIN, ec=EDGE["TRAIN"])
box(172, 41, 56, 32, "Global attention  (1.77 M)", ["over ALL S·977 tokens, 12 heads × 64",
                                                      "Q, K = W_qk · LN(z)   (768 → 1536, + bias)", "   qk_norm, NO RoPE",
                                                      "V = W_v2 · a₁        (serial; no bias)", "logits + key bias  → softmax",
                                                      "→ a₂ (S·977, 768)"], fc=TRAIN, ec=EDGE["TRAIN"])
arrow(104.4, 63, 111.6, 63, "c → V", tx=108, ty=66)
arrow(104.4, 38, 111.6, 43.5, color="#777777", ls="--")
arrow(104.4, 36.5, 171.6, 41.4, color="#777777", ls="--")
ax.text(140, 36.6, "key bias", fontsize=9, color="#777777", va="top")
arrow(164.4, 57, 171.6, 57, "a₁ → V", tx=168, ty=60.5)

box(172, 14, 56, 21, "Output projection  (0.59 M)", ["Δz = W_o · a₂     768 → 768, NO bias, ZERO-init",
                                                       "z_k = z_{k−1} + Δz   (all 977 tokens, incl.", "   camera + register tokens)"],
    fc=TRAIN, ec=EDGE["TRAIN"])
arrow(200, 41, 200, 35.4)
box(112, 14, 52, 21, "Q / K source", ["Q, K of BOTH attentions come from the", "current state z_{k−1} (detached);",
                                       "only V carries the correction"], fc="white", ec=EDGE["TRAIN"], ls="--", fs=10)
arrow(138, 35, 138, 40.6, color="#2e8b57", ls="--")

# 4. loss
box(176, 87, 56, 51, "④ loss after every step", ["decode_full(z_k)  (frozen ① again)",
                                                    "DVLT MultiTaskLoss vs GT, weights 1:", "  pmap  ‖X̂ − X‖₂,  X = o + d·dir",
                                                    "  depth |d̂ − d|  (edge term off: real data)", "  ray   L1 on [dir, o/s]  (GT o = cam centre)",
                                                    "  cam   L1 on camera-head pose_enc", "normalise: pred, GT ÷ own mean point dist.",
                                                    "frame-0 coordinates, no alignment", "(L_k / K).backward()  → grads accumulate",
                                                    "z_k.detach() → next step k+1", "(its decode feeds ② of step k+1)"],
    fc=LOSS, ec=EDGE["LOSS"], fs=10)
path([(228.4, 24), (234, 24), (234, 100), (232.6, 100)])
ax.text(234.6, 62, "z_k", fontsize=10, rotation=90, va="center")
path([(190, 86.6), (190, 84), (92, 84), (92, 104.6)], color=EDGE["LOSS"], ls="--")
ax.text(160, 85.6, "next step: z_k detached; its decoded rays / d feed ② of step k+1", fontsize=9.5, color=EDGE["LOSS"],
        ha="center", va="center", bbox=dict(fc="white", ec="none", alpha=0.9, pad=0.5))

# ---------------------------------------------------------------- left bottom: update + properties
box(3, 50, 42, 28, "After the K steps", ["gradient = ∇ mean_k L_k", "clip grad norm 1.0", "ONE AdamW step",
                                           "  lr 1e-4, 500 warm-up, cosine", "  wd 0.01 (matrices only)", "EMA 0.999",
                                           "20 000 clips (prop_v1)"], fc=LOSS, ec=EDGE["LOSS"])
box(3, 8, 42, 37, "Properties", ["δ ≡ 0  ⇒  Δz = 0 exactly", "  (V path bias-free, no LN, no MLP;",
                                   "   mask only biases keys)", "for fixed z and mask:", "  Δz = A(z, mask) · δ   (linear in δ)",
                                   "DVLT fully frozen; grads flow", "  through decoders + camera head", "  into the propagator only",
                                   "residual NOT in the loss"], fc="white", ec="#555555")

# legend
lx, ly = 3, 3
for i, (fc, ec, lab) in enumerate([(FROZEN, EDGE["FROZEN"], "frozen DVLT"), (NOGRAD, EDGE["NOGRAD"], "no-grad geometry"),
                                   (TRAIN, EDGE["TRAIN"], "trainable"), (LOSS, EDGE["LOSS"], "loss / optimiser")]):
    ax.add_patch(FancyBboxPatch((60 + i * 40, 0.8), 5, 2.6, boxstyle="round,pad=0.2", fc=fc, ec=ec))
    ax.text(67 + i * 40, 2.1, lab, va="center", fontsize=10.5)

os.makedirs(f"{ROOT}/out/opt_train/figures", exist_ok=True)
base = f"{ROOT}/out/opt_train/figures/arch_prop_v1"
path, v = f"{base}.png", 2
while os.path.exists(path):
    path, v = f"{base}_v{v}.png", v + 1
fig.savefig(path, dpi=110)
print("saved", path)
