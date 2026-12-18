#!/usr/bin/env python3
"""Training-free PnP test on s10 (RoMa matches): stable prior operator + explicit data step, NO learned parts.

  D(z)   = RMS((1−α) RMS(F(z)) + α RMS(x0))          F = DVLT loop block with fixed gates (mode B), α-restart (stage-3: stationary)
  z_{k+1} = D(z_k − λ_type · ∇_z E(z_k))   for k >= i_start, else D(z_k)
  E      = Σ Huber(|r|) S / n, r = reprojection residual with depth head + CAMERA HEAD cameras on the RoMa INPUT matches
           (gradient through depth head and camera head + ray decoder, all tokens; model_v7.token_grad_v7)
  λ_type : fixed per token type (camera / registers / patches), calibrated once at i_start so |λ g_type| / |z_type| = ρ
           (fixed λ -> the data force vanishes when the gradient vanishes)
Reference: original DVLT K16 (its own schedule).  Metrics: official rays_to_pose (absrel / ate / rot), camera head (h_*),
E_held (held-out RoMa matches), |Δz| per call, |z − z_prev|.
  PYTHONPATH=$(pwd) python reproj_loop/pnp_free.py   -> out/reproj_loop/pnp_free/{pnp_free.json, summary.txt}"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, f"{ROOT}/shovel")
from dvlt_probe import Probe  # noqa: E402
from gate_fix import FixedGates, rms_normalize  # noqa: E402
from reproj_train.eval_v4_s10 import s10  # noqa: E402
from reproj_train.model_v7 import decode_all, energy_head, metrics, metrics_eval, token_grad_v7  # noqa: E402
from reproj_train.model_v5 import dvlt16  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--K", type=int, default=128)
    ap.add_argument("--i-start", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--rhos", type=float, nargs="+", default=[1e-3, 3e-3, 1e-2])
    ap.add_argument("--per-pair", type=int, default=400)
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--out", default=f"{ROOT}/out/reproj_loop/pnp_free")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    P = Probe("nvidia/dvlt", max_frames=None)
    m = P.m; m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    dev = next(m.parameters()).device
    clip, mt_in, mt_held, _ = s10(dev, a.per_pair)
    S, H, W = clip["gt"]["depth"].shape
    ps = m.patch_start_idx
    print(f"s10 {S} frames {H}x{W} | RoMa input {len(mt_in['src'])} held {len(mt_held['src'])}", flush=True)
    with torch.no_grad():
        x0, rope, (B, S_, H_, W_) = P.init_state(clip["image"])
    x0 = x0.float()
    x0h = rms_normalize(x0)
    fg = FixedGates(m, mode="B")

    @torch.no_grad()
    def evaluate(z):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            d, rays, pose = decode_all(m, z, rope, H, W)
        o = metrics_eval(d, rays, clip["gt"])
        o.update({f"h_{k}": v for k, v in metrics(d, pose, clip["gt"], H, W).items()})
        with torch.autocast("cuda", enabled=False):
            o["E_held"] = energy_head(d, pose, mt_held, H, W)[1]
            o["E_in"] = energy_head(d, pose, mt_in, H, W)[1]
        return o, d, pose

    def fmt(o):
        return (f"AbsRel {o['absrel']:.4f} ATE {o['ate']:.4f} rot {o['rot']:.3f} | head ATE {o['h_ate']:.4f} rot {o['h_rot']:.3f} | "
                f"E in/held {o['E_in']:.3f}/{o['E_held']:.3f}")

    res = {}
    if os.path.exists(f"{a.out}/pnp_free.json"):
        res = json.load(open(f"{a.out}/pnp_free.json"))

    # reference: original DVLT K16
    if "dvlt_K16" not in res:
        with torch.no_grad():
            z16, _, _ = dvlt16(P, clip["image"])
        o, _, _ = evaluate(z16)
        print(f"[dvlt_K16] {fmt(o)}", flush=True)
        res["dvlt_K16"] = dict(final=o)

    def run(name, rho):
        t0 = time.time()
        z = x0.clone()
        rows, lam = [], None
        fg.enable()
        try:
            for i in range(a.K):
                z_prev = z
                st = {}
                if rho is not None and i >= a.i_start:
                    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                        d, rays, pose = decode_all(m, z, rope, H, W)
                    gc, gd, gs = token_grad_v7(m, z, d, pose, mt_in, rope, H, W, 1.0)
                    g = gc + gd
                    groups = [slice(0, 1), slice(1, ps), slice(ps, None)]
                    if lam is None:
                        lam = [rho * float(z[:, s].norm()) / max(float(g[:, s].norm()), 1e-30) for s in groups]
                    step = torch.cat([lam[j] * g[:, s] for j, s in enumerate(groups)], 1)
                    st = dict(data_cam=float(step[:, :1].norm() / z[:, :1].norm()), data_patch=float(step[:, ps:].norm() / z[:, ps:].norm()),
                              g_patch=float(g[:, ps:].norm()), g_cam=float(g[:, :1].norm()))
                    z = z - step
                with torch.no_grad():
                    z = rms_normalize(m._interval_step(z, 0.5, 0.5, rope, B, S).float())
                    if a.alpha > 0:
                        z = rms_normalize((1 - a.alpha) * z + a.alpha * x0h)
                st["move"] = float((z - z_prev)[:, ps:].norm() / z_prev[:, ps:].norm())
                if (i + 1) in (4, 8, 12, 16, 20, 24, 32, 48, 64, 96, 128) or i + 1 == a.K:
                    o, _, _ = evaluate(z)
                    st.update(o)
                    print(f"  [{name}] step {i + 1:>3}: {fmt(o)} | move {st['move']:.2e}"
                          + (f" data cam/patch {st['data_cam']:.1e}/{st['data_patch']:.1e}" if "data_cam" in st else ""), flush=True)
                rows.append(dict(step=i + 1, **st))
        finally:
            fg.restore()
        print(f"[{name}] done in {time.time() - t0:.0f}s | λ {lam}", flush=True)
        return dict(name=name, rho=rho, alpha=a.alpha, i_start=a.i_start, lam=lam, rows=rows)

    plan = [(f"prior_a{a.alpha:g}", None)] + [(f"pnp_a{a.alpha:g}_rho{r:g}", r) for r in a.rhos]
    for name, rho in plan:
        if a.only is not None and name not in a.only:
            continue
        if name in res:
            print(f"skip {name}"); continue
        res[name] = run(name, rho)
        json.dump(res, open(f"{a.out}/pnp_free.json", "w"), indent=1)
    json.dump(res, open(f"{a.out}/pnp_free.json", "w"), indent=1)

    marks = [16, 32, 64, 128]
    L = [f"s10, training-free PnP: z <- D(z − λ∇E_RoMa), D = fixed-gate DVLT block + RMS + restart α, data from step {a.i_start}",
         "run | AbsRel @16/32/64/128 | ATE @... | rot @... | E_held @... | move @128"]
    r16 = res["dvlt_K16"]["final"]
    L.append(f"dvlt_K16 (reference): AbsRel {r16['absrel']:.4f} ATE {r16['ate']:.4f} rot {r16['rot']:.3f} E_held {r16['E_held']:.3f}")
    for k, v in res.items():
        if k == "dvlt_K16":
            continue
        rw = {r["step"]: r for r in v["rows"] if "absrel" in r}
        mk = [s for s in marks if s in rw]
        L.append(f"{k:>22}: " + " ".join(f"{rw[s]['absrel']:.4f}" for s in mk) + " | " + " ".join(f"{rw[s]['ate']:.4f}" for s in mk)
                 + " | " + " ".join(f"{rw[s]['rot']:.3f}" for s in mk) + " | " + " ".join(f"{rw[s]['E_held']:.3f}" for s in mk)
                 + f" | {v['rows'][-1]['move']:.2e}")
    open(f"{a.out}/summary.txt", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
