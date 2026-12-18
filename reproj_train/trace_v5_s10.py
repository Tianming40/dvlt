#!/usr/bin/env python3
"""Behaviour trace of a v5 refiner on s10: DVLT@16, then --calls refiner calls; at EVERY call record what the update does.
Per call k (state z_{k-1} -> z_k = z_{k-1} + Δ):
  before    E_in / E_held of z_{k-1}; gradient stats of token_grad_v5 (|g|, η, |g̃|, GN-predicted ΔE per match)
  update    refiner logs (|m| parts, cos(m, −g̃), α); |Δ|/|z| on camera / register / patch tokens and per frame (patches);
            s_gn = <Δ, −g̃>/|g̃|² (how many GN steps Δ goes along −g̃) and cos(Δ, −g̃)
  energy    line search E_in / E_held at z + tΔ, t ∈ T_LS  (t = 1 is the actual step; arg-min t = how far it should have gone)
            each branch alone: E_in at z + αm_branch (FA, MLP_F, GA, MLP_G, loc)
            Δ split into its part along −g̃ (Δ_par) and the rest (Δ_perp): E_in at z + Δ_par and at z + Δ_perp
            the pure GN step for reference: E_in at z − g̃ and z − 2g̃
  after     official metrics (rays_to_pose: AbsRel / ATE / rot / focal) and the training-time GT loss with DLT-fitted rigid
            cameras (gt_loss_cams parts) — the two camera read-outs side by side; E_in / E_held of z_k
States z at calls in SAVE_AT (fp16) -> states.pt.
python reproj_train/trace_v5_s10.py --ckpt out/reproj_train/v5/snapshots/step008000.pt -> out/reproj_train/trace_v5_s10/<name>/
  {trace.jsonl, summary.txt, states.pt}"""
import argparse
import json
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from dvlt_probe import Probe  # noqa: E402
from reproj_train.eval_v4_s10 import s10  # noqa: E402
from reproj_train.model_v5 import Refiner, decode, dvlt16, energy, gt_loss_cams, metrics_eval, rigid_cameras, token_grad_v5  # noqa: E402

T_LS = [0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]
SAVE_AT = [0, 1, 2, 3, 4, 8, 16, 32, 64, 128]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=f"{ROOT}/out/reproj_train/v5/snapshots/step008000.pt")
    ap.add_argument("--calls", type=int, default=128)
    ap.add_argument("--per-pair", type=int, default=500)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = a.out or f"{ROOT}/out/reproj_train/trace_v5_s10/{os.path.splitext(os.path.basename(a.ckpt))[0]}"
    os.makedirs(out, exist_ok=True)
    P = Probe("nvidia/dvlt", max_frames=None); m = P.m; m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    dev = next(m.parameters()).device
    clip, mt_in, mt_held, _ = s10(dev, a.per_pair)
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    ar = ck["args"]
    ref = Refiner(m.recurrent_blocks[0], r=ar["r"], alpha0=ar["alpha0"], open_cam=ar.get("open_cam", False), use_loc=not ar.get("no_loc", False)).to(dev)
    with torch.no_grad():
        for p, v in zip([p for g in ref.param_groups(1, 1, 1, 1) for p in g["params"]], ck["params"]):
            p.copy_(v)
    ref.eval(); ref.keep_parts = True
    fd_rel = ar.get("fd_rel", 1e-3)

    x, rope, (B, S, H, W) = dvlt16(P, clip["image"])
    ps = m.patch_start_idx
    print(f"s10 {S} frames | input {len(mt_in['src'])} held {len(mt_held['src'])} | {a.ckpt} (step {ck['step']}) -> {out}", flush=True)

    def dec(z):
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            return decode(m, z, rope, H, W)

    def E(d, r, mt):
        with torch.no_grad(), torch.autocast("cuda", enabled=False):
            return float(energy(d.float(), r.float(), mt, H, W, reduce="mean")[0])

    def E2(z):
        d, r = dec(z)
        return E(d, r, mt_in), E(d, r, mt_held)

    def readout(d, r):
        o = metrics_eval(d, r, clip["gt"])
        with torch.no_grad(), torch.autocast("cuda", enabled=False):
            kk, R, c = rigid_cameras(r.float())
            lg, pt = gt_loss_cams(d.float(), kk, R, c, clip["gt"])
        o.update(L_GT_dlt=float(lg), **{f"dlt_{k}": float(v) for k, v in pt.items()})
        return o

    rel = lambda t, z: float(t.norm() / z.norm().clamp_min(1e-30))
    d, r = dec(x)
    rec0 = dict(call=0, E_in=E(d, r, mt_in), E_held=E(d, r, mt_held), **readout(d, r))
    states = {0: x.half().cpu()}
    fh = open(f"{out}/trace.jsonl", "w"); fh.write(json.dumps(rec0) + "\n")
    print("z16", {k: round(v, 4) for k, v in rec0.items()}, flush=True)
    for k in range(1, a.calls + 1):
        rec = dict(call=k, E_in_before=E(d, r, mt_in), E_held_before=E(d, r, mt_held))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            gd, gr, st = token_grad_v5(m, x, d, r, mt_in, rope, H, W, ps, fd_rel, open_cam=ref.open_cam)
            with torch.no_grad():
                xn = ref(x, gd, gr, rope, S).float()
        rec.update(st); rec.update({f"ref_{q}": v for q, v in ref.log.items()})
        D = xn - x
        g = (gd + gr).float(); g2 = float((g * g).sum())
        dot = float((D * -g).sum())
        rec.update(dz_cam=rel(D[:, :1], x[:, :1]), dz_reg=rel(D[:, 1:ps], x[:, 1:ps]), dz_patch=rel(D[:, ps:], x[:, ps:]),
                   dz_frame=[rel(D[f, ps:], x[f, ps:]) for f in range(S)], gtil=rel(g[:, ps:], x[:, ps:]),
                   s_gn=dot / g2 if g2 > 0 else 0.0, cos_dg=dot / (float(D.norm() * g.norm()) + 1e-30))
        ls = [E2(x + t * D) for t in T_LS]
        rec["ls_t"] = T_LS; rec["ls_E_in"] = [e[0] for e in ls]; rec["ls_E_held"] = [e[1] for e in ls]
        rec["branch_E_in"] = {q: E2(x + v)[0] for q, v in ref.parts.items()}
        rec["branch_dz"] = {q: rel(v[:, ps:], x[:, ps:]) for q, v in ref.parts.items()}
        Dpar = (dot / g2) * -g if g2 > 0 else torch.zeros_like(D)
        rec["E_in_par"], rec["E_in_perp"] = E2(x + Dpar)[0], E2(x + D - Dpar)[0]
        rec["E_in_gn1"], rec["E_in_gn2"] = E2(x - g)[0], E2(x - 2 * g)[0]
        x = xn
        d, r = dec(x)
        rec.update(E_in=E(d, r, mt_in), E_held=E(d, r, mt_held), **readout(d, r))
        fh.write(json.dumps(rec) + "\n"); fh.flush()
        if k in SAVE_AT:
            states[k] = x.half().cpu()
        print(f"call {k:3d} E_in {rec['E_in_before']:6.2f}->{rec['E_in']:6.2f} held {rec['E_held']:6.2f} | s_gn {rec['s_gn']:6.2f} "
              f"cos {rec['cos_dg']:.3f} |Δ|/|z| {rec['dz_patch']:.1e} cam {rec['dz_cam']:.1e} | best t "
              f"{T_LS[min(range(len(T_LS)), key=lambda i: rec['ls_E_in'][i])]} | par {rec['E_in_par']:.2f} perp {rec['E_in_perp']:.2f} "
              f"gn1 {rec['E_in_gn1']:.2f} | AbsRel {rec['absrel']:.4f} ATE {rec['ate']:.4f} rot {rec['rot']:.2f}", flush=True)
    torch.save(dict(states=states, S=S, H=H, W=W, ckpt=a.ckpt), f"{out}/states.pt")
    print("done", out)


if __name__ == "__main__":
    main()
