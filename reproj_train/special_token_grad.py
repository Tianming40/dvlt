#!/usr/bin/env python3
"""How large is dE_in/dz on the special tokens (camera token, 4 registers) compared with the patch tokens?  token_grad_v5 sets
them to 0, but the decoder heads attend over ALL tokens before dropping the special ones (heads.py: blocks, then [:, ps:]), so
their true gradient is not 0.  s10, RoMa input matches (same split as eval_v5_s10), state = DVLT@16.  Per group (cam / reg /
patch) and per head (depth / ray / both):
  per-token |g| (mean over tokens), per-token |z|, their ratio, share of |g|^2;
  measured ΔE_in (mean per match, fp32) when ONLY that group moves along −g by a relative step ε (|δ| = ε |z_group|), ε ∈ EPS.
--linesearch: move ONLY the special tokens (cam / reg / cam+reg) along −g (both heads) by ε|z_group|, ε ∈ EPS_LS, and record
E_in, E_held and the official metrics (rays_to_pose: AbsRel / ATE / rot / focal) at every point — does the energy drop they buy
also lower the GT error?
python reproj_train/special_token_grad.py [--linesearch] -> out/reproj_train/special_token_grad/{result.json, summary.txt
  [, linesearch.json, linesearch.txt]}"""
import json
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from dvlt_probe import Probe  # noqa: E402
from reproj_train.eval_v4_s10 import s10  # noqa: E402
from reproj_train.model_v5 import decode, dvlt16, energy, metrics_eval  # noqa: E402

OUT = f"{ROOT}/out/reproj_train/special_token_grad"
EPS = [1e-3, 1e-2]
EPS_LS = [0, 1e-3, 2.5e-3, 5e-3, 1e-2, 2e-2, 4e-2, 8e-2]


def main():
    os.makedirs(OUT, exist_ok=True)
    P = Probe("nvidia/dvlt", max_frames=None); m = P.m; m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    dev = next(m.parameters()).device
    clip, mt, mt_held, _ = s10(dev, 500)
    x, rope, (B, S, H, W) = dvlt16(P, clip["image"])
    ps = m.patch_start_idx
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        d, r = decode(m, x, rope, H, W)
    with torch.enable_grad(), torch.autocast("cuda", enabled=False):
        dl = d.float().requires_grad_(True); rl = r.float().requires_grad_(True)
        E, _, v = energy(dl, rl, mt, H, W, reduce="sum")
        gD, gR = torch.autograd.grad(E, (dl, rl))
    n = int(v.sum()); E0 = float(E) / n
    gds, grs = [], []
    with torch.enable_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for j in range(0, S, 4):
            zj = x[j:j + 4].detach().requires_grad_(True)
            pr = m._decode(zj, H, W, 1, len(zj), rope[j:j + 4])
            gds.append(torch.autograd.grad(pr["depth"][0, ..., 0], zj, grad_outputs=gD[j:j + 4].to(torch.bfloat16), retain_graph=True)[0].float())
            grs.append(torch.autograd.grad(pr["rays"][0], zj, grad_outputs=gR[j:j + 4].to(torch.bfloat16))[0].float())
    G = dict(depth=torch.cat(gds), ray=torch.cat(grs)); G["both"] = G["depth"] + G["ray"]
    groups = dict(cam=slice(0, 1), reg=slice(1, ps), patch=slice(ps, None))
    xf = x.float()

    def Emean(z):
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            dd, rr = decode(m, z, rope, H, W)
        with torch.no_grad(), torch.autocast("cuda", enabled=False):
            return float(energy(dd.float(), rr.float(), mt, H, W, reduce="mean")[0])

    E0m = Emean(xf)
    res = dict(E0=E0m, n=n, groups={})
    for gname, sl in groups.items():
        row = {}
        zt = xf[:, sl].norm(dim=-1).mean().item()
        for h, g in G.items():
            gt = g[:, sl].norm(dim=-1)
            row[h] = dict(g_tok=float(gt.mean()), g_tok_max=float(gt.max()), share=float((g[:, sl] ** 2).sum() / (g ** 2).sum()))
        row["z_tok"] = zt
        row["g_over_z"] = row["both"]["g_tok"] / zt
        row["dE"] = {}
        g = G["both"]
        for eps in EPS:
            delta = torch.zeros_like(xf)
            gs = g[:, sl]
            delta[:, sl] = -gs / gs.norm().clamp_min(1e-30) * eps * xf[:, sl].norm()
            row["dE"][str(eps)] = Emean(xf + delta) - E0m
        res["groups"][gname] = row
        print(gname, json.dumps(row), flush=True)
    json.dump(res, open(f"{OUT}/result.json", "w"), indent=1)
    L = [f"s10 (27 frames), RoMa input matches ({n} valid), state DVLT@16, E_in {E0m:.3f} (mean per match)", "",
         f"{'group':6s} {'#tok/frame':>10s} {'|z| per tok':>11s} {'|g| per tok (depth / ray / both)':>36s} {'|g|/|z|':>9s} "
         f"{'share |g|²':>10s}  ΔE_in when only this group moves along −g by ε|z_group|: " + " ".join(f"ε={e:g}" for e in EPS)]
    for gname, sl in groups.items():
        rw = res["groups"][gname]; nt = len(range(*sl.indices(x.shape[1])))
        L.append(f"{gname:6s} {nt:10d} {rw['z_tok']:11.3f} {rw['depth']['g_tok']:11.3e} / {rw['ray']['g_tok']:9.3e} / {rw['both']['g_tok']:9.3e} "
                 f"{rw['g_over_z']:9.2e} {rw['both']['share']:10.2e}  " + " ".join(f"{rw['dE'][str(e)]:+.4f}" for e in EPS))
    txt = "\n".join(L); print(txt)
    open(f"{OUT}/summary.txt", "w").write(txt + "\n")
    if "--linesearch" not in sys.argv:
        return

    def full(z):
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            dd, rr = decode(m, z, rope, H, W)
        o = metrics_eval(dd, rr, clip["gt"])
        with torch.no_grad(), torch.autocast("cuda", enabled=False):
            o["E_in"] = float(energy(dd.float(), rr.float(), mt, H, W, reduce="mean")[0])
            o["E_held"] = float(energy(dd.float(), rr.float(), mt_held, H, W, reduce="mean")[0])
        return o

    g = G["both"]
    sets = dict(cam=[groups["cam"]], reg=[groups["reg"]], cam_reg=[slice(0, ps)])
    LS = {}
    for name, sls in sets.items():
        sl = sls[0]
        gs = g[:, sl]; dirn = -gs / gs.norm().clamp_min(1e-30); zn = xf[:, sl].norm()
        rows = []
        for eps in EPS_LS:
            z = xf.clone(); z[:, sl] = z[:, sl] + dirn * eps * zn
            o = full(z); o["eps"] = eps; rows.append(o)
            print(name, {k: round(v, 5) for k, v in o.items()}, flush=True)
        LS[name] = rows
    json.dump(LS, open(f"{OUT}/linesearch.json", "w"), indent=1)
    L = ["s10 z16, RoMa; move ONLY the given special tokens along −g (both heads) by ε |z_group|; official rays_to_pose metrics", ""]
    for name, rows in LS.items():
        L.append(f"[{name}]  {'ε':>7s} {'E_in':>7s} {'E_held':>7s} {'AbsRel':>7s} {'ATE':>7s} {'rot°':>6s} {'focal':>6s}")
        for o in rows:
            L.append(f"{'':{len(name) + 3}s}{o['eps']:7.4f} {o['E_in']:7.3f} {o['E_held']:7.3f} {o['absrel']:7.4f} {o['ate']:7.4f} {o['rot']:6.3f} {o['focal']:6.3f}")
        L.append("")
    txt = "\n".join(L); print(txt)
    open(f"{OUT}/linesearch.txt", "w").write(txt + "\n")


if __name__ == "__main__":
    main()
