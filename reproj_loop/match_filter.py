#!/usr/bin/env python3
"""How good are RoMa matches when they are selected with RoMa information ONLY?  GT is used for scoring the selection, never
for selecting.  Per filter, pooled over all directed pairs (equal weight per match):
  kept M matches, patch coverage (fraction of 14x14 patches of all frames with >= 5 matches in at least one pair),
  RoMa error e = |u_b - GT projection| over every match that has GT depth (visible or not): median, < 1 px, > 3 px, > 10 px,
  mean of min(e,20); DVLT K16 residual |r| (ray form) on the same matches; separation DVLT / GT; median cos(r, true error).
  python reproj_loop/match_filter.py -> out/reproj_loop/match_filter/summary.txt
"""
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from reproj_loop.energy_check import (bil, fit_cameras, pi, SC, W, H, DEV, CAP, Probe, load_sequence, preprocess_images, DataField)  # noqa: E402

S = 27
BINS = torch.linspace(0, CAP, 2001, device=DEV)


class Acc:
    """histogram accumulator (median / fractions / capped mean without storing points)"""
    def __init__(self):
        self.h = torch.zeros(2001, device=DEV, dtype=torch.float64)

    def add(self, x):
        self.h += torch.bincount((x.clamp(0, CAP) / CAP * 2000).long(), minlength=2001).double()

    def frac_below(self, t):
        return float(self.h[: int(t / CAP * 2000)].sum() / self.h.sum())

    def median(self):
        return float(BINS[int(torch.searchsorted(self.h.cumsum(0), self.h.sum() / 2))])

    def mean(self):
        return float((self.h * BINS).sum() / self.h.sum())


def main():
    out = f"{ROOT}/out/reproj_loop/match_filter"
    os.makedirs(out, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    P = Probe("nvidia/dvlt", max_frames=S)
    frames = load_sequence(f"{SC}/probe_input")[1][:S]
    images = preprocess_images(frames, img_size=P.img_size, patch_size=14, device=P.acc.device)[DataField.IMAGES]
    with torch.no_grad():
        x, rope, (B, S_, _, _) = P.init_state(images)
        x = x.float(); ts = torch.linspace(0, 1, 16).tolist()
        for k in range(16):
            x = P.m._interval_step(x, ts[k], ts[k + 1] if k < 15 else 1.0, rope, B, S_).float()
        ds, rs = [], []
        for j in range(0, S, 4):
            pr = P.m._decode(x[j:j + 4], H, W, 1, len(x[j:j + 4]), rope[j:j + 4])
            ds.append(pr["depth"][0, ..., 0].float()); rs.append(pr["rays"][0].float())
    d, rays = torch.cat(ds), torch.cat(rs)
    del P, x
    torch.cuda.empty_cache()
    pts = rays[..., 3:] + rays[..., :3] * d[..., None]
    A, c, _, _ = fit_cameras(rays)
    yy, xx = torch.meshgrid(torch.arange(H, device=DEV) + 0.5, torch.arange(W, device=DEV) + 0.5, indexing="ij")
    grid = torch.stack([xx, yy], -1)
    patch = ((yy // 14) * (W // 14) + xx // 14).long().reshape(-1)
    inf = 1e9
    F_ = [  # name, overlap >, forward-backward <, RoMa std (px) <, pair overlap fraction >=
        ("no filter", -1, inf, inf, 0), ("ov>0.5", .5, inf, inf, 0), ("ov>0.9", .9, inf, inf, 0),
        ("ov>0.5 cyc<3", .5, 3, inf, 0), ("ov>0.5 cyc<2", .5, 2, inf, 0), ("ov>0.5 cyc<1", .5, 1, inf, 0), ("ov>0.5 cyc<0.5", .5, .5, inf, 0),
        ("ov>0.5 std<1", .5, inf, 1, 0), ("ov>0.5 std<0.5", .5, inf, .5, 0), ("ov>0.5 std<0.3", .5, inf, .3, 0),
        ("ov>0.5 pair>=.2", .5, inf, inf, .2), ("ov>0.5 cyc<2 pair>=.2 (energy check)", .5, 2, inf, .2),
        ("ov>0.5 cyc<1 pair>=.2", .5, 1, inf, .2), ("ov>0.5 cyc<1 std<0.5 pair>=.2", .5, 1, .5, .2), ("ov>0.9 cyc<0.5 std<0.3 pair>=.2", .9, .5, .3, .2),
        ("ov>0.5 cyc<1 pair>=.05", .5, 1, inf, .05), ("ov>0.5 cyc<1 std<0.5 pair>=.05", .5, 1, .5, .05)]
    R = {f[0]: dict(n=0, pairs=0, e=Acc(), r=Acc(), cos=Acc(), cov=torch.zeros(S, (H // 14) * (W // 14), device=DEV, dtype=torch.bool)) for f in F_}
    for i in range(S):
        for j in range(i + 1, S):
            q = np.load(f"{SC}/roma/pair_{i:03d}_{j:03d}.npz")
            D = {z: {k: torch.from_numpy(q[f"{k}_{z}"]).to(DEV).float() for k in ("u", "ov", "prec", "ugt")} for z in ("ab", "ba")}
            for z, zz, s, t in (("ab", "ba", i, j), ("ba", "ab", j, i)):
                a = D[z]; u = a["u"].reshape(-1, 2); ov = a["ov"].reshape(-1); p = a["prec"].reshape(-1, 3); ug = a["ugt"].reshape(-1, 2)
                cyc = (bil(D[zz]["u"].permute(2, 0, 1), u) - grid.reshape(-1, 2)).norm(dim=-1)
                std = (p[:, 0] * p[:, 2] - p[:, 1] ** 2).clamp_min(1e-12) ** -0.25
                of = float((ov > 0.5).float().mean())
                rb = bil(rays[t].permute(2, 0, 1), u)
                qq = (pts[s].reshape(-1, 3) - rb[:, 3:]) @ A[t].T
                r = pi(qq) - pi(rb[:, :3] @ A[t].T); r[qq[:, 2] <= 1e-6] = 1e3
                e = (u - ug).norm(dim=-1); has = torch.isfinite(e)
                tr = r + (u - ug)
                cs = (r * tr).sum(-1) / (r.norm(dim=-1) * tr.norm(dim=-1)).clamp_min(1e-6)
                for n, o, cy, sd, pf in F_:
                    if of < pf:
                        continue
                    m = (ov > o) & (cyc < cy) & (std < sd)
                    k = int(m.sum())
                    if k < 100:
                        continue
                    w = R[n]; w["n"] += k; w["pairs"] += 1
                    cnt = torch.bincount(patch[m], minlength=w["cov"].shape[1]); w["cov"][s] |= cnt >= 5
                    g = m & has
                    w["e"].add(e[g]); w["r"].add(r[g].norm(dim=-1)); w["cos"].add((cs[g] + 1) * 10)      # cos mapped to [0, 20]
    L = ["RoMa-only selection; GT used for scoring only. Pooled over matches; px = DVLT pixels",
         f"{'filter':38s} {'pairs':>5} {'kept M':>7} {'cover':>6} | {'RoMa err med':>12} {'<1px':>5} {'>3px':>5} {'>10px':>6} {'mean':>5} | {'DVLT med':>8} {'mean':>5} | {'ratio med':>9} {'mean':>5} | {'cos':>5}"]
    for f in F_:
        w = R[f[0]]
        em, rm, e1, r1 = w["e"].median(), w["r"].median(), w["e"].mean(), w["r"].mean()
        L.append(f"{f[0]:38s} {w['pairs']:5d} {w['n'] / 1e6:7.1f} {float(w['cov'].float().mean()):6.2f} | {em:12.2f} {w['e'].frac_below(1):5.2f} {1 - w['e'].frac_below(3):5.2f} "
                 f"{1 - w['e'].frac_below(10):6.3f} {e1:5.2f} | {rm:8.2f} {r1:5.2f} | {rm / max(em, 1e-3):9.1f} {r1 / max(e1, 1e-3):5.1f} | {w['cos'].median() / 10 - 1:5.2f}")
    open(f"{out}/summary.txt", "w").write("\n".join(L) + "\n")
    print("\n".join(L), flush=True)


if __name__ == "__main__":
    main()
