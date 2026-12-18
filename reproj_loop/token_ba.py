#!/usr/bin/env python3
"""Route 1: write the RoMa reprojection residual into DVLT's TOKENS inside the loop (frozen DVLT, no training).

Original DVLT schedule (K16 / K64).  From loop step --start on, at every step k:
  z <- DVLT step k(z)                     -> decode, snapshot 'before'
  repeat --inner times: g = dE/dz through the decoder (dE/d depth, rays first, then frame chunks through the decoder);
       z_try = z - eta * |z| * g/|g|, accept if E(z_try) < E(z) on the same batch, else halve eta (<= --tries)
                                          -> decode, snapshot 'after'
E: RoMa matches with RoMa-only selection, held-out pairs (20 %, same split as explicit_ba.py) never used; ray-form residual
(X_a = o + dir*depth of a; compared with DVLT's own ray of b at u_b, converted to px with the camera of b fitted to its rays,
detached); weights (Sigma_RoMa + 0.2^2 I)^-1, Huber(2); random batch per inner iteration.
Modes: none (only snapshots) | roma | gtm (same points, target = GT projection: perfect observation) | random (random
direction, fixed relative step --eta-random, no acceptance test).
Snapshots (numbers every step): E / median residual on train and held-out pairs, true error (vs GT projection) on held-out,
AbsRel (all / pixels with a training match / without), ATE (mean ray origins), relative rotation error (fitted cameras),
|z|, |g|, accepted step, tries.  --save-maps K1 K2 .. : depth + rays of those steps (before/after) to maps_<mode>.npz.
  python reproj_loop/token_ba.py --K 16 --modes none roma gtm random
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from reproj_loop.energy_check import bil, fit_cameras, pi, SC, W, H, DEV, Probe, load_sequence, preprocess_images, DataField, sim3_ate  # noqa: E402
from reproj_loop.explicit_ba import load_matches, huber, rq_cameras  # noqa: E402

S = 27


class Scene:
    def __init__(self):
        M, self.npair = load_matches()
        has = torch.isfinite(M["ug"]).all(-1)
        self.M = M
        self.train = ((~M["held"]) & has).nonzero()[:, 0]
        self.test = (M["held"] & has).nonzero()[:, 0]
        self.nsrc = torch.zeros(S * H * W, device=DEV).index_add_(0, M["src"][self.train], torch.ones(len(self.train), device=DEV)).reshape(S, H, W)
        z = np.load(f"{SC}/gt.npz"); meta = np.load(f"{SC}/roma/meta.npz")
        c2w = torch.from_numpy(meta["c2w"]).double(); self.c2w = (torch.linalg.inv(c2w[0])[None] @ c2w).float().to(DEV)
        self.gd = F.interpolate(torch.from_numpy(z["depth"])[:, None].to(DEV), size=(H, W), mode="nearest")[:, 0]
        self.valid = self.gd > 0

    def residual(self, d, rays, A, sel, obs):
        """d (S,H,W), rays (S,H,W,6) (may require grad), A (S,3,3) detached; sel: match indices -> r (n,2) px"""
        M = self.M
        src, tgt = M["src"][sel], M["tgt"][sel]
        pts = (rays[..., 3:] + rays[..., :3] * d[..., None]).reshape(-1, 3)
        X = pts[src]
        u = M[obs][sel]
        r = torch.empty(len(sel), 2, device=DEV)
        for t in range(S):
            m = (tgt == t).nonzero()[:, 0]
            if len(m) == 0:
                continue
            rb = bil(rays[t].permute(2, 0, 1), u[m])
            q = (X[m] - rb[:, 3:]) @ A[t].T
            r_t = pi(q) - pi(rb[:, :3] @ A[t].T)
            r = r.index_put((m,), r_t) if not r.requires_grad and not r_t.requires_grad else r.index_put((m,), r_t)
        return r

    def energy(self, d, rays, A, sel, obs):
        return huber(self.residual(d, rays, A, sel, obs), self.M["W"][sel]).mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--K", type=int, default=16)
    ap.add_argument("--modes", nargs="+", default=["none", "roma", "gtm", "random"])
    ap.add_argument("--start", type=int, default=4)
    ap.add_argument("--inner", type=int, default=5)
    ap.add_argument("--eta", type=float, default=0.01, help="initial relative step |dz| / |z|")
    ap.add_argument("--tries", type=int, default=5)
    ap.add_argument("--eta-random", type=float, default=0.005)
    ap.add_argument("--batch", type=int, default=1_000_000)
    ap.add_argument("--chunk", type=int, default=3, help="frames per decoder backward chunk")
    ap.add_argument("--save-maps", type=int, nargs="*", default=[4, 8, 16])
    ap.add_argument("--out", default=f"{ROOT}/out/reproj_loop/token_ba")
    a = ap.parse_args()
    out = f"{a.out}/K{a.K}"
    os.makedirs(out, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    sc = Scene()
    print(f"{sc.npair} directed pairs | train {len(sc.train) / 1e6:.1f}M, held-out {len(sc.test) / 1e6:.1f}M matches | pixels with a training match "
          f"{float((sc.nsrc > 0).float().mean()):.0%}", flush=True)
    P = Probe("nvidia/dvlt", max_frames=S)
    for p in P.m.parameters():
        p.requires_grad_(False)
    frames = load_sequence(f"{SC}/probe_input")[1][:S]
    images = preprocess_images(frames, img_size=P.img_size, patch_size=14, device=P.acc.device)[DataField.IMAGES]

    def decode(x, rope, grad=False, chunk=None):
        ds, rs = [], []
        ch = chunk or 4
        for j in range(0, S, ch):
            pr = P.m._decode(x[j:j + ch], H, W, 1, len(x[j:j + ch]), rope[j:j + ch])
            ds.append(pr["depth"][0, ..., 0].float()); rs.append(pr["rays"][0].float())
        return torch.cat(ds), torch.cat(rs)

    def grad_tokens(x, rope, d, rays, A, sel, obs):
        """dE/dx exactly, without holding the decoder graph of all frames"""
        dl = d.detach().requires_grad_(True); rl = rays.detach().requires_grad_(True)
        E = sc.energy(dl, rl, A, sel, obs)
        gd, gr = torch.autograd.grad(E, (dl, rl))
        g = torch.zeros_like(x)
        for j in range(0, S, a.chunk):
            xc = x[j:j + a.chunk].detach().requires_grad_(True)
            with torch.enable_grad():
                pr = P.m._decode(xc, H, W, 1, len(xc), rope[j:j + a.chunk])
                s = (pr["depth"][0, ..., 0].float() * gd[j:j + a.chunk]).sum() + (pr["rays"][0].float() * gr[j:j + a.chunk]).sum()
                g[j:j + a.chunk] = torch.autograd.grad(s, xc)[0]
        return float(E), g

    @torch.no_grad()
    def snapshot(x, d, rays):
        A, c, fe, _ = fit_cameras(rays)
        o = {}
        for n, sel in (("train", sc.train), ("test", sc.test)):
            sb = sel[torch.randperm(len(sel), device=DEV)[:1_000_000]]
            r = sc.residual(d, rays, A, sb, "u")
            o[f"{n}_E"] = float(huber(r, sc.M["W"][sb]).mean()); o[f"{n}_med"] = float(r.norm(dim=-1).median())
            if n == "test":
                o["true_med"] = float(sc.residual(d, rays, A, sb, "ug").norm(dim=-1).median())
        s = (sc.gd[sc.valid] / d[sc.valid]).median()
        e = (d * s - sc.gd).abs() / sc.gd.clamp_min(1e-6)
        con, unc = sc.valid & (sc.nsrc > 0), sc.valid & (sc.nsrc == 0)
        _, R = rq_cameras(A)
        rel = lambda X: torch.einsum("aji,bjk->abik", X, X)
        Em = torch.einsum("abji,abjk->abik", rel(R), rel(sc.c2w[:, :3, :3]))
        ang = torch.rad2deg(torch.acos(((Em.diagonal(dim1=2, dim2=3).sum(-1) - 1) / 2).clamp(-1, 1)))
        o.update(absrel=float(e[sc.valid].mean()), absrel_con=float(e[con].mean()), absrel_unc=float(e[unc].mean()),
                 ate=float(sim3_ate(rays[..., 3:].reshape(S, -1, 3).mean(1), sc.c2w[:, :3, 3])),
                 rot=float(ang[~torch.eye(S, device=DEV).bool()].mean()), fit_err=fe, znorm=float(x.norm(dim=-1).mean()))
        return o

    res = {}
    for mode in a.modes:
        torch.manual_seed(0)
        x, rope, (B, S_, _, _) = P.init_state(images)
        x = x.float(); ts = torch.linspace(0, 1, a.K).tolist()
        log, maps, t0 = [], {}, time.time()
        for k in range(1, a.K + 1):
            with torch.no_grad():
                x = P.m._interval_step(x, ts[k - 1], ts[k] if k < a.K else 1.0, rope, B, S_).float()
                d, rays = decode(x, rope)
            rec = dict(step=k, before=snapshot(x, d, rays))
            if k in a.save_maps and mode in ("roma", "none"):
                maps[f"before_{k}_depth"] = d.half().cpu().numpy(); maps[f"before_{k}_rays"] = rays.half().cpu().numpy()
            if mode != "none" and k >= a.start:
                info = []
                for it in range(a.inner):
                    with torch.no_grad():
                        A = fit_cameras(rays)[0]
                    sb = sc.train[torch.randint(len(sc.train), (a.batch,), device=DEV)]
                    obs = "ug" if mode == "gtm" else "u"
                    E0, g = grad_tokens(x, rope, d, rays, A, sb, obs)
                    gn = float(g.norm()); zn = float(x.norm())
                    if mode == "random":
                        g = torch.randn_like(g); gn_r = float(g.norm())
                        x = x - a.eta_random * zn * g / gn_r
                        with torch.no_grad():
                            d, rays = decode(x, rope)
                        info.append(dict(E0=E0, E1=float("nan"), eta=a.eta_random, tries=1, gnorm=gn)); continue
                    eta, acc = a.eta, False
                    for tr in range(a.tries):
                        xt = x - eta * zn * g / max(gn, 1e-12)
                        with torch.no_grad():
                            dt, rt = decode(xt, rope)
                            E1 = float(sc.energy(dt, rt, A, sb, obs))
                        if E1 < E0:
                            acc = True; break
                        eta *= 0.5
                    info.append(dict(E0=E0, E1=E1, eta=eta if acc else 0.0, tries=tr + 1, gnorm=gn))
                    if acc:
                        x, d, rays = xt, dt, rt
                    else:
                        break
                rec["inner"] = info
                rec["after"] = snapshot(x, d, rays)
                if k in a.save_maps and mode == "roma":
                    maps[f"after_{k}_depth"] = d.half().cpu().numpy(); maps[f"after_{k}_rays"] = rays.half().cpu().numpy()
            log.append(rec)
            b = rec["before"]; af = rec.get("after")
            msg = (f"[{mode}] step {k:2d} before: res {b['train_med']:.2f}/{b['test_med']:.2f} true {b['true_med']:.2f} AbsRel {b['absrel']:.4f} "
                   f"({b['absrel_con']:.4f}/{b['absrel_unc']:.4f}) ATE {b['ate']:.4f} rot {b['rot']:.3f}")
            if af:
                acc_eta = [i["eta"] for i in rec["inner"]]
                msg += (f" | after: res {af['train_med']:.2f}/{af['test_med']:.2f} true {af['true_med']:.2f} AbsRel {af['absrel']:.4f} "
                        f"({af['absrel_con']:.4f}/{af['absrel_unc']:.4f}) ATE {af['ate']:.4f} rot {af['rot']:.3f} | eta {['%.4f' % e for e in acc_eta]}")
            print(msg + f" ({time.time() - t0:.0f}s)", flush=True)
        res[mode] = log
        if maps:
            np.savez(f"{out}/maps_{mode}.npz", **maps)
        json.dump(dict(args=vars(a), res=res), open(f"{out}/log.json", "w"), indent=1)


if __name__ == "__main__":
    main()
