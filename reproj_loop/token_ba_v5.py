#!/usr/bin/env python3
"""Token BA v5 = RESIDUAL-DRIVEN STATIONARY LOOP (user's design, 2026-11-27).  Frozen DVLT, no training.

  1. original DVLT schedule for --k0 steps (DVLT@16)                               -> snapshot
  2. then --steps calls of the STATIONARY block: constant gates depth_scale(0.5, 0.5) (stage 3, residual_opt/train_stationary.py
     StationaryLoop, no restorer R, NO linear pull - the residual is the only restoring force), and after EVERY call ONE token
     update with v4's patch-local reprojection residual:  z <- z - eta |z| g/|g|   (fixed eta, no acceptance test, like stage-2
     rescue) -> decode before and after every update, snapshot both.
--k0 0: start directly from the encoder output x0 like stage 3 (variant A, user 2026-11-27); then the residual REPLACES
stage 3's linear pull.  Modes: none (constant gates only) | pull (constant gates + alpha (z - x0), stage-3 control) | roma | gtm.
Residual / cameras / exclusion / evaluation exactly as token_ba_v4.py (patch-local camera of b at u, q_z / local depth <= tau
excluded, A_b detached; metrics in the rigid-camera form of v2/v3).  Modes: none (stationary loop only) | roma | gtm | random.
  python reproj_loop/token_ba_v5.py --k0 0 --modes none pull roma gtm --steps 128   -> out/reproj_loop/token_ba_v5/K0_stat128/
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
from reproj_loop.energy_check import bil, fit_cameras, SC, W, H, DEV, Probe, load_sequence, preprocess_images, DataField, sim3_ate  # noqa: E402
from reproj_loop.explicit_ba import load_matches, huber, rq_cameras  # noqa: E402
from residual_opt.train_stationary import StationaryLoop  # noqa: E402

S = 27


@torch.no_grad()
def cameras(rays):
    """rays (S,H,W,6) -> (k (4,) shared fx fy cx cy, R (S,3,3) c2w, c (S,3)), fit error px, front fraction per frame"""
    A, c, fe, _ = fit_cameras(rays)
    k4, R = rq_cameras(A)
    k = k4.median(0).values
    # sanity: every frame's own rays must point in front of its fitted camera
    zc = torch.einsum("sji,snj->sni", R, rays[..., :3].reshape(S, -1, 3)[:, ::97])[..., 2]
    front = (zc > 0).float().mean(1)
    return (k, R, c.float(), A.float()), fe, front


class Scene:
    def __init__(self, tau, w_o=1.0, w_d=1.0):
        self.w_o, self.w_d, self.norm = w_o, w_d, None
        M, self.npair = load_matches()
        has = torch.isfinite(M["ug"]).all(-1)
        self.M, self.tau = M, tau
        self.train = ((~M["held"]) & has).nonzero()[:, 0]
        self.test = (M["held"] & has).nonzero()[:, 0]
        self.nsrc = torch.zeros(S * H * W, device=DEV).index_add_(0, M["src"][self.train], torch.ones(len(self.train), device=DEV)).reshape(S, H, W)
        z = np.load(f"{SC}/gt.npz"); meta = np.load(f"{SC}/roma/meta.npz")
        c2w = torch.from_numpy(meta["c2w"]).double(); self.c2w = (torch.linalg.inv(c2w[0])[None] @ c2w).float().to(DEV)
        self.gd = F.interpolate(torch.from_numpy(z["depth"])[:, None].to(DEV), size=(H, W), mode="nearest")[:, 0]
        self.valid = self.gd > 0

    def residual_ray(self, d, rays, cam, sel, obs):
        """patch-local camera of b at u (v1 form) with exclusion -> r (n,2) px, valid (n,)"""
        A = cam[3]
        M = self.M
        src, tgt = M["src"][sel], M["tgt"][sel]
        X = (rays[..., 3:] + rays[..., :3] * d[..., None]).reshape(-1, 3)[src]
        u = M[obs][sel]
        r = torch.zeros(len(sel), 2, device=DEV); valid = torch.zeros(len(sel), dtype=torch.bool, device=DEV)
        for t in range(S):
            m = (tgt == t).nonzero()[:, 0]
            if len(m) == 0:
                continue
            rb = bil(rays[t].permute(2, 0, 1), u[m])
            ob, vb = rb[:, 3:], rb[:, :3]
            dx = X[m] - ob
            depth = (dx * vb).sum(-1) / vb.norm(dim=-1)                       # depth of X along b's local ray
            q1, q2 = dx @ A[t].T, vb @ A[t].T
            v = (depth > self.tau) & (q1[:, 2] > 0) & (q2[:, 2] > 0)
            z1 = torch.where(v, q1[:, 2], torch.ones_like(q1[:, 2])); z2 = torch.where(v, q2[:, 2], torch.ones_like(q2[:, 2]))
            r_t = q1[:, :2] / z1[:, None] - q2[:, :2] / z2[:, None]
            r_t = torch.where(v[:, None], r_t, torch.zeros_like(r_t))
            r = r.index_put((m,), r_t); valid = valid.index_put((m,), v)
        return r, valid

    def residual(self, d, rays, cam, sel, obs):
        """RIGID form of v2/v3 (evaluation only): d (S,H,W), rays (S,H,W,6), cam detached -> r (n,2) px, valid (n,)"""
        k, R, c = cam[:3]
        M = self.M
        src, tgt = M["src"][sel], M["tgt"][sel]
        X = (rays[..., 3:] + rays[..., :3] * d[..., None]).reshape(-1, 3)[src]
        q = torch.einsum("nji,nj->ni", R[tgt], X - c[tgt])                  # R_b^T (X - c_b)
        valid = q[:, 2] > self.tau
        qz = q[:, 2].clamp_min(self.tau)                                      # only keeps excluded entries finite
        uh = torch.stack([k[0] * q[:, 0] / qz + k[2], k[1] * q[:, 1] / qz + k[3]], -1)
        return uh - M[obs][sel], valid

    @staticmethod
    def ray_terms(rays, st=6):
        """per-frame bundle disagreement, averaged over frames: (E_origin, E_dir); rigid-motion / intrinsics invariant"""
        o = rays[..., 3:].reshape(S, -1, 3)
        e_o = ((o - o.mean(1, keepdim=True)) ** 2).sum(-1).mean()
        d = rays[:, ::st, ::st, :3].reshape(S, -1, 3).double()
        d = d / d.norm(dim=-1, keepdim=True)
        yy, xx = torch.meshgrid(torch.arange(0, H, st, device=d.device) + 0.5, torch.arange(0, W, st, device=d.device) + 0.5, indexing="ij")
        un, vn = (xx.reshape(-1) * 2 / W - 1)[None, :, None].double(), (yy.reshape(-1) * 2 / H - 1)[None, :, None].double()
        z = torch.zeros_like(d)
        M = torch.cat([torch.cat([d, z, -un * d], -1), torch.cat([z, d, -vn * d], -1)], 1)
        e_d = (torch.linalg.eigvalsh(M.transpose(1, 2) @ M)[:, 0] / M.shape[1]).mean().float()
        return e_o, e_d

    def energy(self, d, rays, cam, sel, obs, parts=False):
        r, valid = self.residual_ray(d, rays, cam, sel, obs)
        e_r = huber(r, self.M["W"][sel])[valid].mean()
        e_o, e_d = self.ray_terms(rays)
        if self.norm is None:                                               # first injection: fix the normalisation
            self.norm = dict(r0=float(e_r), o0=float(e_o), d0=float(e_d))
            print(f"normalisation at first injection: E_reproj {self.norm['r0']:.3f}, E_origin {self.norm['o0']:.3e}, E_dir {self.norm['d0']:.3e}", flush=True)
        n = self.norm
        E = e_r + self.w_o * n["r0"] * e_o / max(n["o0"], 1e-30) + self.w_d * n["r0"] * e_d / max(n["d0"], 1e-30)
        if parts:
            return E, int((~valid).sum()), dict(reproj=float(e_r), origin=float(e_o), dir=float(e_d))
        return E, int((~valid).sum())



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k0", type=int, default=16, help="original DVLT schedule first (DVLT@k0)")
    ap.add_argument("--steps", type=int, default=128, help="stationary-loop calls afterwards, one token update after each")
    ap.add_argument("--modes", nargs="+", default=["none", "roma", "gtm"])
    ap.add_argument("--eta", type=float, default=0.002, help="fixed relative step |dz| / |z| per call")
    ap.add_argument("--eta-random", type=float, default=0.002)
    ap.add_argument("--alpha", type=float, default=0.05, help="pull strength of the 'pull' control (stage 3)")
    ap.add_argument("--dump-steps", type=int, nargs="*", default=[], help="scale diagnostics of z and g at these calls (0 = start state)")
    ap.add_argument("--dump-raw", type=int, nargs="*", default=[], help="also save z and g (fp16) at these calls")
    ap.add_argument("--batch", type=int, default=1_000_000)
    ap.add_argument("--tau", type=float, default=0.01, help="matches with q_z <= tau (scene units) are excluded")
    ap.add_argument("--w-origin", type=float, default=0.0)
    ap.add_argument("--w-dir", type=float, default=0.0)
    ap.add_argument("--chunk", type=int, default=3, help="frames per decoder backward chunk")
    ap.add_argument("--save-maps", type=int, nargs="*", default=[0, 16, 32, 64, 128])
    ap.add_argument("--out", default=f"{ROOT}/out/reproj_loop/token_ba_v5")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    out = f"{a.out}/K{a.k0}_stat{a.steps}{a.tag}"
    os.makedirs(out, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    sc = Scene(a.tau, a.w_origin, a.w_dir)
    print(f"{sc.npair} directed pairs | train {len(sc.train) / 1e6:.1f}M, held-out {len(sc.test) / 1e6:.1f}M matches | pixels with a training match "
          f"{float((sc.nsrc > 0).float().mean()):.0%} | tau {a.tau} | w_origin {a.w_origin} w_dir {a.w_dir}", flush=True)
    P = Probe("nvidia/dvlt", max_frames=S)
    for p in P.m.parameters():
        p.requires_grad_(False)
    frames = load_sequence(f"{SC}/probe_input")[1][:S]
    images = preprocess_images(frames, img_size=P.img_size, patch_size=14, device=P.acc.device)[DataField.IMAGES]

    def decode(x, rope):
        ds, rs = [], []
        for j in range(0, S, 4):
            pr = P.m._decode(x[j:j + 4], H, W, 1, len(x[j:j + 4]), rope[j:j + 4])
            ds.append(pr["depth"][0, ..., 0].float()); rs.append(pr["rays"][0].float())
        return torch.cat(ds), torch.cat(rs)

    last_dec = {}

    def grad_tokens(x, rope, d, rays, cam, sel, obs):
        """dE/dx exactly, without holding the decoder graph of all frames"""
        dl = d.detach().requires_grad_(True); rl = rays.detach().requires_grad_(True)
        E, nex = sc.energy(dl, rl, cam, sel, obs)
        gd, gr = torch.autograd.grad(E, (dl, rl))
        last_dec.update(gd=float(gd.norm()), gr_dir=float(gr[..., :3].norm()), gr_org=float(gr[..., 3:].norm()))
        g = torch.zeros_like(x)
        for j in range(0, S, a.chunk):
            xc = x[j:j + a.chunk].detach().requires_grad_(True)
            with torch.enable_grad():
                pr = P.m._decode(xc, H, W, 1, len(xc), rope[j:j + a.chunk])
                s = (pr["depth"][0, ..., 0].float() * gd[j:j + a.chunk]).sum() + (pr["rays"][0].float() * gr[j:j + a.chunk]).sum()
                g[j:j + a.chunk] = torch.autograd.grad(s, xc)[0]
        return float(E), nex, g

    @torch.no_grad()
    def grad_check(x, rope, cam, sel, obs, g):
        """central finite differences of E along a random and along the gradient direction vs <g, delta>"""
        rec = {}
        gen = torch.Generator(device=x.device).manual_seed(1)
        dirs = {"random": torch.randn(x.shape, device=x.device, generator=gen), "gradient": g.clone()}
        for n, dl in dirs.items():
            dl = dl / dl.norm()
            ana = float((g * dl).sum())
            for rel in (1e-3, 1e-4):
                h = rel * float(x.norm())
                Ep = sc.energy(*decode(x + h * dl, rope), cam, sel, obs)[0]
                Em = sc.energy(*decode(x - h * dl, rope), cam, sel, obs)[0]
                rec[f"{n}_h{rel:g}"] = dict(fd=float((Ep - Em) / (2 * h)), analytic=ana)
        return rec

    @torch.no_grad()
    def snapshot(x, d, rays):
        cam, fe, front = cameras(rays)
        o = {}
        for n, sel in (("train", sc.train), ("test", sc.test)):
            sb = sel[torch.randperm(len(sel), device=DEV)[:1_000_000]]
            r, v = sc.residual(d, rays, cam, sb, "u")
            o[f"{n}_E"] = float(huber(r[v], sc.M["W"][sb][v]).mean()); o[f"{n}_med"] = float(r[v].norm(dim=-1).median())
            o[f"{n}_excl"] = float((~v).float().mean())
            rr, vr = sc.residual_ray(d, rays, cam, sb, "u")
            o[f"{n}_med_ray"] = float(rr[vr].norm(dim=-1).median()); o[f"{n}_excl_ray"] = float((~vr).float().mean())
            if n == "test":
                rg, vg = sc.residual(d, rays, cam, sb, "ug")
                o["true_med"] = float(rg[vg].norm(dim=-1).median())
        s = (sc.gd[sc.valid] / d[sc.valid]).median()
        e = (d * s - sc.gd).abs() / sc.gd.clamp_min(1e-6)
        con, unc = sc.valid & (sc.nsrc > 0), sc.valid & (sc.nsrc == 0)
        k, R, c = cam[:3]
        rel = lambda X: torch.einsum("aji,bjk->abik", X, X)
        Em = torch.einsum("abji,abjk->abik", rel(R), rel(sc.c2w[:, :3, :3]))
        ang = torch.rad2deg(torch.acos(((Em.diagonal(dim1=2, dim2=3).sum(-1) - 1) / 2).clamp(-1, 1)))
        e_o, e_d = sc.ray_terms(rays)
        og = rays[..., 3:].reshape(S, -1, 3)
        o.update(e_origin=float(e_o), e_dir=float(e_d), origin_spread=float((og - og.mean(1, keepdim=True)).norm(dim=-1).median()))
        o.update(absrel=float(e[sc.valid].mean()), absrel_con=float(e[con].mean()), absrel_unc=float(e[unc].mean()),
                 ate=float(sim3_ate(c, sc.c2w[:, :3, 3])), rot=float(ang[~torch.eye(S, device=DEV).bool()].mean()),
                 fit_err=fe, fx=float(k[0]), front_min=float(front.min()), znorm=float(x.norm(dim=-1).mean()))
        return o


    SL = StationaryLoop(P.m, use_r=False)                                   # constant gates, no R, no pull
    SLp = StationaryLoop(P.m, use_r=False, alpha_fixed=a.alpha)              # control 'pull': stage-3 linear pull to x0
    fmt = lambda m: (f"E {m['train_E']:.2f} res {m['train_med']:.2f}/{m['test_med']:.2f} true {m['true_med']:.2f} excl {m['train_excl']:.1e} "
                     f"AbsRel {m['absrel']:.4f} ({m['absrel_con']:.4f}/{m['absrel_unc']:.4f}) ATE {m['ate']:.4f} rot {m['rot']:.3f} "
                     f"| fit {m['fit_err']:.2f}px |z| {m['znorm']:.2f}")
    TYPES = {"cam": slice(0, 1), "reg": slice(1, 5), "patch": slice(5, None)}

    @torch.no_grad()
    def scale_stats(x, g, mstep):
        """magnitudes of the tokens z, the gradient g = dE/dz, the applied update eta|z|g/|g| and one loop call M(z) - z"""
        o = {"z_fro": float(x.norm()), "z_rms": float(x.pow(2).mean().sqrt()), "g_fro": float(g.norm()), "g_rms": float(g.pow(2).mean().sqrt()),
             "decoder_grads": dict(last_dec)}
        zt, gt = x.norm(dim=-1), g.norm(dim=-1)                                  # (S, 869) per token
        upd = a.eta * x.norm() * g / g.norm().clamp_min(1e-30)
        rel_u = upd.norm(dim=-1) / zt
        rel_m = (mstep - x).norm(dim=-1) / zt
        cos = (g * x).sum(-1) / (gt * zt).clamp_min(1e-30)
        for n, sl in TYPES.items():
            q = lambda t, f: float(f(t[:, sl]))
            o[n] = dict(z_tok_median=q(zt, torch.median), g_tok_median=q(gt, torch.median), g_tok_max=q(gt, torch.max),
                        g_share=float((gt[:, sl] ** 2).sum() / (gt ** 2).sum()),
                        upd_rel_median=q(rel_u, torch.median), upd_rel_p99=float(torch.quantile(rel_u[:, sl].flatten().float(), 0.99)),
                        upd_rel_max=q(rel_u, torch.max), loop_rel_median=q(rel_m, torch.median),
                        cos_gz_median=q(cos, torch.median), abscos_gz_median=float(cos[:, sl].abs().median()))
        e2 = (gt ** 2).flatten().sort(descending=True).values
        o["g_share_top1pct_tokens"] = float(e2[: max(1, len(e2) // 100)].sum() / e2.sum())
        o["g_share_top10pct_tokens"] = float(e2[: max(1, len(e2) // 10)].sum() / e2.sum())
        top = gt.flatten().topk(8).indices
        o["top_tokens"] = [dict(frame=int(i // gt.shape[1]), token=int(i % gt.shape[1]), g=float(gt.flatten()[i]), z=float(zt.flatten()[i]),
                                upd_rel=float(rel_u.flatten()[i])) for i in top]
        ch_z, ch_g = x.abs().mean((0, 1)), g.abs().mean((0, 1))
        o["top_channels_z"] = [(int(c), float(ch_z[c]), float(ch_z.median())) for c in ch_z.topk(5).indices]
        o["top_channels_g"] = [(int(c), float(ch_g[c]), float(ch_g.median())) for c in ch_g.topk(5).indices]
        o["upd_rel_global"] = a.eta; o["loop_rel_global"] = float((mstep - x).norm() / x.norm())
        return o

    def dump(mode, k, x, d, rays, obs, raw):
        cam = cameras(rays)[0]
        sb = sc.train[torch.randint(len(sc.train), (a.batch,), device=DEV)]
        E0, _, g = grad_tokens(x, rope, d, rays, cam, sb, obs)
        with torch.no_grad():
            mstep = SL.call(x, x, rope, 1, S).float()
        st = scale_stats(x, g, mstep); st.update(call=k, E=E0)
        print(f"[{mode}] SCALE call {k}: |z| rms {st['z_rms']:.3g} | |g| rms {st['g_rms']:.3g} | update/|z| patch median "
              f"{st['patch']['upd_rel_median']:.2e} p99 {st['patch']['upd_rel_p99']:.2e} max {st['patch']['upd_rel_max']:.2e} | "
              f"cam {st['cam']['upd_rel_median']:.2e} reg {st['reg']['upd_rel_median']:.2e} | loop step/|z| {st['loop_rel_global']:.2e} | "
              f"g share cam/reg/patch {st['cam']['g_share']:.2f}/{st['reg']['g_share']:.2f}/{st['patch']['g_share']:.2f} | "
              f"top1% tokens {st['g_share_top1pct_tokens']:.2f} | |cos(g,z)| {st['patch']['abscos_gz_median']:.3f}", flush=True)
        if raw:
            rawd[f"z_{k}"] = x.half().cpu().numpy(); rawd[f"g_{k}"] = (g / g.abs().max()).half().cpu().numpy(); rawd[f"gmax_{k}"] = float(g.abs().max())
        return st

    res = {}
    for mode in a.modes:
        torch.manual_seed(0); sc.norm = None
        with torch.no_grad():
            x, rope, (B, S_, _, _) = P.init_state(images)
            x = x.float(); x0 = x.clone(); ts = torch.linspace(0, 1, max(a.k0, 1)).tolist()
            for k in range(1, a.k0 + 1):
                x = P.m._interval_step(x, ts[k - 1], ts[k] if k < a.k0 else 1.0, rope, B, S_).float()
            d, rays = decode(x, rope)
        log, maps, t0 = [dict(step=0, after=snapshot(x, d, rays))], {}, time.time()
        print(f"[{mode}] start (DVLT@{a.k0}; 0 = encoder output x0): {fmt(log[0]['after'])}", flush=True)
        if 0 in a.save_maps:
            maps["s0_depth"] = d.half().cpu().numpy(); maps["s0_rays"] = rays.half().cpu().numpy()
        obs = "ug" if mode == "gtm" else "u"
        dumps, rawd = [], {}
        if 0 in a.dump_steps and mode not in ("none", "pull"):
            dumps.append(dump(mode, 0, x, d, rays, obs, 0 in a.dump_raw))
        for k in range(1, a.steps + 1):
            with torch.no_grad():
                x = (SLp if mode == "pull" else SL).call(x, x0, rope, B, S_).float()
                d, rays = decode(x, rope)
            rec = dict(step=k, before=snapshot(x, d, rays))
            if mode not in ("none", "pull"):
                cam = cameras(rays)[0]
                sb = sc.train[torch.randint(len(sc.train), (a.batch,), device=DEV)]
                E0, nex0, g = grad_tokens(x, rope, d, rays, cam, sb, obs)
                gn = float(g.norm()); zn = float(x.norm())
                if k in a.dump_steps:
                    with torch.no_grad():
                        mstep = SL.call(x, x, rope, B, S_).float()
                    st = scale_stats(x, g, mstep); st.update(call=k, E=E0); dumps.append(st)
                    print(f"[{mode}] SCALE call {k}: |z| rms {st['z_rms']:.3g} | |g| rms {st['g_rms']:.3g} | update/|z| patch median "
                          f"{st['patch']['upd_rel_median']:.2e} p99 {st['patch']['upd_rel_p99']:.2e} max {st['patch']['upd_rel_max']:.2e} | "
                          f"cam {st['cam']['upd_rel_median']:.2e} reg {st['reg']['upd_rel_median']:.2e} | loop step/|z| {st['loop_rel_global']:.2e} | "
                          f"g share cam/reg/patch {st['cam']['g_share']:.2f}/{st['reg']['g_share']:.2f}/{st['patch']['g_share']:.2f} | "
                          f"top1% tokens {st['g_share_top1pct_tokens']:.2f} | |cos(g,z)| {st['patch']['abscos_gz_median']:.3f}", flush=True)
                    if k in a.dump_raw:
                        rawd[f"z_{k}"] = x.half().cpu().numpy(); rawd[f"g_{k}"] = (g / g.abs().max()).half().cpu().numpy(); rawd[f"gmax_{k}"] = float(g.abs().max())
                if k == 1 and mode != "random":
                    rec["grad_check"] = grad_check(x, rope, cam, sb, obs, g)
                    print(f"[{mode}] gradient check: " + " | ".join(f"{n} fd {v['fd']:.4g} analytic {v['analytic']:.4g}"
                                                                     for n, v in rec["grad_check"].items()), flush=True)
                if mode == "random":
                    g = torch.randn_like(g); gn = float(g.norm())
                x = x - (a.eta_random if mode == "random" else a.eta) * zn * g / max(gn, 1e-12)
                with torch.no_grad():
                    d, rays = decode(x, rope)
                    E1, nex1 = sc.energy(d, rays, cam, sb, obs)
                rec.update(E0=E0, E1=float(E1), excl0=nex0, excl1=nex1, gnorm=gn, after=snapshot(x, d, rays))
            log.append(rec)
            if k in a.save_maps:
                maps[f"s{k}_depth"] = d.half().cpu().numpy(); maps[f"s{k}_rays"] = rays.half().cpu().numpy()
            m = rec.get("after", rec["before"])
            print(f"[{mode}] call {k:3d}: before {fmt(rec['before'])}" + (f" | after {fmt(m)} | E {rec['E0']:.2f}->{rec['E1']:.2f}" if "after" in rec else "")
                  + f" ({time.time() - t0:.0f}s)", flush=True)
        res[mode] = log
        np.savez(f"{out}/maps_{mode}.npz", **maps)
        if dumps:
            json.dump(dumps, open(f"{out}/scale_{mode}.json", "w"), indent=1)
        if rawd:
            np.savez(f"{out}/scale_raw_{mode}.npz", **rawd)
        json.dump(dict(args=vars(a), res=res), open(f"{out}/log.json", "w"), indent=1)


if __name__ == "__main__":
    main()
