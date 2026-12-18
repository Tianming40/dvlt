#!/usr/bin/env python3
"""v10 explicit pipeline (no network), s10.  One call:
  ① decode z -> rays (S,H,W,6), depth d (S,H,W)
  ② cameras from the rays: DLT -> RQ, shared K = median, c = mean ray origin (camera head NOT used)
  ③ ONE Levenberg-Marquardt step on θ = (k ∈ R⁴ shared, (ω_f, t_f) ∈ R⁶ for f ≥ 1, l = log d per pixel) with the Schur complement:
       residual r_m = K π(R_bᵀ(c_a + e^{l} R_a K⁻¹x̃ − c_b)) − u_m, Huber IRLS (δ 2), valid q_z > 0.01·median d and |r| < 50
       per-match Jacobian (2×17) by forward AD; H_cc (n_c×n_c), H_ll diagonal (per pixel), H_cl via per-frame dense V_a (N × n_c)
       Marquardt damping λ·diag(H); accept if E decreases, else λ ×5 and retry
  ④ target y* = the camera change applied rigidly to DVLT's own rays (dir' = R'K'⁻¹K Rᵀ dir, o' = c' + R'Rᵀ(o − c)), d' = d e^{Δl}
  ⑤ write into PATCH tokens by CGLS through the frozen decoders (min ‖J Δξ − (y* − y)‖²), as gn_lift.py
Metrics after ③ (explicit geometry) and after ⑤ (decoded), as explicit_ba.py.  -> out/reproj_loop/v10_explicit/{summary.txt, traj.json}
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.func import jacfwd, vmap
from torch.nn.attention import sdpa_kernel, SDPBackend

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from reproj_loop.energy_check import SC, W, H, DEV, Probe, load_sequence, preprocess_images, DataField, sim3_ate, fit_cameras  # noqa: E402
from reproj_loop.explicit_ba import load_matches, rq_cameras, so3, S  # noqa: E402

N = H * W
DELTA, RMAX = 2.0, 50.0


def skew(w):
    z = w[0] * 0
    return torch.stack([torch.stack([z, -w[2], w[1]]), torch.stack([w[2], z, -w[0]]), torch.stack([-w[1], w[0], z])])


def res1(dl, x, y, l, k, Ra, ca, Rb, cb, u):
    """one match; dl (17,) local perturbation [k 4 | ω_a 3 | t_a 3 | ω_b 3 | t_b 3 | l 1] -> r (2,)"""
    kk = k + dl[0:4]
    I3 = torch.eye(3, dtype=dl.dtype, device=dl.device)
    Ra2, ca2 = Ra @ (I3 + skew(dl[4:7])), ca + dl[7:10]
    Rb2, cb2 = Rb @ (I3 + skew(dl[10:13])), cb + dl[13:16]
    z = torch.exp(l + dl[16])
    v = torch.stack([z * (x - kk[2]) / kk[0], z * (y - kk[3]) / kk[1], z])
    q = Rb2.T @ (Ra2 @ v + ca2 - cb2)
    return torch.stack([kk[0] * q[0] / q[2] + kk[2] - u[0], kk[1] * q[1] / q[2] + kk[3] - u[1]])


JAC = vmap(jacfwd(res1), in_dims=(None, 0, 0, 0, None, None, None, 0, 0, 0))


def geo_r(k, R, c, logd, src, tgt, u):
    """vectorised residual: -> r (m,2), q_z (m,)"""
    fs, pix = src // N, src % N
    x, y = (pix % W).float() + 0.5, (pix // W).float() + 0.5
    z = logd.reshape(-1)[src].exp()
    v = torch.stack([z * (x - k[2]) / k[0], z * (y - k[3]) / k[1], z], -1)
    X = torch.einsum("mij,mj->mi", R[fs], v) + c[fs]
    q = torch.einsum("mji,mj->mi", R[tgt], X - c[tgt])
    qz = q[:, 2]
    qs = torch.where(qz.abs() > 1e-9, qz, torch.full_like(qz, 1e-9))
    r = torch.stack([k[0] * q[:, 0] / qs + k[2], k[1] * q[:, 1] / qs + k[3]], -1) - u
    return r, qz


def rho(m):
    return torch.where(m < DELTA, 0.5 * m ** 2, DELTA * (m - 0.5 * DELTA))


def energy(k, R, c, logd, M, sel, tau):
    """mean robust cost; invalid (behind / |r| > r_max) count as ρ(r_max) so that steps are comparable"""
    tot = 0.0
    for j in range(0, len(sel), 4_000_000):
        s = sel[j:j + 4_000_000]
        r, qz = geo_r(k, R, c, logd, M["src"][s], M["tgt"][s], M["u"][s])
        m = r.norm(dim=-1)
        ok = (qz > tau) & (m < RMAX)
        tot += float(torch.where(ok, rho(m), torch.full_like(m, float(rho(torch.tensor(RMAX)))).to(m)).sum())
    return tot / len(sel)


def lm_step(k, R, c, logd, M, by_src, tau, lam, chunk=250_000):
    """build Schur system at the current geometry, return a function solve(lam) -> (Δk, Δω, Δt, Δl)"""
    nc = 4 + 6 * (S - 1)
    D = nc + 1                                                       # + dummy column for frame 0's (fixed) pose
    pose_idx = lambda f: torch.where(f[:, None] > 0, 4 + 6 * (f[:, None] - 1) + torch.arange(6, device=DEV), torch.full((len(f), 6), nc, device=DEV))
    Hcc = torch.zeros(D * D, device=DEV, dtype=torch.float64)
    gc = torch.zeros(D, device=DEV, dtype=torch.float64)
    per = []
    for a in range(S):
        sel = by_src[a]
        h = torch.zeros(N, device=DEV, dtype=torch.float64); gl = torch.zeros(N, device=DEV, dtype=torch.float64)
        V = torch.zeros(N * D, device=DEV, dtype=torch.float64)
        for j in range(0, len(sel), chunk):
            s = sel[j:j + chunk]
            src, tgt, u = M["src"][s], M["tgt"][s], M["u"][s]
            r, qz = geo_r(k, R, c, logd, src, tgt, u)
            mm = r.norm(dim=-1)
            ok = (qz > tau) & (mm < RMAX)
            s, src, tgt, u, r, mm = s[ok], src[ok], tgt[ok], u[ok], r[ok], mm[ok]
            if len(s) == 0:
                continue
            pix = src % N
            x, y = (pix % W).float() + 0.5, (pix // W).float() + 0.5
            J = JAC(torch.zeros(17, device=DEV), x, y, logd[a].reshape(-1)[pix], k, R[a], c[a], R[tgt], c[tgt], u)   # (m,2,17)
            w = torch.where(mm < DELTA, torch.ones_like(mm), DELTA / mm).double()
            J = J.double(); r = r.double()
            Jc, Jl = J[..., :16], J[..., 16]
            if a == 0:
                Jc = Jc.clone(); Jc[..., 4:10] = 0
            Jc = torch.where((tgt == 0)[:, None, None] & (torch.arange(16, device=DEV) >= 10)[None, None], torch.zeros_like(Jc), Jc)
            idx = torch.cat([torch.arange(4, device=DEV).expand(len(s), 4), pose_idx(torch.full_like(tgt, a)), pose_idx(tgt)], 1)  # (m,16)
            wJc = Jc * w[:, None, None]
            Hcc.index_add_(0, (idx[:, :, None] * D + idx[:, None, :]).reshape(-1), torch.einsum("mki,mkj->mij", wJc, Jc).reshape(-1))
            gc.index_add_(0, idx.reshape(-1), torch.einsum("mki,mk->mi", wJc, r).reshape(-1))
            h.index_add_(0, pix, w * (Jl ** 2).sum(1))
            gl.index_add_(0, pix, w * (Jl * r).sum(1))
            V.index_add_(0, (pix[:, None] * D + idx).reshape(-1), torch.einsum("mki,mk->mi", wJc, Jl).reshape(-1))
        per.append((h, gl, V.reshape(N, D).to("cpu", torch.float32)))
        del V
    Hcc = Hcc.reshape(D, D)

    def solve(lam):
        Sc = Hcc + lam * torch.diag(Hcc.diagonal())
        b = -gc.clone()
        dls = []
        for (h, gl, Vc) in per:
            Vg = Vc.to(DEV).double()
            inv = torch.where(h > 0, 1.0 / (h * (1 + lam)).clamp_min(1e-30), torch.zeros_like(h))
            Sc = Sc - Vg.T @ (Vg * inv[:, None])
            b = b + Vg.T @ (inv * gl)
        Sc, b = Sc[:nc, :nc], b[:nc]
        dth = torch.linalg.solve(Sc + 1e-12 * torch.eye(nc, device=DEV, dtype=torch.float64), b)
        dth_d = torch.cat([dth, torch.zeros(1, device=DEV, dtype=torch.float64)])
        for (h, gl, Vc) in per:
            Vg = Vc.to(DEV).double()
            inv = torch.where(h > 0, 1.0 / (h * (1 + lam)).clamp_min(1e-30), torch.zeros_like(h))
            dls.append((-(gl + Vg @ dth_d) * inv).float())
        dk = dth[:4].float()
        dp = dth[4:].float().reshape(S - 1, 6)
        return dk, dp[:, :3], dp[:, 3:], torch.stack(dls).reshape(S, H, W)
    return solve


def apply(k, R, c, logd, dk, dw, dt, dl):
    R2 = torch.cat([R[:1], R[1:] @ so3(dw)])
    c2 = torch.cat([c[:1], c[1:] + dt])
    return k + dk, R2, c2, logd + dl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=f"{ROOT}/out/reproj_loop/v10_explicit")
    ap.add_argument("--calls", type=int, default=6)
    ap.add_argument("--cg", type=int, default=20)
    ap.add_argument("--lam0", type=float, default=1e-3)
    ap.add_argument("--chunk", type=int, default=2)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False

    P = Probe("nvidia/dvlt", max_frames=S); m = P.m
    for p in m.parameters():
        p.requires_grad_(False)
    frames = load_sequence(f"{SC}/probe_input")[1][:S]
    images = preprocess_images(frames, img_size=P.img_size, patch_size=14, device=P.acc.device)[DataField.IMAGES]
    with torch.no_grad():
        x, rope, (B, S_, _, _) = P.init_state(images)
        x = x.float(); ts = torch.linspace(0, 1, 16).tolist()
        for kk in range(16):
            x = P.m._interval_step(x, ts[kk], ts[kk + 1] if kk < 15 else 1.0, rope, B, S_).float()
    ps = m.patch_start_idx

    def decode(z, rj):
        pr = m._decode(z, H, W, 1, z.shape[0], rj)
        return pr["rays"][0].float(), pr["depth"][0, ..., 0].float()

    @torch.no_grad()
    def decode_all(z):
        rs, ds = [], []
        for j in range(0, S, 4):
            r, d = decode(z[j:j + 4], rope[j:j + 4]); rs.append(r); ds.append(d)
        return torch.cat(rs), torch.cat(ds)

    # ---------------------------------------------------------------- matches / GT
    M, npair = load_matches()
    has = torch.isfinite(M["ug"]).all(-1)
    train = ((~M["held"]) & has).nonzero()[:, 0]
    test = (M["held"] & has).nonzero()[:, 0]
    by_src = [train[(M["src"][train] // N) == f] for f in range(S)]
    nsrc = torch.zeros(S * N, device=DEV).index_add_(0, M["src"][train], torch.ones(len(train), device=DEV)).reshape(S, H, W)
    zg = np.load(f"{SC}/gt.npz"); meta = np.load(f"{SC}/roma/meta.npz")
    c2w = torch.from_numpy(meta["c2w"]).double(); c2w = (torch.linalg.inv(c2w[0])[None] @ c2w).float().to(DEV)
    gd = F.interpolate(torch.from_numpy(zg["depth"])[:, None].to(DEV), size=(H, W), mode="nearest")[:, 0]
    valid = gd > 0

    def cams_from_rays(r):
        A, c, fe, _ = fit_cameras(r)
        k4, Rm = rq_cameras(A)
        return k4.median(0).values, Rm, c, fe

    @torch.no_grad()
    def metrics(k, R, c, logd, tau):
        d = logd.exp()
        s = (gd[valid] / d[valid]).median()
        e = (d * s - gd).abs() / gd.clamp_min(1e-6)
        con, unc = valid & (nsrc > 0), valid & (nsrc == 0)
        rel = lambda X: torch.einsum("aji,bjk->abik", X, X)
        E = torch.einsum("abji,abjk->abik", rel(R), rel(c2w[:, :3, :3]))
        ang = torch.rad2deg(torch.acos(((E.diagonal(dim1=2, dim2=3).sum(-1) - 1) / 2).clamp(-1, 1)))
        o = {}
        for n, sel in (("train", train), ("test", test)):
            sb = sel[torch.randperm(len(sel), device=DEV, generator=torch.Generator(device=DEV).manual_seed(0))[:2_000_000]]
            r, qz = geo_r(k, R, c, logd, M["src"][sb], M["tgt"][sb], M["u"][sb])
            o[f"{n}_med"] = float(r.norm(dim=-1)[qz > tau].median())
        return dict(absrel=float(e[valid].mean()), absrel_con=float(e[con].mean()), absrel_unc=float(e[unc].mean()),
                    ate=float(sim3_ate(c, c2w[:, :3, 3])), rot=float(ang[~torch.eye(S, device=DEV).bool()].mean()), fx=float(k[0]), **o)

    fmt = lambda q: (f"AbsRel {q['absrel']:.4f} (matched {q['absrel_con']:.4f}, unmatched {q['absrel_unc']:.4f}) ATE {q['ate']:.4f} "
                     f"rot {q['rot']:.3f}° | resid train {q['train_med']:.2f} held-out {q['test_med']:.2f} px | fx {q['fx']:.1f}")

    def yvec(r, d, s0):
        return torch.cat([r[..., :3], r[..., 3:] / s0, d.clamp_min(1e-6).log()[..., None]], -1)

    def lift(z, y_t, s0):
        """CGLS write into patch tokens: min ‖J Δξ − (y* − y)‖²  (as gn_lift.py)"""
        rels = []
        for j in range(0, S, a.chunk):
            zj, rj = z[j:j + a.chunk], rope[j:j + a.chunk]
            sp = zj[:, :ps]
            f = lambda zp: yvec(*decode(torch.cat([sp, zp], 1), rj), s0)
            with sdpa_kernel(SDPBackend.MATH):
                y0, vjp = torch.func.vjp(f, zj[:, ps:])
                res = (y_t[j:j + a.chunk] - y0).detach(); rs0 = float((res * res).sum())
                dz = torch.zeros_like(zj[:, ps:])
                (s,) = vjp(res); pdir = s.clone(); gam = float((s * s).sum())
                for _ in range(a.cg):
                    _, q = torch.func.jvp(f, (zj[:, ps:],), (pdir,))
                    al = gam / max(float((q * q).sum()), 1e-30)
                    dz = dz + al * pdir; res = res - al * q
                    (s,) = vjp(res)
                    gn = float((s * s).sum()); pdir = s + (gn / max(gam, 1e-30)) * pdir; gam = gn
            z[j:j + a.chunk, ps:] = zj[:, ps:] + dz.detach()
            rels.append((float((res * res).sum()) / max(rs0, 1e-30)) ** 0.5)
            del vjp
            torch.cuda.empty_cache()
        return z, float(np.mean(rels))

    # ---------------------------------------------------------------- calls
    z = x.clone()
    rays, d = decode_all(z)
    s0 = float(d.median())
    k, R, c, fe = cams_from_rays(rays)
    tau = 0.01 * s0
    q0 = metrics(k, R, c, d.log(), tau)
    L = [f"v10 explicit | calls {a.calls}, CG {a.cg}, λ0 {a.lam0} | train {len(train) / 1e6:.1f}M held-out {len(test) / 1e6:.1f}M | patch tokens only",
         f"call 0 decoded   " + fmt(q0) + f" | ray-cam fit {fe:.2f} px"]
    print("\n".join(L), flush=True)
    traj = [dict(call=0, dec=q0)]
    lam = a.lam0
    for call in range(1, a.calls + 1):
        t0 = time.time()
        logd = d.clamp_min(1e-6).log()
        E0 = energy(k, R, c, logd, M, train, tau)
        solve = lm_step(k, R, c, logd, M, by_src, tau, lam)
        t1 = time.time()
        for tries in range(8):
            dk, dw, dt, dl = solve(lam)
            k2, R2, c2, l2 = apply(k, R, c, logd, dk, dw, dt, dl)
            E1 = energy(k2, R2, c2, l2, M, train, tau)
            if E1 < E0:
                lam = max(lam / 3, 1e-6)
                break
            lam *= 5
        qg = metrics(k2, R2, c2, l2, tau)
        t2 = time.time()
        # target on DVLT's own rays: dir' = R2 K2⁻¹ K Rᵀ dir, o' = c2 + R2 Rᵀ (o − c), d' = d e^{Δl}
        dr, org = rays[..., :3], rays[..., 3:]
        u = torch.einsum("sji,shwj->shwi", R, dr)
        pa, pb = k[0] * u[..., 0] + k[2] * u[..., 2], k[1] * u[..., 1] + k[3] * u[..., 2]
        us = torch.stack([(pa - k2[2] * u[..., 2]) / k2[0], (pb - k2[3] * u[..., 2]) / k2[1], u[..., 2]], -1)
        dir_t = torch.einsum("sij,shwj->shwi", R2, us)
        org_t = c2[:, None, None] + torch.einsum("sij,sjk,shwk->shwi", R2, R.transpose(1, 2), org - c[:, None, None])
        y_t = torch.cat([dir_t, org_t / s0, l2[..., None]], -1)
        z, cgr = lift(z, y_t, s0)
        rays, d = decode_all(z)
        k, R, c, fe = cams_from_rays(rays)
        qd = metrics(k, R, c, d.log(), tau)
        traj.append(dict(call=call, E_before=E0, E_after_lm=E1, lam=lam, lm_tries=tries + 1, geo=qg, dec=qd, cg_rel_res=cgr,
                         dz_rel=float((z - x)[:, ps:].norm() / x[:, ps:].norm()), fit_err=fe))
        L += [f"call {call}: LM E {E0:.3f} -> {E1:.3f} (tries {tries + 1}, λ now {lam:.1e}, build {t1 - t0:.0f}s solve {t2 - t1:.0f}s)",
              f"   after LM (geometry) " + fmt(qg),
              f"   after write (decoded) " + fmt(qd) + f" | CG rel res {cgr:.3f} | ray-cam fit {fe:.2f} px | |z−z16|/|z16| {traj[-1]['dz_rel']:.2e} "
              f"({time.time() - t2:.0f}s)"]
        print("\n".join(L[-3:]), flush=True)
        json.dump(traj, open(f"{a.out}/traj.json", "w"))
    open(f"{a.out}/summary.txt", "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
