#!/usr/bin/env python3
"""Training-free "explicit geometric step + J⁺ write-back" test on s10 (no network).

1. Δy (geometry step): the converged explicit BA "cams + depth" (RoMa, out/reproj_loop/explicit_ba/geometry.npz) = where Gauss-Newton
   iterations from DVLT@16 end.  Applied to DVLT's OWN decoded geometry as a per-frame rigid change (keeps DVLT's per-pixel detail):
     camera coords u = R0ᵀ dir, re-intrinsics u* = K1⁻¹ K0 u, dir* = R1 u*;  o* = c1 + R1 R0ᵀ (o − c0);  d* = d · z1 / z0
   (k0 R0 c0 z0 = BA start = DLT fit to DVLT K16 rays, k1 R1 c1 z1 = BA end; unmatched pixels keep their depth).
2. Write-back: PATCH tokens only (camera token / registers untouched), exact min-norm least squares through the frozen ray + depth
   decoders:  Δz = Jᵀ (J Jᵀ + μI)⁻¹ (y* − y(z)),  y = [dir, origin / s0, log depth] per pixel, solved per frame pair by CG in output
   space (J v by forward-mode AD, Jᵀ u by reverse mode).  Repeated (Gauss-Newton on the decode fit) for --lifts rounds.
Metrics as explicit_ba.py (cameras DLT-fitted to the decoded rays): AbsRel (matched / unmatched pixels), ATE, rotation, RoMa
residual on training / held-out pairs.  -> out/reproj_loop/gn_lift/{summary.txt, traj.json}
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from reproj_loop.energy_check import SC, W, H, DEV, Probe, load_sequence, preprocess_images, DataField, sim3_ate, fit_cameras  # noqa: E402
from reproj_loop.explicit_ba import load_matches, rq_cameras, Geo, huber, S  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=f"{ROOT}/out/reproj_loop/gn_lift")
    ap.add_argument("--lifts", type=int, default=4)
    ap.add_argument("--cg", type=int, default=20)
    ap.add_argument("--mu", type=float, default=0.0)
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
        for k in range(16):
            x = P.m._interval_step(x, ts[k], ts[k + 1] if k < 15 else 1.0, rope, B, S_).float()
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

    rays16, d16 = decode_all(x)
    s0 = float(d16.median())

    # ---------------------------------------------------------------- target geometry from the converged explicit BA
    g = np.load(f"{ROOT}/out/reproj_loop/explicit_ba/geometry.npz")
    T = lambda k: torch.from_numpy(g[k]).float().to(DEV)
    k0, R0, c0, z0, k1, R1, c1, z1 = (T(k) for k in ("k0", "R0", "c0", "z0", "k1", "R1", "c1", "z1"))
    dr, org = rays16[..., :3], rays16[..., 3:]
    u = torch.einsum("sji,shwj->shwi", R0, dr)                                   # camera coords (R0ᵀ dir)
    pa, pb = k0[0] * u[..., 0] + k0[2] * u[..., 2], k0[1] * u[..., 1] + k0[3] * u[..., 2]
    us = torch.stack([(pa - k1[2] * u[..., 2]) / k1[0], (pb - k1[3] * u[..., 2]) / k1[1], u[..., 2]], -1)
    dir_t = torch.einsum("sij,shwj->shwi", R1, us)
    org_t = c1[:, None, None] + torch.einsum("sij,sjk,shwk->shwi", R1, R0.transpose(1, 2), org - c0[:, None, None])
    d_t = d16 * (z1 / z0.clamp_min(1e-6))
    y_t = torch.cat([dir_t, org_t / s0, d_t.clamp_min(1e-6).log()[..., None]], -1)

    def yvec(r, d):
        return torch.cat([r[..., :3], r[..., 3:] / s0, d.clamp_min(1e-6).log()[..., None]], -1)

    # ---------------------------------------------------------------- matches / GT / metrics (as explicit_ba.py)
    M, npair = load_matches()
    has = torch.isfinite(M["ug"]).all(-1)
    train = ((~M["held"]) & has).nonzero()[:, 0]
    test = (M["held"] & has).nonzero()[:, 0]
    nsrc = torch.zeros(S * H * W, device=DEV).index_add_(0, M["src"][train], torch.ones(len(train), device=DEV)).reshape(S, H, W)
    zg = np.load(f"{SC}/gt.npz"); meta = np.load(f"{SC}/roma/meta.npz")
    c2w = torch.from_numpy(meta["c2w"]).double(); c2w = (torch.linalg.inv(c2w[0])[None] @ c2w).float().to(DEV)
    gd = F.interpolate(torch.from_numpy(zg["depth"])[:, None].to(DEV), size=(H, W), mode="nearest")[:, 0]
    valid = gd > 0

    @torch.no_grad()
    def metrics(r, d):
        A, c, fe, _ = fit_cameras(r)
        k4, Rm = rq_cameras(A)
        Gm = Geo(k4.median(0).values, Rm, c, d.clamp_min(1e-6).log())
        s = (gd[valid] / d[valid]).median()
        e = (d * s - gd).abs() / gd.clamp_min(1e-6)
        con, unc = valid & (nsrc > 0), valid & (nsrc == 0)
        rel = lambda X: torch.einsum("aji,bjk->abik", X, X)
        E = torch.einsum("abji,abjk->abik", rel(Rm), rel(c2w[:, :3, :3]))
        ang = torch.rad2deg(torch.acos(((E.diagonal(dim1=2, dim2=3).sum(-1) - 1) / 2).clamp(-1, 1)))
        o = {}
        for n, sel in (("train", train), ("test", test)):
            sb = sel[torch.randperm(len(sel), device=DEV, generator=torch.Generator(device=DEV).manual_seed(0))[:2_000_000]]
            rr = Gm.residual(M, sb, "u")
            o[f"{n}_med"] = float(rr.norm(dim=-1).median())
        return dict(absrel=float(e[valid].mean()), absrel_con=float(e[con].mean()), absrel_unc=float(e[unc].mean()),
                    ate=float(sim3_ate(c, c2w[:, :3, 3])), rot=float(ang[~torch.eye(S, device=DEV).bool()].mean()), fit_err=fe, **o)

    def fid(r, d):
        y = yvec(r, d); dy = y - y_t
        rms = lambda t: float(t.pow(2).mean().sqrt())
        return dict(dir=rms(dy[..., :3]), org=rms(dy[..., 3:6]), logd=rms(dy[..., 6]))

    fmt = lambda q, f: (f"AbsRel {q['absrel']:.4f} (matched {q['absrel_con']:.4f}, unmatched {q['absrel_unc']:.4f}) ATE {q['ate']:.4f} "
                        f"rot {q['rot']:.3f}° | resid train {q['train_med']:.2f} held-out {q['test_med']:.2f} px | ray-cam fit {q['fit_err']:.2f} px"
                        + (f" | |y−y*| dir {f['dir']:.2e} org {f['org']:.2e} logd {f['logd']:.2e}" if f else ""))
    rt = torch.cat([dir_t, org_t], -1)
    L = [f"s0 (median depth) {s0:.3f} | lifts {a.lifts}, CG {a.cg}, mu {a.mu} | patch tokens only",
         "DVLT@16      " + fmt(metrics(rays16, d16), fid(rays16, d16)),
         "target y*    " + fmt(metrics(rt, d_t), None)]
    print("\n".join(L), flush=True)
    traj = [dict(lift=0, **metrics(rays16, d16), **{f"fid_{k}": v for k, v in fid(rays16, d16).items()})]

    # ---------------------------------------------------------------- write-back rounds
    z = x.clone()
    for it in range(1, a.lifts + 1):
        t0 = time.time(); cgres = []
        for j in range(0, S, a.chunk):
            zj, rj = z[j:j + a.chunk], rope[j:j + a.chunk]
            sp = zj[:, :ps]
            f = lambda zp: yvec(*decode(torch.cat([sp, zp], 1), rj))
            with sdpa_kernel(SDPBackend.MATH):
                # CGLS: min_Δz ‖J Δz − (y* − y)‖² + μ‖Δz‖²  (token-space least squares; residual decreases monotonically)
                y0, vjp = torch.func.vjp(f, zj[:, ps:])
                res = (y_t[j:j + a.chunk] - y0).detach(); rs0 = float((res * res).sum())
                dz = torch.zeros_like(zj[:, ps:])
                (s,) = vjp(res); pdir = s.clone(); gam = float((s * s).sum())
                for _ in range(a.cg):
                    _, q = torch.func.jvp(f, (zj[:, ps:],), (pdir,))
                    al = gam / max(float((q * q).sum()) + a.mu * float((pdir * pdir).sum()), 1e-30)
                    dz = dz + al * pdir; res = res - al * q
                    (s,) = vjp(res); s = s - a.mu * dz
                    gn = float((s * s).sum()); pdir = s + (gn / max(gam, 1e-30)) * pdir; gam = gn
            z[j:j + a.chunk, ps:] = zj[:, ps:] + dz.detach()
            cgres.append((float((res * res).sum()) / max(rs0, 1e-30)) ** 0.5)
            del vjp
            torch.cuda.empty_cache()
        r, d = decode_all(z)
        q, fd = metrics(r, d), fid(r, d)
        traj.append(dict(lift=it, cg_rel_res=float(np.mean(cgres)), dz_rel=float((z - x)[:, ps:].norm() / x[:, ps:].norm()), **q,
                         **{f"fid_{k}": v for k, v in fd.items()}))
        L.append(f"lift {it} ({time.time() - t0:.0f}s, CG rel res {np.mean(cgres):.3f}, |z−z16|/|z16| patches {traj[-1]['dz_rel']:.3e}) " + fmt(q, fd))
        print(L[-1], flush=True)
        json.dump(traj, open(f"{a.out}/traj.json", "w"))
    open(f"{a.out}/summary.txt", "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
