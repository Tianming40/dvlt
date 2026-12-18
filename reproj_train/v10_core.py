"""v10 explicit core (no learned parameters), shapes generic (S frames, H×W pixels, N = H·W).
  cams_from_rays : DLT ray cameras (model_v4.rigid_cameras: shared K, R c2w, c = mean origin)
  LM             : one Levenberg-Marquardt step on θ = (k ∈ R⁴, (ω_f, t_f) f ≥ 1, l = log depth per pixel) with the Schur complement
                   (per-match 2×17 Jacobian by forward AD, H_ll diagonal, per-source-frame dense V = H_cl rows)
  target / lift  : rigid per-frame change applied to DVLT's own rays + CGLS write into PATCH tokens (eval only)
  patch features : inputs of the propagation network; harmonic fill = non-learned propagation baseline
Design: reproj_loop/README.md "v10 direction"; formulas: out/docs/reproj_formulation_walkthrough.html."""
import torch
import torch.nn.functional as F
from torch.func import jacfwd, vmap

DELTA, RMAX = 2.0, 50.0
DLMAX = 0.3                     # |Δl| per LM step (safety clamp)


def so3(w):
    z = torch.zeros_like(w[:, 0])
    return torch.linalg.matrix_exp(torch.stack([torch.stack([z, -w[:, 2], w[:, 1]], -1), torch.stack([w[:, 2], z, -w[:, 0]], -1),
                                                torch.stack([-w[:, 1], w[:, 0], z], -1)], -2))


def _skew(w):
    z = w[0] * 0
    return torch.stack([torch.stack([z, -w[2], w[1]]), torch.stack([w[2], z, -w[0]]), torch.stack([-w[1], w[0], z])])


def _res1(dl, x, y, l, k, Ra, ca, Rb, cb, u):
    """one match; dl (17,) = [k 4 | ω_a 3 | t_a 3 | ω_b 3 | t_b 3 | l 1] -> r (2,)"""
    kk = k + dl[0:4]
    I3 = torch.eye(3, dtype=dl.dtype, device=dl.device)
    Ra2, ca2 = Ra @ (I3 + _skew(dl[4:7])), ca + dl[7:10]
    Rb2, cb2 = Rb @ (I3 + _skew(dl[10:13])), cb + dl[13:16]
    z = torch.exp(l + dl[16])
    v = torch.stack([z * (x - kk[2]) / kk[0], z * (y - kk[3]) / kk[1], z])
    q = Rb2.T @ (Ra2 @ v + ca2 - cb2)
    return torch.stack([kk[0] * q[0] / q[2] + kk[2] - u[0], kk[1] * q[1] / q[2] + kk[3] - u[1]])


_JAC = vmap(jacfwd(_res1), in_dims=(None, 0, 0, 0, None, None, None, 0, 0, 0))


def rho(m):
    return torch.where(m < DELTA, 0.5 * m ** 2, DELTA * (m - 0.5 * DELTA))


@torch.no_grad()
def cams_from_rays(rays):
    from reproj_train.model_v4 import rigid_cameras
    return rigid_cameras(rays.float())


def geo_r(k, R, c, logd, src, tgt, u):
    """-> r (m,2) px, q_z (m,)"""
    S, H, W = logd.shape
    N = H * W
    fs, pix = src // N, src % N
    x, y = (pix % W).float() + 0.5, (pix // W).float() + 0.5
    z = logd.reshape(-1)[src].exp()
    v = torch.stack([z * (x - k[2]) / k[0], z * (y - k[3]) / k[1], z], -1)
    X = torch.einsum("mij,mj->mi", R[fs], v) + c[fs]
    q = torch.einsum("mji,mj->mi", R[tgt], X - c[tgt])
    qz = q[:, 2]
    qs = torch.where(qz.abs() > 1e-9, qz, torch.full_like(qz, 1e-9))
    return torch.stack([k[0] * q[:, 0] / qs + k[2], k[1] * q[:, 1] / qs + k[3]], -1) - u, qz


@torch.no_grad()
def energy(k, R, c, logd, mt, tau, chunk=4_000_000, prior=None):
    """mean robust cost; invalid matches count as ρ(r_max) (steps comparable);
    prior = (λ_p, anchor (S,H,W), mask (S,H,W)) adds ½ λ_p Σ_mask (l − anchor)²"""
    tot, n = 0.0, len(mt["src"])
    if prior is not None:
        lp, anc, msk = prior
        tot += 0.5 * lp * float(((logd - anc) ** 2)[msk].sum())
    cap = float(rho(torch.tensor(RMAX)))
    for j in range(0, n, chunk):
        r, qz = geo_r(k, R, c, logd, mt["src"][j:j + chunk], mt["tgt"][j:j + chunk], mt["u"][j:j + chunk])
        mm = r.norm(dim=-1)
        tot += float(torch.where((qz > tau) & (mm < RMAX), rho(mm), torch.full_like(mm, cap)).sum())
    return tot / max(n, 1)


@torch.no_grad()
def lm_build(k, R, c, logd, mt, tau, chunk=250_000, store_cpu=False, prior=None):
    """Gauss-Newton system at the current geometry -> solve(lam) -> (dk (4), dw (S-1,3), dt (S-1,3), dl (S,H,W)), stats.
    prior = (λ_p, anchor (S,H,W)): ½ λ_p (l − anchor)² on the matched pixels (fixes per-pixel depth along weakly constrained rays
    and the global-scale gauge; unmatched pixels have no data and keep Δl = 0)."""
    if prior is not None:
        lp, anc = prior
        anc = anc.reshape(anc.shape[0], -1)
    S, H, W = logd.shape
    N, dev = H * W, logd.device
    nc = 4 + 6 * (S - 1); D = nc + 1                                  # + dummy column (frame 0's pose is fixed)
    ar6 = torch.arange(6, device=dev)
    pose_idx = lambda f: torch.where(f[:, None] > 0, 4 + 6 * (f[:, None] - 1) + ar6, torch.full((len(f), 6), nc, device=dev))
    Hcc = torch.zeros(D * D, device=dev, dtype=torch.float64)
    gc = torch.zeros(D, device=dev, dtype=torch.float64)
    srcf = mt["src"] // N
    per, nval, matched_all = [], 0, []
    for a in range(S):
        sel = (srcf == a).nonzero()[:, 0]
        h = torch.zeros(N, device=dev, dtype=torch.float64); gl = torch.zeros(N, device=dev, dtype=torch.float64)
        V = torch.zeros(N * D, device=dev, dtype=torch.float64)
        for j in range(0, len(sel), chunk):
            s = sel[j:j + chunk]
            src, tgt, u = mt["src"][s], mt["tgt"][s], mt["u"][s]
            r, qz = geo_r(k, R, c, logd, src, tgt, u)
            mm = r.norm(dim=-1)
            ok = (qz > tau) & (mm < RMAX)
            src, tgt, u, r, mm = src[ok], tgt[ok], u[ok], r[ok], mm[ok]
            if len(src) == 0:
                continue
            nval += len(src)
            pix = src % N
            x, y = (pix % W).float() + 0.5, (pix // W).float() + 0.5
            J = _JAC(torch.zeros(17, device=dev), x, y, logd[a].reshape(-1)[pix], k, R[a], c[a], R[tgt], c[tgt], u).double()
            w = torch.where(mm < DELTA, torch.ones_like(mm), DELTA / mm).double()
            r = r.double()
            Jc, Jl = J[..., :16], J[..., 16]
            mask = torch.ones(len(src), 16, device=dev, dtype=torch.float64)
            if a == 0:
                mask[:, 4:10] = 0
            mask[:, 10:] *= (tgt != 0).double()[:, None]
            Jc = Jc * mask[:, None, :]
            idx = torch.cat([torch.arange(4, device=dev).expand(len(src), 4), pose_idx(torch.full_like(tgt, a)), pose_idx(tgt)], 1)
            wJc = Jc * w[:, None, None]
            Hcc.index_add_(0, (idx[:, :, None] * D + idx[:, None, :]).reshape(-1), torch.einsum("mki,mkj->mij", wJc, Jc).reshape(-1))
            gc.index_add_(0, idx.reshape(-1), torch.einsum("mki,mk->mi", wJc, r).reshape(-1))
            h.index_add_(0, pix, w * (Jl ** 2).sum(1))
            gl.index_add_(0, pix, w * (Jl * r).sum(1))
            V.index_add_(0, (pix[:, None] * D + idx).reshape(-1), torch.einsum("mki,mk->mi", wJc, Jl).reshape(-1))
        V = V.reshape(N, D)
        matched_a = h > 0
        matched_all.append(matched_a)
        if prior is not None:
            mk = matched_a.double()
            h = h + lp * mk
            gl = gl + lp * mk * (logd[a].reshape(-1) - anc[a]).double()
        per.append((h, gl, V.to("cpu", torch.float32) if store_cpu else V.float()))
    Hcc = Hcc.reshape(D, D)

    def solve(lam):
        Sc = Hcc + lam * torch.diag(Hcc.diagonal())
        b = -gc.clone()
        invs = []
        for (h, gl, Vc) in per:
            Vg = Vc.to(dev).double()
            inv = torch.where(h > 0, 1.0 / (h * (1 + lam)).clamp_min(1e-30), torch.zeros_like(h))
            Sc = Sc - Vg.T @ (Vg * inv[:, None])
            b = b + Vg.T @ (inv * gl)
            invs.append(inv)
        A = Sc[:nc, :nc]
        dg = A.diagonal()
        ref = float(dg[dg > 0].mean()) if bool((dg > 0).any()) else 1.0
        A = A + torch.diag(torch.where(dg > 1e-12 * ref, 1e-9 * ref, ref))          # unconstrained params (frame w/o matches) pinned
        try:
            dth = torch.linalg.solve(A, b[:nc])
            if not bool(torch.isfinite(dth).all()):
                raise RuntimeError("non-finite")
        except Exception:                                                            # -> zero step, LM rejects / raises λ
            dth = torch.zeros(nc, device=dev, dtype=torch.float64)
        dth_d = torch.cat([dth, torch.zeros(1, device=dev, dtype=torch.float64)])
        dls = [(-(gl + Vc.to(dev).double() @ dth_d) * inv).float().clamp(-DLMAX, DLMAX) for (h, gl, Vc), inv in zip(per, invs)]
        dp = dth[4:].float().reshape(S - 1, 6)
        return dth[:4].float(), dp[:, :3], dp[:, 3:], torch.stack(dls).reshape(S, H, W)

    matched = torch.stack(matched_all).reshape(S, H, W)
    return solve, dict(n_valid=nval, matched=matched)


def apply_step(k, R, c, logd, dk, dw, dt, dl):
    return k + dk, torch.cat([R[:1], R[1:] @ so3(dw)]), torch.cat([c[:1], c[1:] + dt]), logd + dl


@torch.no_grad()
def lm(k, R, c, logd, mt, tau, steps=1, lam=1e-3, max_tries=6, lam_p=0.0, anchor=None):
    """`steps` LM iterations (damping adapted); lam_p > 0: depth prior ½ λ_p (l − anchor)² on matched pixels (anchor default = logd
    at entry).  -> k, R, c, logd (new), info"""
    anchor = logd.clone() if anchor is None else anchor
    info = dict(E=[], lam=[], tries=[])
    matched = None
    for _ in range(steps):
        solve, st = lm_build(k, R, c, logd, mt, tau, prior=(lam_p, anchor) if lam_p > 0 else None)
        matched = st["matched"] if matched is None else (matched | st["matched"])
        pr = (lam_p, anchor, matched) if lam_p > 0 else None
        E0 = energy(k, R, c, logd, mt, tau, prior=pr)
        if not info["E"]:
            info["E"].append(E0)
        for t in range(max_tries):
            dk, dw, dt, dl = solve(lam)
            k2, R2, c2, l2 = apply_step(k, R, c, logd, dk, dw, dt, dl)
            E1 = energy(k2, R2, c2, l2, mt, tau, prior=pr)
            if E1 < E0:
                lam = max(lam / 3, 1e-7)
                k, R, c, logd = k2, R2, c2, l2
                info["E"].append(E1)
                break
            lam *= 5
        info["lam"].append(lam); info["tries"].append(t + 1)
    info["matched"] = matched
    return k, R, c, logd, info


# ----------------------------------------------------------------------------- per-patch features / baseline
@torch.no_grad()
def patch_features(dl_lm, matched, mt, k, R, c, logd, ps=14):
    """φ (S, P, 4) = [mean Δl over matched pixels (0 if none), log(1+#matches as source), matched fraction, log(1+mean |r| after LM)]"""
    S, H, W = dl_lm.shape
    gh, gw = H // ps, W // ps
    pool = lambda t: t.reshape(S, gh, ps, gw, ps).sum((2, 4)).reshape(S, gh * gw)
    mf = matched.float()
    cnt = pool(mf)
    dmean = pool(dl_lm * mf) / cnt.clamp_min(1)
    N = H * W
    r, qz = geo_r(k, R, c, logd, mt["src"], mt["tgt"], mt["u"])
    mm = r.norm(dim=-1)
    mm = torch.where((qz > 0) & torch.isfinite(mm), mm, torch.full_like(mm, RMAX)).clamp_max(RMAX)
    pix = mt["src"] % N
    pid = (mt["src"] // N) * (gh * gw) + ((pix // W) // ps) * gw + (pix % W) // ps
    nm = torch.zeros(S * gh * gw, device=dl_lm.device).index_add_(0, pid, torch.ones_like(mm))
    rs = torch.zeros(S * gh * gw, device=dl_lm.device).index_add_(0, pid, mm)
    nm, rs = nm.reshape(S, -1), rs.reshape(S, -1)
    return torch.nan_to_num(torch.stack([dmean, torch.log1p(nm), cnt / (ps * ps), torch.log1p(rs / nm.clamp_min(1))], -1), 0.0, 0.0, 0.0)


def plane_to_pixels(abc, H, W, ps=14):
    """abc (S, P, 3) per-patch plane a + b·du + c·dv (du, dv ∈ [-0.5, 0.5)) -> (S, H, W)"""
    S = abc.shape[0]
    gh, gw = H // ps, W // ps
    t = (torch.arange(ps, device=abc.device, dtype=abc.dtype) + 0.5) / ps - 0.5
    A = abc.reshape(S, gh, gw, 3)
    out = A[..., 0, None, None] + A[..., 1, None, None] * t[None, :] + A[..., 2, None, None] * t[:, None]   # (S, gh, gw, ps(v), ps(u))
    return out.permute(0, 1, 3, 2, 4).reshape(S, H, W)


@torch.no_grad()
def harmonic_fill(dl_lm, matched, iters=400, ps=14):
    """non-learned baseline: per-patch mean Δl of matched pixels, unknown patches filled by Jacobi iterations of the Laplace
    equation on the patch grid (known patches fixed), broadcast to the unmatched pixels"""
    S, H, W = dl_lm.shape
    gh, gw = H // ps, W // ps
    mf = matched.float()
    cnt = mf.reshape(S, gh, ps, gw, ps).sum((2, 4))
    known = cnt > 0
    val = (dl_lm * mf).reshape(S, gh, ps, gw, ps).sum((2, 4)) / cnt.clamp_min(1)
    f = val.clone()
    kern = torch.tensor([[0, 1, 0], [1, 0, 1], [0, 1, 0]], device=dl_lm.device, dtype=dl_lm.dtype)[None, None]
    for _ in range(iters):
        num = F.conv2d(F.pad(f[:, None], (1, 1, 1, 1), mode="replicate"), kern)[:, 0]
        f = torch.where(known, val, num / 4)
    fill = f.repeat_interleave(ps, 1).repeat_interleave(ps, 2)
    return torch.where(matched, dl_lm, fill)


# ----------------------------------------------------------------------------- write-back (evaluation)
def rigid_target(rays, k, R, c, k2, R2, c2, logd2, s0):
    """y* (S,H,W,7) = [dir', o'/s0, log d']: dir' = R2 K2⁻¹ K Rᵀ dir, o' = c2 + R2 Rᵀ (o − c)"""
    dr, org = rays[..., :3], rays[..., 3:]
    u = torch.einsum("sji,shwj->shwi", R, dr)
    pa, pb = k[0] * u[..., 0] + k[2] * u[..., 2], k[1] * u[..., 1] + k[3] * u[..., 2]
    us = torch.stack([(pa - k2[2] * u[..., 2]) / k2[0], (pb - k2[3] * u[..., 2]) / k2[1], u[..., 2]], -1)
    dir_t = torch.einsum("sij,shwj->shwi", R2, us)
    org_t = c2[:, None, None] + torch.einsum("sij,sjk,shwk->shwi", R2, R.transpose(1, 2), org - c[:, None, None])
    return torch.cat([dir_t, org_t / s0, logd2[..., None]], -1)


def lift(m, z, rope, y_t, s0, H, W, cg=20, chunk=2):
    """CGLS write into PATCH tokens: min ‖J Δξ − (y* − y(z))‖² through the frozen ray + depth decoders.  -> z (new), mean rel. residual"""
    from torch.nn.attention import sdpa_kernel, SDPBackend
    ps = m.patch_start_idx
    S = z.shape[0]
    z = z.clone()
    rels = []

    def yv(zz, rj):
        pr = m._decode(zz, H, W, 1, zz.shape[0], rj)
        r, d = pr["rays"][0].float(), pr["depth"][0, ..., 0].float()
        return torch.cat([r[..., :3], r[..., 3:] / s0, d.clamp_min(1e-6).log()[..., None]], -1)

    for j in range(0, S, chunk):
        zj, rj = z[j:j + chunk], rope[j:j + chunk]
        sp = zj[:, :ps]
        f = lambda zp: yv(torch.cat([sp, zp], 1), rj)
        with sdpa_kernel(SDPBackend.MATH), torch.autocast("cuda", enabled=False):
            y0, vjp = torch.func.vjp(f, zj[:, ps:])
            res = (y_t[j:j + chunk] - y0).detach(); rs0 = float((res * res).sum())
            dz = torch.zeros_like(zj[:, ps:])
            (s,) = vjp(res); pdir = s.clone(); gam = float((s * s).sum())
            for _ in range(cg):
                _, q = torch.func.jvp(f, (zj[:, ps:],), (pdir,))
                al = gam / max(float((q * q).sum()), 1e-30)
                dz = dz + al * pdir; res = res - al * q
                (s,) = vjp(res)
                gn = float((s * s).sum()); pdir = s + (gn / max(gam, 1e-30)) * pdir; gam = gn
        z[j:j + chunk, ps:] = zj[:, ps:] + dz.detach()
        rels.append((float((res * res).sum()) / max(rs0, 1e-30)) ** 0.5)
        del vjp
    return z, sum(rels) / len(rels)
