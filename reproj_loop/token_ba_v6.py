#!/usr/bin/env python3
"""Token BA v6 = explicit-BA residual with ONE RIGID CAMERA PER FRAME EXTRACTED DIFFERENTIABLY from the current rays (user,
2026-11-27: v4 is a BA with 864 small patch cameras per frame and no rig constraint -> make the rig rigid).
Per frame f, from the decoded rays (all differentiable, nothing detached):
  A_f = DLT of the unit directions (smallest eigenvector of M^T M, every 6th pixel, as energy_check.fit_cameras)
  K_f, R_f = RQ of A_f  (shared K = mean over frames of fx fy cx cy),   c_f = mean_p o_f(p)
Residual (as explicit_ba.py):  X = c_a + d_a(p) R_a K^-1 (x+0.5, y+0.5, 1)^T,  q = R_b^T (X - c_b),  r = K pi(q) - u.
=> a single pixel's ray direction / origin no longer enters X or the projection except through the frame's camera fit: the token
gradient can only ask for (i) a change of a whole frame camera (R, c, K) or (ii) a change of a pixel's depth.
Exclusion: q_z <= tau, |r| > r_max (acceptance counts only q_z exclusions).  Optional v3 ray terms (default 0).
Evaluation metrics as in v2-v5 (rigid detached form).

v4 description:
Token BA v4 = PATCH-LOCAL camera of b (v1's ray form) + clean exclusion, optionally + v3's ray-bundle terms.

Idea (user, 2026-11-27): DVLT is "one small pinhole per patch" - use it as such instead of fitting a rigid camera.  For a match
(a, p) -> (b, u):  X = o_a(p) + d_a(p) v_a(p);   o_bar = Bil(o_b, u) (= origin of the patch containing u), v_bar = Bil(v_b, u)
(direction at the exact pixel u);  r = pi(A_b (X - o_bar)) - pi(A_b v_bar), A_b = DLT of b's directions (detached) only converts
the small angle between (X - o_bar) and v_bar into pixels (its fit error cancels in the difference).  Gradient flows into BOTH
sides (a's point, b's local origin / direction).  Excluded: depth of X along b's local ray (X - o_bar).v_bar/|v_bar| <= tau, or
q_z <= 0 (no clamp-blow-up: v1's failure).  --w-origin / --w-dir (default 0) add v3's ray-bundle terms.
Evaluation metrics (train/test/true residual, ATE, rotation) are computed with the RIGID-camera form of v2/v3 so all versions
are comparable; the patch-local residual is logged in addition (*_ray).

v3 description:
Token BA v3 = v2 + RAY-BUNDLE terms that make each frame's rays ONE pinhole camera (frozen DVLT, no training).

Motivation (README "Why token BA does not behave like BA"): DVLT's rays are one small pinhole per patch; a token gradient can
fit training matches by moving single patches' start points / directions instead of the frame camera.  v3 adds, per frame f,
terms that are INVARIANT to a rigid motion / intrinsics change of the whole frame and only penalise disagreement between patches:
  E_origin = mean_p |o(p) - mean_p o(p)|^2                      (origins aggregate into one centre; mean not detached)
  E_dir    = lambda_min(M^T M) / rows                           (DLT algebraic residual of the frame's directions; eigenvalue
                                                                  gradient is stable, no eigenvector needed)
  E = E_reproj + w_o * E_r0 * E_origin / E_origin0 + w_d * E_r0 * E_dir / E_dir0     (normalised at the first injection, so
      w = 1 means "as large as the reprojection energy at the start"); acceptance uses the total E (+ excluded count).
Everything else exactly as v2.

v2 description:
Token BA v2: write the RoMa reprojection residual into DVLT's TOKENS inside the loop (frozen DVLT, no training).

Differences to v1 (token_ba.py) - ONLY the energy and the camera; update rule, step size, schedule are unchanged:
  camera  : per inner iteration, from the CURRENT rays, the same fit as explicit_ba.py: DLT -> RQ, shared intrinsics
            K = median over frames, centre c_b = mean ray origin of b; DETACHED, kept fixed for gradient + acceptance test.
  residual: X = o_a + d_a v_a (DVLT rays of the SOURCE frame, differentiable) ; q = R_b^T (X - c_b) ;
            u_hat = K pi(q) ; r = u_hat - u   (target = RoMa observation itself, as in explicit_ba.py)
  validity: matches with q_z <= tau (behind / too close to camera b) are EXCLUDED (no clamp-blow-up); E = mean Huber over
            the valid matches only; the excluded count is logged.
  accept  : same batch, same cameras: E1 < E0 AND excluded count not increased (no "pushing points behind the camera").
  check   : finite-difference gradient check at the first injection (random and gradient direction), logged.

Schedule: original DVLT schedule (K16 / K64). From loop step --start on, at every step k:
  z <- DVLT step k(z) -> decode, snapshot 'before'
  repeat --inner times: cameras from current rays; g = dE/dz through the decoder (dE/d depth, rays first, then frame
       chunks through the decoder); z_try = z - eta |z| g/|g|; accept (see above), else halve eta (<= --tries)
  -> decode, snapshot 'after'.   --start K = inject only after the last loop step (no loop afterwards).
Modes: none (only snapshots) | roma | gtm (same points, target = GT projection) | random (random direction, fixed
relative step --eta-random, no acceptance test).
  python reproj_loop/token_ba_v4.py --K 16 --modes roma --start 16 --tag _start16 [--w-origin 1 --w-dir 1 --tag _start16_rayterms]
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

S = 27


def rigid_cameras_diff(rays, st=1):
    """differentiable: rays (S,H,W,6) -> k (4,) shared [fx fy cx cy], R (S,3,3) camera-to-world, c (S,3); DVLT corner pixels.
    The DLT normal matrix M^T M is accumulated in closed form over ALL pixels (st=1), so the camera gradient reaches every pixel."""
    Sf = rays.shape[0]
    yy, xx = torch.meshgrid(torch.arange(0, H, st, device=rays.device) + 0.5, torch.arange(0, W, st, device=rays.device) + 0.5, indexing="ij")
    d = rays[:, ::st, ::st, :3].reshape(Sf, -1, 3).double()
    d = d / d.norm(dim=-1, keepdim=True)
    un, vn = (xx.reshape(-1) * 2 / W - 1).double(), (yy.reshape(-1) * 2 / H - 1).double()
    # rows [d, 0, -un d] and [0, d, -vn d]  ->  M^T M in 3x3 blocks
    DD = torch.einsum("sni,snj->sij", d, d)
    DU = torch.einsum("n,sni,snj->sij", un, d, d); DV = torch.einsum("n,sni,snj->sij", vn, d, d)
    DW = torch.einsum("n,sni,snj->sij", un ** 2 + vn ** 2, d, d)
    Z = torch.zeros_like(DD)
    MtM = torch.cat([torch.cat([DD, Z, -DU], -1), torch.cat([Z, DD, -DV], -1), torch.cat([-DU, -DV, DW], -1)], -2)
    V = torch.linalg.eigh(MtM)[1][..., 0].reshape(Sf, 3, 3)
    T = torch.tensor([[W / 2, 0, W / 2], [0, H / 2, H / 2], [0, 0, 1.0]], device=rays.device, dtype=torch.float64)
    A = T @ V
    sg = torch.sign(torch.einsum("sj,snj->sn", A[:, 2], d).median(1).values).detach()
    A = A * sg[:, None, None]                                                # A ~ K R^T  (world direction -> pixel)
    # RQ via QR of the flipped transpose (same as explicit_ba.rq_cameras, batched, differentiable)
    q, r = torch.linalg.qr(A.flip(-2).transpose(-1, -2))
    K = r.transpose(-1, -2).flip(-2).flip(-1); Rt = q.transpose(-1, -2).flip(-2)
    Dg = torch.sign(torch.diagonal(K, dim1=-2, dim2=-1)).detach()
    K = K * Dg[:, None, :]; Rt = Dg[:, :, None] * Rt
    det = torch.sign(torch.linalg.det(Rt)).detach()
    Rt = Rt * det[:, None, None]
    K = K / K[:, 2:3, 2:3]
    k = torch.stack([K[:, 0, 0], K[:, 1, 1], K[:, 0, 2], K[:, 1, 2]], -1).mean(0)
    c = rays[..., 3:].reshape(Sf, -1, 3).mean(1)
    return k.float(), Rt.transpose(-1, -2).float(), c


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
    def __init__(self, tau, w_o=1.0, w_d=1.0, r_max=None):
        self.w_o, self.w_d, self.norm, self.r_max = w_o, w_d, None, r_max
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
        nex_geo = 0                                                           # exclusions by geometry only (behind / too close)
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
            nex_geo += int((~v).sum())
            z1 = torch.where(v, q1[:, 2], torch.ones_like(q1[:, 2])); z2 = torch.where(v, q2[:, 2], torch.ones_like(q2[:, 2]))
            r_t = q1[:, :2] / z1[:, None] - q2[:, :2] / z2[:, None]
            if self.r_max is not None:                                        # near-plane points project to "infinity"
                v = v & (r_t.detach().norm(dim=-1) < self.r_max)
            r_t = torch.where(v[:, None], r_t, torch.zeros_like(r_t))
            r = r.index_put((m,), r_t); valid = valid.index_put((m,), v)
        self.last_nex_geo = nex_geo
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

    def residual_rigid_diff(self, d, rays, sel, obs):
        """v6: rigid per-frame cameras extracted differentiably from the rays -> r (n,2) px, valid (n,)"""
        k, R, c = rigid_cameras_diff(rays)
        M = self.M
        src, tgt = M["src"][sel], M["tgt"][sel]
        fs, pix = src // (H * W), src % (H * W)
        x, y = (pix % W) + 0.5, (pix // W) + 0.5
        z = d.reshape(-1)[src]
        Xc = torch.stack([(x - k[2]) / k[0] * z, (y - k[3]) / k[1] * z, z], -1)          # in a's camera, z-depth = DVLT depth
        X = torch.einsum("nij,nj->ni", R[fs], Xc) + c[fs]
        q = torch.einsum("nji,nj->ni", R[tgt], X - c[tgt])
        v = q[:, 2] > self.tau
        self.last_nex_geo = int((~v).sum())
        qz = torch.where(v, q[:, 2], torch.ones_like(q[:, 2]))
        r = torch.stack([k[0] * q[:, 0] / qz + k[2], k[1] * q[:, 1] / qz + k[3]], -1) - M[obs][sel]
        if self.r_max is not None:
            v = v & (r.detach().norm(dim=-1) < self.r_max)
        r = torch.where(v[:, None], r, torch.zeros_like(r))
        return r, v

    def energy(self, d, rays, cam, sel, obs, parts=False):
        r, valid = self.residual_rigid_diff(d, rays, sel, obs)
        e_r = huber(r, self.M["W"][sel])[valid].mean()
        e_o, e_d = self.ray_terms(rays)
        if self.norm is None:                                               # first injection: fix the normalisation
            self.norm = dict(r0=float(e_r), o0=float(e_o), d0=float(e_d))
            print(f"normalisation at first injection: E_reproj {self.norm['r0']:.3f}, E_origin {self.norm['o0']:.3e}, E_dir {self.norm['d0']:.3e}", flush=True)
        n = self.norm
        E = e_r + self.w_o * n["r0"] * e_o / max(n["o0"], 1e-30) + self.w_d * n["r0"] * e_d / max(n["d0"], 1e-30)
        # count for the acceptance rule: only geometric exclusions ("pushed behind / onto camera b"), not the |r| > r_max cap
        nex = self.last_nex_geo if self.r_max is not None else int((~valid).sum())
        if parts:
            return E, nex, dict(reproj=float(e_r), origin=float(e_o), dir=float(e_d), excl_all=int((~valid).sum()))
        return E, nex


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
    ap.add_argument("--tau", type=float, default=0.01, help="matches with q_z <= tau (scene units) are excluded")
    ap.add_argument("--r-max", type=float, default=None, help="also exclude matches whose patch-local residual exceeds this [px]")
    ap.add_argument("--w-origin", type=float, default=0.0)
    ap.add_argument("--w-dir", type=float, default=0.0)
    ap.add_argument("--chunk", type=int, default=3, help="frames per decoder backward chunk")
    ap.add_argument("--save-maps", type=int, nargs="*", default=[4, 8, 16])
    ap.add_argument("--out", default=f"{ROOT}/out/reproj_loop/token_ba_v6")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    out = f"{a.out}/K{a.K}{a.tag}"
    os.makedirs(out, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    sc = Scene(a.tau, a.w_origin, a.w_dir, a.r_max)
    print(f"{sc.npair} directed pairs | train {len(sc.train) / 1e6:.1f}M, held-out {len(sc.test) / 1e6:.1f}M matches | pixels with a training match "
          f"{float((sc.nsrc > 0).float().mean()):.0%} | tau {a.tau} | r_max {a.r_max} | w_origin {a.w_origin} w_dir {a.w_dir}", flush=True)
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

    def grad_tokens(x, rope, d, rays, cam, sel, obs):
        """dE/dx exactly, without holding the decoder graph of all frames"""
        dl = d.detach().requires_grad_(True); rl = rays.detach().requires_grad_(True)
        E, nex = sc.energy(dl, rl, cam, sel, obs)
        gd, gr = torch.autograd.grad(E, (dl, rl))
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
            rr, vr = sc.residual_rigid_diff(d, rays, sb, "u")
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

    res = {}
    for mode in a.modes:
        torch.manual_seed(0); sc.norm = None
        x, rope, (B, S_, _, _) = P.init_state(images)
        x = x.float(); ts = torch.linspace(0, 1, a.K).tolist()
        log, maps, t0 = [], {}, time.time()
        checked = False
        for k in range(1, a.K + 1):
            with torch.no_grad():
                x = P.m._interval_step(x, ts[k - 1], ts[k] if k < a.K else 1.0, rope, B, S_).float()
                d, rays = decode(x, rope)
            rec = dict(step=k, before=snapshot(x, d, rays))
            if k in a.save_maps and mode in ("roma", "none"):
                maps[f"before_{k}_depth"] = d.half().cpu().numpy(); maps[f"before_{k}_rays"] = rays.half().cpu().numpy()
            if mode != "none" and k >= a.start:
                info = []
                obs = "ug" if mode == "gtm" else "u"
                for it in range(a.inner):
                    cam = cameras(rays)[0]
                    sb = sc.train[torch.randint(len(sc.train), (a.batch,), device=DEV)]
                    E0, nex0, g = grad_tokens(x, rope, d, rays, cam, sb, obs)
                    gn = float(g.norm()); zn = float(x.norm())
                    if not checked and mode != "random":
                        rec["grad_check"] = grad_check(x, rope, cam, sb, obs, g); checked = True
                        print(f"[{mode}] gradient check step {k}: " + " | ".join(
                            f"{n} fd {v['fd']:.4g} analytic {v['analytic']:.4g}" for n, v in rec["grad_check"].items()), flush=True)
                    if mode == "random":
                        g = torch.randn_like(g); gn_r = float(g.norm())
                        x = x - a.eta_random * zn * g / gn_r
                        with torch.no_grad():
                            d, rays = decode(x, rope)
                        info.append(dict(E0=E0, E1=float("nan"), excl0=nex0, excl1=-1, eta=a.eta_random, tries=1, gnorm=gn)); continue
                    eta, acc = a.eta, False
                    for tr in range(a.tries):
                        xt = x - eta * zn * g / max(gn, 1e-12)
                        with torch.no_grad():
                            dt, rt = decode(xt, rope)
                            E1, nex1, p1 = sc.energy(dt, rt, cam, sb, obs, parts=True); E1 = float(E1)
                        if E1 < E0 and nex1 <= nex0:
                            acc = True; break
                        eta *= 0.5
                    info.append(dict(E0=E0, E1=E1, parts1=p1, excl0=nex0, excl1=nex1, eta=eta if acc else 0.0, tries=tr + 1, gnorm=gn))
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
            f = lambda m: (f"E {m['train_E']:.2f} res {m['train_med']:.2f}/{m['test_med']:.2f} true {m['true_med']:.2f} excl {m['train_excl']:.1e} "
                           f"AbsRel {m['absrel']:.4f} ({m['absrel_con']:.4f}/{m['absrel_unc']:.4f}) ATE {m['ate']:.4f} rot {m['rot']:.3f} "
                           f"| origin spread {m['origin_spread']:.4f} fit {m['fit_err']:.2f}px | ray-form res {m['train_med_ray']:.2f}/{m['test_med_ray']:.2f} excl {m['train_excl_ray']:.1e}")
            msg = f"[{mode}] step {k:2d} before: {f(b)}"
            if af:
                msg += f" | after: {f(af)} | eta {['%.4f' % i['eta'] for i in rec['inner']]}"
            print(msg + f" ({time.time() - t0:.0f}s)", flush=True)
        res[mode] = log
        if maps:
            np.savez(f"{out}/maps_{mode}.npz", **maps)
        json.dump(dict(args=vars(a), res=res), open(f"{out}/log.json", "w"), indent=1)


if __name__ == "__main__":
    main()
