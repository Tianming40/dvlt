#!/usr/bin/env python3
"""Explicit BA control: optimise EXPLICIT cameras and per-pixel depth (no tokens, no decoder) with the RoMa reprojection energy,
starting from DVLT K16.  Separates "is the energy / observation good enough" from "can the residual be written into tokens".

Variables: shared fx fy cx cy, pose of every frame (frame 0 fixed), log z-depth of every pixel (504x336x27).
Start: pinhole cameras fitted to DVLT's rays (shared intrinsics = median), z-depth = DVLT points in those cameras.
Matches: RoMa-only selection (overlap > 0.5, forward-backward < 1 px, RoMa std < 0.5 px, pair overlap >= 5 %); 20 % of the frame
pairs held out.  E = mean Huber(sqrt(r^T (Sigma + 0.2^2 I)^-1 r), delta 2), r in px, random subset of matches per iteration.
Observations: 'roma' or 'gt' (same points and weights, target = GT projection; upper bound).  GT only scores.
  python reproj_loop/explicit_ba.py -> out/reproj_loop/explicit_ba/{summary.txt, traj.json}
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

S = 27


def dvlt_geometry(K=16):
    P = Probe("nvidia/dvlt", max_frames=S)
    frames = load_sequence(f"{SC}/probe_input")[1][:S]
    images = preprocess_images(frames, img_size=P.img_size, patch_size=14, device=P.acc.device)[DataField.IMAGES]
    with torch.no_grad():
        x, rope, (B, S_, _, _) = P.init_state(images)
        x = x.float(); ts = torch.linspace(0, 1, K).tolist()
        for k in range(K):
            x = P.m._interval_step(x, ts[k], ts[k + 1] if k < K - 1 else 1.0, rope, B, S_).float()
        ds, rs = [], []
        for j in range(0, S, 4):
            pr = P.m._decode(x[j:j + 4], H, W, 1, len(x[j:j + 4]), rope[j:j + 4])
            ds.append(pr["depth"][0, ..., 0].float()); rs.append(pr["rays"][0].float())
    return torch.cat(ds), torch.cat(rs)


def load_matches(min_ov=0.5, max_cyc=1.0, max_std=0.5, min_pair=0.05, seed=0):
    yy, xx = torch.meshgrid(torch.arange(H, device=DEV) + 0.5, torch.arange(W, device=DEV) + 0.5, indexing="ij")
    grid = torch.stack([xx, yy], -1).reshape(-1, 2)
    rng = np.random.default_rng(seed)
    cols = {k: [] for k in ("src", "tgt", "u", "W", "ug", "held", "pair")}
    npair = 0
    for i in range(S):
        for j in range(i + 1, S):
            q = np.load(f"{SC}/roma/pair_{i:03d}_{j:03d}.npz")
            D = {z: {k: torch.from_numpy(q[f"{k}_{z}"]).to(DEV).float() for k in ("u", "ov", "prec", "ugt")} for z in ("ab", "ba")}
            held = rng.random() < 0.2                              # both directions of a frame pair together
            for z, zz, s, t in (("ab", "ba", i, j), ("ba", "ab", j, i)):
                a = D[z]; u = a["u"].reshape(-1, 2); ov = a["ov"].reshape(-1); p = a["prec"].reshape(-1, 3)
                if float((ov > 0.5).float().mean()) < min_pair:
                    continue
                det = (p[:, 0] * p[:, 2] - p[:, 1] ** 2).clamp_min(1e-12)
                cyc = (bil(D[zz]["u"].permute(2, 0, 1), u) - grid).norm(dim=-1)
                idx = ((ov > min_ov) & (cyc < max_cyc) & (det ** -0.25 < max_std)).nonzero()[:, 0]
                if len(idx) < 100:
                    continue
                # covariance + systematic floor -> Cholesky factor of the inverse
                c = torch.stack([torch.stack([p[idx, 2], -p[idx, 1]], -1), torch.stack([-p[idx, 1], p[idx, 0]], -1)], -2) / det[idx][:, None, None]
                c = c + 0.04 * torch.eye(2, device=DEV)
                L = torch.linalg.cholesky(torch.linalg.inv(c).double() + 1e-9 * torch.eye(2, device=DEV).double()).float()
                cols["src"].append(s * H * W + idx); cols["tgt"].append(torch.full_like(idx, t)); cols["u"].append(u[idx])
                cols["W"].append(torch.stack([L[:, 0, 0], L[:, 1, 0], L[:, 1, 1]], -1)); cols["ug"].append(a["ugt"].reshape(-1, 2)[idx])
                cols["held"].append(torch.full_like(idx, int(held)).bool()); cols["pair"].append(torch.full_like(idx, npair)); npair += 1
    return {k: torch.cat(v) for k, v in cols.items()}, npair


def so3(w):
    """exp map (n,3) -> (n,3,3)"""
    z = torch.zeros_like(w[:, 0])
    return torch.linalg.matrix_exp(torch.stack([torch.stack([z, -w[:, 2], w[:, 1]], -1), torch.stack([w[:, 2], z, -w[:, 0]], -1),
                                                torch.stack([-w[:, 1], w[:, 0], z], -1)], -2))


def rq_cameras(A):
    """A (S,3,3) ~ K R^T (world -> pixel direction) -> K (S,4: fx fy cx cy), R c2w (S,3,3)"""
    Ks, Rs = [], []
    for a in A.double().cpu().numpy():
        q, r = np.linalg.qr(np.flipud(a).T)
        K = np.flipud(np.fliplr(r.T)); Rt = np.flipud(q.T)
        D = np.diag(np.sign(np.diag(K))); K, Rt = K @ D, D @ Rt
        if np.linalg.det(Rt) < 0:
            Rt = -Rt
        K = K / K[2, 2]
        Ks.append([K[0, 0], K[1, 1], K[0, 2], K[1, 2]]); Rs.append(Rt.T)
    return torch.tensor(np.array(Ks), dtype=torch.float32, device=DEV), torch.tensor(np.array(Rs), dtype=torch.float32, device=DEV)


class Geo:
    def __init__(self, k4, R, c, logz):
        self.k0, self.R0, self.c0, self.l0 = k4, R, c, logz.reshape(-1)
        self.ext = float((c - c.mean(0)).norm(dim=-1).mean())
        self.dk = torch.zeros(4, device=DEV, requires_grad=True)
        self.w = torch.zeros(S - 1, 3, device=DEV, requires_grad=True)
        self.t = torch.zeros(S - 1, 3, device=DEV, requires_grad=True)
        self.l = self.l0.clone().requires_grad_(True)

    def cams(self):
        k = torch.cat([self.k0[:2] * self.dk[:2].exp(), self.k0[2:] + self.dk[2:] * 100])
        R = torch.cat([self.R0[:1], self.R0[1:] @ so3(self.w)])
        c = torch.cat([self.c0[:1], self.c0[1:] + self.t * self.ext])
        return k, R, c

    def residual(self, M, sel, obs):
        k, R, c = self.cams()
        src, tgt = M["src"][sel], M["tgt"][sel]
        fs, pix = src // (H * W), src % (H * W)
        x, y = (pix % W) + 0.5, (pix // W) + 0.5
        z = self.l[src].exp()
        X = torch.stack([(x - k[2]) / k[0] * z, (y - k[3]) / k[1] * z, z], -1)
        X = (R[fs] @ X[..., None])[..., 0] + c[fs] - c[tgt]
        q = (R[tgt].transpose(1, 2) @ X[..., None])[..., 0]
        zc = q[:, 2].clamp_min(1e-3)
        return torch.stack([k[0] * q[:, 0] / zc + k[2], k[1] * q[:, 1] / zc + k[3]], -1) - M[obs][sel]


def huber(r, Wm):
    # |L^T r| with L L^T = weight
    a = torch.stack([Wm[:, 0] * r[:, 0] + Wm[:, 1] * r[:, 1], Wm[:, 2] * r[:, 1]], -1)
    m = (a ** 2).sum(-1).clamp_min(1e-12).sqrt()
    return torch.where(m < 2, 0.5 * m ** 2, 2 * (m - 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=f"{ROOT}/out/reproj_loop/explicit_ba")
    ap.add_argument("--iters", type=int, default=1500)
    ap.add_argument("--only", default=None, help="run one configuration (exact name) and save its geometry to geometry.npz")
    ap.add_argument("--batch", type=int, default=3_000_000)
    ap.add_argument("--start-K", type=int, default=16, help="start geometry = DVLT after K steps of its own schedule (0 = decode z0)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    d, rays = dvlt_geometry(a.start_K)
    print(f"start geometry: DVLT K{a.start_K}", flush=True)
    torch.cuda.empty_cache()
    M, npair = load_matches()
    has = torch.isfinite(M["ug"]).all(-1)
    train = ((~M["held"]) & has).nonzero()[:, 0]                  # same points for both observation types
    test = (M["held"] & has).nonzero()[:, 0]
    nsrc = torch.zeros(S * H * W, device=DEV).index_add_(0, M["src"][train], torch.ones(len(train), device=DEV)).reshape(S, H, W)

    z = np.load(f"{SC}/gt.npz"); meta = np.load(f"{SC}/roma/meta.npz")
    Kg = meta["K"]; kg = torch.tensor([Kg[0, 0], Kg[1, 1], Kg[0, 2], Kg[1, 2]], dtype=torch.float32, device=DEV)
    c2w = torch.from_numpy(meta["c2w"]).double(); c2w = (torch.linalg.inv(c2w[0])[None] @ c2w).float().to(DEV)
    gd = F.interpolate(torch.from_numpy(z["depth"])[:, None].to(DEV), size=(H, W), mode="nearest")[:, 0]
    valid = gd > 0

    A, c, fe, _ = fit_cameras(rays)
    k4, R = rq_cameras(A)
    k4 = k4.median(0).values
    pts = rays[..., 3:] + rays[..., :3] * d[..., None]
    zc = torch.einsum("sji,shwj->shwi", R, pts - c[:, None, None])[..., 2].clamp_min(1e-4)
    head = [f"{npair} directed pairs, {len(M['src']) / 1e6:.1f}M matches, train {len(train) / 1e6:.1f}M, held-out pairs {len(test) / 1e6:.1f}M | pixels with >= 1 "
            f"train match {float((nsrc > 0).float().mean()):.0%} | camera fit error {fe:.2f} px | start fx fy cx cy {[round(float(v), 2) for v in k4]} (GT {[round(float(v), 2) for v in kg]})"]
    print(head[0], flush=True)

    @torch.no_grad()
    def metrics(G, obs):
        k, Rm, cm = G.cams()
        dep = G.l.exp().reshape(S, H, W)
        s = (gd[valid] / dep[valid]).median()
        e = (dep * s - gd).abs() / gd.clamp_min(1e-6)
        con, unc = valid & (nsrc > 0), valid & (nsrc == 0)
        # rotation error of all relative rotations (gauge-free)
        rel = lambda X: torch.einsum("aji,bjk->abik", X, X)
        E = torch.einsum("abji,abjk->abik", rel(Rm), rel(c2w[:, :3, :3]))
        ang = torch.rad2deg(torch.acos(((E.diagonal(dim1=2, dim2=3).sum(-1) - 1) / 2).clamp(-1, 1)))
        o = {}
        for n, sel in (("train", train), ("test", test)):
            sb = sel[torch.randperm(len(sel), device=DEV)[:2_000_000]]
            r = G.residual(M, sb, "u"); rg = G.residual(M, sb, "ug")
            o[f"{n}_med"] = float(r.norm(dim=-1).median()); o[f"{n}_E"] = float(huber(r, M["W"][sb]).mean())
            o[f"{n}_true"] = float(rg.norm(dim=-1).median())
        return dict(absrel=float(e[valid].mean()), absrel_con=float(e[con].mean()), absrel_unc=float(e[unc].mean()),
                    ate=float(sim3_ate(cm, c2w[:, :3, 3])), rot=float(ang[~torch.eye(S, device=DEV).bool()].mean()), k=[float(v) for v in k], **o)

    fmt = lambda m: (f"AbsRel {m['absrel']:.4f} (constrained px {m['absrel_con']:.4f}, others {m['absrel_unc']:.4f}) ATE {m['ate']:.4f} rot {m['rot']:.3f}deg | "
                     f"residual train {m['train_med']:.2f} held-out {m['test_med']:.2f} | true error held-out {m['test_true']:.2f} px | fx {m['k'][0]:.1f}")
    runs = [("cams only", "u", ("w", "t", "dk"), None), ("cams only, GT intrinsics fixed", "u", ("w", "t"), "gt"), ("depth only", "u", ("l",), None),
            ("cams + depth", "u", ("w", "t", "dk", "l"), None), ("cams + depth, GT intrinsics fixed", "u", ("w", "t", "l"), "gt"),
            ("cams + depth, GT matches", "ug", ("w", "t", "dk", "l"), None)]
    lr = dict(w=1e-3, t=1e-3, dk=1e-3, l=3e-3)
    res, L = {}, list(head)
    if a.only:
        runs = [r for r in runs if r[0] == a.only]
        assert runs
    for name, obs, var, kk in runs:
        torch.manual_seed(0)
        G = Geo(kg if kk else k4, R, c, zc.log())
        m0 = metrics(G, obs); traj = [dict(it=0, **m0)]
        opt = torch.optim.Adam([dict(params=[getattr(G, v)], lr=lr[v]) for v in var])
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.iters)
        t0 = time.time()
        for it in range(1, a.iters + 1):
            sb = train[torch.randint(len(train), (a.batch,), device=DEV)]
            E = huber(G.residual(M, sb, obs), M["W"][sb]).mean()
            opt.zero_grad(); E.backward(); opt.step(); sch.step()
            if it % 100 == 0:
                traj.append(dict(it=it, **metrics(G, obs)))
        res[name] = traj
        L += [f"== {name} ({time.time() - t0:.0f}s)", "   start " + fmt(traj[0]), "   end   " + fmt(traj[-1])]
        print("\n".join(L[-3:]), flush=True)
        if a.only:
            with torch.no_grad():
                held = M["held"] & has
                cnt = torch.bincount(M["pair"][held]); pid = int(cnt.argmax())          # held-out pair with the most matches
                sel = (held & (M["pair"] == pid)).nonzero()[:, 0]
                G0 = Geo(kg if kk else k4, R, c, zc.log())
                sv = dict(src=(M["src"][sel]).cpu().numpy(), tgt=int(M["tgt"][sel[0]]), u=M["u"][sel].cpu().numpy(),
                          r0=G0.residual(M, sel, "u").cpu().numpy(), r1=G.residual(M, sel, "u").cpu().numpy())
                for n, g in (("0", G0), ("1", G)):
                    k_, R_, c_ = g.cams()
                    sv.update({f"k{n}": k_.cpu().numpy(), f"R{n}": R_.cpu().numpy(), f"c{n}": c_.cpu().numpy(), f"z{n}": g.l.exp().reshape(S, H, W).cpu().numpy()})
                np.savez(f"{a.out}/geometry.npz", gd=gd.cpu().numpy(), gt_c2w=c2w.cpu().numpy(), nsrc=nsrc.cpu().numpy().astype(np.int16), **sv)
            print("\n".join(L), flush=True)
            return
        json.dump(res, open(f"{a.out}/traj.json", "w"))
    open(f"{a.out}/summary.txt", "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
