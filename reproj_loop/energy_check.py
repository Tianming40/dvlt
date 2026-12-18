#!/usr/bin/env python3
"""Step 0: does the RoMa reprojection energy separate good from bad geometry?  Scores only - no optimisation, no training.

Geometries: GT; DVLT (fp32) after K = 8/16/32/64 (own schedule each); every step of K16 and selected steps of K64;
hybrids at K16 (DVLT depth + GT cameras, GT depth + DVLT cameras; one global scale).
Residual of a directed pair a->b at every pixel centre u_a of a with match u_b (DVLT pixels, corner convention):
  fit : pi_b(X_a) - u_b, camera of b fitted (DLT) to DVLT's rays of b, centre = mean ray origin
  ray : pi_b(X_a - o_b(u_b)) - pi_b(v_b(u_b)): compares with DVLT's OWN ray at u_b; the fitted matrix only converts the
        small difference to pixels, so its fit error cancels (pixel version of the angular residual)  [main form]
Point set identical for all geometries, chosen WITHOUT looking at any geometry's residual: overlap > 0.5, forward-backward
RoMa error < 2 px, directed pairs with RoMa overlap fraction >= 0.2, GT depth present.
'clean' subset (diagnostic, uses GT): GT-visible and RoMa within 1 px of the GT match.
Scores: median |r|, mean of min(|r|, 20), fraction < 1 px, Huber energy of sqrt(r^T P r) (delta 2).

  python reproj_loop/energy_check.py              -> out/reproj_loop/energy_check/{summary.txt,energy.json,energy.png}
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from dvlt_probe import Probe, sim3_ate  # noqa: E402
from dvlt.util.preprocess import load_sequence, preprocess_images  # noqa: E402
from dvlt.common.constants import DataField  # noqa: E402

SC = f"{ROOT}/out/data/gt_00777c41d4_s10"
W, H = 504, 336
DEV = "cuda"
CAP = 20.0


def bil(x, u):
    """x (C,H,W), u (N,2) corner-convention DVLT pixels -> (N,C)"""
    g = torch.stack([u[:, 0] / W * 2 - 1, u[:, 1] / H * 2 - 1], -1)[None, :, None]
    return F.grid_sample(x[None], g, mode="bilinear", align_corners=False, padding_mode="border")[0, :, :, 0].T


def fit_cameras(rays):
    """rays (S,H,W,6) -> A (S,3,3) with A (X - c) ~ (u,v,1), c (S,3), median fit error in px"""
    S = rays.shape[0]
    st = 6
    yy, xx = torch.meshgrid(torch.arange(0, H, st, device=DEV) + 0.5, torch.arange(0, W, st, device=DEV) + 0.5, indexing="ij")
    uv = torch.stack([xx, yy], -1).reshape(-1, 2).double()
    d = rays[:, ::st, ::st, :3].reshape(S, -1, 3).double()
    d = d / d.norm(dim=-1, keepdim=True)
    un, vn = uv[:, 0] * 2 / W - 1, uv[:, 1] * 2 / H - 1
    z = torch.zeros_like(d)
    M = torch.cat([torch.cat([d, z, -un[None, :, None] * d], -1), torch.cat([z, d, -vn[None, :, None] * d], -1)], 1)
    V = torch.linalg.eigh(M.transpose(1, 2) @ M)[1][..., 0].reshape(S, 3, 3)
    T = torch.tensor([[W / 2, 0, W / 2], [0, H / 2, H / 2], [0, 0, 1.0]], device=DEV, dtype=torch.float64)
    A = T @ V
    sg = torch.sign(torch.einsum("sj,snj->sn", A[:, 2], d).median(1).values)
    A = A * sg[:, None, None]
    q = torch.einsum("sij,snj->sni", A, d)
    err = (q[..., :2] / q[..., 2:] - uv).norm(dim=-1)
    c = rays[..., 3:].reshape(S, -1, 3).mean(1)
    # intrinsics of the fit (RQ) for the log
    Kf = []
    for s in range(S):
        Ai = A[s]
        Q, R = torch.linalg.qr(torch.linalg.inv(Ai))
        K = torch.linalg.inv(R); K = K / K[2, 2]
        Kf.append(torch.stack([K[0, 0].abs(), K[1, 1].abs(), K[0, 2], K[1, 2]]))
    return A.float(), c, float(err.median()), torch.stack(Kf).median(0).values.tolist()


def pi(q):
    return q[..., :2] / q[..., 2:].clamp_min(1e-6)


def load_pairs(S, min_ov):
    """fixed point sets (GPU): list of dict per directed pair"""
    yy, xx = torch.meshgrid(torch.arange(H, device=DEV) + 0.5, torch.arange(W, device=DEV) + 0.5, indexing="ij")
    grid = torch.stack([xx, yy], -1)
    out, drop = [], dict(ov=0, cyc=0, gt=0, kept=0)
    for i in range(S):
        for j in range(i + 1, S):
            q = np.load(f"{SC}/roma/pair_{i:03d}_{j:03d}.npz")
            D = {d: {k: torch.from_numpy(q[f"{k}_{d}"]).to(DEV) for k in ("u", "ov", "prec", "ugt", "vis")} for d in ("ab", "ba")}
            for d, e, s, t in (("ab", "ba", i, j), ("ba", "ab", j, i)):
                a = D[d]
                m0 = a["ov"] > 0.5
                if float(m0.float().mean()) < min_ov:
                    continue
                back = bil(D[e]["u"].permute(2, 0, 1), a["u"].reshape(-1, 2)).reshape(H, W, 2)
                m1 = m0 & ((back - grid).norm(dim=-1) < 2)
                m2 = m1 & torch.isfinite(a["ugt"]).all(-1)
                drop["ov"] += int(m0.sum()); drop["cyc"] += int(m1.sum()); drop["gt"] += int(m2.sum())
                if int(m2.sum()) < 500:
                    continue
                idx = m2.reshape(-1).nonzero()[:, 0]
                f = lambda k: a[k].reshape(H * W, -1)[idx]
                ub, ug, vis = f("u"), f("ugt"), f("vis")[:, 0]
                out.append(dict(a=s, b=t, idx=idx, u=ub, P=f("prec"), ug=ug, clean=vis & ((ub - ug).norm(dim=-1) < 1), vis=vis))
    return out, drop


def residuals(pts, rays, A, c, p, form):
    """pts (S,H,W,3) world points, rays (S,H,W,6)"""
    X = pts[p["a"]].reshape(-1, 3)[p["idx"]]
    if form == "fit":
        q = (X - c[p["b"]]) @ A[p["b"]].T
        r = pi(q) - p["u"]
    else:
        rb = bil(rays[p["b"]].permute(2, 0, 1), p["u"])
        q = (X - rb[:, 3:]) @ A[p["b"]].T
        r = pi(q) - pi(rb[:, :3] @ A[p["b"]].T)
    bad = q[:, 2] <= 1e-6
    r[bad] = 1e3
    return r


def score(r, P, sel=None):
    if sel is not None:
        r, P = r[sel], P[sel]
    if len(r) < 100:
        return None
    e = r.norm(dim=-1)
    m = (P[:, 0] * r[:, 0] ** 2 + 2 * P[:, 1] * r[:, 0] * r[:, 1] + P[:, 2] * r[:, 1] ** 2).clamp_min(0).sqrt()
    hub = torch.where(m < 2, 0.5 * m ** 2, 2 * (m - 1))
    return [float(e.median()), float(e.clamp(max=CAP).mean()), float((e < 1).float().mean()), float(hub.mean())]


def evaluate(pairs, pts, rays, signal=False):
    A, c, fit_err, Kf = fit_cameras(rays)
    S_all = {f: [] for f in ("ray", "fit", "ray_clean")}
    sig = []
    for p in pairs:
        r = residuals(pts, rays, A, c, p, "ray")
        S_all["ray"].append(score(r, p["P"]))
        S_all["ray_clean"].append(score(r, p["P"], p["clean"]))
        S_all["fit"].append(score(residuals(pts, rays, A, c, p, "fit"), p["P"]))
        if signal and int(p["vis"].sum()) >= 500:
            # r = (u_hat - u_roma); true error = (u_hat - u_gt) = r + (u_roma - u_gt)
            v = p["vis"]
            tr = r[v] + (p["u"] - p["ug"])[v]; rr = r[v]
            ok = (tr.norm(dim=-1) < CAP) & (rr.norm(dim=-1) < CAP)
            tr, rr = tr[ok], rr[ok]
            cs = (tr * rr).sum(-1) / (tr.norm(dim=-1) * rr.norm(dim=-1)).clamp_min(1e-6)
            sig.append([float(tr.norm(dim=-1).median()), float((p["u"] - p["ug"])[v].norm(dim=-1).median()), float(cs.median()),
                        float((cs > 0.5).float().mean()), float(1 - ((tr - rr) ** 2).sum() / (tr ** 2).sum())])
    return dict(scores=S_all, fit_err=fit_err, Kfit=Kf, signal=sig)


def evaluate_gt(pairs):
    S_all = {f: [] for f in ("ray", "fit", "ray_clean")}
    for p in pairs:
        r = p["ug"] - p["u"]
        for f in ("ray", "fit"):
            S_all[f].append(score(r, p["P"]))
        S_all["ray_clean"].append(score(r, p["P"], p["clean"]))
    return dict(scores=S_all, fit_err=0.0, Kfit=None, signal=[])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=f"{ROOT}/out/reproj_loop/energy_check")
    ap.add_argument("--frames", type=int, default=27)
    ap.add_argument("--Ks", type=int, nargs="+", default=[8, 16, 32, 64])
    ap.add_argument("--min-ov", type=float, default=0.2)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    S = a.frames
    pairs, drop = load_pairs(S, a.min_ov)
    npt = sum(len(p["idx"]) for p in pairs)
    head = [f"{S} frames | {len(pairs)} directed pairs, {npt / 1e6:.1f}M matches | overlap>0.5 {drop['ov'] / 1e6:.1f}M -> "
            f"forward-backward<2px {drop['cyc'] / 1e6:.1f}M -> with GT depth {drop['gt'] / 1e6:.1f}M | clean subset "
            f"{np.mean([float(p['clean'].float().mean()) for p in pairs]):.0%}"]
    print(head[0], flush=True)
    # ---- GT on the DVLT grid (frame-0 world not needed: everything is gauge-invariant)
    z = np.load(f"{SC}/gt.npz"); meta = np.load(f"{SC}/roma/meta.npz")
    K = torch.from_numpy(meta["K"]).float().to(DEV)
    c2w = torch.from_numpy(meta["c2w"]).double()[:S]
    c2w = (torch.linalg.inv(c2w[0])[None] @ c2w).float().to(DEV)
    gd = F.interpolate(torch.from_numpy(z["depth"][:S])[:, None].to(DEV), size=(H, W), mode="nearest")[:, 0]
    yy, xx = torch.meshgrid(torch.arange(H, device=DEV) + 0.5, torch.arange(W, device=DEV) + 0.5, indexing="ij")
    cam = torch.stack([(xx - K[0, 2]) / K[0, 0], (yy - K[1, 2]) / K[1, 1], torch.ones_like(xx)], -1)
    gdir = torch.einsum("sij,hwj->shwi", c2w[:, :3, :3], cam)                        # camera z component = 1
    grays = torch.cat([gdir, c2w[:, None, None, :3, 3].expand(S, H, W, 3)], -1)
    valid = gd > 0

    P = Probe("nvidia/dvlt", max_frames=S)
    frames = load_sequence(f"{SC}/probe_input")[1][:S]
    images = preprocess_images(frames, img_size=P.img_size, patch_size=14, device=P.acc.device)[DataField.IMAGES]
    assert images.shape[-2:] == (H, W)

    @torch.no_grad()
    def decode(x, rope):
        ds, rs = [], []
        for j in range(0, S, 4):
            pr = P.m._decode(x[j:j + 4], H, W, 1, len(x[j:j + 4]), rope[j:j + 4])
            ds.append(pr["depth"][0, ..., 0].float()); rs.append(pr["rays"][0].float())
        return torch.cat(ds), torch.cat(rs)

    def accuracy(d, rays):
        s = (gd[valid] / d[valid]).median()
        return dict(absrel=float(((d * s - gd).abs() / gd)[valid].mean()),
                    ate=float(sim3_ate(rays[..., 3:].reshape(S, -1, 3).mean(1), c2w[:, :3, 3])), scale=float(s))

    res = {"GT": dict(**evaluate_gt(pairs), acc=dict(absrel=0.0, ate=0.0))}
    track = {}
    for Kk in a.Ks:
        x, rope, (B, S_, _, _) = P.init_state(images)
        x = x.float()
        ts = torch.linspace(0, 1, Kk).tolist()
        watch = set(range(1, 17)) if Kk == 16 else {1, 2, 3, 4, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32, 40, 48, 56, 64} if Kk == 64 else set()
        for k in range(Kk):
            with torch.no_grad():
                x = P.m._interval_step(x, ts[k], ts[k + 1] if k + 1 < Kk else 1.0, rope, B, S_).float()
            if (k + 1) in watch or k + 1 == Kk:
                d, rays = decode(x, rope)
                pts = rays[..., 3:] + rays[..., :3] * d[..., None]
                R = evaluate(pairs, pts, rays, signal=(k + 1 == Kk))
                R["acc"] = accuracy(d, rays)
                if k + 1 in watch:
                    track.setdefault(f"K{Kk}", []).append((k + 1, R))
                if k + 1 == Kk:
                    res[f"DVLT K{Kk}"] = R
                    if Kk == 16:
                        s = R["acc"]["scale"]                                        # GT = s * DVLT units
                        nrm = float(rays[..., :3].norm(dim=-1).median()); nrm_gt = float(gdir.norm(dim=-1).median())
                        h1 = evaluate(pairs, grays[..., 3:] + gdir * (d * s)[..., None], grays); h1["acc"] = dict(absrel=R["acc"]["absrel"], ate=0.0)
                        # GT depth on DVLT rays (missing GT depth never used: points without it are not in the sets)
                        h2 = evaluate(pairs, rays[..., 3:] + rays[..., :3] * (gd / s)[..., None], rays); h2["acc"] = dict(absrel=0.0, ate=R["acc"]["ate"])
                        res["K16 depth + GT cams"] = h1; res["GT depth + K16 cams"] = h2
                        head.append(f"K16 ray-direction norm {nrm:.3f} (GT, camera z = 1: {nrm_gt:.3f}) | camera fit error {R['fit_err']:.2f} px | "
                                    f"fitted fx fy cx cy {[round(v, 1) for v in R['Kfit']]} vs GT {[round(float(v), 1) for v in (K[0, 0], K[1, 1], K[0, 2], K[1, 2])]}")
                        print(head[-1], flush=True)
        print(f"K{Kk} done: absrel {res[f'DVLT K{Kk}']['acc']['absrel']:.4f} ate {res[f'DVLT K{Kk}']['acc']['ate']:.4f}", flush=True)

    def agg(R, form, col, how=np.median):
        v = np.array([s[col] if s else np.nan for s in R["scores"][form]])
        return float(how(v[np.isfinite(v)]))

    L = head + ["", "median over directed pairs (columns: median |r| px / mean of min(|r|,20) px / fraction < 1 px / Huber energy with RoMa precision)"]
    for form, t in (("ray", "ray form, all fixed points"), ("ray_clean", "ray form, 'clean' points (GT diagnostic)"), ("fit", "fitted-camera form, all fixed points")):
        L.append(f"-- {t}")
        for n, R in res.items():
            base = np.array([s[1] if s else np.nan for s in res["GT"]["scores"][form]]); v = np.array([s[1] if s else np.nan for s in R["scores"][form]])
            ok = np.isfinite(base) & np.isfinite(v)
            extra = "" if n == "GT" else f" | GT lower on {np.mean(base[ok] < v[ok]):4.0%} of pairs"
            L.append(f"  {n:22s} {agg(R, form, 0):8.2f} {agg(R, form, 1):8.2f} {agg(R, form, 2):8.2f} {agg(R, form, 3):9.2f} | AbsRel {R['acc']['absrel']:.4f} ATE {R['acc']['ate']:.4f}{extra}")
    L.append("-- what is in the DVLT residual (GT-visible points): median true error px | median RoMa error px | median cos(r, true error) | frac cos>0.5 | R^2 of r as estimate of the true error")
    for n, R in res.items():
        if R["signal"]:
            m = np.median(np.array(R["signal"]), 0)
            L.append(f"  {n:22s} {m[0]:7.2f} {m[1]:7.2f} {m[2]:7.2f} {m[3]:7.2f} {m[4]:7.2f}")
    L.append("-- along the loop (ray form): step: median|r| / capped mean | AbsRel ATE")
    for n, T in track.items():
        for k, R in T:
            L.append(f"  {n} step {k:2d}: {agg(R, 'ray', 0):7.2f} {agg(R, 'ray', 1):7.2f} | {R['acc']['absrel']:.4f} {R['acc']['ate']:.4f}")
    open(f"{a.out}/summary.txt", "w").write("\n".join(L) + "\n")
    print("\n".join(L), flush=True)
    json.dump(dict(pairs=[(p["a"], p["b"], len(p["idx"])) for p in pairs], res=res, track=track), open(f"{a.out}/energy.json", "w"))


if __name__ == "__main__":
    main()
