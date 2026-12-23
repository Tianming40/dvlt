#!/usr/bin/env python3
"""Pure per-ray Δ signal, iterated on the decoded geometry of DVLT@16 (no network, no z, no write-back).
Each iteration:
  1. cameras: DLT refitted from the CURRENT rays (rigid_cameras: shared intrinsics, per-frame R, c = mean origin)
  2. residual per match (source pixel i -> target frame b, observed u):  X_i = o_i + d_i·dir_i,  r = K π(R_bᵀ(X_i − c_b)) − u
     valid = q_z > τ only (τ = 0.01·median depth of DVLT@16); NO Huber / weights / gates / confidence modulation / scales / clamp
  3. per ray, 3 DoF in the basis A_i = [d·dir, ρ t₁, ρ t₂] (t₁ = source camera x-axis ⟂ ray, t₂ = d̂ × t₁, ρ = d‖dir‖):
     J = ∂r/∂X · A_i (2×3),  H_i = Σ JᵀJ,  g_i = Σ Jᵀr,  Δ_i = −pinv(H_i) g_i   (minimum-norm least squares; pinv rtol 1e-6 only
     to drop the exactly-zero direction of rays seen in ONE other frame: 2 equations, 3 unknowns)
  4. update every matched ray exactly in that basis:  X' = X + A_i Δ_i,  d' = d(1 + Δl),  dir' = (X' − o)/d',  o unchanged
Metrics after every iteration = the eval metrics of eval_v11 / eval_v10 on (d, rays): official AbsRel / ATE / rot / focal (rays_to_pose),
AbsRel covered / uncovered, DLT-camera ATE / rot, held-out reprojection median; + the energy that Δ minimises (mean ‖r‖², median ‖r‖).
Same clips and match sets (seed + i) as eval_v11.
python reproj_train/check_ray_delta.py [--split val --iters 10]  -> out/reproj_train/check_ray_delta/<split>.json + figure"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from dvlt_probe import Probe  # noqa: E402
from reproj_train.eval_v10 import gt_match_sets, held_px  # noqa: E402
from reproj_train.model_v4 import metrics_eval, rigid_cameras  # noqa: E402
from reproj_train.model_v5 import decode, dvlt16  # noqa: E402
from reproj_train.model_v10 import cam_metrics, depth_metrics, explicit  # noqa: E402
from reproj_train.train import CACHE, load_clip  # noqa: E402

KEYS = ["E", "r_med", "absrel", "absrel_cov", "absrel_unc", "ate", "rot", "focal", "dlt_ate", "dlt_rot", "held"]


@torch.no_grad()
def ray_delta(d, rays, k, R, c, mt, tau, rtol=1e-6, chunk=2_000_000):
    """-> Δ (S·N,3) (0 for rays without a valid match), matched (S·N,), A-basis pieces, energy stats"""
    S, H, W = d.shape
    N = H * W
    dirs, org, dd = rays[..., :3].reshape(-1, 3), rays[..., 3:].reshape(-1, 3), d.reshape(-1)
    X = org + dd[:, None] * dirs
    dh = dirs / dirs.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    fs_all = torch.arange(S, device=d.device).repeat_interleave(N)
    ex = R[fs_all][:, :, 0]
    t1 = ex - (ex * dh).sum(-1, keepdim=True) * dh
    t1 = t1 / t1.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    t2 = torch.cross(dh, t1, dim=-1)
    rho = dd * dirs.norm(dim=-1)
    A = torch.stack([dd[:, None] * dirs, rho[:, None] * t1, rho[:, None] * t2], -1)          # (S·N,3,3) columns
    Hm = torch.zeros(S * N, 3, 3, device=d.device, dtype=torch.float64)
    gm = torch.zeros(S * N, 3, device=d.device, dtype=torch.float64)
    r2_sum, n_val, mags = 0.0, 0, []
    for j in range(0, len(mt["src"]), chunk):
        src, tgt, u = mt["src"][j:j + chunk], mt["tgt"][j:j + chunk], mt["u"][j:j + chunk]
        Rb = R[tgt]
        q = torch.einsum("mji,mj->mi", Rb, X[src] - c[tgt])
        qz = q[:, 2]
        ok = qz > tau
        q, Rb, src, u = q[ok], Rb[ok], src[ok], u[ok]
        qz = q[:, 2]
        r = torch.stack([k[0] * q[:, 0] / qz + k[2], k[1] * q[:, 1] / qz + k[3]], -1) - u
        z0 = torch.zeros_like(qz)
        Pm = torch.stack([torch.stack([k[0] / qz, z0, -k[0] * q[:, 0] / qz ** 2], -1),
                          torch.stack([z0, k[1] / qz, -k[1] * q[:, 1] / qz ** 2], -1)], -2)
        J = (Pm @ Rb.transpose(-1, -2) @ A[src]).double()                                     # (m,2,3)
        Hm.index_add_(0, src, J.transpose(-1, -2) @ J)
        gm.index_add_(0, src, (J.transpose(-1, -2) @ r.double()[..., None])[..., 0])
        rn = r.norm(dim=-1)
        r2_sum += float((rn ** 2).sum()); n_val += len(rn); mags.append(rn)
    matched = Hm.diagonal(dim1=-2, dim2=-1).sum(-1) > 0
    delta = torch.zeros(S * N, 3, device=d.device)
    if matched.any():
        sol = -(torch.linalg.pinv(Hm[matched], rtol=rtol, hermitian=True) @ gm[matched][..., None])[..., 0]
        delta[matched] = sol.float()
    mags = torch.cat(mags)
    return delta, matched, X, A, dict(E=r2_sum / max(n_val, 1), r_med=float(mags.median()), n_valid=n_val,
                                      lost=1 - n_val / len(mt["src"]))


@torch.no_grad()
def metrics(d, rays, gt, cov0, mh, tau):
    o = metrics_eval(d, rays, gt)
    o.update({q: v for q, v in depth_metrics(d.clamp_min(1e-6).log(), cov0, gt["depth"]).items() if q != "absrel"})
    k, R, c = rigid_cameras(rays.float())
    cm = cam_metrics(k, R, c, gt)
    o.update(dlt_ate=cm["ate"], dlt_rot=cm["rot"], held=held_px(k, R, c, d.clamp_min(1e-6).log(), mh, tau))
    return o


@torch.no_grad()
def run_clip(m, P, cl, mt, mh, iters):
    gt = cl["gt"]
    S, H, W = gt["depth"].shape
    x, rope, _ = dvlt16(P, cl["image"])
    x = x.float()
    d, rays = decode(m, x, rope, H, W)                                  # fp32 decode
    d, rays = d.float(), rays.float()
    cov0 = explicit(m, x, rope, H, W, mt, 1, bf16=False)["cov"]          # coverage as in eval_v11
    tau = 0.01 * float(d.median())
    traj = []
    for it in range(iters + 1):
        k, R, c = rigid_cameras(rays)
        delta, matched, X, A, en = ray_delta(d, rays, k, R, c, mt, tau)
        rec = dict(it=it, **metrics(d, rays, gt, cov0, mh, tau), E=en["E"], r_med=en["r_med"], lost=en["lost"],
                   matched=float(matched.float().mean()))
        dm = delta[matched]
        rec["delta_med"] = [float(dm[:, j].abs().median()) for j in range(3)] if len(dm) else [0.0] * 3
        rec["neg_depth"] = float((dm[:, 0] <= -1).float().mean()) if len(dm) else 0.0
        traj.append(rec)
        if it == iters:
            break
        # ---- apply Δ to the rays
        dd = d.reshape(-1)
        Xn = X + (A @ delta[..., None])[..., 0]
        dn = dd * (1 + delta[:, 0])
        org = rays[..., 3:].reshape(-1, 3)
        dirn = (Xn - org) / dn[:, None]
        dirn = torch.where(matched[:, None], dirn, rays[..., :3].reshape(-1, 3))
        d = torch.where(matched, dn, dd).reshape(S, H, W)
        rays = torch.cat([dirn, org], -1).reshape(S, H, W, 6)
    return traj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--max-clips", type=int, default=20)
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--noise", type=float, default=0.5)
    ap.add_argument("--max-matches", type=int, default=6_000_000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    out_dir = f"{ROOT}/out/reproj_train/check_ray_delta"
    os.makedirs(out_dir, exist_ok=True)
    P = Probe("nvidia/dvlt", max_frames=None)
    m = P.m; m.eval()
    dev = next(m.parameters()).device
    files = sorted(glob.glob(f"{CACHE}/{a.split}/*.npz"))[: a.max_clips]
    clips = {}
    for i, f in enumerate(files):
        cl = load_clip(f, dev)
        mt, mh = gt_match_sets(cl, a, i)
        tr = run_clip(m, P, cl, mt, mh, a.iters)
        clips[cl["name"]] = tr
        t0, t1, tl = tr[0], tr[1], tr[-1]
        print(f"[{i + 1}/{len(files)}] {cl['name']} | E {t0['E']:.2f}→{t1['E']:.2f}→{tl['E']:.2f} | AbsRel {t0['absrel']:.4f}→"
              f"{t1['absrel']:.4f}→{tl['absrel']:.4f} | ATE {t0['ate']:.4f}→{t1['ate']:.4f}→{tl['ate']:.4f} | rot {t0['rot']:.2f}→"
              f"{t1['rot']:.2f}→{tl['rot']:.2f} | held {t0['held']:.2f}→{t1['held']:.2f}→{tl['held']:.2f} | |Δ| it0 "
              f"{', '.join(f'{v:.4f}' for v in t0['delta_med'])}", flush=True)
        torch.cuda.empty_cache()
    names = list(clips)
    mean = [{q: float(np.mean([clips[n][it][q] for n in names])) for q in KEYS + ["lost", "neg_depth"]} | {"it": it}
            for it in range(a.iters + 1)]
    print(f"\n=== {a.split}: {len(names)} clips, mean over clips (it 0 = DVLT@16) ===")
    print(" it |   E (px²)  r̄med |  AbsRel (cov / unc)        |  ATE    rot    focal | DLT ATE  rot   | held px | lost  Δl≤−1")
    for q in mean:
        print(f"{q['it']:>3} | {q['E']:9.3f} {q['r_med']:5.2f} | {q['absrel']:.4f} ({q['absrel_cov']:.4f} / {q['absrel_unc']:.4f}) | "
              f"{q['ate']:.4f} {q['rot']:5.3f} {q['focal']:.4f} | {q['dlt_ate']:.4f} {q['dlt_rot']:5.3f} | {q['held']:7.2f} | "
              f"{q['lost']:.3f} {q['neg_depth']:.4f}")
    json.dump(dict(split=a.split, args=vars(a), mean=mean, clips=clips), open(f"{out_dir}/{a.split}.json", "w"))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    panels = [("E", "energy mean ‖r‖² (px²)"), ("absrel", "AbsRel"), ("absrel_cov", "AbsRel covered"), ("absrel_unc", "AbsRel uncovered"),
              ("ate", "ATE (official)"), ("rot", "rot err ° (official)"), ("focal", "focal err (official)"), ("held", "held-out reproj px")]
    fig, ax = plt.subplots(2, 4, figsize=(17, 7.5))
    its = np.arange(a.iters + 1)
    for q, (key, name) in zip(ax.flat, panels):
        for n in names:
            v = np.array([clips[n][it][key] for it in its])
            q.plot(its, v / v[0], color="#2e86ab", alpha=0.2, lw=1)
        gm = np.exp(np.mean([np.log(np.array([clips[n][it][key] for it in its]) / clips[n][0][key]) for n in names], 0))
        q.plot(its, gm, color="#2e86ab", lw=2.5, marker="o", ms=4, label="geo. mean over clips")
        q.axhline(1, color="k", ls="--", lw=1.2, label="DVLT@16")
        q.set_yscale("log"); q.set_title(f"{name}\nDVLT@16 mean = {mean[0][key]:.4g}", fontsize=9)
        q.set_xlabel("iteration (pure per-ray Δ, DLT refit each it)"); q.grid(alpha=0.25, which="both")
    ax[0, 0].set_ylabel("metric / DVLT@16"); ax[1, 0].set_ylabel("metric / DVLT@16"); ax[0, 0].legend(fontsize=8)
    fig.suptitle(f"{a.split} ({len(names)} clips): rays of DVLT@16 moved by the pure per-ray least-squares Δ = −pinv(ΣJᵀJ)ΣJᵀr, "
                 f"{a.iters} iterations (thin = clips)", fontsize=11)
    fig.tight_layout()
    path = f"{ROOT}/out/reproj_train/figures/check_ray_delta_{a.split}.png"
    fig.savefig(path, dpi=110)
    print("saved", path, f"{out_dir}/{a.split}.json")


if __name__ == "__main__":
    main()
