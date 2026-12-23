#!/usr/bin/env python3
"""Check of v11's residual signal: if the decoded geometry y of DVLT@16 is moved EXACTLY by the per-pixel GN step Δ of
correction_map (the quantity behind the v11 input C), does it (1) lower the reprojection energy and (2) move towards GT?
Per source pixel i (matched): X_i' = X_i + t · A_i Δ_i,  A_i = [d·dir, ρ t₁, ρ t₂],  Δ = (Δl, Δα₁, Δα₂) (clamped as in v11), t = step scale.
Energy  E = Σ_matches Huber_δ=2(‖r‖), r = K π(R_bᵀ(X' − c_b)) − u, on the matches valid at t = 0 (no 50 px gate afterwards)
   (a) "fixed cams": target cameras = DLT cameras of the t = 0 rays (exactly the model the GN step assumes)
   (b) "refit cams": rays rebuilt from X' (origin kept), DLT cameras refitted (what decoding the moved y would give)
GT distance: Sim3 (Umeyama) fitted ONCE from the t = 0 points to GT world points, applied unchanged to X'(t);
   median ‖X' − X_gt‖ over matched pixels, and the share of matched pixels whose error decreases.
Only the decoded geometry is moved (no network, no write-back into z).
python reproj_train/check_cmap_step.py [--split val --max-clips 20]   -> out/reproj_train/check_cmap_step/<split>.json + figure"""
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
from reproj_train.eval_v10 import gt_match_sets  # noqa: E402
from reproj_train.model_v4 import rigid_cameras  # noqa: E402
from reproj_train.model_v5 import decode, dvlt16  # noqa: E402
from reproj_train.model_v7 import gt_rays  # noqa: E402
from reproj_train.model_v11 import DELTA, RMAX, correction_map  # noqa: E402
from reproj_train.train import CACHE, load_clip  # noqa: E402

TS = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]


@torch.no_grad()
def residuals(X, k, R, c, mt):
    """X (S·N,3) world points of all pixels -> r (m,2), q_z (m,)"""
    src, tgt, u = mt["src"], mt["tgt"], mt["u"]
    q = torch.einsum("mji,mj->mi", R[tgt], X[src] - c[tgt])
    qz = q[:, 2]
    qs = torch.where(qz.abs() > 1e-9, qz, torch.full_like(qz, 1e-9))
    r = torch.stack([k[0] * q[:, 0] / qs + k[2], k[1] * q[:, 1] / qs + k[3]], -1) - u
    return r, qz


def huber(m):
    return torch.where(m < DELTA, 0.5 * m ** 2, DELTA * (m - 0.5 * DELTA))


@torch.no_grad()
def umeyama(P, Q):
    """Sim3 s, R, t with s R P + t ≈ Q (P, Q (n,3))"""
    mp, mq = P.mean(0), Q.mean(0)
    Pc, Qc = P - mp, Q - mq
    U, Sg, Vt = torch.linalg.svd(Qc.T @ Pc / len(P))
    D = torch.eye(3, device=P.device, dtype=P.dtype)
    if torch.det(U @ Vt) < 0:
        D[2, 2] = -1
    Rm = U @ D @ Vt
    s = (Sg * D.diagonal()).sum() / Pc.pow(2).sum(-1).mean()
    return s, Rm, mq - s * Rm @ mp


@torch.no_grad()
def check_clip(m, P, cl, mt):
    gt = cl["gt"]
    S, H, W = gt["depth"].shape
    N = H * W
    x, rope, _ = dvlt16(P, cl["image"])
    d, rays = decode(m, x.float(), rope, H, W)                       # fp32 decode
    d, rays = d.float(), rays.float()
    k, R, c = rigid_cameras(rays)
    tau = 0.01 * float(d.median())
    _, info = correction_map(d, rays, k, R, c, mt, tau)
    dl = info["delta"].reshape(S * N, 3)
    matched = info["matched"].reshape(-1)

    dirs, org, dd = rays[..., :3].reshape(-1, 3), rays[..., 3:].reshape(-1, 3), d.reshape(-1)
    X0 = org + dd[:, None] * dirs
    dh = dirs / dirs.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    fs = torch.arange(S, device=d.device).repeat_interleave(N)
    ex = R[fs][:, :, 0]
    t1 = ex - (ex * dh).sum(-1, keepdim=True) * dh
    t1 = t1 / t1.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    t2 = torch.cross(dh, t1, dim=-1)
    rho = dd * dirs.norm(dim=-1)
    move = dl[:, :1] * dd[:, None] * dirs + rho[:, None] * (dl[:, 1:2] * t1 + dl[:, 2:3] * t2)      # A_i Δ_i (0 if unmatched)

    r0, qz0 = residuals(X0, k, R, c, mt)
    m0 = r0.norm(dim=-1)
    valid = (qz0 > tau) & (m0 < RMAX) & torch.isfinite(m0)

    rg, _, vg = gt_rays(gt)
    Xg = (rg[..., 3:] + rg[..., :3] * gt["depth"][..., None]).reshape(-1, 3).float()
    vg = vg.reshape(-1) & (gt["depth"].reshape(-1) > 0)
    idx = vg.nonzero()[:, 0]
    if len(idx) > 300_000:
        idx = idx[torch.randperm(len(idx), device=idx.device)[:300_000]]
    s, Ra, ta = umeyama(X0[idx].double(), Xg[idx].double())
    align = lambda X: (s * X.double() @ Ra.T + ta).float()
    sel = matched & vg
    err0 = (align(X0)[sel] - Xg[sel]).norm(dim=-1)

    out = dict(name=cl["name"], S=S, n_match=len(mt["src"]), n_valid=int(valid.sum()), matched_frac=float(matched.float().mean()),
               clamp_frac=[float((dl[matched, j].abs() >= cm - 1e-7).float().mean()) for j, cm in enumerate((0.3, 0.05, 0.05))],
               gt_scale=float(Xg[vg].sub(Xg[vg].mean(0)).norm(dim=-1).median()), steps=[])
    for t in TS:
        Xt = X0 + t * move
        o = dict(t=t)
        for tag in ("fixed", "refit"):
            if tag == "fixed":
                kk, RR, cc = k, R, c
            else:
                dt = dd * (1 + t * dl[:, 0])
                dir_t = (Xt - org) / dt.clamp_min(1e-6)[:, None]
                kk, RR, cc = rigid_cameras(torch.cat([dir_t, org], -1).reshape(S, H, W, 6))
            r, qz = residuals(Xt, kk, RR, cc, mt)
            mm = r.norm(dim=-1)
            ok = valid & (qz > tau) & torch.isfinite(mm)
            o[f"E_{tag}"] = float(huber(mm[ok]).sum() / valid.sum())        # per valid-at-t0 match
            o[f"r_med_{tag}"] = float(mm[ok].median())
            o[f"lost_{tag}"] = float(1 - ok.sum() / valid.sum())
        err = (align(Xt)[sel] - Xg[sel]).norm(dim=-1)
        o["gt_err_med"] = float(err.median())
        o["gt_err_mean"] = float(err.mean())
        o["gt_closer_frac"] = float((err < err0).float().mean())
        out["steps"].append(o)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--max-clips", type=int, default=20)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--noise", type=float, default=0.5)
    ap.add_argument("--max-matches", type=int, default=6_000_000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    out_dir = f"{ROOT}/out/reproj_train/check_cmap_step"
    os.makedirs(out_dir, exist_ok=True)
    P = Probe("nvidia/dvlt", max_frames=None)
    m = P.m; m.eval()
    dev = next(m.parameters()).device
    files = sorted(glob.glob(f"{CACHE}/{a.split}/*.npz"))[: a.max_clips]
    res = []
    for i, f in enumerate(files):
        cl = load_clip(f, dev)
        mt, _ = gt_match_sets(cl, a, i)                             # same matches as eval_v11 (seed + i)
        o = check_clip(m, P, cl, mt)
        res.append(o)
        st = {q["t"]: q for q in o["steps"]}
        print(f"[{i + 1}/{len(files)}] {o['name']} S {o['S']} | matched {o['matched_frac']:.2f} clamp(Δl,α1,α2) "
              f"{', '.join(f'{v:.2f}' for v in o['clamp_frac'])} | E_fixed {st[0]['E_fixed']:.3f}→{st[1]['E_fixed']:.3f} "
              f"E_refit {st[0]['E_refit']:.3f}→{st[1]['E_refit']:.3f} | GT err med {st[0]['gt_err_med'] * 100:.2f}→"
              f"{st[1]['gt_err_med'] * 100:.2f} cm, closer {st[1]['gt_closer_frac']:.2f}", flush=True)
        torch.cuda.empty_cache()
    keys = ["E_fixed", "E_refit", "r_med_fixed", "r_med_refit", "lost_refit", "gt_err_med", "gt_err_mean", "gt_closer_frac"]
    mean = [{"t": t, **{q: float(np.mean([o["steps"][j][q] for o in res])) for q in keys}} for j, t in enumerate(TS)]
    rel = lambda q, j: float(np.exp(np.mean([np.log(o["steps"][j][q] / o["steps"][0][q]) for o in res])))
    print(f"\n=== {a.split}: {len(res)} clips; mean over clips (ratios = geometric mean of per-clip ratio to t = 0) ===")
    print("   t | E_fixed (ratio) | E_refit (ratio) | r̄med fixed / refit px | GT err med cm (ratio) | closer to GT")
    for j, q in enumerate(mean):
        print(f"{q['t']:>4} | {q['E_fixed']:.3f} ({rel('E_fixed', j):.3f}) | {q['E_refit']:.3f} ({rel('E_refit', j):.3f}) | "
              f"{q['r_med_fixed']:.2f} / {q['r_med_refit']:.2f} | {q['gt_err_med'] * 100:.2f} ({rel('gt_err_med', j):.3f}) | "
              f"{q['gt_closer_frac']:.3f}")
    json.dump(dict(split=a.split, args=vars(a), ts=TS, mean=mean, clips=res), open(f"{out_dir}/{a.split}.json", "w"))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    for o in res:
        ax[0].plot(TS, [q["E_fixed"] / o["steps"][0]["E_fixed"] for q in o["steps"]], color="#2e86ab", alpha=0.25, lw=1)
        ax[0].plot(TS, [q["E_refit"] / o["steps"][0]["E_refit"] for q in o["steps"]], color="#e4572e", alpha=0.25, lw=1)
        ax[1].plot(TS, [q["gt_err_med"] / o["steps"][0]["gt_err_med"] for q in o["steps"]], color="#3d9a3d", alpha=0.25, lw=1)
        ax[2].plot(TS, [q["gt_closer_frac"] for q in o["steps"]], color="#3d9a3d", alpha=0.25, lw=1)
    ax[0].plot(TS, [rel("E_fixed", j) for j in range(len(TS))], color="#2e86ab", lw=2.5, label="cameras fixed (GN model)")
    ax[0].plot(TS, [rel("E_refit", j) for j in range(len(TS))], color="#e4572e", lw=2.5, label="cameras refitted from moved rays")
    ax[1].plot(TS, [rel("gt_err_med", j) for j in range(len(TS))], color="#3d9a3d", lw=2.5, label="median over clips (geo)")
    ax[2].plot(TS, [q["gt_closer_frac"] for q in mean], color="#3d9a3d", lw=2.5)
    for q in ax[:2]:
        q.axhline(1, color="k", lw=1.2, ls="--", label="DVLT@16 (t = 0)")
    ax[2].axhline(0.5, color="k", lw=0.8, ls=":")
    ax[0].set_title("(a) reprojection energy / E(DVLT@16)"); ax[0].set_ylabel("ratio")
    ax[1].set_title("(b) median point error to GT / DVLT@16\n(Sim3 fitted once at t = 0)")
    ax[2].set_title("(c) share of matched pixels closer to GT"); ax[2].set_ylim(0, 1)
    for q in ax:
        q.set_xlabel("step scale t  (X' = X + t·AΔ;  t = 1 = GN step)"); q.grid(alpha=0.25); q.legend(fontsize=8) if q.get_legend_handles_labels()[0] else None
    fig.suptitle(f"{a.split} ({len(res)} clips): moving DVLT@16 geometry by v11's per-pixel GN step Δ (thin = clips)", fontsize=11)
    fig.tight_layout()
    path = f"{ROOT}/out/reproj_train/figures/check_cmap_step_{a.split}.png"
    fig.savefig(path, dpi=110)
    print("saved", path, f"{out_dir}/{a.split}.json")


if __name__ == "__main__":
    main()
