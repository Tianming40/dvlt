#!/usr/bin/env python3
"""DVLT camera head (pose_enc: T, quat, fov; trained with CameraLoss, unused at inference) vs the camera fitted to the decoded
rays (DLT of the directions -> RQ, centre = mean ray origin), at every loop step of K16 and K64 (stage-1 step_decode dumps,
fp16).  Both live in DVLT's world frame (frame 0 = identity).  CPU only, no model run.
  -> out/reproj_loop/camhead_vs_rays/{summary.txt, camhead_vs_rays.png}"""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from reproj_loop.viz_rays import dlt  # noqa: E402

H, W, S = 336, 504, 27
OUT = f"{ROOT}/out/reproj_loop/camhead_vs_rays"


def quat_to_mat(q):
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
                     np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
                     np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], -2)


def rq(A):
    q, r = np.linalg.qr(np.flipud(A).T)
    K = np.flipud(np.fliplr(r.T)); Rt = np.flipud(q.T)
    D = np.diag(np.sign(np.diag(K))); K, Rt = K @ D, D @ Rt
    if np.linalg.det(Rt) < 0:
        Rt = -Rt
    return K / K[2, 2], Rt.T                                               # K, R (camera-to-world)


def angle(Ra, Rb):
    return np.degrees(np.arccos(np.clip((np.trace(Ra.T @ Rb) - 1) / 2, -1, 1)))


def rel_rot_err(R, Rg):
    e = [angle(R[a].T @ R[b], Rg[a].T @ Rg[b]) for a in range(S) for b in range(S) if a != b]
    return float(np.mean(e))


def sim3_ate(p, g):
    mp, mg = p.mean(0), g.mean(0); P_, G_ = p - mp, g - mg
    U, D, Vt = np.linalg.svd(G_.T @ P_ / len(p)); Sg = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        Sg[2, 2] = -1
    R = U @ Sg @ Vt; s = (D * np.diag(Sg)).sum() / ((P_ ** 2).sum() / len(p)); t = mg - s * R @ mp
    return float(np.sqrt(((g - (s * (R @ p.T).T + t)) ** 2).sum(1).mean()) / np.linalg.norm(G_, axis=1).mean())


def main():
    os.makedirs(OUT, exist_ok=True)
    res, L = {}, []
    for K in (16, 64):
        D = f"{ROOT}/out/stage1_2_collapse/stepdecode_s10_K{K}"
        meta = np.load(f"{D}/meta.npz", allow_pickle=True)
        g = meta["gt_c2w"].astype(np.float64); g = np.linalg.inv(g[0])[None] @ g
        Rg, cg = g[:, :3, :3], g[:, :3, 3]
        rows = []
        for st in range(K):
            z = np.load(f"{D}/step_{st:02d}.npz")
            pe = z["pose_enc"].astype(np.float64); rays = z["rays"].astype(np.float32)
            Rh, ch = quat_to_mat(pe[:, 3:7]), pe[:, :3]
            fxh = np.median((W / 2) / np.tan(pe[:, 8] / 2))
            Rr, cr, fxr = [], [], []
            for f in range(S):
                Kf, Rf = rq(dlt(rays[f, ..., :3].astype(np.float64)))
                Rr.append(Rf); fxr.append(Kf[0, 0]); cr.append(rays[f, ..., 3:].reshape(-1, 3).astype(np.float64).mean(0))
            Rr, cr = np.array(Rr), np.array(cr)
            radius = np.linalg.norm(cg - cg.mean(0), axis=1).mean()
            rows.append(dict(step=st + 1, rot_head_vs_rays=float(np.mean([angle(Rh[f], Rr[f]) for f in range(S)])),
                             centre_head_vs_rays=float(np.linalg.norm(ch - cr, axis=1).mean() / np.linalg.norm(cr - cr.mean(0), axis=1).mean()),
                             ate_head=sim3_ate(ch, cg), ate_rays=sim3_ate(cr, cg), ate_head_vs_rays=sim3_ate(ch, cr),
                             rot_head=rel_rot_err(Rh, Rg), rot_rays=rel_rot_err(Rr, Rg), fx_head=float(fxh), fx_rays=float(np.median(fxr))))
        res[K] = rows
        L.append(f"== K{K}  (GT fx {float(meta['gt_intrinsics'][0, 0]) * W / 1752:.1f} in DVLT px)")
        L.append("step | rot head vs rays [deg] | centre head vs rays (rel.) | ATE head / rays | rot err head / rays [deg] | fx head / rays")
        for r in rows:
            if K == 16 or r["step"] in (1, 2, 4, 6, 8, 12, 16, 24, 32, 48, 64):
                L.append(f"{r['step']:4d} | {r['rot_head_vs_rays']:7.3f} | {r['centre_head_vs_rays']:.3f} | {r['ate_head']:.4f} / {r['ate_rays']:.4f} | "
                         f"{r['rot_head']:7.3f} / {r['rot_rays']:7.3f} | {r['fx_head']:.1f} / {r['fx_rays']:.1f}")
    open(f"{OUT}/summary.txt", "w").write("\n".join(L) + "\n"); print("\n".join(L))

    fig, ax = plt.subplots(2, 3, figsize=(18, 9))
    for i, K in enumerate((16, 64)):
        rows = res[K]; s = [r["step"] for r in rows]
        a = ax[i, 0]
        a.plot(s, [r["ate_head"] for r in rows], color="#f47230", lw=2, label="camera head (pose_enc)")
        a.plot(s, [r["ate_rays"] for r in rows], color="#257de0", lw=2, label="fitted to the rays")
        a.set_yscale("log"); a.set_title(f"K{K}: ATE vs GT (camera centres)", loc="left"); a.legend(frameon=False)
        a = ax[i, 1]
        a.plot(s, [r["rot_head"] for r in rows], color="#f47230", lw=2, label="camera head")
        a.plot(s, [r["rot_rays"] for r in rows], color="#257de0", lw=2, label="fitted to the rays")
        a.set_yscale("log"); a.set_title(f"K{K}: relative rotation error vs GT [deg]", loc="left"); a.legend(frameon=False)
        a = ax[i, 2]
        a.plot(s, [r["rot_head_vs_rays"] for r in rows], color="#6250d6", lw=2, label="rotation head vs rays [deg]")
        a.plot(s, [r["centre_head_vs_rays"] for r in rows], color="#00b894", lw=2, label="centre head vs rays (/ trajectory radius)")
        a.set_yscale("log"); a.set_title(f"K{K}: how far the two cameras disagree", loc="left"); a.legend(frameon=False)
        for a in ax[i]:
            a.set_xlabel("loop step"); a.grid(color="#e6e6e6", which="both"); a.spines["top"].set_visible(False); a.spines["right"].set_visible(False)
    fig.suptitle("DVLT camera head (pose_enc, one decoded cam token) vs camera fitted to the decoded rays — s10 scene", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(f"{OUT}/camhead_vs_rays.png", dpi=105); print("saved", OUT)


if __name__ == "__main__":
    main()
