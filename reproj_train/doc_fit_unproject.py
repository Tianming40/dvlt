#!/usr/bin/env python3
"""Trace DVLT's inference-time 'fit cameras from rays, then unproject depth' (DVLTWrapper._postprocess_predictions ->
rays_to_pose -> _camray_to_caminfo -> _compute_rotation_intrinsics_batch -> _ransac_homography_batch -> _ql_decomposition;
then depth_to_world_coords_points) step by step on one real clip, capturing every intermediate tensor, asserting the
re-implementation equals the official function, and drawing the figures for out/docs/dvlt_fit_unproject_walkthrough.html.
python reproj_train/doc_fit_unproject.py [--clip scene0013_00_0]"""
import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from dvlt.common import rays as R_  # noqa: E402
from dvlt.common.geometry import depth_to_world_coords_points  # noqa: E402
from dvlt_probe import Probe  # noqa: E402
from reproj_train.model import umeyama  # noqa: E402
from reproj_train.model_v5 import dvlt16  # noqa: E402
from reproj_train.train import CACHE, load_clip  # noqa: E402

OUT = f"{ROOT}/out/docs/fit_unproject_assets"


def trace_fit(rays, conf, H, W, ps=14):
    """exact re-implementation of rays_to_pose with all intermediates. rays (S,H,W,6), conf (S,H,W) float32"""
    S = rays.shape[0]
    ph, pw = H // ps, W // ps
    t = {}
    rp = F.interpolate(rays.permute(0, 3, 1, 2), size=(ph, pw), mode="bilinear", align_corners=True).permute(0, 2, 3, 1)
    cp = F.interpolate(conf[:, None], size=(ph, pw), mode="bilinear", align_corners=True)[:, 0]
    t["rays_patch"], t["conf_patch"] = rp, cp
    I = R_._create_identity_ray_grid_normalized(ph, pw, H, W, rays.device, rays.dtype)          # (ph,pw,3)
    t["I"] = I
    N = ph * pw
    src3 = I.reshape(1, N, 3).expand(S, N, 3).clone()
    dirs = F.normalize(rp.reshape(S, N, 6)[..., :3], dim=-1)
    origins = rp.reshape(S, N, 6)[..., 3:]
    w = cp.reshape(S, N).clone()
    zt = 1e-4
    zmask = (dirs[..., 2].abs() > zt) & (src3[..., 2].abs() > zt)
    src2 = torch.where(zmask[..., None], src3[..., :2] / src3[..., 2:3], src3[..., :2])
    dst2 = torch.where(zmask[..., None], dirs[..., :2] / dirs[..., 2:3], dirs[..., :2])
    w[~zmask] = 0
    t.update(dirs_n=dirs, origins=origins, zmask=zmask, src2=src2, dst2=dst2, w=w)
    n_sample = max(8, int(N * 0.3))
    n_iter, k8, thr = 100, 8, 0.2
    A_all, scores, inl_best, cand, samples, best_it, err_best = [], [], [], [], [], [], []
    for i in range(0, S, 2):                                                    # official: chunks of 2 frames, generator re-seeded per chunk
        sl = slice(i, min(i + 2, S))
        s_, d_, w_ = src2[sl], dst2[sl], w[sl]
        B = s_.shape[0]
        ci = torch.argsort(w_, descending=True, dim=1)[:, :n_sample]
        gen = torch.Generator(device=rays.device).manual_seed(42)
        ri = torch.stack([torch.randperm(n_sample, device=rays.device, generator=gen)[:k8] for _ in range(n_iter)], 0)
        idx = ci[:, ri]                                                           # (B,n_iter,8)
        bi = torch.arange(B, device=rays.device).view(B, 1, 1).expand_as(idx)
        Hb = R_._find_homography_weighted_batch(s_[bi, idx].flatten(0, 1), d_[bi, idx].flatten(0, 1),
                                                w_[bi, idx].flatten(0, 1)).unflatten(0, (B, n_iter))
        sh = torch.cat([s_, torch.ones_like(s_[..., :1])], -1)
        proj = torch.einsum("bkij,bnj->bkni", Hb, sh)
        pxy = proj[..., :2] / proj[..., 2:3].clamp(min=1e-8)
        err = (pxy - d_[:, None]).norm(dim=-1)                                    # (B,n_iter,N)
        inl = err < thr
        sc = (inl * w_[:, None]).sum(-1)
        bst = sc.argmax(1)
        for b in range(B):
            m = inl[b, bst[b]]
            A = R_._find_homography_weighted(s_[b][m], d_[b][m], w_[b][m]) if m.sum() >= 4 else torch.eye(3, device=rays.device)
            if torch.linalg.det(A) < 0:
                A = -A
            A_all.append(A); scores.append(sc[b]); inl_best.append(m); cand.append(ci[b]); best_it.append(int(bst[b]))
            samples.append(idx[b]); err_best.append(err[b, bst[b]])
    A = torch.stack(A_all)
    Rl, Ll, f_n, pp_n = [], [], [], []
    for a in A:
        Q, L = R_._ql_decomposition(a)
        L = L / L[2, 2]
        Rl.append(Q); Ll.append(L); f_n.append(torch.stack([L[0, 0], L[1, 1]])); pp_n.append(torch.stack([L[2, 0], L[2, 1]]))
    Rm, L, f_n, pp_n = torch.stack(Rl), torch.stack(Ll), torch.stack(f_n), torch.stack(pp_n)
    T = (origins * cp.reshape(S, N, 1)).sum(1) / (cp.reshape(S, N).sum(-1, keepdim=True) + 1e-8)
    f_inv = 1.0 / f_n.clamp(min=0.1, max=10.0)
    fpx = torch.stack([f_inv[:, 0] * W / 2, f_inv[:, 1] * H / 2], -1)
    ppx = torch.stack([(pp_n[:, 0] + 1) * W / 2, (pp_n[:, 1] + 1) * H / 2], -1)
    K = torch.zeros(S, 3, 3, device=rays.device); K[:, 0, 0], K[:, 1, 1] = fpx[:, 0], fpx[:, 1]
    K[:, 0, 2], K[:, 1, 2], K[:, 2, 2] = ppx[:, 0], ppx[:, 1], 1
    c2w = torch.eye(4, device=rays.device).repeat(S, 1, 1); c2w[:, :3, :3], c2w[:, :3, 3] = Rm, T
    t.update(n_sample=n_sample, A=A, R=Rm, L=L, f_n=f_n, pp_n=pp_n, T=T, K=K, c2w=c2w, scores=torch.stack(scores),
             inl=torch.stack(inl_best), cand=torch.stack(cand), samples=torch.stack(samples), best_it=best_it,
             err_best=torch.stack(err_best))
    return t


def export_3d(F_, patches, rays, depth, direct, unp, t, image, H, W, ps=14):
    """real 3-D data of a few patches of frame F_ for every step (pred world frame = frame-0 camera frame, y down, z fwd)"""
    r6 = lambda z: np.round(np.asarray(z, dtype=np.float64), 6).tolist()
    S = rays.shape[0]
    ph, pw = H // ps, W // ps
    R, K, T = t["R"][F_], t["K"][F_], t["T"][F_]
    Ki = torch.linalg.inv(K)
    out = dict(frame=F_, H=H, W=W, ps=ps, patches=[], cams=[])
    for s in range(S):                                         # fitted cameras of all frames (frustum corners at unit z)
        Ks = torch.linalg.inv(t["K"][s]); Rs, Ts = t["R"][s], t["T"][s]
        cor = torch.tensor([[0, 0, 1], [W, 0, 1], [W, H, 1], [0, H, 1]], dtype=torch.float32, device=Ks.device)
        out["cams"].append(dict(T=r6(Ts.cpu()), R=r6(Rs.cpu()), K=r6(t["K"][s].cpu()),
                                corners_dir=r6((Rs @ (Ks @ cor.T)).T.cpu())))
    # context cloud of frame F_ (WORLD_POINTS, every 6 px, image colour)
    sub = (slice(None, None, 6), slice(None, None, 6))
    out["cloud"] = dict(p=r6(unp[F_][sub].reshape(-1, 3).cpu()), c=np.round(image[F_].permute(1, 2, 0)[sub].reshape(-1, 3).cpu().numpy() * 255).astype(int).tolist())
    # the 972 sampled rays of frame F_ (step B/C): sample origin, normalised sampled dir, fitted pinhole dir at same position
    rp = t["rays_patch"][F_].reshape(-1, 6)
    xs = torch.linspace(0, W - 1, pw, device=rays.device); ys = torch.linspace(0, H - 1, ph, device=rays.device)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    pc = torch.stack([xx + .5, yy + .5, torch.ones_like(xx)], -1).reshape(-1, 3)
    fdir = F.normalize((R @ (Ki @ pc.T)).T, dim=-1)
    out["samples"] = dict(o=r6(rp[:, 3:].cpu()), d=r6(F.normalize(rp[:, :3], dim=-1).cpu()), fit_d=r6(fdir.cpu()))
    for (i, j) in patches:
        v0, u0 = i * ps, j * ps
        vv, uu = torch.meshgrid(torch.arange(v0, v0 + ps, device=rays.device), torch.arange(u0, u0 + ps, device=rays.device), indexing="ij")
        vv, uu = vv.reshape(-1), uu.reshape(-1)
        o = rays[F_, vv, uu, 3:]; dr = rays[F_, vv, uu, :3]; d = depth[F_, vv, uu]
        pint = torch.stack([uu.float(), vv.float(), torch.ones_like(uu, dtype=torch.float32)], -1)      # unprojection: integer pixels
        pcen = pint + torch.tensor([.5, .5, 0], device=rays.device)                                    # rays / fit: pixel centres
        udir = (R @ (Ki @ pint.T)).T                                                                   # z-comp in cam = 1
        cdir = (R @ (Ki @ pcen.T)).T
        ang = torch.rad2deg(torch.acos((F.normalize(dr, dim=-1) * F.normalize(cdir, dim=-1)).sum(-1).clamp(-1, 1)))
        # bilinear sample (align_corners=True): output (i,j) reads input index (y_s, x_s)
        x_s, y_s = j * (W - 1) / (pw - 1), i * (H - 1) / (ph - 1)
        x0, y0 = int(np.floor(x_s)), int(np.floor(y_s)); x1, y1 = min(x0 + 1, W - 1), min(y0 + 1, H - 1)
        ax_, ay_ = x_s - x0, y_s - y0
        nb = [(y0, x0, (1 - ax_) * (1 - ay_)), (y0, x1, ax_ * (1 - ay_)), (y1, x0, (1 - ax_) * ay_), (y1, x1, ax_ * ay_)]
        samp = rp[i * pw + j]
        chk = sum(w * rays[F_, y, x] for y, x, w in nb)
        assert float((chk - samp).abs().max()) < 1e-4, "bilinear reconstruction mismatch"
        out["patches"].append(dict(
            ij=[i, j], u0=u0, v0=v0, o=r6(o.cpu()), dir=r6(dr.cpu()), d=r6(d.cpu()), p_direct=r6(direct[F_, vv, uu].cpu()),
            p_unproj=r6(unp[F_, vv, uu].cpu()), unproj_dir=r6(udir.cpu()), ang_deg=r6(ang.cpu()),
            sample=dict(x=x_s, y=y_s, nb=[[y, x, w, (y // ps) == i and (x // ps) == j] for y, x, w in nb],
                        nb_o=r6(torch.stack([rays[F_, y, x, 3:] for y, x, _ in nb]).cpu()),
                        nb_dir=r6(torch.stack([rays[F_, y, x, :3] for y, x, _ in nb]).cpu()),
                        o=r6(samp[3:].cpu()), dir=r6(samp[:3].cpu()), fit_dir=r6(fdir[i * pw + j].cpu()),
                        centre_off_px=float(np.hypot(x_s - (u0 + 6.5), y_s - (v0 + 6.5)))),
            stats=dict(o_spread=float((o - o.mean(0)).norm(dim=-1).mean()), o_to_T=float((o - T).norm(dim=-1).mean()),
                       ang_med=float(ang.median()), ang_max=float(ang.max()), d_med=float(d.median()),
                       dp_med=float((direct[F_, vv, uu] - unp[F_, vv, uu]).norm(dim=-1).median()))))
    json.dump(out, open(f"{OUT}/patches3d.json", "w"))
    print("patches3d:", [(p["ij"], {k: round(v, 5) for k, v in p["stats"].items()}, round(p["sample"]["centre_off_px"], 2)) for p in out["patches"]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", default="scene0013_00_0")
    ap.add_argument("--frame", type=int, default=3)
    ap.add_argument("--patches", type=lambda s: [tuple(map(int, q.split(","))) for q in s.split(";")],
                    default="1,17;13,8;12,26;26,35", help="patch (row,col) list 'i,j;i,j' on the 27x36 grid")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    P = Probe("nvidia/dvlt", max_frames=None)
    m = P.m.eval()
    dev = next(m.parameters()).device
    cl = load_clip(f"{CACHE}/val/{a.clip}.npz", dev)
    gt = cl["gt"]
    S, H, W = gt["depth"].shape
    with torch.no_grad():
        x, rope, _ = dvlt16(P, cl["image"])
        pr = [m._decode(x[j:j + 2], H, W, 1, len(x[j:j + 2]), rope[j:j + 2]) for j in range(0, S, 2)]
    rays = torch.cat([p["rays"][0] for p in pr]).float()
    depth = torch.cat([p["depth"][0, ..., 0] for p in pr]).float()
    conf = torch.cat([p["depth_conf"][0] for p in pr]).float()
    direct = rays[..., 3:] + rays[..., :3] * depth[..., None]
    F_ = a.frame
    rec = dict(clip=a.clip, S=S, H=H, W=W, x_shape=list(x.shape), frame=F_)

    with torch.no_grad(), torch.autocast("cuda", enabled=False):
        off_c2w, off_K = R_.rays_to_pose(rays[None], torch.ones(1, S, H, W, device=dev), H, W, 14)
        t = trace_fit(rays, torch.ones(S, H, W, device=dev), H, W)
        unp, cam_pts, _ = depth_to_world_coords_points(depth, t["c2w"], t["K"])
        # GT sanity: GT rays (pixel centres) -> official fit
        grays = R_.compute_world_rays(gt["c2w"][None].float(), gt["K"][None].expand(1, S, 3, 3).float(), H, W)[0]
        g_c2w, g_K = R_.rays_to_pose(grays[None], torch.ones(1, S, H, W, device=dev), H, W, 14)
    rec["match_official"] = dict(R=float((off_c2w[0, :, :3, :3] - t["R"]).abs().max()), T=float((off_c2w[0, :, :3, 3] - t["T"]).abs().max()),
                                 K=float((off_K[0] - t["K"]).abs().max()))
    print("re-implementation vs official max |diff|:", rec["match_official"])

    # ---------- numbers
    c = t["c2w"]
    rec["gt_K"] = gt["K"].tolist()
    rec["K_frame"] = t["K"][F_].tolist(); rec["A_frame"] = t["A"][F_].tolist(); rec["R_frame"] = t["R"][F_].tolist()
    rec["L_frame"] = t["L"][F_].tolist(); rec["T_frame"] = t["T"][F_].tolist()
    rec["f_px"] = t["K"][:, [0, 1], [0, 1]].tolist(); rec["pp_px"] = t["K"][:, [0, 1], [2, 2]].tolist()
    rec["gtfit_K"] = g_K[0].tolist()
    rec["gtfit_R_err_deg"] = [float(torch.rad2deg(torch.acos(((g_c2w[0, s, :3, :3].T @ gt["c2w"][s, :3, :3].float()).trace() - 1).clamp(-2, 2) / 2)))
                              for s in range(S)]
    rec["n_sample"] = t["n_sample"]; rec["best_it"] = t["best_it"]
    rec["inlier_frac"] = t["inl"].float().mean(1).tolist()
    rec["cand_rows"] = [int(t["cand"][F_].min() // 36), int(t["cand"][F_].max() // 36)]
    rec["err_best_q"] = torch.quantile(t["err_best"][F_], torch.tensor([.5, .9, .99, 1.], device=dev)).tolist()
    # pixel-level consistency of the predicted ray field with the fitted camera
    u = torch.arange(W, device=dev) + 0.5; v = torch.arange(H, device=dev) + 0.5
    vv, uu = torch.meshgrid(v, u, indexing="ij")
    pix = torch.stack([uu, vv, torch.ones_like(uu)], -1)
    fit_dir = torch.einsum("sij,sjk,hwk->shwi", c[:, :3, :3], torch.linalg.inv(t["K"]), pix)
    ang = torch.rad2deg(torch.acos((F.normalize(fit_dir, dim=-1) * F.normalize(rays[..., :3], dim=-1)).sum(-1).clamp(-1, 1)))
    dz = (torch.einsum("sij,shwj->shwi", c[:, :3, :3].transpose(1, 2), rays[..., :3])[..., 2])   # z-comp of pred dir in fitted cam frame
    ospread = (rays[..., 3:] - t["T"][:, None, None]).norm(dim=-1)
    scene = (direct - direct.reshape(-1, 3).mean(0)).norm(dim=-1).median()
    dpts = (direct - unp).norm(dim=-1)
    rec["ang_deg_q"] = {s: torch.quantile(ang[s].flatten()[::7], torch.tensor([.5, .9, .99], device=dev)).tolist() for s in range(S)}
    rec["dirz_q"] = torch.quantile(dz.flatten()[::31], torch.tensor([.01, .5, .99], device=dev)).tolist()
    rec["ospread_rel_q"] = torch.quantile((ospread / scene).flatten()[::31], torch.tensor([.5, .9, .99], device=dev)).tolist()
    rec["dpts_rel_q"] = torch.quantile((dpts / depth).flatten()[::31], torch.tensor([.5, .9, .99], device=dev)).tolist()
    rec["scene_scale"] = float(scene)
    rec["halfpx_rel"] = float(0.5 / t["K"][:, 0, 0].mean())
    # GT comparisons (scale/alignment-invariant)
    sc_, Ra, ta = umeyama(t["T"].double(), gt["c2w"][:, :3, 3].double())
    rad = (gt["c2w"][:, :3, 3] - gt["c2w"][:, :3, 3].mean(0)).norm(dim=-1).mean()
    rec["ate_rel"] = float((sc_ * t["T"].double() @ Ra.T + ta - gt["c2w"][:, :3, 3].double()).norm(dim=-1).pow(2).mean().sqrt() / rad)
    json.dump(rec, open(f"{OUT}/numbers.json", "w"), indent=1)
    export_3d(F_, a.patches, rays, depth, direct, unp, t, cl["image"][0], H, W)

    # ---------- figures
    img = cl["image"][0, F_].permute(1, 2, 0).cpu().numpy()
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10})
    cpu = lambda z: z.detach().float().cpu().numpy()

    # fig1: per-pixel decoded quantities of one frame
    fig, ax = plt.subplots(2, 3, figsize=(13, 6.2))
    ax[0, 0].imshow(img); ax[0, 0].set_title(f"input frame {F_}  (H×W = {H}×{W})")
    im = ax[0, 1].imshow(cpu(depth[F_]), cmap="viridis"); ax[0, 1].set_title("depth d = exp(min(x,15))   (S,H,W)"); fig.colorbar(im, ax=ax[0, 1], shrink=.8)
    dn = F.normalize(rays[F_, ..., :3], dim=-1); ax[0, 2].imshow(cpu(dn * .5 + .5)); ax[0, 2].set_title("ray dir (ch 0:3), normalised, as RGB")
    im = ax[1, 0].imshow(cpu(ospread[F_] / scene), cmap="magma"); ax[1, 0].set_title("‖o(pixel) − T‖ / scene scale   (ch 3:6)"); fig.colorbar(im, ax=ax[1, 0], shrink=.8)
    im = ax[1, 1].imshow(cpu(ang[F_]), cmap="magma", vmax=float(torch.quantile(ang[F_].flatten()[::7], .99))); ax[1, 1].set_title("∠(pred dir, fitted-camera ray)  [deg]"); fig.colorbar(im, ax=ax[1, 1], shrink=.8)
    im = ax[1, 2].imshow(cpu(conf[F_]), cmap="cividis"); ax[1, 2].set_title("depth_conf = exp(c)+1  (NOT used: uniform weights)"); fig.colorbar(im, ax=ax[1, 2], shrink=.8)
    for q in ax.flat: q.set_xticks([]); q.set_yticks([])
    fig.tight_layout(); fig.savefig(f"{OUT}/f1_decoded.png", dpi=110); plt.close(fig)

    # fig2: downsampling positions (align_corners=True) vs patch centres
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
    ax[0].imshow(img)
    xs = np.linspace(0, W - 1, 36); ys = np.linspace(0, H - 1, 27)
    gx, gy = np.meshgrid(xs, ys); cx_, cy_ = np.meshgrid(np.arange(36) * 14 + 7, np.arange(27) * 14 + 7)
    ax[0].scatter(cx_, cy_, s=6, c="#4cc9f0", label="patch centre (14i+7)"); ax[0].scatter(gx, gy, s=6, c="#f72585", label="bilinear sample pos (align_corners)")
    ax[0].legend(loc="lower right", fontsize=8); ax[0].set_title("rays (S,378,504,6) → rays_patch (S,27,36,6): where it samples")
    off = np.sqrt((gx - cx_) ** 2 + (gy - cy_) ** 2)
    im = ax[1].imshow(off, cmap="viridis"); fig.colorbar(im, ax=ax[1], shrink=.8); ax[1].set_title("sample-pos offset from patch centre [px]  (27×36)")
    for q in ax: q.set_xticks([]); q.set_yticks([])
    fig.tight_layout(); fig.savefig(f"{OUT}/f2_downsample.png", dpi=110); plt.close(fig)

    # fig3: src / dst 2-D points, candidate set, one RANSAC sample
    s2, d2 = cpu(t["src2"][F_]), cpu(t["dst2"][F_]); ci = cpu(t["cand"][F_]).astype(int); smp = cpu(t["samples"][F_][t["best_it"][F_]]).astype(int)
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.4))
    ax[0].scatter(s2[:, 0], s2[:, 1], s=4, c="#999"); ax[0].scatter(s2[ci, 0], s2[ci, 1], s=4, c="#f4a261", label=f"candidates (top {t['n_sample']} by weight)")
    ax[0].scatter(s2[smp, 0], s2[smp, 1], s=40, marker="x", c="#e63946", label="best sample (8 pts)"); ax[0].invert_yaxis(); ax[0].set_aspect("equal")
    ax[0].set_title("src: identity grid  (x_n−1, y_n−1)   972×2"); ax[0].legend(fontsize=7, loc="lower right")
    ax[1].scatter(d2[:, 0], d2[:, 1], s=4, c=np.arange(len(d2)) // 36, cmap="viridis"); ax[1].scatter(d2[smp, 0], d2[smp, 1], s=40, marker="x", c="#e63946")
    ax[1].invert_yaxis(); ax[1].set_aspect("equal"); ax[1].set_title("dst: world-frame dir / z   972×2  (colour = patch row)")
    Ab = t["A"][F_]; sh = torch.cat([t["src2"][F_], torch.ones_like(t["src2"][F_][:, :1])], -1) @ Ab.T; pj = cpu(sh[:, :2] / sh[:, 2:])
    e = np.linalg.norm(pj - d2, axis=1)
    ax[2].hist(cpu(t["err_best"][F_]), bins=60, color="#457b9d", alpha=.8, label="best RANSAC H (8 pts)")
    ax[2].hist(e, bins=60, color="#e76f51", alpha=.6, label="final refit A (all inliers)"); ax[2].axvline(0.2, c="k", ls="--", label="threshold 0.2")
    ax[2].set_yscale("log"); ax[2].set_xlabel("‖H·src − dst‖  (normalised 2-D units)"); ax[2].legend(fontsize=7); ax[2].set_title("transfer error of the 972 patches")
    fig.tight_layout(); fig.savefig(f"{OUT}/f3_ransac_points.png", dpi=110); plt.close(fig)

    # fig4: RANSAC score per iteration for every frame
    fig, ax = plt.subplots(1, 1, figsize=(8, 3.2))
    for s in range(S):
        ax.plot(cpu(t["scores"][s]), lw=1, label=f"frame {s}")
    ax.axhline(972, c="k", ls=":", lw=1); ax.set_xlabel("RANSAC iteration (100, each = 8 random candidates)"); ax.set_ylabel("score = #inliers (w=1)")
    ax.set_title("inlier count per hypothesis (threshold 0.2)"); ax.legend(fontsize=7, ncol=4)
    fig.tight_layout(); fig.savefig(f"{OUT}/f4_ransac_scores.png", dpi=110); plt.close(fig)

    # fig5: origins (top view) vs T vs aligned GT centres
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.8))
    o = cpu(t["origins"]); Tn = cpu(t["T"]); gc = cpu(gt["c2w"][:, :3, 3])
    al = cpu(sc_.float() * t["T"] @ Ra.float().T + ta.float())
    for s in range(S):
        ax[0].scatter(o[s, :, 0], o[s, :, 2], s=2, alpha=.4)
    ax[0].scatter(Tn[:, 0], Tn[:, 2], c="k", marker="+", s=80, label="T = mean of 972 origins"); ax[0].set_aspect("equal")
    ax[0].set_title("per-patch origins o (x–z, pred frame), 8 frames"); ax[0].legend(fontsize=7)
    ax[1].plot(gc[:, 0], gc[:, 2], "o-", c="#2a9d8f", label="GT centres"); ax[1].plot(al[:, 0], al[:, 2], "x--", c="#e76f51", label="T after Sim3 to GT")
    ax[1].set_aspect("equal"); ax[1].legend(fontsize=7); ax[1].set_title(f"trajectory, ATE/radius = {rec['ate_rel']:.3f}")
    fig.tight_layout(); fig.savefig(f"{OUT}/f5_origins.png", dpi=110); plt.close(fig)

    # fig6: direct vs unprojected points
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
    im = ax[0].imshow(cpu(dpts[F_] / depth[F_]), cmap="magma", vmax=float(torch.quantile((dpts[F_] / depth[F_]).flatten()[::7], .99)))
    ax[0].set_title("‖P_direct − P_unproj‖ / d   (frame)"); fig.colorbar(im, ax=ax[0], shrink=.8); ax[0].set_xticks([]); ax[0].set_yticks([])
    sub = slice(None, None, 6)
    pd_ = cpu(direct[:, sub, sub].reshape(-1, 3)); pu = cpu(unp[:, sub, sub].reshape(-1, 3))
    ax[1].scatter(pd_[:, 0], pd_[:, 2], s=.2, c="#e76f51", alpha=.3); ax[1].set_aspect("equal"); ax[1].set_title("WORLD_POINTS_DIRECT = o + d·dir  (top view)")
    ax[2].scatter(pu[:, 0], pu[:, 2], s=.2, c="#264653", alpha=.3); ax[2].set_aspect("equal"); ax[2].set_title("WORLD_POINTS = R·d·K⁻¹[u,v,1] + T  (top view)")
    lim = (np.percentile(pu[:, 0], [1, 99]), np.percentile(pu[:, 2], [1, 99]))
    for q in ax[1:]: q.set_xlim(*lim[0]); q.set_ylim(*lim[1])
    fig.tight_layout(); fig.savefig(f"{OUT}/f6_points.png", dpi=110); plt.close(fig)

    # fig7: per-frame fitted intrinsics vs GT
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.2))
    fp = np.array(rec["f_px"]); pp = np.array(rec["pp_px"]); Kg = np.array(rec["gt_K"])
    ax[0].plot(fp[:, 0], "o-", label="fx"); ax[0].plot(fp[:, 1], "s-", label="fy"); ax[0].axhline(Kg[0, 0], c="k", ls="--", label="GT f")
    ax[0].set_xlabel("frame"); ax[0].set_title("focal per frame [px] (fitted independently)"); ax[0].legend(fontsize=7)
    ax[1].plot(pp[:, 0], "o-", label="cx"); ax[1].plot(pp[:, 1], "s-", label="cy"); ax[1].axhline(Kg[0, 2], c="C0", ls="--"); ax[1].axhline(Kg[1, 2], c="C1", ls="--")
    ax[1].set_xlabel("frame"); ax[1].set_title("principal point per frame [px] (dashed = GT)"); ax[1].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(f"{OUT}/f7_intrinsics.png", dpi=110); plt.close(fig)
    print(json.dumps({k: v for k, v in rec.items() if k not in ("gtfit_K",)}, indent=0)[:4000])


if __name__ == "__main__":
    main()
