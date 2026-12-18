#!/usr/bin/env python3
"""Evaluate the trained residual loops (lora_res, lora_nores) - inference only.

(1) s10 scene (27 frames, ScanNet++ DSLR) with REAL RoMa matches (RoMa-only filter, 3000 random matches per directed pair, like
    training density) and, for comparison, with GT matches;  ScanNet val and BundleFusion OOD with GT matches (as in training).
(2) Cameras in two ways for every method and K: the camera HEAD (used in training) and a rigid camera FITTED TO THE DECODED RAYS
    (DLT over all pixels -> RQ, shared median-free mean intrinsics, centre = mean ray origin; DVLT's official cameras also come
    from the rays).  Baseline DVLT original schedule K16 in both ways.
Optional: --h-off also evaluates the trained models with the residual switched off at inference.
  python reproj_train/evaluate.py   -> out/reproj_train/eval/{summary.txt, eval.json}
"""
import argparse
from types import SimpleNamespace
import glob
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from dvlt_probe import Probe  # noqa: E402
from dvlt.util.preprocess import load_sequence, preprocess_images  # noqa: E402
from dvlt.common.constants import DataField  # noqa: E402
from reproj_train.model import ResidualLoop, residual_features, gt_matches, metrics, umeyama  # noqa: E402
from reproj_train.train import load_clip  # noqa: E402

CACHE = "/storage/user/zhtia/reproj_train_cache"
SC = f"{ROOT}/out/data/gt_00777c41d4_s10"


def rigid_cameras(rays):
    """rigid cameras fitted to the rays (as token_ba_v6.rigid_cameras_diff, but for any image size): DLT normal matrix over all
    pixels -> eigh -> RQ, shared intrinsics = mean, centre = mean ray origin.  -> k (4,), R c2w (S,3,3), c (S,3)"""
    Sf, H, W = rays.shape[:3]
    yy, xx = torch.meshgrid(torch.arange(H, device=rays.device) + 0.5, torch.arange(W, device=rays.device) + 0.5, indexing="ij")
    d = rays[..., :3].reshape(Sf, -1, 3).double(); d = d / d.norm(dim=-1, keepdim=True)
    un, vn = (xx.reshape(-1) * 2 / W - 1).double(), (yy.reshape(-1) * 2 / H - 1).double()
    DD = torch.einsum("sni,snj->sij", d, d)
    DU = torch.einsum("n,sni,snj->sij", un, d, d); DV = torch.einsum("n,sni,snj->sij", vn, d, d)
    DW = torch.einsum("n,sni,snj->sij", un ** 2 + vn ** 2, d, d)
    Z = torch.zeros_like(DD)
    MtM = torch.cat([torch.cat([DD, Z, -DU], -1), torch.cat([Z, DD, -DV], -1), torch.cat([-DU, -DV, DW], -1)], -2)
    V = torch.linalg.eigh(MtM)[1][..., 0].reshape(Sf, 3, 3)
    T = torch.tensor([[W / 2, 0, W / 2], [0, H / 2, H / 2], [0, 0, 1.0]], device=rays.device, dtype=torch.float64)
    A = T @ V
    A = A * torch.sign(torch.einsum("sj,snj->sn", A[:, 2], d).median(1).values)[:, None, None]
    q, r = torch.linalg.qr(A.flip(-2).transpose(-1, -2))
    K = r.transpose(-1, -2).flip(-2).flip(-1); Rt = q.transpose(-1, -2).flip(-2)
    Dg = torch.sign(torch.diagonal(K, dim1=-2, dim2=-1))
    K = K * Dg[:, None, :]; Rt = Dg[:, :, None] * Rt
    Rt = Rt * torch.sign(torch.linalg.det(Rt))[:, None, None]
    K = K / K[:, 2:3, 2:3]
    k = torch.stack([K[:, 0, 0], K[:, 1, 1], K[:, 0, 2], K[:, 1, 2]], -1).mean(0)
    return k.float(), Rt.transpose(-1, -2).float(), rays[..., 3:].reshape(Sf, -1, 3).mean(1)


def decode_all(loop, x, rope, H, W, chunk=4):
    ds, ps, rs = [], [], []
    for j in range(0, x.shape[0], chunk):
        pr = loop.m._decode(x[j:j + chunk], H, W, 1, len(x[j:j + chunk]), rope[j:j + chunk])
        ds.append(pr["depth"][0, ..., 0].float()); ps.append(pr["pose_enc"][0].float()); rs.append(pr["rays"][0].float())
    return torch.cat(ds), torch.cat(ps), torch.cat(rs)


@torch.no_grad()
def ray_camera_metrics(rays, gt):
    """rigid cameras fitted to the rays -> ATE, relative rotation error, focal error (same definitions as model.metrics)"""
    k, R, c = rigid_cameras(rays.float())
    K, c2w = gt["K"], gt["c2w"]
    Rg, cg = c2w[:, :3, :3].double(), c2w[:, :3, 3].double()
    sc, Ra, ta = umeyama(c.double(), cg)
    ate = float(((sc * c.double() @ Ra.T + ta - cg).norm(dim=-1).pow(2).mean().sqrt()) / (cg - cg.mean(0)).norm(dim=-1).mean())
    E = torch.einsum("aji,bjk->abik", R.double(), R.double()).transpose(-1, -2) @ torch.einsum("aji,bjk->abik", Rg, Rg)
    ang = torch.rad2deg(torch.acos(((E.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2).clamp(-1, 1)))
    S = len(R)
    rot = float(ang[~torch.eye(S, dtype=torch.bool, device=ang.device)].mean())
    focal = float(((k[0] / K[0, 0] - 1).abs() + (k[1] / K[1, 1] - 1).abs()) / 2)
    return dict(ate_rays=ate, rot_rays=rot, focal_rays=focal)


@torch.no_grad()
def run_loop(loop, P, image, gt, mt, Ks, use_res):
    x, rope, (B, S, H, W) = P.init_state(image)
    x = x.float()
    out = {}
    with torch.autocast("cuda", dtype=torch.bfloat16):
        d, pose, rays = decode_all(loop, x, rope, H, W)
        for k in range(1, max(Ks) + 1):
            fp, fc, _ = loop.features(d, pose, mt, H, W, use=use_res)
            x = loop.step(x, fp, fc, rope, S)
            d, pose, rays = decode_all(loop, x, rope, H, W)
            if k in Ks:
                m = metrics(d.float(), pose.float(), gt, H, W)
                m["res_med"] = residual_features(d, pose, mt, H, W)[2].get("res_med", float("nan"))
                m.update(ray_camera_metrics(rays, gt))
                out[k] = m
    return out


@torch.no_grad()
def run_dvlt(P, loop, image, gt, mt, K=16):
    x, rope, (B, S, H, W) = P.init_state(image)
    x = x.float(); ts = torch.linspace(0, 1, K).tolist()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(K):
            x = P.m._interval_step(x, ts[i], ts[i + 1] if i + 1 < K else 1.0, rope, B, S).float()
        d, pose, rays = decode_all(loop, x, rope, H, W)
    m = metrics(d.float(), pose.float(), gt, H, W)
    m["res_med"] = residual_features(d, pose, mt, H, W)[2].get("res_med", float("nan"))
    m.update(ray_camera_metrics(rays, gt))
    return m


def load_trained(m, path, dev):
    ck = torch.load(path, map_location="cpu")
    loop = ResidualLoop(m, lora_rank=ck["args"]["rank"], target_rms=ck["target_rms"], u_type=ck["args"].get("u", "mlp"),
                        dz_clip=ck["args"].get("dz_clip", 0.0), dz_mode=ck["args"].get("dz_mode", "hard"),
                        dz_learn=ck["args"].get("dz_learn", False), dz_max=ck["args"].get("dz_max", 1.0)).to(dev)
    with torch.no_grad():
        if ck.get("dz_theta") is not None:
            loop.dz_theta.copy_(ck["dz_theta"])
        if "in_scale" in ck:
            loop.in_scale.copy_(ck["in_scale"])
        loop.stat.g_frame.copy_(ck["gates"][0]); loop.stat.g_global.copy_(ck["gates"][1])
        loop.U.load_state_dict(ck["U"])
        for p, v in zip(loop.lora, ck["lora"]):
            p.copy_(v)
    loop.eval()
    return loop, ck["step"]


def s10_data(dev, img_size, per_pair, seed=0):
    from reproj_loop.explicit_ba import load_matches                  # RoMa-only filter (DVLT grid 336x504)
    frames = load_sequence(f"{SC}/probe_input")[1][:27]
    image = preprocess_images(frames, img_size=img_size, patch_size=14, device=dev)[DataField.IMAGES]
    H, W = image.shape[-2:]
    z = np.load(f"{SC}/gt.npz"); meta = np.load(f"{SC}/roma/meta.npz")
    gd = F.interpolate(torch.from_numpy(z["depth"])[:, None].float(), size=(H, W), mode="nearest")[:, 0].to(dev)
    c2w = torch.from_numpy(meta["c2w"]).double(); c2w = (torch.linalg.inv(c2w[0])[None] @ c2w).float().to(dev)
    gt = dict(depth=gd, K=torch.from_numpy(meta["K"]).float().to(dev), c2w=c2w)
    M, npair = load_matches()
    g = torch.Generator(device=dev).manual_seed(seed)
    keep = []
    for p in range(npair):
        idx = (M["pair"] == p).nonzero()[:, 0]
        keep.append(idx[torch.randperm(len(idx), generator=g, device=dev)[:per_pair]])
    keep = torch.cat(keep)
    roma = dict(src=M["src"][keep], tgt=M["tgt"][keep], u=M["u"][keep])
    gtm = gt_matches(gd, gt["K"], c2w, per_pair, g)
    return image, gt, roma, gtm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["lora_res", "lora_nores"])
    ap.add_argument("--nores-runs", nargs="*", default=["lora_nores", "v2_nores"], help="runs trained with h = 0 (evaluated with h = 0)")
    ap.add_argument("--K", type=int, nargs="*", default=[4, 8, 16, 24, 32, 64])
    ap.add_argument("--per-pair", type=int, default=3000)
    ap.add_argument("--h-off", action="store_true", help="also evaluate the trained models with h switched off at inference")
    ap.add_argument("--out", default=f"{ROOT}/out/reproj_train/eval")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    P = Probe("nvidia/dvlt", max_frames=None); m = P.m; m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    dev = next(m.parameters()).device

    # datasets: (name, list of (image, gt, matches))
    data = {}
    for sp in ("val", "ood_bf"):
        items = []
        for i, f in enumerate(sorted(glob.glob(f"{CACHE}/{sp}/*.npz"))):
            c = load_clip(f, dev)
            g = torch.Generator(device=dev).manual_seed(i)
            items.append((c["image"], c["gt"], gt_matches(c["gt"]["depth"], c["gt"]["K"], c["gt"]["c2w"], 4000, g)))
        data[sp] = items
    image, gt, roma, gtm = s10_data(dev, P.img_size, a.per_pair)
    data["s10_roma"] = [(image, gt, roma)]
    data["s10_gtmatch"] = [(image, gt, gtm)]
    print("data: " + ", ".join(f"{k} {len(v)}" for k, v in data.items()) + f" | s10 RoMa matches {len(roma['src'])}, GT matches {len(gtm['src'])}", flush=True)

    mean = lambda ds: {k: float(np.mean([d[k] for d in ds])) for k in ds[0]}
    res, L = {}, []
    base_loop = SimpleNamespace(m=m)                                                # decode helper only (no LoRA)
    for sp, items in data.items():
        b = mean([run_dvlt(P, base_loop, im, g, mt) for im, g, mt in items])
        res.setdefault(sp, {})["dvlt_K16"] = b
        L.append(f"[{sp}] DVLT K16: absrel {b['absrel']:.4f} | head ATE {b['ate']:.4f} rot {b['rot']:.2f} | rays ATE {b['ate_rays']:.4f} "
                 f"rot {b['rot_rays']:.2f} | res {b['res_med']:.2f}")
        print(L[-1], flush=True)
    for run in a.runs:
        loop, step = load_trained(m, f"{ROOT}/out/reproj_train/{run}/best.pt", dev)
        nores = run in a.nores_runs
        modes = [(run, not nores)] + ([(f"{run}_hoff", False)] if a.h_off and not nores else [])
        for name, use in modes:
            for sp, items in data.items():
                outs = [run_loop(loop, P, im, g, mt, a.K, use) for im, g, mt in items]
                r = {k: mean([o[k] for o in outs]) for k in a.K}
                res[sp][name] = r
                for k in a.K:
                    q = r[k]
                    L.append(f"[{sp}] {name} (best step {step}) K{k}: absrel {q['absrel']:.4f} | head ATE {q['ate']:.4f} rot {q['rot']:.2f} | "
                             f"rays ATE {q['ate_rays']:.4f} rot {q['rot_rays']:.2f} | res {q['res_med']:.2f}")
                print("\n".join(L[-len(a.K):]), flush=True)
        # remove LoRA wrappers before loading the next run (restore the frozen base layers)
        attn = m.recurrent_blocks[0].global_attn.attn
        attn.qkv, attn.proj = attn.qkv.base, attn.proj.base
    open(f"{a.out}/summary.txt", "w").write("\n".join(L) + "\n")
    json.dump(res, open(f"{a.out}/eval.json", "w"), indent=1)
    print("saved", a.out, flush=True)


if __name__ == "__main__":
    main()
