#!/usr/bin/env python3
"""v11 stage 1 = train ONLY the residual embedding by direct supervision: the realised change must equal the requested correction.
Model: reproj_train/model_v11.py (difference form z ← z + B(z+e) − B(z), B = DVLT loop block with gates folded at (1,1), FROZEN).
Design: reproj_loop/README.md "v11 stage 1".
Per step: ScanNet clip (4–16 frames), dense noisy GT matches -> model A (DVLT, K ∈ {8,16,24,32}, no grad) -> n0 ~ U{0..8} calls with the
CURRENT embedding (no grad) -> at that state: decode, DLT cameras, correction map (Δ, H) -> ONE call with grad -> decode again ->
realised δ = A⁻¹ ΔX  (A = ρ [d̂, t₁, t₂], so δ = [d̂, t₁, t₂]ᵀ ΔX / ρ)  ->
    L = Σ_matched (δ − Δ)ᵀ H (δ − Δ) / Σ_matched Δᵀ H Δ          (residual-space metric; e = 0 ⇒ L = 1, perfect execution ⇒ L = 0)
Unmatched pixels are NOT constrained.  Decodes in fp32 (bf16 depth resolution ~0.4 % vs requested |Δl| ~1.5 %).
python reproj_train/train_v11s1.py --run v11s1 --resume"""
import argparse
import glob
import json
import math
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from dvlt_probe import Probe  # noqa: E402
from reproj_train.model_v4 import rigid_cameras  # noqa: E402
from reproj_train.model_v5 import decode, dvlt16  # noqa: E402
from reproj_train.model_v10 import dense_gt_matches  # noqa: E402
from reproj_train.model_v11 import LoopV11, correction_map, dvlt_loss, gt_batch, make_loss  # noqa: E402
from reproj_train.train import CACHE, EMA, ScanNetStream, to_dev  # noqa: E402


def dec(m, x, rope, H, W, bf16):
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
        return decode(m, x, rope, H, W)


def basis(d, rays, R):
    """per pixel orthonormal [d̂, t₁, t₂] (S,H,W,3,3 columns) and ρ = d‖dir‖ — A = ρ · basis (as correction_map)"""
    S = d.shape[0]
    dirs = rays[..., :3]
    dh = dirs / dirs.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    ex = R[:, None, None, :, 0].expand_as(dh)
    t1 = ex - (ex * dh).sum(-1, keepdim=True) * dh
    t1 = t1 / t1.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    t2 = torch.cross(dh, t1, dim=-1)
    return torch.stack([dh, t1, t2], -1), d * dirs.norm(dim=-1)


def stage1_loss(d, rays, d2, rays2, R, info):
    """-> L (scalar, grad through d2 / rays2), stats"""
    mk = info["matched"]
    B, rho = basis(d, rays, R)
    X = rays[..., 3:] + rays[..., :3] * d[..., None]
    X2 = rays2[..., 3:] + rays2[..., :3] * d2[..., None]
    dX = (X2 - X)[mk]                                                       # (n,3)
    delta_r = torch.einsum("nij,ni->nj", B[mk], dX) / rho[mk][:, None]      # realised, A-basis
    Dq, Hq = info["delta"][mk], info["H"][mk]
    err = delta_r - Dq
    num = torch.einsum("ni,nij,nj->n", err, Hq, err).sum()
    den = torch.einsum("ni,nij,nj->n", Dq, Hq, Dq).sum().clamp_min(1e-12)
    L = num / den
    with torch.no_grad():
        dXq = torch.einsum("nij,nj->ni", B[mk], Dq) * rho[mk][:, None]     # requested ΔX
        dot = float((dX * dXq).sum()); nq = float((dXq * dXq).sum())
        st = dict(gain=dot / max(nq, 1e-30), cos=dot / max(float(dX.norm() * dXq.norm()), 1e-30),
                  gain_H=float(torch.einsum("ni,nij,nj->n", delta_r, Hq, Dq).sum() / den),
                  dl_gain=float((delta_r[:, 0] * Dq[:, 0]).sum() / (Dq[:, 0] ** 2).sum().clamp_min(1e-30)),
                  dl_cos=float((delta_r[:, 0] * Dq[:, 0]).sum() / (delta_r[:, 0].norm() * Dq[:, 0].norm()).clamp_min(1e-30)),
                  unm_over_m=float((X2 - X)[~mk].norm(dim=-1).pow(2).mean().sqrt() / dX.norm(dim=-1).pow(2).mean().sqrt().clamp_min(1e-30)))
    return L, st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="v11s1")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--lr", type=float, default=1e-4, help="residual embedding")
    ap.add_argument("--wd", type=float, default=0.0)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--k-start", type=int, nargs="+", default=[8, 16, 24, 32])
    ap.add_argument("--n0", type=int, nargs=2, default=[0, 8], help="calls with the current embedding before the supervised one")
    ap.add_argument("--c-scale", type=float, nargs=3, default=[1.0, 4.0, 4.0])
    ap.add_argument("--bf16-decode", action="store_true", help="decode in bf16 (default fp32)")
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--noise", type=float, default=0.5)
    ap.add_argument("--max-matches", type=int, default=6_000_000)
    ap.add_argument("--smin", type=int, default=4)
    ap.add_argument("--smax", type=int, default=16)
    ap.add_argument("--stride-min", type=int, default=15)
    ap.add_argument("--stride-max", type=int, default=45)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--ckpt-every", type=int, default=50)
    ap.add_argument("--snap-every", type=int, default=500)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    out = f"{ROOT}/out/reproj_train/{a.run}"
    os.makedirs(f"{out}/snapshots", exist_ok=True)
    bf = a.bf16_decode

    P = Probe("nvidia/dvlt", max_frames=None)
    m = P.m; m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    dev = next(m.parameters()).device
    pstart = m.patch_start_idx
    from residual_opt.data_scannet import list_scenes
    val_rooms = {str(np.load(f)["image_file"]).split("/")[-1][:9] for f in glob.glob(f"{CACHE}/val/*.npz")}
    scenes = [s for s in list_scenes() if s[:9] not in val_rooms]
    stream = torch.utils.data.DataLoader(ScanNetStream(scenes, a.smin, a.smax, a.stride_min, a.stride_max, a.seed),
                                         batch_size=None, num_workers=a.workers, prefetch_factor=2, persistent_workers=True)
    data_it = iter(stream)
    gen = torch.Generator(device=dev).manual_seed(a.seed)

    loop = LoopV11(m.recurrent_blocks[0]).to(dev).eval()
    loop.diff = True
    for p in loop.parameters():
        p.requires_grad_(False)
    loop.embed.weight.requires_grad_(True)
    params = [loop.embed.weight]
    LOSS = make_loss().to(dev)
    print(f"v11 stage 1 | trainable: embedding only {loop.embed.weight.numel() / 1e6:.2f}M lr {a.lr:.0e} (B + gates frozen, diff form) | "
          f"A steps {a.k_start} | n0 {a.n0} + 1 supervised call | loss Σ(δ−Δ)ᵀH(δ−Δ)/ΣΔᵀHΔ on matched px | C scales {a.c_scale} | "
          f"decode {'bf16' if bf else 'fp32'} | dense GT matches stride {a.stride} σ {a.noise}px", flush=True)

    opt = torch.optim.AdamW([dict(params=params, lr=a.lr, weight_decay=a.wd)])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, s / a.warmup) * 0.5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps)))
    ema = EMA(params, a.ema) if a.ema > 0 else None
    rng = np.random.default_rng(a.seed)
    start = 1

    def save_weights(path, step):
        torch.save(dict(params=[p.detach().cpu() for p in params], args=vars(a), step=step, stage=1), path)

    if a.resume and os.path.exists(f"{out}/last.pt"):
        ck = torch.load(f"{out}/last.pt", map_location="cpu", weights_only=False)
        with torch.no_grad():
            for p, v in zip(params, ck["params"]):
                p.copy_(v)
        opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        if ema is not None and ck.get("ema") is not None:
            for s_, v in zip(ema.shadow, ck["ema"]):
                s_.copy_(v)
        rng.bit_generator.state = ck["rng"]; gen.set_state(ck["gen"])
        start = ck["step"] + 1
        print(f"resumed from step {ck['step']}", flush=True)
    else:
        save_weights(f"{out}/snapshots/step000000.pt", 0)

    t0 = time.time()
    keys = ("L", "gain", "cos", "gain_H", "dl_gain", "dl_cos", "unm_over_m", "gt_before", "gt_after", "r_before", "r_after")
    run = {k: 0.0 for k in keys}; run["n"] = 0; run["sec"] = 0.0
    for step in range(start, a.steps + 1):
        t_step = time.time()
        cl = to_dev(next(data_it), dev)
        gt = cl["gt"]
        S, H, W = gt["depth"].shape
        mt = dense_gt_matches(gt["depth"], gt["K"], gt["c2w"], gen, a.stride, a.noise, max_total=a.max_matches)
        batch = gt_batch(gt, cl["image"])
        K = int(rng.choice(a.k_start))
        n0 = int(rng.integers(a.n0[0], a.n0[1] + 1))
        with torch.no_grad():
            x, rope, _ = dvlt16(P, cl["image"], K)
            x = x.float()
            for i in range(n0):
                d, rays = dec(m, x, rope, H, W, True)
                k, R, c = rigid_cameras(rays)
                Cm, _ = correction_map(d, rays, k, R, c, mt, 0.01 * float(d.median()), scales=a.c_scale)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    x = loop.call(x, loop.inject(Cm, pstart), rope, S).float()
            d, rays = dec(m, x, rope, H, W, bf)
            k, R, c = rigid_cameras(rays)
            Cm, info = correction_map(d, rays, k, R, c, mt, 0.01 * float(d.median()), scales=a.c_scale, return_H=True)
            gt_before = float(dvlt_loss(LOSS, d, rays, batch)[0])
        t_nograd = time.time() - t_step
        with torch.autocast("cuda", dtype=torch.bfloat16):
            x2 = loop.call(x, loop.inject(Cm, pstart), rope, S).float()
        d2, rays2 = dec(m, x2, rope, H, W, bf)
        L, st = stage1_loss(d, rays, d2, rays2, R, info)
        opt.zero_grad(set_to_none=True)
        lv = float(L)
        skipped, gn = False, 0.0
        if math.isfinite(lv):
            L.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(params, a.clip))
            if math.isfinite(gn):
                opt.step()
                if ema is not None:
                    ema.update()
            else:
                skipped = True
        else:
            skipped = True
        sched.step()
        with torch.no_grad():
            gt_after = float(dvlt_loss(LOSS, d2.detach(), rays2.detach(), batch)[0])
            k2, R2, c2 = rigid_cameras(rays2.detach())
            _, info2 = correction_map(d2.detach(), rays2.detach(), k2, R2, c2, mt, 0.01 * float(d2.median()), scales=a.c_scale)
        st.update(L=lv, gt_before=gt_before, gt_after=gt_after, r_before=info["r_mean"], r_after=info2["r_mean"])
        sec = time.time() - t_step
        with open(f"{out}/diag.jsonl", "a") as fh:
            fh.write(json.dumps(dict(step=step, clip=cl["name"], S=S, K=K, n0=n0, **st, matched=float(info["matched"].float().mean()),
                                     grad=gn, skipped=skipped, lr=opt.param_groups[0]["lr"], t_nograd=t_nograd, sec=sec,
                                     mem_gb=torch.cuda.max_memory_allocated() / 2**30)) + "\n")
        for kk in keys:
            run[kk] += st[kk]
        run["n"] += 1; run["sec"] += sec
        if step % 25 == 0 or step <= 3:
            n = max(run["n"], 1)
            g = lambda kk: run[kk] / n
            print(f"step {step:>5} | L {g('L'):.4f} | gain {g('gain'):.3f} cos {g('cos'):.3f} gain_H {g('gain_H'):.3f} | Δl gain {g('dl_gain'):.3f} "
                  f"cos {g('dl_cos'):.3f} | |ΔX| unm/m {g('unm_over_m'):.2f} | residual {g('r_before'):.2f}->{g('r_after'):.2f}px | GT loss "
                  f"{g('gt_before'):.4f}->{g('gt_after'):.4f} | K {K} n0 {n0} S {S} | grad {gn:.2e} | {run['sec']/n:.1f}s/step | lr "
                  f"{sched.get_last_lr()[0]:.1e} | {torch.cuda.max_memory_allocated() / 2**30:.1f}GB ({time.time() - t0:.0f}s)", flush=True)
            run = {kk: 0.0 for kk in run}; run["n"] = 0
        if step % a.snap_every == 0 or step == a.steps:
            if ema is not None:
                ema.swap()
            save_weights(f"{out}/snapshots/step{step:06d}.pt", step)
            if ema is not None:
                ema.swap()
        if step % a.ckpt_every == 0 or step == a.steps:
            torch.save(dict(params=[p.detach().cpu() for p in params], opt=opt.state_dict(), sched=sched.state_dict(),
                            ema=[s_.cpu() for s_ in ema.shadow] if ema else None, rng=rng.bit_generator.state, gen=gen.get_state(),
                            step=step, args=vars(a), stage=1), f"{out}/last.pt.tmp")
            os.replace(f"{out}/last.pt.tmp", f"{out}/last.pt")
    if ema is not None:
        ema.swap(); save_weights(f"{out}/final_ema.pt", a.steps); ema.swap()
    print(f"done; outputs in {out}", flush=True)


if __name__ == "__main__":
    main()
