#!/usr/bin/env python3
"""train v11 = residual-driven optimizer loop (model: reproj_train/model_v11.py; design: reproj_loop/README.md "v11 design").
Per step: on-the-fly ScanNet clip (4–16 frames), dense noisy GT matches -> model A = DVLT with its own K-step schedule (K ∈ {8,16,24,32},
frozen, no grad) -> n0 ~ U{0..24} calls of model B without grad -> window of b ~ U{1..8} calls WITH grad (BPTT, every call and every
decode+loss checkpointed) -> DVLT's original MultiTaskLoss after each window call, weights 0.8^(b−j) normalised.
No evaluation during training (decided: evaluation designed after training); snapshots every --snap-every steps.
python reproj_train/train_v11.py --run v11 --resume"""
import argparse
import glob
import json
import math
import os
import sys
import time

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from dvlt_probe import Probe  # noqa: E402
from reproj_train.model_v4 import rigid_cameras  # noqa: E402
from reproj_train.model_v5 import decode, dvlt16  # noqa: E402
from reproj_train.model_v10 import dense_gt_matches  # noqa: E402
from reproj_train.model_v11 import LoopV11, correction_map, dvlt_loss, gt_batch, make_loss  # noqa: E402
from reproj_train.train import CACHE, EMA, ScanNetStream, to_dev  # noqa: E402


def decode_bf16(m, x, rope, H, W):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return decode(m, x, rope, H, W)


def cmap(d, rays, mt, a):
    k, R, c = rigid_cameras(rays.detach())
    return correction_map(d.detach(), rays.detach(), k, R, c, mt, 0.01 * float(d.detach().median()), scales=a.c_scale)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="v11")
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--lr-block", type=float, default=1e-5, help="model B: full fine-tune incl. LayerNorm")
    ap.add_argument("--lr-gates", type=float, default=1e-5, help="folded constant gates s_attn / s_mlp / s_out")
    ap.add_argument("--lr-embed", type=float, default=1e-4, help="residual embedding (zero-init)")
    ap.add_argument("--wd-embed", type=float, default=0.01)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--k-start", type=int, nargs="+", default=[8, 16, 24, 32], help="model A steps (own schedule)")
    ap.add_argument("--n0", type=int, nargs=2, default=[0, 24], help="B calls without grad ~ U{a..b}")
    ap.add_argument("--win", type=int, nargs=2, default=[1, 8], help="B calls with grad ~ U{a..b}")
    ap.add_argument("--gamma", type=float, default=0.8, help="window loss weight 0.8^(b−j), normalised")
    ap.add_argument("--c-scale", type=float, nargs=3, default=[1.0, 4.0, 4.0], help="fixed input scales of (Δl, Δα₁, Δα₂) channels")
    ap.add_argument("--stride", type=int, default=2, help="dense GT match grid stride")
    ap.add_argument("--noise", type=float, default=0.5, help="GT match pixel noise σ (px)")
    ap.add_argument("--max-matches", type=int, default=6_000_000)
    ap.add_argument("--smin", type=int, default=4)
    ap.add_argument("--smax", type=int, default=16)
    ap.add_argument("--stride-min", type=int, default=15)
    ap.add_argument("--stride-max", type=int, default=45)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--ckpt-every", type=int, default=50)
    ap.add_argument("--snap-every", type=int, default=1000)
    ap.add_argument("--no-diff", action="store_true", help="call z ← B(z + e) instead of z + B(z + e) − B(z)")
    ap.add_argument("--detach-calls", action="store_true",
                    help="window calls each with grad but NO BPTT: every call starts from the detached state of the previous call")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    out = f"{ROOT}/out/reproj_train/{a.run}"
    os.makedirs(f"{out}/snapshots", exist_ok=True)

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

    loop = LoopV11(m.recurrent_blocks[0]).to(dev)
    loop.eval()                                                       # drop-path off; all params trainable
    loop.diff = not a.no_diff
    for p in loop.parameters():
        p.requires_grad_(True)
    LOSS = make_loss().to(dev)
    groups = loop.param_groups(a.lr_block, a.lr_gates, a.lr_embed, a.wd_embed)
    params = [p for g in groups for p in g["params"]]
    print(f"v11 | model B {sum(p.numel() for p in groups[0]['params']) / 1e6:.2f}M lr {a.lr_block:.0e} + gates "
          f"{sum(p.numel() for p in groups[1]['params'])} lr {a.lr_gates:.0e} + embed {loop.embed.weight.numel() / 1e6:.2f}M lr "
          f"{a.lr_embed:.0e} | A steps {a.k_start} | n0 {a.n0} | window {a.win} γ {a.gamma} | C scales {a.c_scale} | {'NO-DIFF z ← B(z+e)' if a.no_diff else 'diff z + B(z+e) − B(z)'} | {'DETACHED calls (no BPTT)' if a.detach_calls else 'BPTT window'} | dense GT matches "
          f"stride {a.stride} σ {a.noise}px max {a.max_matches} | loss = DVLT MultiTaskLoss (pmap/depth/ray/cam on DLT cams)", flush=True)

    opt = torch.optim.AdamW(groups)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, s / a.warmup) * 0.5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps)))
    ema = EMA(params, a.ema) if a.ema > 0 else None
    rng = np.random.default_rng(a.seed)
    start = 1

    def save_weights(path, step):
        torch.save(dict(params=[p.detach().cpu() for p in params], args=vars(a), step=step), path)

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

    def call_fn(x, Cm, rope, S):
        return loop.call(x, loop.inject(Cm, pstart), rope, S)

    def loss_fn(x, rope, H, W, batch):
        d, rays = decode_bf16(m, x, rope, H, W)
        tot, parts = dvlt_loss(LOSS, d, rays, batch)
        return tot, d.detach(), rays.detach(), parts

    t0 = time.time()
    run = dict(lA=0.0, lS=0.0, lE=0.0, n=0, sec=0.0)
    for step in range(start, a.steps + 1):
        t_step = time.time()
        cl = to_dev(next(data_it), dev)
        gt = cl["gt"]
        S, H, W = gt["depth"].shape
        mt = dense_gt_matches(gt["depth"], gt["K"], gt["c2w"], gen, a.stride, a.noise, max_total=a.max_matches)
        batch = gt_batch(gt, cl["image"])
        K = int(rng.choice(a.k_start))
        n0 = int(rng.integers(a.n0[0], a.n0[1] + 1))
        b = int(rng.integers(a.win[0], a.win[1] + 1))
        with torch.no_grad():
            x, rope, _ = dvlt16(P, cl["image"], K)
            x = x.float()
            d, rays = decode_bf16(m, x, rope, H, W)
            lA, pA = dvlt_loss(LOSS, d, rays, batch)
            lA = float(lA)
            cinfo = []
            for i in range(n0):
                Cm, info = cmap(d, rays, mt, a)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    x = call_fn(x, Cm, rope, S).float()
                d, rays = decode_bf16(m, x, rope, H, W)
                cinfo.append(info)
            lS = lA if n0 == 0 else float(dvlt_loss(LOSS, d, rays, batch)[0])
        t_nograd = time.time() - t_step
        # ---- window with grad
        wts = torch.tensor([a.gamma ** (b - 1 - j) for j in range(b)]); wts = (wts / wts.sum()).tolist()
        total, lw, dz = 0.0, [], 0.0
        for j in range(b):
            Cm, info = cmap(d, rays, mt, a)
            cinfo.append(info)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                x_in = x.detach() if a.detach_calls else x                 # --detach-calls: one-step supervision per call
                x_new = checkpoint(call_fn, x_in, Cm, rope, S, use_reentrant=False).float()
            dz = float((x_new - x).detach()[:, pstart:].pow(2).mean().sqrt() / x.detach()[:, pstart:].pow(2).mean().sqrt())
            x = x_new
            lj, d, rays, parts = checkpoint(loss_fn, x, rope, H, W, batch, use_reentrant=False)
            total = total + wts[j] * lj
            lw.append(float(lj))
        opt.zero_grad(set_to_none=True)
        lv = float(total)
        grads, skipped = {}, False
        if math.isfinite(lv):
            total.backward()
            for g in groups:
                ps_ = [q for q in g["params"] if q.grad is not None]
                grads[g["name"]] = float(torch.nn.utils.clip_grad_norm_(ps_, a.clip)) if ps_ else 0.0
            if all(math.isfinite(v) for v in grads.values()):
                opt.step()
                if ema is not None:
                    ema.update()
            else:
                skipped = True
        else:
            skipped = True
        sched.step()
        ci = cinfo[-1]
        mk = ci["matched"]
        cstat = dict(matched=float(mk.float().mean()), r_mean=ci["r_mean"], r_mean_first=cinfo[0]["r_mean"],
                     dl=float(ci["delta"][..., 0][mk].abs().mean()) if mk.any() else 0.0,
                     da=float(ci["delta"][..., 1:][mk].abs().mean()) if mk.any() else 0.0,
                     logH=[float(ci["logH"][..., c_][mk].mean()) if mk.any() else 0.0 for c_ in range(3)])
        sec = time.time() - t_step
        with open(f"{out}/diag.jsonl", "a") as fh:
            fh.write(json.dumps(dict(step=step, clip=cl["name"], S=S, K=K, n0=n0, b=b, loss=lv, l_A=lA, l_start=lS, l_win=lw,
                                     parts_A={kk: v for kk, v in pA.items()} if isinstance(pA, dict) else None, parts_end=parts,
                                     n_match=len(mt["src"]), c=cstat, dz_rel=dz, grad=grads, skipped=skipped,
                                     lr={g["name"]: g["lr"] for g in opt.param_groups}, t_nograd=t_nograd, sec=sec,
                                     mem_gb=torch.cuda.max_memory_allocated() / 2**30)) + "\n")
        run["lA"] += lA; run["lS"] += lS; run["lE"] += lw[-1]; run["n"] += 1; run["sec"] += sec
        if step % 25 == 0 or step <= 3:
            n = max(run["n"], 1)
            print(f"step {step:>5} | loss A(z_K) {run['lA']/n:.4f} -> window start {run['lS']/n:.4f} -> end {run['lE']/n:.4f} | "
                  f"K {K} n0 {n0} b {b} S {S} | |C| Δl {cstat['dl']:.4f} Δα {cstat['da']:.5f} matched {cstat['matched']:.2f} "
                  f"r̄ {cstat['r_mean_first']:.2f}->{cstat['r_mean']:.2f}px | dz/z {dz:.2e} | grad {grads} | {run['sec']/n:.1f}s/step | "
                  f"lr {sched.get_last_lr()[0]:.1e} | {torch.cuda.max_memory_allocated() / 2**30:.1f}GB ({time.time() - t0:.0f}s)", flush=True)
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
                            step=step, args=vars(a)), f"{out}/last.pt.tmp")
            os.replace(f"{out}/last.pt.tmp", f"{out}/last.pt")
    if ema is not None:
        ema.swap(); save_weights(f"{out}/final_ema.pt", a.steps); ema.swap()
    print(f"done; outputs in {out}", flush=True)


if __name__ == "__main__":
    main()
