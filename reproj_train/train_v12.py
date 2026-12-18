#!/usr/bin/env python3
"""train v12 = residual module (model_v12.py): attention on the residual signal only, routing from the state, z_{t+1} = z_t + Δz.
Per step: ScanNet clip (4–16 frames), dense noisy GT matches -> model A (DVLT, K ∈ {8,16,24,32}, frozen, no grad) -> n0 ~ U{0..8}
calls without grad -> window b ~ U{1..4} calls WITH grad (BPTT, call and decode+loss checkpointed) -> DVLT's original MultiTaskLoss
(pmap / depth / ray / cam on the DLT ray cameras) on the PROPOSAL z+Δz of every window call, weights 0.8^(b−j) normalised.
Every call (n0 and window) is line-searched: accept the first α ∈ (1, .5, .25) with E(z+αΔz) < E(z) (robust reprojection energy on
the matches, DLT cameras refit), else reject (z unchanged) and END that loop (n0 or window) — later calls from the same state would repeat it exactly; the carried
state is the accepted one (α constant, graph kept); window weights renormalised over the calls made.
Only the residual module trains (routing q/k copied from DVLT's loop block at a small lr).  No eval during training.
python reproj_train/train_v12.py --run v12 --resume"""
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
from reproj_train.model_v11 import dvlt_loss, gt_batch, make_loss  # noqa: E402
from reproj_train.model_v12 import ResidualModule, features, residual_stats  # noqa: E402
from reproj_train.train import CACHE, EMA, ScanNetStream, to_dev  # noqa: E402


def decode_bf16(m, x, rope, H, W):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return decode(m, x, rope, H, W)


def signal(d, rays, mt):
    """(no grad) -> value map, ctx map, info"""
    d, rays = d.detach(), rays.detach()
    k, R, c = rigid_cameras(rays)
    g, Hm, matched, info = residual_stats(d, rays, k, R, c, mt, 0.01 * float(d.median()))
    gmap, cmap = features(g, Hm, matched)
    info["matched"] = float(matched.float().mean())
    info["g_abs"] = float(gmap.abs().sum(1)[matched].mean()) if matched.any() else 0.0
    return gmap, cmap, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="v12")
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--lr", type=float, default=1e-4, help="new layers")
    ap.add_argument("--lr-routing", type=float, default=1e-5, help="q/k copied from DVLT's loop block")
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--dv", type=int, default=384)
    ap.add_argument("--k-start", type=int, nargs="+", default=[8, 16, 24, 32])
    ap.add_argument("--n0", type=int, nargs=2, default=[0, 8])
    ap.add_argument("--win", type=int, nargs=2, default=[1, 4])
    ap.add_argument("--gamma", type=float, default=0.8)
    ap.add_argument("--alphas", type=float, nargs="+", default=[1.0, 0.5, 0.25], help="backtracking steps; rejected -> z unchanged")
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
    ap.add_argument("--snap-every", type=int, default=1000)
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

    net = ResidualModule(m.recurrent_blocks[0], layers=a.layers, dv=a.dv).to(dev).train()
    for p in net.parameters():
        p.requires_grad_(True)
    LOSS = make_loss().to(dev)
    routing = net.routing_params()
    rid = {id(p) for p in routing}
    new = [p for p in net.parameters() if id(p) not in rid]
    groups = [dict(name="routing", params=routing, lr=a.lr_routing, weight_decay=0.0),
              dict(name="new", params=new, lr=a.lr, weight_decay=a.wd)]
    params = [p for g in groups for p in g["params"]]
    print(f"v12 residual module | {a.layers} × [frame attn, gate, global attn, gate], dv {a.dv} | params: routing (copied q/k) "
          f"{sum(p.numel() for p in routing) / 1e6:.2f}M lr {a.lr_routing:.0e}, new {sum(p.numel() for p in new) / 1e6:.2f}M lr {a.lr:.0e} | "
          f"A steps {a.k_start} | n0 {a.n0} | window {a.win} γ {a.gamma} | loss = DVLT MultiTaskLoss | dense GT matches stride "
          f"{a.stride} σ {a.noise}px", flush=True)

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

    def call_fn(x, gmap, cmap, rope, S):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            dz = net(x, gmap, cmap, rope, S, pstart)
        return x + dz.float()

    def loss_fn(x, rope, H, W, batch):
        d, rays = decode_bf16(m, x, rope, H, W)
        tot, parts = dvlt_loss(LOSS, d, rays, batch)
        return tot, d.detach(), rays.detach(), parts

    @torch.no_grad()
    def search(x, dz, sig0, rope, H, W, alphas):
        """(no grad) backtracking: first α with E(x + α·dz) < E(x) -> (α, d, rays, sig) or (0, None, None, None)"""
        E0 = sig0[2]["E"]
        for al in alphas:
            d_, r_ = decode_bf16(m, x.detach() + al * dz.detach(), rope, H, W)
            s_ = signal(d_, r_, mt)
            if s_[2]["E"] < E0:
                return al, d_, r_, s_
        return 0.0, None, None, None

    t0 = time.time()
    run = dict(lA=0.0, lS=0.0, lE=0.0, lP=0.0, acc=0.0, n=0, sec=0.0)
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
            lA = float(dvlt_loss(LOSS, d, rays, batch)[0])
            sig = signal(d, rays, mt)
            E_first, r_first = sig[2]["E"], sig[2]["r_mean"]
            al_n0 = []
            for i in range(n0):
                dz_ = call_fn(x, sig[0], sig[1], rope, S) - x
                al, d_, r_, s_ = search(x, dz_, sig, rope, H, W, a.alphas)
                al_n0.append(al)
                if al == 0:
                    break                                               # rejected: state unchanged -> every later call identical
                x, d, rays, sig = x + al * dz_, d_, r_, s_
            lS = lA if n0 == 0 else float(dvlt_loss(LOSS, d, rays, batch)[0])
        E_start, r_start = sig[2]["E"], sig[2]["r_mean"]
        t_nograd = time.time() - t_step
        wts = [a.gamma ** (b - 1 - j) for j in range(b)]
        total, lw, al_win, dz = 0.0, [], [], 0.0
        for j in range(b):
            x_prop = checkpoint(call_fn, x, sig[0], sig[1], rope, S, use_reentrant=False)
            dzv = x_prop - x
            dz = float(dzv.detach()[:, pstart:].pow(2).mean().sqrt() / x.detach()[:, pstart:].pow(2).mean().sqrt())
            lj, dp, rp, parts = checkpoint(loss_fn, x_prop, rope, H, W, batch, use_reentrant=False)   # loss on the PROPOSAL
            total = total + wts[j] * lj
            lw.append(float(lj))
            with torch.no_grad():
                sp = signal(dp, rp, mt)
            if sp[2]["E"] < sig[2]["E"]:
                al, x, d, rays, sig = 1.0, x_prop, dp, rp, sp
            else:
                al, d_, r_, s_ = search(x, dzv, sig, rope, H, W, [q for q in a.alphas if q < 1])
                if al > 0:
                    x, d, rays, sig = x + al * dzv, d_, r_, s_          # α constant, graph kept through Δz
            al_win.append(al)
            if al == 0:
                break                                                   # rejected: end the window (later calls would repeat it)
        total = total / sum(wts[:len(lw)])                              # γ-weights renormalised over the calls actually made
        with torch.no_grad():
            lE = float(dvlt_loss(LOSS, d, rays, batch)[0])             # loss of the ACCEPTED end state
        info_end = sig[2]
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
        sec = time.time() - t_step
        acc = sum(q > 0 for q in al_n0 + al_win) / max(len(al_n0 + al_win), 1)
        with open(f"{out}/diag.jsonl", "a") as fh:
            fh.write(json.dumps(dict(step=step, clip=cl["name"], S=S, K=K, n0=n0, b=b, loss=lv, l_A=lA, l_start=lS, l_prop=lw, l_end=lE,
                                     alpha_n0=al_n0, alpha_win=al_win, E_first=E_first, E_start=E_start, E_end=info_end["E"],
                                     parts_end=parts, n_match=len(mt["src"]), r_first=r_first, r_win_start=r_start,
                                     r_end=info_end["r_mean"], matched=info_end["matched"], g_abs=info_end["g_abs"], dz_rel=dz,
                                     grad=grads, skipped=skipped, lr={g["name"]: g["lr"] for g in opt.param_groups}, t_nograd=t_nograd,
                                     sec=sec, mem_gb=torch.cuda.max_memory_allocated() / 2**30)) + "\n")
        run["lA"] += lA; run["lS"] += lS; run["lE"] += lE; run["lP"] += lw[-1]; run["acc"] += acc; run["n"] += 1; run["sec"] += sec
        if step % 25 == 0 or step <= 3:
            n = max(run["n"], 1)
            print(f"step {step:>5} | loss A(z_K) {run['lA']/n:.4f} -> window start {run['lS']/n:.4f} -> end {run['lE']/n:.4f} "
                  f"(last proposal {run['lP']/n:.4f}) | accept {run['acc']/n:.2f} | K {K} n0 {n0} b {b} S {S} | residual {r_first:.2f} "
                  f"-> start {r_start:.2f} -> end {info_end['r_mean']:.2f}px | dz/z {dz:.2e} | grad {grads} | {run['sec']/n:.1f}s/step | "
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
