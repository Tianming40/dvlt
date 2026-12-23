#!/usr/bin/env python3
"""Train the residual-driven propagator (opt_train/propagator.py) on top of frozen DVLT.

Per optimizer step (one ScanNet clip, S ∈ [smin, smax] frames, dense noisy GT matches):
  z ← z16 (DVLT, its own 16-step schedule, frozen, no grad);  decode (DVLT _decode incl. camera head)
  K ~ U{kmin..kmax};  for k = 1..K:
      corr_k = pixel_correction(correction_step(d, rays, matches))       no grad  (ray_residual: frame0 gauge, focal, self_w 0.5)
      z_k    = propagator(z_{k−1}.detach(), corr_k)                     with grad
      L_k    = DVLT MultiTaskLoss(decode_full(z_k), GT)                 pmap / depth / ray / cam (camera head), normalize
      (L_k / K).backward()                                              graph freed; gradients accumulate; NO BPTT across steps
      (d, rays) ← decode of z_k (detached) -> next residual
  clip grad, one AdamW step, EMA.
--exec-w w > 0 (prop_v2): EXECUTION term added to every step's loss, L_k = L_gt + w·L_exec, teaching the network to carry out the
  explicit correction:  y_corr = correction_step's own corrected geometry from (d, rays) of step k−1 (pose + focal on ALL rays, depth
  on matched pixels);  L_exec = mean_px |dir_k − dir_corr|₁ + mean_px |o_k − o_corr|₁ / s + mean_matched |d_k − d_corr| / s,
  s = mean ‖X_corr‖ (detached; same L1 / scale convention as DVLT's ray / depth losses).  w = 0 (default) = prop_v1 exactly.
DVLT is frozen; only the propagator (≈5.2M, random init, W_o = 0) is trained.
--loss consist (prop_v3): the objective is ONLY self-consistency of decode(z_k), no GT, no anchor:
  L_k = L_o + L_X,  L_o = mean_f mean_i ‖o_i − ō_f‖ / s (s = mean ‖X − X̄‖, in graph),  L_X = mean_m ‖X_a − X_b(u)‖ / (r_a + r_b),
  r = ‖X − o‖.  GT loss still logged (no grad) in l_steps; [L, L_o, L_X] per step in l_consist.
--loss exec (prop_v4): the objective is ONLY L_exec (as defined above, weight 1), no GT; GT loss still logged in l_steps.
--residual reproj (prop_v5): instead of the explicit correction, the propagator (opt_train/propagator_reproj.py) gets the raw
  reprojection errors of ray_residual/reproj_error.py w.r.t. DVLT's own per-frame camera (rays_to_pose):  e1 = π_f(X_i) − p_i (every
  pixel, frame attention) and e2 = π_A(X_B(u)) − π_A(X_A,i) (per match, kept per target frame B, global attention).
--step-update (prop_v4s): one optimizer step after EVERY correction step k on that step's loss alone (K updates per clip, no
  accumulation); lr schedule / snapshot counter still per clip.
--incr (prop_v6): incremental attention form of CorrectionPropagator (see propagator.py).
python opt_train/train.py --run prop_v1 --resume"""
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
from opt_train.loss import decode_full, dvlt_loss, gt_batch, make_loss  # noqa: E402
from opt_train.propagator import CorrectionPropagator  # noqa: E402
from opt_train.propagator_reproj import ReprojPropagator  # noqa: E402
from ray_residual.ray_correction import correction_step, interp, pixel_correction  # noqa: E402
from ray_residual.reproj_error import frame_cameras, pair_grid, reproj_errors  # noqa: E402
from reproj_train.model_v5 import dvlt16  # noqa: E402
from reproj_train.model_v10 import dense_gt_matches  # noqa: E402
from reproj_train.train import CACHE, EMA, ScanNetStream, to_dev  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="prop_v1")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--kmin", type=int, default=16, help="correction steps per clip K ~ U{kmin..kmax}")
    ap.add_argument("--kmax", type=int, default=32)
    ap.add_argument("--self-w", type=float, default=0.5, help="ray_residual depth update: own-depth share")
    ap.add_argument("--exec-w", type=float, default=0.0, help="weight of the execution term L_exec (0 = prop_v1: GT loss only)")
    ap.add_argument("--loss", choices=["gt", "consist", "exec"], default="gt",
                    help="gt: DVLT MultiTaskLoss vs GT (prop_v1/v2); consist: self-consistency only (origin convergence + matched-point distance); exec: L_exec only (no GT in the objective)")
    ap.add_argument("--step-update", action="store_true",
                    help="optimizer step after EVERY correction step k (loss L_k, no /K, no accumulation over the K steps)")
    ap.add_argument("--incr", action="store_true",
                    help="CorrectionPropagator incremental form: a1 = c + frame(c), a2 = a1 + global(c), z += W_o a2")
    ap.add_argument("--residual", choices=["corr", "reproj"], default="corr",
                    help="corr: ray_correction 8-dim corrections -> CorrectionPropagator (prop_v1-v4); reproj: e1 (frame) / e2 (global, per "
                         "target frame) reprojection errors from ray_residual.reproj_error -> ReprojPropagator")
    ap.add_argument("--e-clip", type=float, default=16.0, help="reproj: clamp e1/e2 at ± this many px")
    ap.add_argument("--e-scale", type=float, default=2.0, help="reproj: divide clamped e1/e2 by this (px)")
    ap.add_argument("--in-scale", type=float, nargs=7, default=[1.0] * 7, help="fixed input scales of (δo, δdir, δd) channels")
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
    ap.add_argument("--no-ckpt-decode", action="store_true", help="do not gradient-checkpoint decode + loss (more memory)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    out = f"{ROOT}/out/opt_train/{a.run}"
    os.makedirs(f"{out}/snapshots", exist_ok=True)

    P = Probe("nvidia/dvlt", max_frames=None)
    m = P.m; m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    dev = next(m.parameters()).device
    from residual_opt.data_scannet import list_scenes
    val_rooms = {str(np.load(f)["image_file"]).split("/")[-1][:9] for f in glob.glob(f"{CACHE}/val/*.npz")}
    scenes = [s for s in list_scenes() if s[:9] not in val_rooms]
    stream = torch.utils.data.DataLoader(ScanNetStream(scenes, a.smin, a.smax, a.stride_min, a.stride_max, a.seed),
                                         batch_size=None, num_workers=a.workers, prefetch_factor=2, persistent_workers=True)
    data_it = iter(stream)
    gen = torch.Generator(device=dev).manual_seed(a.seed)

    assert not (a.residual == "reproj" and (a.loss == "exec" or a.exec_w > 0)), "L_exec needs the explicit correction (--residual corr)"
    if a.residual == "reproj":
        net = ReprojPropagator(patch_start=m.patch_start_idx, clip=a.e_clip, scale=a.e_scale).to(dev)
    else:
        net = CorrectionPropagator(patch_start=m.patch_start_idx, incr=a.incr).to(dev)
        net.in_scale.copy_(torch.tensor(a.in_scale))
    params = list(net.parameters())
    decay = [p for n, p in net.named_parameters() if p.ndim >= 2]
    no_decay = [p for n, p in net.named_parameters() if p.ndim < 2]
    LOSS = make_loss().to(dev)
    print(f"opt_train | propagator {sum(p.numel() for p in params) / 1e6:.2f}M random init (W_o = 0) lr {a.lr:.0e} wd {a.wd} | "
          f"K ~ U{{{a.kmin}..{a.kmax}}} steps per clip, loss/K per step, grad accumulation, no BPTT | ray_residual frame0 focal "
          f"self_w {a.self_w} | in_scale {a.in_scale} | dense GT matches stride {a.stride} σ {a.noise}px max {a.max_matches} | " +
          (f"loss = DVLT MultiTaskLoss (pmap/depth/ray/cam via camera head)" if a.loss == "gt" else "loss = L_exec only (GT logged only)" if a.loss == "exec" else "loss = CONSIST only: L_o (origin spread / s) + L_X (matched ‖ΔX‖/(r_a+r_b)); GT logged only") + (f" + {a.exec_w}·L_exec (execute the explicit correction)"
                                                                         if a.exec_w > 0 else ""), flush=True)

    opt = torch.optim.AdamW([dict(params=decay, weight_decay=a.wd), dict(params=no_decay, weight_decay=0.0)], lr=a.lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, s / a.warmup) * 0.5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps)))
    ema = EMA(params, a.ema) if a.ema > 0 else None
    rng = np.random.default_rng(a.seed)
    start = 1

    def save_weights(path, step):
        torch.save(dict(state=net.state_dict(), args=vars(a), step=step), path)

    if a.resume and os.path.exists(f"{out}/last.pt"):
        ck = torch.load(f"{out}/last.pt", map_location="cpu", weights_only=False)
        net.load_state_dict(ck["state"])
        opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        if ema is not None and ck.get("ema") is not None:
            for s_, v in zip(ema.shadow, ck["ema"]):
                s_.copy_(v)
        rng.bit_generator.state = ck["rng"]; gen.set_state(ck["gen"])
        start = ck["step"] + 1
        print(f"resumed from step {ck['step']}", flush=True)
    else:
        save_weights(f"{out}/snapshots/step000000.pt", 0)

    def consist_loss(d, rays, mt):
        """self-consistency of decode(z_k): L_o = mean_f mean_i ‖o_i − ō_f‖ / s,  s = mean_px ‖X − X̄‖ (in graph);
        L_X = mean_m ‖X_a,i − X_b(u)‖ / (r_a + r_b),  r = ‖X − o‖ (distance along the ray).  No GT, no anchor."""
        d, rays = d.float(), rays.float()
        S_, H_, W_ = d.shape
        o = rays[..., 3:]
        X = o + d[..., None] * rays[..., :3]
        s = (X - X.reshape(-1, 3).mean(0)).norm(dim=-1).mean().clamp_min(1e-6)
        lo = (o - o.reshape(S_, -1, 3).mean(1)[:, None, None]).norm(dim=-1).mean() / s
        Xf, rf = X.reshape(-1, 3), (X - o).norm(dim=-1).reshape(-1, 1)
        Xb = interp(torch.cat([Xf, rf], -1), H_, W_, mt["tgt"], mt["u"])
        lx = ((Xf[mt["src"]] - Xb[:, :3]).norm(dim=-1) / (rf[mt["src"], 0] + Xb[:, 3]).clamp_min(1e-6)).mean()
        return lo + lx, float(lo), float(lx)

    def dec_loss(x, rope, H, W, batch, tgt=None, mt_=None):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            d, rays, pe = decode_full(m, x, rope, H, W)
        tot, parts = dvlt_loss(LOSS, d, rays, pe, batch)
        if mt_ is not None:                                            # consist mode: GT loss only monitored
            lc, lo, lx = consist_loss(d, rays, mt_)
            parts = dict(parts, loss_gt=float(tot), loss_o=lo, loss_x=lx)
            tot = lc
        if tgt is not None:                                            # execution term vs the explicitly corrected geometry
            d_c, r_c, hm_, s_ = tgt
            le = ((rays[..., :3] - r_c[..., :3]).abs().mean() + (rays[..., 3:] - r_c[..., 3:]).abs().mean() / s_
                  + ((d - d_c).abs()[hm_].mean() / s_ if hm_.any() else d.sum() * 0))
            parts = dict(parts, loss_gt=float(tot), loss_exec=float(le))
            tot = le if a.loss == "exec" else tot + a.exec_w * le
        return tot, d.detach(), rays.detach(), parts

    t0 = time.time()
    run = dict(l0=0.0, l1=0.0, lK=0.0, lmean=0.0, n=0, sec=0.0)
    for step in range(start, a.steps + 1):
        t_step = time.time()
        cl = to_dev(next(data_it), dev)
        gt = cl["gt"]
        S, H, W = gt["depth"].shape
        mt = dense_gt_matches(gt["depth"], gt["K"], gt["c2w"], gen, a.stride, a.noise, max_total=a.max_matches)
        batch = gt_batch(gt, cl["image"])
        K = int(rng.integers(a.kmin, a.kmax + 1))
        mt_c = mt if a.loss == "consist" else None
        with torch.no_grad():
            x, rope, _ = dvlt16(P, cl["image"])
            x = x.float()
            l0, d, rays, parts0 = dec_loss(x, rope, H, W, batch, None, mt_c)
            l0 = parts0.get("loss_gt", float(l0))
            l0 = float(l0)
        opt.zero_grad(set_to_none=True)
        ls, lex, lcs, cst, finite = [], [], [], [], True
        grads_k, n_skip = [], 0
        for k in range(K):
            tgt = None
            if a.residual == "reproj":
                with torch.no_grad():                                   # DVLT camera per frame -> e1 (pixels), e2 (per match)
                    cam = frame_cameras(rays)
                    rr = reproj_errors(d, rays, mt, cam)
                    grid = pair_grid(rr["e2"], rr["v2"], mt, S, H, W)
                    hm = rr["v1"]
                    n1, n2 = rr["e1"][rr["v1"]].norm(dim=-1), rr["e2"][rr["v2"]].norm(dim=-1)
                    sub = n2[torch.randint(0, len(n2), (min(len(n2), 2**20),), device=dev)] if len(n2) else n2
                cst.append(dict(e1=float(n1.median()), e1p90=float(n1.quantile(0.9) if len(n1) < 2**24 else n1[:2**24].quantile(0.9)),
                                e2=float(n2.median()) if len(n2) else 0.0, e2p90=float(sub.quantile(0.9)) if len(sub) else 0.0,
                                f=float(cam["K"][:, 0, 0].mean())))
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    x_new, pinfo = net(x.detach(), rr["e1"], rr["v1"], grid)
                del grid
            else:
                with torch.no_grad():
                    d_c, r_c, info = correction_step(d, rays, mt, a.self_w, gauge="frame0")
                    corr = pixel_correction(info)
                    if a.exec_w > 0 or a.loss == "exec":
                        s_c = float((r_c[..., 3:] + d_c[..., None] * r_c[..., :3]).norm(dim=-1).mean().clamp_min(1e-6))
                        tgt = (d_c, r_c, info["has_match"], s_c)
                hm = info["has_match"]
                cst.append(dict(gap=info["gap_deg_med"], dc=float(info["dc"].norm(dim=-1).median()),
                                dw=float(torch.rad2deg(info["dw"].norm(dim=-1)).median()), dphi=float(info["dphi"]),
                                dd=float((info["d_d"][hm] / d[hm]).abs().median()) if hm.any() else 0.0, div=info["diverged"]))
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    x_new, pinfo = net(x.detach(), corr)
            x_new = x_new.float()
            if a.no_ckpt_decode:
                lk, d, rays, parts = dec_loss(x_new, rope, H, W, batch, tgt, mt_c)
            else:
                lk, d, rays, parts = checkpoint(dec_loss, x_new, rope, H, W, batch, tgt, mt_c, use_reentrant=False)
            lv = float(lk)
            ls.append(parts.get("loss_gt", lv))                         # l_steps = GT loss (comparable with prop_v1)
            if tgt is not None:
                lex.append(parts["loss_exec"])
            if mt_c is not None:
                lcs.append([lv, parts["loss_o"], parts["loss_x"]])
            cst[-1]["dz"] = pinfo["dz_rel"]
            if not math.isfinite(lv):
                finite = False
                break
            if a.step_update:                                           # update right away: K optimizer steps per clip
                lk.backward()
                g_k = float(torch.nn.utils.clip_grad_norm_(params, a.clip))
                if math.isfinite(g_k):
                    opt.step()
                    if ema is not None:
                        ema.update()
                    grads_k.append(g_k)
                else:
                    n_skip += 1
                opt.zero_grad(set_to_none=True)
            else:
                (lk / K).backward()
            x = x_new.detach()
        grad, skipped = 0.0, not finite
        if a.step_update:
            grad, skipped = (float(np.mean(grads_k)) if grads_k else 0.0), (not finite) or n_skip > 0
        elif finite:
            grad = float(torch.nn.utils.clip_grad_norm_(params, a.clip))
            if math.isfinite(grad):
                opt.step()
                if ema is not None:
                    ema.update()
            else:
                skipped = True
        opt.zero_grad(set_to_none=True)
        sched.step()
        sec = time.time() - t_step
        with open(f"{out}/diag.jsonl", "a") as fh:
            fh.write(json.dumps(dict(step=step, clip=cl["name"], S=S, K=K, l0=l0, l_steps=ls, l_exec=lex, l_consist=lcs, parts0=parts0, parts_end=parts,
                                     corr=cst, n_match=len(mt["src"]), match_frac=float(hm.float().mean()), grad=grad,
                                     skipped=skipped, lr=opt.param_groups[0]["lr"], sec=sec,
                                     mem_gb=torch.cuda.max_memory_allocated() / 2**30)) + "\n")
        run["l0"] += l0; run["l1"] += ls[0]; run["lK"] += ls[-1]; run["lmean"] += float(np.mean(ls)); run["n"] += 1; run["sec"] += sec
        if step % 25 == 0 or step <= 3:
            n = max(run["n"], 1)
            print(f"step {step:>5} | loss z16 {run['l0']/n:.4f} -> step1 {run['l1']/n:.4f} -> stepK {run['lK']/n:.4f} (mean {run['lmean']/n:.4f}) | "
                  f"K {K} S {S} | " + (f"gap° {cst[0]['gap']:.3f}->{cst[-1]['gap']:.3f} |δd/d| {cst[0]['dd']:.2e}->{cst[-1]['dd']:.2e} " if a.residual == "corr" else
                  f"e1 px {cst[0]['e1']:.3f}->{cst[-1]['e1']:.3f} e2 px {cst[0]['e2']:.3f}->{cst[-1]['e2']:.3f} ") +
                  f"dz/z {cst[0]['dz']:.2e}->{cst[-1]['dz']:.2e} | grad {grad:.2e} | {run['sec']/n:.1f}s/step | lr {sched.get_last_lr()[0]:.1e} | "
                  f"{torch.cuda.max_memory_allocated() / 2**30:.1f}GB ({time.time() - t0:.0f}s)", flush=True)
            run = {kk: 0.0 for kk in run}; run["n"] = 0
        if step % a.snap_every == 0 or step == a.steps:
            if ema is not None:
                ema.swap()
            save_weights(f"{out}/snapshots/step{step:06d}.pt", step)
            if ema is not None:
                ema.swap()
        if step % a.ckpt_every == 0 or step == a.steps:
            torch.save(dict(state=net.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                            ema=[s_.cpu() for s_ in ema.shadow] if ema else None, rng=rng.bit_generator.state, gen=gen.get_state(),
                            step=step, args=vars(a)), f"{out}/last.pt.tmp")
            os.replace(f"{out}/last.pt.tmp", f"{out}/last.pt")
    if ema is not None:
        ema.swap(); save_weights(f"{out}/final_ema.pt", a.steps); ema.swap()
    print(f"done; outputs in {out}", flush=True)


if __name__ == "__main__":
    main()
