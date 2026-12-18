#!/usr/bin/env python3
"""train v10 = explicit LM (no parameters) + learned propagation of the LM depth correction to unmatched pixels.
Model: reproj_train/model_v10.py (+ v10_core.py); design: reproj_loop/README.md "v10 direction" / "v10 explicit pipeline".
Per step: on-the-fly ScanNet clip (4–16 frames) -> DVLT@16 (frozen, no grad) -> dense noisy GT matches -> 1–2 LM steps in geometry
(no write-back) -> PropNet once -> scale-invariant log-depth L1 on uncovered pixels (+ 0.1 all).
Eval during training: geometry only (DVLT@16 / LM / LM + harmonic fill / LM + net), AbsRel all / covered / uncovered + LM cameras.
python reproj_train/train_v10.py --run v10 --resume"""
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
from reproj_train import v10_core as vc  # noqa: E402
from reproj_train.model_v5 import dvlt16  # noqa: E402
from reproj_train.model_v10 import (PropNet, cam_metrics, dense_gt_matches, depth_metrics, explicit, features, propagate,  # noqa: E402
                                    si_log_l1)
from reproj_train.train import CACHE, EMA, ScanNetStream, load_clip, to_dev  # noqa: E402


def evaluate(net, P, clips, a, seed=0, detail=None):
    net.eval()
    m = P.m
    rows = []
    for i, cl in enumerate(clips):
        gen = torch.Generator(device=cl["gt"]["depth"].device).manual_seed(seed + i)
        gt = cl["gt"]
        S, H, W = gt["depth"].shape
        mt = dense_gt_matches(gt["depth"], gt["K"], gt["c2w"], gen, a.stride, a.noise, max_total=a.max_matches)
        x, rope, _ = dvlt16(P, cl["image"])
        ex = explicit(m, x, rope, H, W, mt, a.eval_lm_steps, lam_p=a.lam_p)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            ln, _ = propagate(net, x, rope, ex, features(ex, mt), H, W, m.patch_start_idx)
        lh = ex["logd0"] + vc.harmonic_fill(ex["dl"], ex["cov"])
        r = {}
        for tag, ld in (("dvlt", ex["logd0"]), ("lm", ex["logd_lm"]), ("harm", lh), ("net", ln.float())):
            r.update({f"{tag}_{q}": v for q, v in depth_metrics(ld, ex["cov"], gt["depth"]).items()})
        r.update({f"cam0_{q}": v for q, v in cam_metrics(*ex["cams0"], gt).items()})
        r.update({f"cam_{q}": v for q, v in cam_metrics(*ex["cams"], gt).items()})
        r.update(E0=ex["info"]["E"][0], E1=ex["info"]["E"][-1], frac_unc=float(((gt["depth"] > 0) & ~ex["cov"]).sum()) / float((gt["depth"] > 0).sum()))
        rows.append(r)
        if detail is not None:
            detail[cl.get("name", str(i))] = r
    net.train()
    return {q: float(np.nanmean([r[q] for r in rows])) for q in rows[0]}


def fmt(e):
    return (f"AbsRel all / unc: dvlt {e['dvlt_absrel']:.4f}/{e['dvlt_absrel_unc']:.4f} lm {e['lm_absrel']:.4f}/{e['lm_absrel_unc']:.4f} "
            f"harm {e['harm_absrel']:.4f}/{e['harm_absrel_unc']:.4f} net {e['net_absrel']:.4f}/{e['net_absrel_unc']:.4f} | "
            f"cov {e['lm_absrel_cov']:.4f} | unc frac {e['frac_unc']:.2f} | cams ATE {e['cam0_ate']:.4f}->{e['cam_ate']:.4f} "
            f"rot {e['cam0_rot']:.2f}->{e['cam_rot']:.2f} | E {e['E0']:.2f}->{e['E1']:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="v10")
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--lr", type=float, default=1e-4, help="new layers")
    ap.add_argument("--lr-routing", type=float, default=1e-5, help="LN₁ / q / k / q-k norm copied from DVLT's frame attention")
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--w-all", type=float, default=0.1)
    ap.add_argument("--lm-steps", type=int, nargs=2, default=[1, 2], help="training: LM steps ~ U{a..b}")
    ap.add_argument("--eval-lm-steps", type=int, default=2)
    ap.add_argument("--lam-p", type=float, default=100.0, help="LM depth prior ½ λ_p (l − l_decoded)² on matched pixels (0 = off)")
    ap.add_argument("--stride", type=int, default=2, help="dense GT match grid stride")
    ap.add_argument("--noise", type=float, default=0.5, help="GT match pixel noise σ (px)")
    ap.add_argument("--max-matches", type=int, default=6_000_000)
    ap.add_argument("--dv", type=int, default=384)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--smin", type=int, default=4)
    ap.add_argument("--smax", type=int, default=16)
    ap.add_argument("--stride-min", type=int, default=15)
    ap.add_argument("--stride-max", type=int, default=45)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--max-eval", type=int, default=None)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--ckpt-every", type=int, default=100)
    ap.add_argument("--no-eval0", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = False          # LM Jacobians / projections in fp32: TF32 broke the rotation solve
    torch.backends.cudnn.allow_tf32 = False
    out = f"{ROOT}/out/reproj_train/{a.run}"
    os.makedirs(out, exist_ok=True)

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
    net = PropNet(m.recurrent_blocks[0], dv=a.dv, rounds=a.rounds).to(dev)
    evs = {sp: [load_clip(f, dev) for f in sorted(glob.glob(f"{CACHE}/{sp}/*.npz"))[: a.max_eval]] for sp in ("val", "ood_bf")}

    routing = net.routing_params()
    rid = {id(p) for p in routing}
    new = [p for p in net.parameters() if id(p) not in rid]
    groups = [dict(name="routing", params=routing, lr=a.lr_routing, weight_decay=0.0),
              dict(name="new", params=new, lr=a.lr, weight_decay=a.wd)]
    params = [p for g in groups for p in g["params"]]
    print(f"v10 propagation net | trainable {sum(p.numel() for p in params) / 1e6:.2f}M (routing {sum(p.numel() for p in routing) / 1e6:.2f}M "
          f"lr {a.lr_routing:.0e}, new {sum(p.numel() for p in new) / 1e6:.2f}M lr {a.lr:.0e}) | LM steps {a.lm_steps} | dense GT matches "
          f"stride {a.stride} noise {a.noise}px max {a.max_matches} | w_all {a.w_all} | depth prior λ_p {a.lam_p} | stationary read-out", flush=True)

    opt = torch.optim.AdamW(groups)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, s / a.warmup) * 0.5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps)))
    ema = EMA(params, a.ema) if a.ema > 0 else None
    rng = np.random.default_rng(a.seed)
    log, best, start = [], None, 1

    def save_weights(path, step):
        torch.save(dict(params=[p.detach().cpu() for p in params], args=vars(a), step=step), path)

    def run_eval(step, tag):
        ev, det = {}, {}
        for sp, cl in evs.items():
            det[sp] = {}
            ev[sp] = evaluate(net, P, cl, a, detail=det[sp])
            print(f"  eval {tag} [{sp}] " + fmt(ev[sp]), flush=True)
        os.makedirs(f"{out}/evals", exist_ok=True)
        json.dump(dict(step=step, tag=tag, mean=ev, detail=det), open(f"{out}/evals/step{step:06d}.json", "w"))
        log.append(dict(step=step, eval=ev))
        return ev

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
        log, best, start = ck["log"], ck["best"], ck["step"] + 1
        print(f"resumed from step {ck['step']}", flush=True)
    else:
        if not a.no_eval0:
            run_eval(0, "untrained (net = pure explicit)")
        os.makedirs(f"{out}/snapshots", exist_ok=True)
        save_weights(f"{out}/snapshots/step000000.pt", 0)

    t0 = time.time()
    run = dict(loss=0.0, l_un=0.0, l_un_lm=0.0, frac_un=0.0, S=0.0, n_match=0.0, t_lm=0.0, n=0)
    for step in range(start, a.steps + 1):
        t_step = time.time()
        cl = to_dev(next(data_it), dev)
        gt = cl["gt"]
        S_, H, W = gt["depth"].shape
        mt = dense_gt_matches(gt["depth"], gt["K"], gt["c2w"], gen, a.stride, a.noise, max_total=a.max_matches)
        x, rope, _ = dvlt16(P, cl["image"])
        t1 = time.time()
        ex = explicit(m, x, rope, H, W, mt, int(rng.integers(a.lm_steps[0], a.lm_steps[1] + 1)), lam_p=a.lam_p)
        t_lm = time.time() - t1
        phi = features(ex, mt)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ln, dln = propagate(net, x, rope, ex, phi, H, W, m.patch_start_idx)
        loss, parts = si_log_l1(ln.float(), ex["cov"], gt["depth"], a.w_all)
        with torch.no_grad():
            _, p_lm = si_log_l1(ex["logd_lm"], ex["cov"], gt["depth"], a.w_all)
        opt.zero_grad(set_to_none=True)
        lv = float(loss)
        grads, skipped = {}, False
        if math.isfinite(lv) and loss.requires_grad:
            loss.backward()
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
        with open(f"{out}/diag.jsonl", "a") as fh:
            fh.write(json.dumps(dict(step=step, clip=cl["name"], loss=lv, parts=parts, l_un_lm=p_lm["l_un"], S=S_, n_match=len(mt["src"]),
                                     lm_steps=len(ex["info"]["E"]) - 1, E=ex["info"]["E"], grad=grads, skipped=skipped,
                                     dln_abs=float(dln.abs().mean()), lr={g["name"]: g["lr"] for g in opt.param_groups},
                                     t_lm=t_lm, sec=time.time() - t_step, mem_gb=torch.cuda.max_memory_allocated() / 2**30)) + "\n")
        run["loss"] += lv; run["l_un"] += parts["l_un"]; run["l_un_lm"] += p_lm["l_un"]; run["frac_un"] += parts["frac_un"]
        run["S"] += S_; run["n_match"] += len(mt["src"]); run["t_lm"] += t_lm; run["n"] += 1
        if step % 25 == 0 or step <= 3:
            n = max(run["n"], 1)
            print(f"step {step:>5} loss {run['loss']/n:.4f} | L_unc net {run['l_un']/n:.4f} vs LM-only {run['l_un_lm']/n:.4f} | unc frac "
                  f"{run['frac_un']/n:.2f} | |Δl_net| {float(dln.abs().mean()):.4f} | grad {grads} | frames {run['S']/n:.1f} | matches "
                  f"{run['n_match']/n/1e6:.2f}M | LM {run['t_lm']/n:.1f}s | lr {sched.get_last_lr()[0]:.1e} | "
                  f"{torch.cuda.max_memory_allocated() / 2**30:.1f}GB ({time.time() - t0:.0f}s)", flush=True)
            run = {k: 0.0 for k in run}; run["n"] = 0
        if step % a.eval_every == 0 or step == a.steps:
            if ema is not None:
                ema.swap()
            ev = run_eval(step, "(EMA)" if ema else "")
            os.makedirs(f"{out}/snapshots", exist_ok=True)
            save_weights(f"{out}/snapshots/step{step:06d}.pt", step)
            score = ev["val"]["net_absrel_unc"]
            if best is None or score < best:
                best = score
                save_weights(f"{out}/best.pt", step)
            if ema is not None:
                ema.swap()
            json.dump(dict(args=vars(a), log=log), open(f"{out}/log.json", "w"), indent=1)
        if step % a.ckpt_every == 0 or step == a.steps:
            torch.save(dict(params=[p.detach().cpu() for p in params], opt=opt.state_dict(), sched=sched.state_dict(),
                            ema=[s_.cpu() for s_ in ema.shadow] if ema else None, rng=rng.bit_generator.state, gen=gen.get_state(),
                            log=log, best=best, step=step, args=vars(a)), f"{out}/last.pt.tmp")
            os.replace(f"{out}/last.pt.tmp", f"{out}/last.pt")
    if ema is not None:
        ema.swap(); save_weights(f"{out}/final_ema.pt", a.steps); ema.swap()
    print(f"done; outputs in {out}", flush=True)


if __name__ == "__main__":
    main()
