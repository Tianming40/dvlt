#!/usr/bin/env python3
"""train v5 = refiner on top of DVLT@16 (model: reproj_train/model_v5.py; design: reproj_loop/README.md "Refiner architecture —
FINAL simplified version").

Per training step: one on-the-fly ScanNet clip (4–16 frames), CLEAN GT matches, all of them input (no held-out in training);
z16 = original DVLT, 16 steps of its own schedule (no grad); K ~ U{kmin..kmax} refinement calls; the gradient window = b consecutive
calls at a RANDOM position (start n0 ~ U{0..K−b}, the calls before it without gradient, nothing after it); after every call in the
window L_GT(depth, ray-fitted rigid cameras) (= v4's gt_loss_cams); loss = mean over the window.
Evaluation: val / OOD cache clips, GT matches with whole unordered frame pairs held out (p 0.2) -> per call E_in, E_held; metrics
with DVLT's official rays_to_pose at the calls in --eval-K (K0 = z16 = DVLT@16).
python reproj_train/train_v5.py --run v5 ...
v6 = the same with --open-cam (camera token's own gradient fed into the refiner, own GN step length, zero-init gates) and
--init <v5 snapshot> (warm start): python reproj_train/train_v5.py --run v6 --open-cam --init out/reproj_train/v5/snapshots/step008000.pt
Records (out/reproj_train/<run>/):
  diag.jsonl     per step: clip, S, K, n0, #matches, loss, mean GT parts, GT parts of the window's START state, grad norm per group,
                 α, lr per group, time, memory; per call: E_in, η / |g| / |g̃| / predicted ΔE per path, L_GT and parts (window calls),
                 refiner: |m| and per-layer parts (FA, MLP_F, GA, MLP_G, local) relative to |z|, cos(m, −g̃) overall / FA / GA, max per
                 patch |m|/|z|
  params.jsonl   every 50 steps: per trainable tensor |p − p_init| / |p_init| and |p|
  evals/stepN.json  every eval: mean per K, per-clip metrics per K, per-call curves (means over clips)
  snapshots/stepN.pt  weights at every eval (EMA), step 0 = init;  log.json, best.pt, last.pt (resume), final_ema.pt
"""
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
from reproj_train.model import gt_matches  # noqa: E402
from reproj_train.model_v5 import Refiner, decode, dvlt16, energy, gt_loss_cams, metrics_eval, rigid_cameras, token_grad_v5  # noqa: E402
from reproj_train.train import CACHE, EMA, ScanNetStream, load_clip, to_dev  # noqa: E402
from reproj_train.train_v4 import split_matches  # noqa: E402


def rollout(ref, P, clip, mt_in, mt_held, n0, b, grad, gen=None, Ks=(), fd_rel=1e-3):
    """n0 calls without gradient, then b calls (with gradient and a loss after each if grad=True).
    -> (loss or None, parts, per-call stats, metrics at the calls in Ks (0 = z16))"""
    m = P.m
    x, rope, (B, S, H, W) = dvlt16(P, clip["image"])
    ps = m.patch_start_idx
    stats, out, losses, parts = [], {}, [], {}

    def call_stats(st, d, rays):
        if mt_held is not None and len(mt_held["src"]):
            with torch.no_grad(), torch.autocast("cuda", enabled=False):
                st["E_held"] = float(energy(d.detach().float(), rays.detach().float(), mt_held, H, W, reduce="mean")[0])
        st.update({f"ref_{k}": v for k, v in ref.log.items()})
        stats.append(st)

    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        d, rays = decode(m, x, rope, H, W)
        if 0 in Ks:
            out[0] = metrics_eval(d, rays, clip["gt"])
        if mt_held is not None and len(mt_held["src"]):
            with torch.autocast("cuda", enabled=False):
                out.setdefault("E0", {})["E_held"] = float(energy(d.float(), rays.float(), mt_held, H, W, reduce="mean")[0])
        for k in range(1, n0 + 1):
            gd, gr, st = token_grad_v5(m, x, d, rays, mt_in, rope, H, W, ps, fd_rel, open_cam=getattr(ref, "open_cam", False))
            x = ref(x, gd, gr, rope, S).float()
            d, rays = decode(m, x, rope, H, W)
            call_stats(st, d, rays)
            if k in Ks:
                out[k] = metrics_eval(d, rays, clip["gt"])
    if not grad:
        return None, {}, stats, out
    x, d, rays = x.detach(), d.detach(), rays.detach()
    with torch.no_grad(), torch.autocast("cuda", enabled=False):   # GT error of the state the window starts from (baseline)
        kk, R, c = rigid_cameras(rays.float())
        l0, p0 = gt_loss_cams(d.float(), kk, R, c, clip["gt"])
        parts["start"] = dict(p0, L_GT=float(l0))
    with torch.autocast("cuda", dtype=torch.bfloat16):            # separate autocast context (cached-weight bug, experiment.md 3.9)
        for k in range(n0 + 1, n0 + b + 1):
            gd, gr, st = token_grad_v5(m, x, d, rays, mt_in, rope, H, W, ps, fd_rel, open_cam=getattr(ref, "open_cam", False))
            x = checkpoint(ref, x, gd, gr, rope, S, use_reentrant=False).float()
            d, rays = checkpoint(decode, m, x, rope, H, W, use_reentrant=False)
            with torch.autocast("cuda", enabled=False):
                kk, R, c = rigid_cameras(rays.float())
                lg, pt = gt_loss_cams(d.float(), kk, R, c, clip["gt"])
            losses.append(lg)
            for key, v in pt.items():
                parts[key] = parts.get(key, 0.0) + v / b
            st.update(L_GT=float(lg), **{f"gt_{key}": v for key, v in pt.items()})       # per-call GT loss and its parts
            call_stats(st, d, rays)
    return torch.stack(losses).mean(), parts, stats, out


def evaluate(ref, P, clips, Ks, seed=0, p_held=0.2, fd_rel=1e-3, detail=None):
    """-> mean metrics per K; if detail is a dict it receives per-clip metrics and per-call curves (E_in, E_held, refiner logs)"""
    ref.eval()
    res = {k: [] for k in Ks}
    Eh = {k: [] for k in Ks}
    curves = []
    for i, c in enumerate(clips):
        gen = torch.Generator(device=c["gt"]["depth"].device).manual_seed(seed + i)
        S, H, W = c["gt"]["depth"].shape
        mt = gt_matches(c["gt"]["depth"], c["gt"]["K"], c["gt"]["c2w"], 4000, gen)
        mi, mh = split_matches(mt, S, H, W, gen, p_held)
        _, _, st, o = rollout(ref, P, c, mi, mh, max(Ks), 0, grad=False, gen=gen, Ks=Ks, fd_rel=fd_rel)
        for k in Ks:
            res[k].append(o[k])
            Eh[k].append(o["E0"]["E_held"] if k == 0 else st[k - 1]["E_held"])
        if detail is not None:
            detail.setdefault("per_clip", {})[c.get("name", str(i))] = {
                str(k): dict(o[k], E_held=o["E0"]["E_held"] if k == 0 else st[k - 1]["E_held"]) for k in Ks}
            curves.append(st)
    if detail is not None and curves:
        keys = [q for q, v in curves[0][0].items() if isinstance(v, (int, float))]
        detail["curves"] = {q: [float(np.mean([cv[j][q] for cv in curves if q in cv[j]])) for j in range(len(curves[0]))] for q in keys}
    ref.train()
    return {k: dict({q: float(np.mean([v[q] for v in res[k]])) for q in res[k][0]}, E_held=float(np.mean(Eh[k]))) for k in Ks}


def fmt(ev):
    return " | ".join(f"K{k}: {v['absrel']:.4f} ate {v['ate']:.4f} rot {v['rot']:.2f} Eh {v['E_held']:.2f}" for k, v in ev.items())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="v5")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--lr-base", type=float, default=1e-5, help="W_v, LN₂, fc1 (from DVLT)")
    ap.add_argument("--lr-folded", type=float, default=1e-6, help="W_o, fc2 (DVLT weights × LayerScale·gate, ~10x smaller)")
    ap.add_argument("--lr-new", type=float, default=1e-4, help="W_iᵍ, W_s, W_oᵍ")
    ap.add_argument("--lr-alpha", type=float, default=1e-3)
    ap.add_argument("--alpha0", type=float, default=0.01)
    ap.add_argument("--r", type=int, default=256)
    ap.add_argument("--fd-rel", type=float, default=1e-3, help="finite-difference step for J g: h·|g| = fd_rel·|z|")
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--kmin", type=int, default=8)
    ap.add_argument("--kmax", type=int, default=32)
    ap.add_argument("--bptt", type=int, default=8, help="gradient window (calls)")
    ap.add_argument("--matches", type=int, default=3000)
    ap.add_argument("--matches-total", type=int, default=150000)
    ap.add_argument("--smin", type=int, default=4)
    ap.add_argument("--smax", type=int, default=16)
    ap.add_argument("--stride-min", type=int, default=15)
    ap.add_argument("--stride-max", type=int, default=45)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--skip-spike", type=float, default=3.0)
    ap.add_argument("--clip", type=float, default=1.0, help="gradient-norm clip per parameter group")
    ap.add_argument("--max-eval", type=int, default=None)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--eval-K", type=int, nargs="*", default=[0, 4, 8, 16, 32, 64])
    ap.add_argument("--ckpt-every", type=int, default=500)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--open-cam", action="store_true", help="v6: feed the camera token's own gradient (own GN step, zero-init gates)")
    ap.add_argument("--no-loc", action="store_true", help="v6: drop the local branch W_oᵍ(softplus(W_s h) ⊙ W_iᵍ g̃)")
    ap.add_argument("--start-step", type=int, default=0, help="with --init on a fresh start: continue the step count / lr schedule "
                    "from this step (no step-0 eval / snapshot); used to finish v5 / v6 from their snapshots after the requeue incident")
    ap.add_argument("--init", default=None, help="warm start: refiner weights from a v5 snapshot / best.pt (new parameters keep their init)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    out = f"{ROOT}/out/reproj_train/{a.run}"
    os.makedirs(out, exist_ok=True)

    P = Probe("nvidia/dvlt", max_frames=None)
    m = P.m; m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    dev = next(m.parameters()).device
    evs = {sp: [load_clip(f, dev) for f in sorted(glob.glob(f"{CACHE}/{sp}/*.npz"))[: a.max_eval]] for sp in ("val", "ood_bf")}
    from residual_opt.data_scannet import list_scenes
    val_rooms = {str(np.load(f)["image_file"]).split("/")[-1][:9] for f in glob.glob(f"{CACHE}/val/*.npz")}
    scenes = [s for s in list_scenes() if s[:9] not in val_rooms]
    stream = torch.utils.data.DataLoader(ScanNetStream(scenes, a.smin, a.smax, a.stride_min, a.stride_max, a.seed),
                                         batch_size=None, num_workers=a.workers, prefetch_factor=2, persistent_workers=True)
    data_it = iter(stream)

    ref = Refiner(m.recurrent_blocks[0], r=a.r, alpha0=a.alpha0, open_cam=a.open_cam, use_loc=not a.no_loc).to(dev)
    init_dvlt = {n: p.detach().clone() for n, p in ref.named_parameters() if p.requires_grad}   # DVLT-derived init (drift reference)
    if a.init and not (a.resume and os.path.exists(f"{out}/last.pt")):
        ck0 = torch.load(a.init, map_location="cpu", weights_only=False)
        ps0 = [p for g in ref.param_groups(1, 1, 1, 1) for p in g["params"]]
        assert len(ck0["params"]) <= len(ps0)
        with torch.no_grad():
            for p, v in zip(ps0, ck0["params"]):                  # same order; extra (v6) parameters come last and keep their init
                p.copy_(v)
        print(f"warm start from {a.init} (step {ck0['step']}): {len(ck0['params'])} of {len(ps0)} tensors loaded", flush=True)
    init = init_dvlt                                                    # drift always relative to the DVLT-derived init
    groups = ref.param_groups(a.lr_base, a.lr_folded, a.lr_new, a.lr_alpha)
    params = [p for g in groups for p in g["params"]]
    print(f"v5 refiner | trainable {sum(p.numel() for p in params) / 1e6:.2f}M (" +
          ", ".join(f"{g['name']} {sum(p.numel() for p in g['params']) / 1e6:.2f}M lr {g['lr']:.0e}" for g in groups) +
          f") | α0 {a.alpha0} | K {a.kmin}-{a.kmax}, window {a.bptt} at a random position | step length: exact GN step along g (fd_rel {a.fd_rel}) | "
          f"clean GT matches | open_cam {a.open_cam} | loc {not a.no_loc} | init {a.init}", flush=True)

    opt = torch.optim.AdamW(groups)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, s / a.warmup) * 0.5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps)))
    ema = EMA(params, a.ema) if a.ema > 0 else None
    rng = np.random.default_rng(a.seed)
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    log, best, start, recent = [], None, 1, []

    def save_weights(path, step):
        torch.save(dict(params=[p.detach().cpu() for p in params], args=vars(a), step=step), path)

    def run_eval(step, tag):
        """eval on val / OOD; mean metrics -> log.json, per-clip metrics + per-call curves -> evals/step{step}.json"""
        ev, det = {}, {}
        for sp, cl in evs.items():
            det[sp] = {}
            ev[sp] = evaluate(ref, P, cl, a.eval_K, fd_rel=a.fd_rel, detail=det[sp])
            print(f"  eval {tag} [{sp}] " + fmt(ev[sp]), flush=True)
        os.makedirs(f"{out}/evals", exist_ok=True)
        json.dump(dict(step=step, tag=tag, Ks=a.eval_K, mean=ev, detail=det), open(f"{out}/evals/step{step:06d}.json", "w"))
        log.append(dict(step=step, eval=ev))
        return ev

    def param_drift():
        """per trainable tensor: |p - p_init| / |p_init| (absolute |p| for zero-init tensors) and |p|"""
        dd = {}
        with torch.no_grad():
            for n, p in ref.named_parameters():
                if n in init:
                    n0_ = float(init[n].float().norm())
                    diff = float((p - init[n]).float().norm())
                    dd[n] = dict(rel=diff / n0_ if n0_ > 0 else None, abs=diff, norm=float(p.float().norm()))
        return dd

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
        log, best, start, recent = ck["log"], ck["best"], ck["step"] + 1, ck.get("recent", [])
        print(f"resumed from step {ck['step']}", flush=True)
    elif a.start_step > 0:
        assert a.init, "--start-step needs --init"
        for _ in range(a.start_step):                                  # lr schedule continues where the original run was
            sched.step()
        start = a.start_step + 1
        print(f"continuing from step {a.start_step} (weights {a.init}, fresh AdamW moments), lr now {sched.get_last_lr()}", flush=True)
    else:
        run_eval(0, "untrained (K0 = DVLT@16)")
        os.makedirs(f"{out}/snapshots", exist_ok=True)
        save_weights(f"{out}/snapshots/step000000.pt", 0)

    t0 = time.time()
    run = dict(loss=0.0, depth=0.0, rot=0.0, trans=0.0, focal=0.0, S=0.0, n0=0.0, skip=0.0, n=0)
    for step in range(start, a.steps + 1):
        t_step = time.time()
        c = to_dev(next(data_it), dev)
        S_, H, W = c["gt"]["depth"].shape
        K = int(rng.integers(a.kmin, a.kmax + 1))
        n0 = int(rng.integers(0, K - a.bptt + 1))
        npp = min(a.matches, max(200, a.matches_total // (S_ * (S_ - 1))))
        mt = gt_matches(c["gt"]["depth"], c["gt"]["K"], c["gt"]["c2w"], npp, gen)
        loss, parts, stats, _ = rollout(ref, P, c, mt, None, n0, a.bptt, grad=True, gen=gen, fd_rel=a.fd_rel)
        opt.zero_grad(set_to_none=True)
        lv = float(loss)
        spike = not math.isfinite(lv) or (a.skip_spike > 0 and len(recent) >= 20 and lv > a.skip_spike * float(np.mean(recent)))
        grads = {}
        if not spike:
            loss.backward()
            for g in groups:
                ps_ = [q for q in g["params"] if q.grad is not None]
                grads[g["name"]] = float(torch.nn.utils.clip_grad_norm_(ps_, a.clip)) if ps_ else 0.0
            gn = math.sqrt(sum(v ** 2 for v in grads.values()))
            if not math.isfinite(gn):
                opt.zero_grad(set_to_none=True); spike = True
            else:
                opt.step()
                if ema is not None:
                    ema.update()
                recent = (recent + [lv])[-50:]
        else:
            del loss
            gn = float("nan")
        sched.step()
        with open(f"{out}/diag.jsonl", "a") as fh:
            fh.write(json.dumps(dict(step=step, clip=c["name"], loss=lv, parts=parts, S=S_, K=K, n0=n0, n_match=len(mt["src"]), grad=grads,
                                     gn_total=gn, skipped=bool(spike), alpha=float(ref.alpha), lr={g["name"]: g["lr"] for g in opt.param_groups},
                                     sec=time.time() - t_step, mem_gb=torch.cuda.max_memory_allocated() / 2**30, calls=stats)) + "\n")
        if step % 50 == 0 or step == 1:
            with open(f"{out}/params.jsonl", "a") as fh:
                fh.write(json.dumps(dict(step=step, drift=param_drift())) + "\n")
        run["loss"] += lv; run["n"] += 1; run["S"] += S_; run["n0"] += n0; run["skip"] += spike
        for key in ("depth", "rot", "trans", "focal"):
            run[key] += parts.get(key, 0.0)
        if step % 50 == 0:
            n = max(run["n"], 1)
            print(f"step {step:>5} loss {run['loss']/n:.4f} (depth {run['depth']/n:.4f} rot {run['rot']/n:.4f} trans {run['trans']/n:.4f} "
                  f"focal {run['focal']/n:.4f}) | E_in first/last {stats[0]['E_in']:.2f}/{stats[-1]['E_in']:.2f} | "
                  f"|αm|/|z| {stats[-1]['ref_alpha'] * stats[-1]['ref_m']:.2e} α {stats[-1]['ref_alpha']:.4f} | "
                  f"grad {gn:.3f} | frames {run['S']/n:.1f} n0 {run['n0']/n:.1f} | skipped {int(run['skip'])} | "
                  f"lr {sched.get_last_lr()[0]:.1e} ({time.time() - t0:.0f}s)", flush=True)
            run = {k: 0.0 for k in run}; run["n"] = 0
        if step % a.eval_every == 0 or step == a.steps:
            if ema is not None:
                ema.swap()
            ev = run_eval(step, "(EMA)" if ema else "")
            os.makedirs(f"{out}/snapshots", exist_ok=True)
            save_weights(f"{out}/snapshots/step{step:06d}.pt", step)                       # kept for later analysis (EMA weights)
            score = np.mean([ev["val"][k]["absrel"] + ev["val"][k]["ate"] for k in a.eval_K if k > 0])
            if best is None or score < best:
                best = score
                save_weights(f"{out}/best.pt", step)
            if ema is not None:
                ema.swap()
            json.dump(dict(args=vars(a), log=log), open(f"{out}/log.json", "w"), indent=1)
        if step % a.ckpt_every == 0 or step == a.steps:
            torch.save(dict(params=[p.detach().cpu() for p in params], opt=opt.state_dict(), sched=sched.state_dict(),
                            ema=[s_.cpu() for s_ in ema.shadow] if ema else None, rng=rng.bit_generator.state, gen=gen.get_state(),
                            log=log, best=best, step=step, recent=recent, args=vars(a)), f"{out}/last.pt.tmp")
            os.replace(f"{out}/last.pt.tmp", f"{out}/last.pt")
    if ema is not None:
        ema.swap(); save_weights(f"{out}/final_ema.pt", a.steps); ema.swap()
    print(f"done; outputs in {out}", flush=True)


if __name__ == "__main__":
    main()
