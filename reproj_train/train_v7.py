#!/usr/bin/env python3
"""train v7 = refiner on top of DVLT@16 with the camera-head read-out (model: reproj_train/model_v7.py; design: reproj_loop/README.md v7).

Same protocol as train_v5 (on-the-fly ScanNet clip 4–16 frames, clean GT matches all as input, z16 = DVLT 16 steps no grad, K ~ U{kmin..kmax}
calls, gradient window of b calls at a random position, loss after every window call, mean over the window), except:
  energy / gradient: depth head + CAMERA HEAD cameras, ∂E/∂z through both heads, all tokens, × global constant c (--gscale), no η
  values: λ-weighted g_c / g_d per attention (FA, GA), λ learned (init 1); no local branch; three step sizes α_cam / α_reg / α_patch (init 0.01), inputs not rescaled per token type
  loss: depth + camera-head camera (rot, trans, 0.5 focal) + DVLT RayLoss (--w-ray)
  eval: official rays_to_pose metrics (absrel / ate / rot / focal) + camera-head metrics (h_*), E_held with camera-head cameras
--measure N: smoke measurement on N training clips (no training): |g|/|z| per path and token group with c = 1, the c that gives the
  v6 patch level (--target-rel), then cos(m, −g) of the UNTRAINED refiner with that c (-> sign of α0), GT parts at z16; then exit.
python reproj_train/train_v7.py --run v7 --gscale C --resume
Records as train_v5 (diag.jsonl, params.jsonl, evals/, snapshots/, log.json, best.pt, last.pt, final_ema.pt)."""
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
from reproj_train.model_v7 import (RefinerV7, decode_all, dvlt16, energy_head, metrics, metrics_eval, token_grad_v7,  # noqa: E402
                                   train_loss)
from reproj_train.train import CACHE, EMA, ScanNetStream, load_clip, to_dev  # noqa: E402
from reproj_train.train_v4 import split_matches  # noqa: E402


def rollout(ref, P, clip, mt_in, mt_held, n0, b, grad, c, Ks=(), w_ray=1.0):
    """n0 calls without gradient, then b calls with gradient and a loss after each (if grad).
    -> (loss or None, parts, per-call stats, metrics at the calls in Ks (0 = z16))"""
    m = P.m
    x, rope, (B, S, H, W) = dvlt16(P, clip["image"])
    stats, out, losses, parts = [], {}, [], {}

    def held(d, pose):
        with torch.no_grad(), torch.autocast("cuda", enabled=False):
            return energy_head(d.detach().float(), pose.detach().float(), mt_held, H, W)[1]

    def mets(d, rays, pose):
        o = metrics_eval(d, rays, clip["gt"])
        o.update({f"h_{k}": v for k, v in metrics(d.float(), pose.float(), clip["gt"], H, W).items()})
        return o

    has_held = mt_held is not None and len(mt_held["src"])
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        d, rays, pose = decode_all(m, x, rope, H, W)
        if 0 in Ks:
            out[0] = mets(d, rays, pose)
        if has_held:
            out.setdefault("E0", {})["E_held"] = held(d, pose)
        for k in range(1, n0 + 1):
            gc, gd, st = token_grad_v7(m, x, d, pose, mt_in, rope, H, W, c)
            x = ref(x, gc, gd, rope, S).float()
            d, rays, pose = decode_all(m, x, rope, H, W)
            if has_held:
                st["E_held"] = held(d, pose)
            st.update({f"ref_{q}": v for q, v in ref.log.items()}); stats.append(st)
            if k in Ks:
                out[k] = mets(d, rays, pose)
    if not grad:
        return None, {}, stats, out
    x, d, rays, pose = x.detach(), d.detach(), rays.detach(), pose.detach()
    with torch.no_grad(), torch.autocast("cuda", enabled=False):
        l0, p0 = train_loss(d.float(), pose.float(), rays.float(), clip["gt"], H, W, w_ray)
        parts["start"] = dict(p0, L_GT=float(l0))
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for k in range(n0 + 1, n0 + b + 1):
            gc, gd, st = token_grad_v7(m, x, d, pose, mt_in, rope, H, W, c)
            x = checkpoint(ref, x, gc, gd, rope, S, use_reentrant=False).float()
            d, rays, pose = checkpoint(decode_all, m, x, rope, H, W, use_reentrant=False)
            with torch.autocast("cuda", enabled=False):
                lg, pt = train_loss(d.float(), pose.float(), rays.float(), clip["gt"], H, W, w_ray)
            losses.append(lg)
            for key, v in pt.items():
                parts[key] = parts.get(key, 0.0) + v / b
            st.update(L_GT=float(lg), **{f"gt_{key}": v for key, v in pt.items()})
            st.update({f"ref_{q}": v for q, v in ref.log.items()}); stats.append(st)
    return torch.stack(losses).mean(), parts, stats, out


def evaluate(ref, P, clips, Ks, c, seed=0, p_held=0.2, detail=None):
    ref.eval()
    res = {k: [] for k in Ks}
    Eh = {k: [] for k in Ks}
    curves = []
    for i, cl in enumerate(clips):
        gen = torch.Generator(device=cl["gt"]["depth"].device).manual_seed(seed + i)
        S, H, W = cl["gt"]["depth"].shape
        mt = gt_matches(cl["gt"]["depth"], cl["gt"]["K"], cl["gt"]["c2w"], 4000, gen)
        mi, mh = split_matches(mt, S, H, W, gen, p_held)
        _, _, st, o = rollout(ref, P, cl, mi, mh, max(Ks), 0, grad=False, c=c, Ks=Ks)
        for k in Ks:
            res[k].append(o[k])
            Eh[k].append(o["E0"]["E_held"] if k == 0 else st[k - 1]["E_held"])
        if detail is not None:
            detail.setdefault("per_clip", {})[cl.get("name", str(i))] = {
                str(k): dict(o[k], E_held=o["E0"]["E_held"] if k == 0 else st[k - 1]["E_held"]) for k in Ks}
            curves.append(st)
    if detail is not None and curves:
        keys = [q for q, v in curves[0][0].items() if isinstance(v, (int, float))]
        detail["curves"] = {q: [float(np.mean([cv[j][q] for cv in curves if q in cv[j]])) for j in range(len(curves[0]))] for q in keys}
    ref.train()
    return {k: dict({q: float(np.mean([v[q] for v in res[k]])) for q in res[k][0]}, E_held=float(np.mean(Eh[k]))) for k in Ks}


def fmt(ev):
    return " | ".join(f"K{k}: {v['absrel']:.4f} ate {v['ate']:.4f} rot {v['rot']:.2f} (head ate {v['h_ate']:.4f} rot {v['h_rot']:.2f}) "
                      f"Eh {v['E_held']:.2f}" for k, v in ev.items())


def measure(a, P, ref, data_it, dev, gen):
    """smoke measurement: gradient scale with c = 1 -> c for the v6 level; cos(m, −g) of the untrained refiner with that c"""
    m = P.m
    ps = m.patch_start_idx
    raw, rows = [], []
    clips = []
    for i in range(a.measure):
        cl = to_dev(next(data_it), dev)
        S, H, W = cl["gt"]["depth"].shape
        npp = min(a.matches, max(200, a.matches_total // (S * (S - 1))))
        mt = gt_matches(cl["gt"]["depth"], cl["gt"]["K"], cl["gt"]["c2w"], npp, gen)
        x, rope, _ = dvlt16(P, cl["image"])
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            d, rays, pose = decode_all(m, x, rope, H, W)
            gc, gd, st = token_grad_v7(m, x, d, pose, mt, rope, H, W, 1.0)
        with torch.no_grad(), torch.autocast("cuda", enabled=False):
            l0, p0 = train_loss(d, pose, rays, cl["gt"], H, W, a.w_ray)
            o = metrics_eval(d, rays, cl["gt"]); oh = metrics(d, pose, cl["gt"], H, W)
        tot = float((gc + gd)[:, ps:].pow(2).mean().sqrt()) / st["z_rms"]
        raw.append(tot)
        st.update(S=S, n_match=len(mt["src"]), g_patch_total=tot, L_GT=float(l0), **{f"gt_{k}": v for k, v in p0.items()},
                  ate=o["ate"], rot=o["rot"], h_ate=oh["ate"], h_rot=oh["rot"], origin0=float(rays[0, ..., 3:].norm(dim=-1).mean()))
        rows.append(st); clips.append((x, rope, d, pose, mt, H, W, S))
        print(f"clip {i} S {S} matches {len(mt['src'])} E {st['E_in']:.2f} | c=1: |g|/|z| patch total {tot:.3e} (cam-path {st['gc_patch']:.3e} "
              f"depth-path {st['gd_patch']:.3e}) cam-token c/d {st['gc_cam']:.3e}/{st['gd_cam']:.3e} reg c/d {st['gc_reg']:.3e}/"
              f"{st['gd_reg']:.3e} | L_GT {float(l0):.3f} {p0} | official ate {o['ate']:.4f} rot {o['rot']:.2f} head ate "
              f"{oh['ate']:.4f} rot {oh['rot']:.2f} | |origin frame0| {st['origin0']:.2e}", flush=True)
    c = a.target_rel / float(np.median(raw))
    print(f"\n=> c = {a.target_rel:.2e} / median {np.median(raw):.3e} = {c:.4g}", flush=True)
    cos = []
    for x, rope, d, pose, mt, H, W, S in clips:
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            gc, gd, st = token_grad_v7(m, x, d, pose, mt, rope, H, W, c)
            ref(x, gc, gd, rope, S)
        lg = ref.log
        cos.append(lg["cos_m"])
        print(f"  untrained refiner with c: cos(m,−g) {lg['cos_m']:+.4f} (FA {lg['cos_fa']:+.4f} GA {lg['cos_ga']:+.4f}) |m|/|z| {lg['m']:.3e} "
              f"(FA {lg['m_fa']:.2e} MLP_F {lg['m_mf']:.2e} GA {lg['m_ga']:.2e} MLP_G {lg['m_mg']:.2e}) | |g|/|z| patch c/d "
              f"{st['gc_patch']:.2e}/{st['gd_patch']:.2e} cam c/d {st['gc_cam']:.2e}/{st['gd_cam']:.2e}", flush=True)
    sgn = 1.0 if np.mean(cos) > 0 else -1.0
    print(f"=> mean cos(m,−g) {np.mean(cos):+.4f} (per clip {[round(v, 4) for v in cos]}) -> alpha0 = {0.01 * sgn:+.2f}", flush=True)
    return dict(c=c, raw=raw, cos=cos, alpha0=0.01 * sgn, rows=rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="v7")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--lr-base", type=float, default=1e-5, help="W_v, LN₂, fc1 (from DVLT)")
    ap.add_argument("--lr-folded", type=float, default=1e-6, help="W_o, fc2")
    ap.add_argument("--lr-alpha", type=float, default=1e-3, help="α and the four λ")
    ap.add_argument("--alpha0", type=float, default=0.01)
    ap.add_argument("--gscale", type=float, default=1.0, help="global constant c on both gradients")
    ap.add_argument("--target-rel", type=float, default=1.6e-3, help="--measure: target |c g|/|z| on patches (v6 median |g̃|/|z|)")
    ap.add_argument("--w-ray", type=float, default=1.0)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--kmin", type=int, default=8)
    ap.add_argument("--kmax", type=int, default=32)
    ap.add_argument("--bptt", type=int, default=8)
    ap.add_argument("--matches", type=int, default=3000)
    ap.add_argument("--matches-total", type=int, default=150000)
    ap.add_argument("--smin", type=int, default=4)
    ap.add_argument("--smax", type=int, default=16)
    ap.add_argument("--stride-min", type=int, default=15)
    ap.add_argument("--stride-max", type=int, default=45)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--skip-spike", type=float, default=3.0)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--max-eval", type=int, default=None)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--eval-K", type=int, nargs="*", default=[0, 4, 8, 16, 32, 64])
    ap.add_argument("--ckpt-every", type=int, default=200)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--measure", type=int, default=0)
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
    assert m.has_camera_head, "v7 needs the DVLT camera head"
    dev = next(m.parameters()).device
    from residual_opt.data_scannet import list_scenes
    val_rooms = {str(np.load(f)["image_file"]).split("/")[-1][:9] for f in glob.glob(f"{CACHE}/val/*.npz")}
    scenes = [s for s in list_scenes() if s[:9] not in val_rooms]
    stream = torch.utils.data.DataLoader(ScanNetStream(scenes, a.smin, a.smax, a.stride_min, a.stride_max, a.seed),
                                         batch_size=None, num_workers=a.workers, prefetch_factor=2, persistent_workers=True)
    data_it = iter(stream)
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    ref = RefinerV7(m.recurrent_blocks[0], alpha0=a.alpha0, ps=m.patch_start_idx).to(dev)
    if a.measure:
        r = measure(a, P, ref, data_it, dev, gen)
        json.dump(r, open(f"{out}/measure.json", "w"), indent=1)
        return
    evs = {sp: [load_clip(f, dev) for f in sorted(glob.glob(f"{CACHE}/{sp}/*.npz"))[: a.max_eval]] for sp in ("val", "ood_bf")}

    init = {n: p.detach().clone() for n, p in ref.named_parameters() if p.requires_grad}
    groups = ref.param_groups(a.lr_base, a.lr_folded, a.lr_alpha)
    params = [p for g in groups for p in g["params"]]
    print(f"v7 refiner | trainable {sum(p.numel() for p in params) / 1e6:.2f}M (" +
          ", ".join(f"{g['name']} {sum(p.numel() for p in g['params']) / 1e6:.2f}M lr {g['lr']:.0e}" for g in groups) +
          f") | α0 {a.alpha0} | c {a.gscale:.4g} | w_ray {a.w_ray} | K {a.kmin}-{a.kmax}, window {a.bptt} | camera-head energy, "
          f"both head gradients on all tokens, no η, λ-routing | clean GT matches", flush=True)

    opt = torch.optim.AdamW(groups)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, s / a.warmup) * 0.5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps)))
    ema = EMA(params, a.ema) if a.ema > 0 else None
    rng = np.random.default_rng(a.seed)
    log, best, start, recent = [], None, 1, []

    def save_weights(path, step):
        torch.save(dict(params=[p.detach().cpu() for p in params], args=vars(a), step=step), path)

    def run_eval(step, tag):
        ev, det = {}, {}
        for sp, cl in evs.items():
            det[sp] = {}
            ev[sp] = evaluate(ref, P, cl, a.eval_K, a.gscale, detail=det[sp])
            print(f"  eval {tag} [{sp}] " + fmt(ev[sp]), flush=True)
        os.makedirs(f"{out}/evals", exist_ok=True)
        json.dump(dict(step=step, tag=tag, Ks=a.eval_K, mean=ev, detail=det), open(f"{out}/evals/step{step:06d}.json", "w"))
        log.append(dict(step=step, eval=ev))
        return ev

    def param_drift():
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
    else:
        run_eval(0, "untrained (K0 = DVLT@16)")
        os.makedirs(f"{out}/snapshots", exist_ok=True)
        save_weights(f"{out}/snapshots/step000000.pt", 0)

    t0 = time.time()
    run = dict(loss=0.0, depth=0.0, rot=0.0, trans=0.0, focal=0.0, ray=0.0, S=0.0, n0=0.0, skip=0.0, n=0)
    for step in range(start, a.steps + 1):
        t_step = time.time()
        cl = to_dev(next(data_it), dev)
        S_, H, W = cl["gt"]["depth"].shape
        K = int(rng.integers(a.kmin, a.kmax + 1))
        n0 = int(rng.integers(0, K - a.bptt + 1))
        npp = min(a.matches, max(200, a.matches_total // (S_ * (S_ - 1))))
        mt = gt_matches(cl["gt"]["depth"], cl["gt"]["K"], cl["gt"]["c2w"], npp, gen)
        loss, parts, stats, _ = rollout(ref, P, cl, mt, None, n0, a.bptt, grad=True, c=a.gscale, w_ray=a.w_ray)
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
            fh.write(json.dumps(dict(step=step, clip=cl["name"], loss=lv, parts=parts, S=S_, K=K, n0=n0, n_match=len(mt["src"]), grad=grads,
                                     gn_total=gn, skipped=bool(spike), alpha=[float(v) for v in ref.alpha], lam=[float(v) for v in ref.lam],
                                     lr={g["name"]: g["lr"] for g in opt.param_groups}, sec=time.time() - t_step,
                                     mem_gb=torch.cuda.max_memory_allocated() / 2**30, calls=stats)) + "\n")
        if step % 50 == 0 or step == 1:
            with open(f"{out}/params.jsonl", "a") as fh:
                fh.write(json.dumps(dict(step=step, drift=param_drift())) + "\n")
        run["loss"] += lv; run["n"] += 1; run["S"] += S_; run["n0"] += n0; run["skip"] += spike
        for key in ("depth", "rot", "trans", "focal", "ray"):
            run[key] += parts.get(key, 0.0)
        if step % 50 == 0 or step <= 3:
            n = max(run["n"], 1)
            print(f"step {step:>5} loss {run['loss']/n:.4f} (depth {run['depth']/n:.4f} rot {run['rot']/n:.4f} trans {run['trans']/n:.4f} "
                  f"focal {run['focal']/n:.4f} ray {run['ray']/n:.4f}) | E_in first/last {stats[0]['E_in']:.2f}/{stats[-1]['E_in']:.2f} | "
                  f"|Δz|/|z| patch {stats[-1]['ref_dz_patch']:.2e} cam {stats[-1]['ref_dz_cam']:.2e} α c/r/p {[round(float(v), 4) for v in ref.alpha]} leak FA/GA {stats[-1]['ref_leak_fa']:.2f}/{stats[-1]['ref_leak_ga']:.2f} cos {stats[-1]['ref_cos_m']:+.3f} "
                  f"λ {[round(float(v), 3) for v in ref.lam]} | grad {gn:.3f} | frames {run['S']/n:.1f} | skipped {int(run['skip'])} | "
                  f"lr {sched.get_last_lr()[0]:.1e} | {torch.cuda.max_memory_allocated() / 2**30:.1f}GB ({time.time() - t0:.0f}s)", flush=True)
            run = {k: 0.0 for k in run}; run["n"] = 0
        if step % a.eval_every == 0 or step == a.steps:
            if ema is not None:
                ema.swap()
            ev = run_eval(step, "(EMA)" if ema else "")
            os.makedirs(f"{out}/snapshots", exist_ok=True)
            save_weights(f"{out}/snapshots/step{step:06d}.pt", step)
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
