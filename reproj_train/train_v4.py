#!/usr/bin/env python3
"""train v4 (design: reproj_loop/README.md "U_θ design proposal v4"; model: reproj_train/model_v4.py).

Per training step: one clip (on-the-fly ScanNet, 4–16 frames), GT matches split by UNORDERED frame pair into INPUT (fed to U through
the energy gradient) and HELD-OUT (only in the loss); K ~ U{kmin..kmax}; the first K−b calls without gradient, the last b calls with
gradient and a loss after each call, weighted γ^(b−i):  L = Σ_i w_i ( L_GT(depth, ray-fitted cameras) + λ · mean Huber(held-out) ).
python reproj_train/train_v4.py --run v4 ...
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
from reproj_train.model import gt_matches, PS  # noqa: E402
from reproj_train.model_v4 import LoopV4, energy, gt_loss_cams, metrics_eval, rigid_cameras  # noqa: E402
from reproj_train.train import CACHE, EMA, ScanNetStream, load_clip, to_dev  # noqa: E402


# ----------------------------------------------------------------------------- matches: split + evidence
def split_matches(mt, S, H, W, gen, p_held=0.2):
    """hold out whole unordered frame pairs (both directions) with probability p_held (at least one pair if S ≥ 3)"""
    fs = mt["src"] // (H * W)
    a, b = torch.minimum(fs, mt["tgt"]), torch.maximum(fs, mt["tgt"])
    key = a * S + b
    held_pairs = torch.rand(S * S, generator=gen, device=key.device) < p_held
    if S >= 3 and not held_pairs[key].any():
        held_pairs[key[torch.randint(len(key), (1,), generator=gen, device=key.device)]] = True
    h = held_pairs[key]
    pick = lambda m_: {k: v[m_] for k, v in mt.items()}
    return pick(~h), pick(h)


def evidence(mt, S, T, H, W, pstart):
    """log(1 + #input matches whose source pixel lies in the patch), per state token (0 for camera / register tokens)"""
    fs, pix = mt["src"] // (H * W), mt["src"] % (H * W)
    gw = W // PS
    tok = pstart + (pix // W) // PS * gw + (pix % W) // PS
    n = torch.zeros(S * T, device=fs.device)
    n.index_add_(0, fs * T + tok, torch.ones_like(fs, dtype=torch.float32))
    return torch.log1p(n).reshape(S, T)


# ----------------------------------------------------------------------------- rollout
def rollout(loop, P, clip, mt_in, mt_held, K, b, grad, Ks=(), gamma=0.8, lam=0.02):
    """grad=True: calls 1..K−b without gradient, K−b+1..K with gradient and a loss after each (weight γ^(K−k)) -> loss, parts, per-call
    stats.  grad=False: metrics (ray-fitted cameras) at the calls in Ks + per-call stats."""
    x, rope, (B, S, H, W) = P.init_state(clip["image"])
    x = x.float()
    T = x.shape[1]
    n_tok = evidence(mt_in, S, T, H, W, loop.pstart)
    out, stats, losses, wsum, parts = {}, [], [], 0.0, {}
    n0 = max(K - b, 0) if grad else K

    def call_stats(st, d, rays):
        with torch.no_grad():
            Eh, rh, vh = energy(d.detach(), rays.detach(), mt_held, H, W, reduce="mean")
        st.update(E_held=float(Eh), res_held=float(rh[vh].norm(dim=-1).median()) if vh.any() else float("nan"))
        st.update({f"dz_{k}": float(v) for k, v in loop.dz_log.items()})
        stats.append(st)

    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        d, rays = loop.decode(x, rope, H, W)
        for k in range(1, n0 + 1):
            gd, gr, st = loop.token_grad(x, d, rays, mt_in, rope, H, W)
            x = loop.step(x, *loop.norm_grads(gd, gr), n_tok, rope, S)
            d, rays = loop.decode(x, rope, H, W)
            call_stats(st, d, rays)
            if k in Ks:
                out[k] = metrics_eval(d, rays, clip["gt"])
    if not grad:
        return out, stats
    x, d, rays = x.detach(), d.detach(), rays.detach()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for k in range(n0 + 1, K + 1):
            gd, gr, st = loop.token_grad(x, d, rays, mt_in, rope, H, W)
            x = checkpoint(loop.step, x, *loop.norm_grads(gd, gr), n_tok, rope, S, use_reentrant=False)
            d, rays = checkpoint(loop.decode, x, rope, H, W, use_reentrant=False)
            with torch.autocast("cuda", enabled=False):
                kk, R, c = rigid_cameras(rays.float())
                lg, pt = gt_loss_cams(d.float(), kk, R, c, clip["gt"])
                Eh, _, _ = energy(d.float(), rays.float(), mt_held, H, W, reduce="mean")
            w = gamma ** (K - k)
            losses.append(w * (lg + lam * Eh)); wsum += w
            for key, v in pt.items():
                parts[key] = parts.get(key, 0.0) + w * v
            parts["E_held"] = parts.get("E_held", 0.0) + w * float(Eh)
            call_stats(st, d, rays)
    return torch.stack(losses).sum() / wsum, {key: v / wsum for key, v in parts.items()}, stats


@torch.no_grad()
def dvlt_baseline(P, clip, K=16):
    x, rope, (B, S, H, W) = P.init_state(clip["image"])
    with torch.autocast("cuda", dtype=torch.bfloat16):
        x = x.float(); ts = torch.linspace(0, 1, K).tolist()
        for i in range(K):
            x = P.m._interval_step(x, ts[i], ts[i + 1] if i + 1 < K else 1.0, rope, B, S).float()
        ds, rs = [], []
        for j in range(0, S, 4):
            pr = P.m._decode(x[j:j + 4], H, W, 1, len(x[j:j + 4]), rope[j:j + 4])
            ds.append(pr["depth"][0, ..., 0].float()); rs.append(pr["rays"][0].float())
    return metrics_eval(torch.cat(ds), torch.cat(rs), clip["gt"])


def evaluate(loop, P, clips, Ks, seed=0, p_held=0.2):
    loop.eval()
    res = {k: [] for k in Ks}
    Eh = {k: [] for k in Ks}
    for i, c in enumerate(clips):
        gen = torch.Generator(device=c["gt"]["depth"].device).manual_seed(seed + i)
        S, H, W = c["gt"]["depth"].shape
        mt = gt_matches(c["gt"]["depth"], c["gt"]["K"], c["gt"]["c2w"], 4000, gen)
        mi, mh = split_matches(mt, S, H, W, gen, p_held)
        o, st = rollout(loop, P, c, mi, mh, max(Ks), 0, grad=False, Ks=Ks)
        for k in Ks:
            res[k].append(o[k]); Eh[k].append(st[k - 1]["E_held"])
    loop.train()
    return {k: dict({q: float(np.mean([v[q] for v in res[k]])) for q in res[k][0]}, E_held=float(np.mean(Eh[k]))) for k in Ks}


def fmt(ev):
    return " | ".join(f"K{k}: {v['absrel']:.4f} ate {v['ate']:.4f} rot {v['rot']:.2f} Eh {v['E_held']:.2f}" for k, v in ev.items())


@torch.no_grad()
def grad_scale(loop, P, files, dev, calls=16):
    """(s0, s0_d, s0_r) = median per-frame patch RMS of the total / depth-path / ray-path token gradient along the untrained loop
    (U ≈ 0 at init) on fixed cache clips"""
    vals = ([], [], [])
    for i, f in enumerate(files):
        c = load_clip(f, dev)
        S, H, W = c["gt"]["depth"].shape
        mt = gt_matches(c["gt"]["depth"], c["gt"]["K"], c["gt"]["c2w"], 1000, torch.Generator(device=dev).manual_seed(i))
        x, rope, _ = P.init_state(c["image"])
        x = x.float()
        n_tok = evidence(mt, S, x.shape[1], H, W, loop.pstart)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            d, rays = loop.decode(x, rope, H, W)
            for k in range(calls + 1):
                gd, gr, st = loop.token_grad(x, d, rays, mt, rope, H, W)
                for i_, g in enumerate((gd + gr, gd, gr)):
                    rms = g[:, loop.pstart:].pow(2).mean((1, 2)).sqrt()               # patches (as in loop._norm)
                    vals[i_].extend(float(v) for v in rms if v > 0)
                if k < calls:
                    z0 = torch.zeros_like(x)
                    x = loop.step(x, z0, z0, z0, torch.zeros(*x.shape[:2], 2, device=dev), n_tok, rope, S)   # untrained = no update
                    d, rays = loop.decode(x, rope, H, W)
    assert all(len(v) > 0 for v in vals)
    return tuple(float(np.median(v)) for v in vals)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="v4")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--lr", type=float, default=1e-4, help="LoRA")
    ap.add_argument("--lr-u", type=float, default=3e-5)
    ap.add_argument("--lr-gates", type=float, default=2e-4, help="gates and β")
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--kmin", type=int, default=8)
    ap.add_argument("--kmax", type=int, default=64)
    ap.add_argument("--bptt", type=int, default=8)
    ap.add_argument("--gamma", type=float, default=0.8, help="loss weight γ^(K−k) inside the gradient window")
    ap.add_argument("--lam", type=float, default=0.02, help="weight of the held-out mean Huber energy")
    ap.add_argument("--p-held", type=float, default=0.2, help="probability of holding out an unordered frame pair")
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--r", type=int, default=256, help="width of the local branch")
    ap.add_argument("--no-global", action="store_true", help="coupling branch: frame attention only")
    ap.add_argument("--dz-clip", type=float, default=0.1)
    ap.add_argument("--dz-max", type=float, default=1.0)
    ap.add_argument("--no-dz-learn", action="store_true")
    ap.add_argument("--update-special", action="store_true", help="also feed / update the camera and register tokens (default: patches only)")
    ap.add_argument("--matches", type=int, default=3000)
    ap.add_argument("--matches-total", type=int, default=150000)
    ap.add_argument("--smin", type=int, default=4)
    ap.add_argument("--smax", type=int, default=16)
    ap.add_argument("--stride-min", type=int, default=15)
    ap.add_argument("--stride-max", type=int, default=45)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--skip-spike", type=float, default=3.0)
    ap.add_argument("--clip", type=float, default=1.0, help="gradient-norm clip (per group by default)")
    ap.add_argument("--no-clip-per-group", dest="clip_per_group", action="store_false", help="clip the global norm instead")
    ap.add_argument("--max-eval", type=int, default=None)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--eval-K", type=int, nargs="*", default=[4, 8, 16, 24, 32, 64])
    ap.add_argument("--ckpt-every", type=int, default=500)
    ap.add_argument("--resume", action="store_true")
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
    tr_files = sorted(glob.glob(f"{CACHE}/train/*.npz"))
    evs = {sp: [load_clip(f, dev) for f in sorted(glob.glob(f"{CACHE}/{sp}/*.npz"))[: a.max_eval]] for sp in ("val", "ood_bf")}
    from residual_opt.data_scannet import list_scenes
    val_rooms = {str(np.load(f)["image_file"]).split("/")[-1][:9] for f in glob.glob(f"{CACHE}/val/*.npz")}
    scenes = [s for s in list_scenes() if s[:9] not in val_rooms]
    stream = torch.utils.data.DataLoader(ScanNetStream(scenes, a.smin, a.smax, a.stride_min, a.stride_max, a.seed),
                                         batch_size=None, num_workers=a.workers, prefetch_factor=2, persistent_workers=True)
    data_it = iter(stream)

    rs = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for f in tr_files[:8]:
            c = load_clip(f, dev)
            x, rope, (B, S, H, W) = P.init_state(c["image"])
            x = x.float(); ts = torch.linspace(0, 1, 16).tolist()
            for i in range(16):
                x = m._interval_step(x, ts[i], ts[i + 1] if i + 1 < 16 else 1.0, rope, B, S).float()
            rs.append(float(x.pow(2).mean().sqrt()))
    loop = LoopV4(m, lora_rank=a.rank, target_rms=float(np.mean(rs)), r=a.r, use_global=not a.no_global, dz_clip=a.dz_clip,
                  dz_learn=not a.no_dz_learn, dz_max=a.dz_max,
                  patches_only=not a.update_special).to(dev)
    loop.s0 = grad_scale(loop, P, tr_files[:32], dev)
    params = [p for g in loop.param_groups(a.lr, a.lr_gates, a.lr_u) for p in g["params"]]
    print(f"v4 | target RMS {loop.stat.target_rms:.3f} | grad scales s0 total/depth/ray {' / '.join(f'{v:.4g}' for v in loop.s0)} | trainable {sum(p.numel() for p in params) / 1e6:.3f}M "
          f"(U {sum(p.numel() for p in loop.U.parameters()) / 1e6:.3f}M) | global {not a.no_global} | K {a.kmin}-{a.kmax}, bptt {a.bptt}, "
          f"γ {a.gamma}, λ {a.lam}, held {a.p_held} | dz-clip {a.dz_clip} learn {not a.no_dz_learn} | patches only {not a.update_special} | lr LoRA {a.lr} U {a.lr_u} gates {a.lr_gates}",
          flush=True)

    opt = torch.optim.AdamW(loop.param_groups(a.lr, a.lr_gates, a.lr_u))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, s / a.warmup) * 0.5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps)))
    ema = EMA(params, a.ema) if a.ema > 0 else None
    rng = np.random.default_rng(a.seed)
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    log, best, start, base, recent = [], None, 1, {}, []

    def save_weights(path, step):
        torch.save(dict(params=[p.detach().cpu() for p in params], s0=loop.s0, target_rms=loop.stat.target_rms, args=vars(a), step=step), path)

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
        log, best, start, base, recent, loop.s0 = ck["log"], ck["best"], ck["step"] + 1, ck["base"], ck.get("recent", []), tuple(ck["s0"])
        print(f"resumed from step {ck['step']}", flush=True)
    else:
        for sp, cl in evs.items():
            dv = [dvlt_baseline(P, c) for c in cl]
            base[sp] = dict(dvlt_K16={k: float(np.mean([v[k] for v in dv])) for k in dv[0]}, untrained=evaluate(loop, P, cl, a.eval_K))
            bb = base[sp]["dvlt_K16"]
            print(f"[{sp}] DVLT schedule K16 (depth + official rays_to_pose): absrel {bb['absrel']:.4f} ate {bb['ate']:.4f} rot {bb['rot']:.2f}", flush=True)
            print(f"[{sp}] untrained v4 loop: " + fmt(base[sp]["untrained"]), flush=True)

    t0 = time.time()
    run = dict(loss=0.0, depth=0.0, rot=0.0, trans=0.0, focal=0.0, E_held=0.0, S=0.0, K=0.0, gn=0.0, skip=0.0, n=0)
    for step in range(start, a.steps + 1):
        t_step = time.time()
        c = to_dev(next(data_it), dev)
        S_, H, W = c["gt"]["depth"].shape
        K = int(rng.integers(a.kmin, a.kmax + 1))
        npp = min(a.matches, max(200, a.matches_total // (S_ * (S_ - 1))))
        mt = gt_matches(c["gt"]["depth"], c["gt"]["K"], c["gt"]["c2w"], npp, gen)
        mi, mh = split_matches(mt, S_, H, W, gen, a.p_held)
        loss, parts, stats = rollout(loop, P, c, mi, mh, K, a.bptt, grad=True, gamma=a.gamma, lam=a.lam)
        opt.zero_grad(set_to_none=True)
        lv = float(loss)
        spike = not math.isfinite(lv) or (a.skip_spike > 0 and len(recent) >= 20 and lv > a.skip_spike * float(np.mean(recent)))
        grads = {}
        if not spike:
            loss.backward()
            # gradient clipping PER GROUP (the groups differ by orders of magnitude: U coupling 15–94, LoRA 0.2–2, U local 0.02–0.2 in
            # the smoke test) -> one group's spike no longer rescales the others' updates
            groups = dict(U_local=[p for n_, p in loop.U.named_parameters() if n_.startswith(("Wa", "Wb", "ln_a"))],
                          U_coup=[p for n_, p in loop.U.named_parameters() if not n_.startswith(("Wa", "Wb", "ln_a"))],
                          lora=list(loop.lora),
                          gates=[loop.stat.g_frame, loop.stat.g_global] + ([loop.dz_theta] if loop.dz_theta is not None else []))
            grads = {}
            for gname, ps in groups.items():
                ps = [q for q in ps if q.grad is not None]
                grads[gname] = float(torch.nn.utils.clip_grad_norm_(ps, a.clip)) if (ps and a.clip_per_group) else \
                    float(torch.sqrt(sum((q.grad.float() ** 2).sum() for q in ps))) if ps else 0.0
            gn = math.sqrt(sum(v ** 2 for v in grads.values()))                   # total norm BEFORE clipping
            if not a.clip_per_group:
                torch.nn.utils.clip_grad_norm_(params, a.clip)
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
        beta = (loop.dz_max * torch.sigmoid(loop.dz_theta.detach())).tolist() if loop.dz_theta is not None else [loop.dz_clip]
        with open(f"{out}/diag.jsonl", "a") as fh:
            fh.write(json.dumps(dict(step=step, loss=lv, parts=parts, S=S_, K=K, grad=grads, gn_total=gn, skipped=bool(spike), beta=beta,
                                     sec=time.time() - t_step, mem_gb=torch.cuda.max_memory_allocated() / 2**30, calls=stats)) + "\n")
        run["loss"] += lv; run["n"] += 1; run["S"] += S_; run["K"] += K; run["skip"] += spike; run["gn"] += 0.0 if spike else gn
        for key in ("depth", "rot", "trans", "focal", "E_held"):
            run[key] += parts.get(key, 0.0)
        if step % 50 == 0:
            n = max(run["n"], 1)
            print(f"step {step:>5} loss {run['loss']/n:.4f} (depth {run['depth']/n:.4f} rot {run['rot']/n:.4f} trans {run['trans']/n:.4f} "
                  f"focal {run['focal']/n:.4f} E_held {run['E_held']/n:.2f}) | E_in first/last {stats[0]['E_in']:.2f}/{stats[-1]['E_in']:.2f} | "
                  f"|Δz|/|z| last {stats[-1]['dz_ratio_med']:.4f} | β {' '.join(f'{b_:.3f}' for b_ in beta)} | grad {gn if not spike else float('nan'):.3f} | "
                  f"frames {run['S']/n:.1f} K {run['K']/n:.1f} | skipped {int(run['skip'])} | lr {sched.get_last_lr()[0]:.1e} ({time.time() - t0:.0f}s)",
                  flush=True)
            run = {k: 0.0 for k in run}; run["n"] = 0
        if step % a.eval_every == 0 or step == a.steps:
            if ema is not None:
                ema.swap()
            ev = {sp: evaluate(loop, P, cl, a.eval_K) for sp, cl in evs.items()}
            for sp, e in ev.items():
                print(f"  eval{' (EMA)' if ema else ''} [{sp}] " + fmt(e), flush=True)
            log.append(dict(step=step, eval=ev))
            score = np.mean([ev["val"][k]["absrel"] + ev["val"][k]["ate"] for k in a.eval_K])
            if best is None or score < best:
                best = score
                save_weights(f"{out}/best.pt", step)
            if ema is not None:
                ema.swap()
            json.dump(dict(args=vars(a), baseline=base, log=log), open(f"{out}/log.json", "w"), indent=1)
        if step % a.ckpt_every == 0 or step == a.steps:
            torch.save(dict(params=[p.detach().cpu() for p in params], opt=opt.state_dict(), sched=sched.state_dict(),
                            ema=[s_.cpu() for s_ in ema.shadow] if ema else None, rng=rng.bit_generator.state, gen=gen.get_state(),
                            log=log, best=best, step=step, base=base, recent=recent, s0=loop.s0, args=vars(a)), f"{out}/last.pt.tmp")
            os.replace(f"{out}/last.pt.tmp", f"{out}/last.pt")
    if ema is not None:
        ema.swap(); save_weights(f"{out}/final_ema.pt", a.steps); ema.swap()
    print(f"done; outputs in {out}", flush=True)


if __name__ == "__main__":
    main()
