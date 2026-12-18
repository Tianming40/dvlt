#!/usr/bin/env python3
"""Train the residual-driven stationary DVLT loop (reproj_train/model.py) with GT supervision.

Per iteration: one clip, GT matches of all ordered frame pairs (from GT depth + poses, occlusion test, no noise), K calls from the
encoder output x0:
    geometry of z_{k-1} (depth + camera head) -> residual inputs h  (no second order)
    z_k = RMS( M_θ( z_{k-1} + U_θ(z_{k-1}, h) ) )
    loss_k = GT loss of the geometry of z_k (depth + camera head)
Gradient: the first K-b calls WITHOUT gradient (residual still injected), the last b = min(K, --bptt) calls with gradient and a
loss after EACH of them (mean); --bptt 0 = full backpropagation through all K calls (train v1).  Gradient checkpointing per call.
Trained: LoRA (global attention qkv/proj), U_θ, constant gates.  --no-residual: control with h ≡ 0.
Data: --data cache = the fixed stage-3 clips (train v1); --data scannet = clips sampled ON THE FLY from all ScanNet training
rooms (rooms of the val split excluded), random frame count [smin, smax] and random stride [stride-min, stride-max].
--ema: exponential moving average of the trainable weights, used for evaluation and the saved checkpoint.
Checkpoints: out/<run>/last.pt every --ckpt-every steps; --resume continues from it (chain jobs past the 24 h limit).
  train v1:  python reproj_train/train.py --run lora_res
  train v2:  python reproj_train/train.py --run v2_res --u xattn --data scannet --steps 20000 --kmin 8 --kmax 64 --bptt 16 --ema 0.999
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
from reproj_train.model import ResidualLoop, residual_features, gt_matches, gt_loss, metrics  # noqa: E402

CACHE = "/storage/user/zhtia/reproj_train_cache"


def load_clip(f, dev):
    g = np.load(f)
    img = np.load(str(g["image_file"]))["image"]
    return dict(name=os.path.basename(f)[:-4], image=torch.from_numpy(img).to(dev).float()[None] / 255.0,
                gt=dict(depth=torch.from_numpy(g["depth"].astype(np.float32)).to(dev), K=torch.from_numpy(g["K"]).to(dev),
                        c2w=torch.from_numpy(g["c2w"]).to(dev)))


# ----------------------------------------------------------------------------- on-the-fly ScanNet clips
class ScanNetStream(torch.utils.data.IterableDataset):
    """endless random clips from the ScanNet training rooms; same preprocessing as the stage-3 cache (preprocess_images on the
    640x480 colour, to_model_res on depth / K, K shifted to the corner convention, poses relative to frame 0)."""

    def __init__(self, scenes, smin, smax, stride_min, stride_max, seed):
        super().__init__()
        self.scenes, self.smin, self.smax, self.st0, self.st1, self.seed = scenes, smin, smax, stride_min, stride_max, seed

    def __iter__(self):
        from residual_opt.data_scannet import sample_clip, to_model_res
        from dvlt.util.preprocess import preprocess_images
        from dvlt.common.constants import DataField
        wi = torch.utils.data.get_worker_info()
        rng = np.random.default_rng(self.seed * 1000 + (wi.id if wi else 0) + int(time.time()) % 100000)
        while True:
            sc = self.scenes[rng.integers(len(self.scenes))]
            S = int(rng.integers(self.smin, self.smax + 1)); stride = int(rng.integers(self.st0, self.st1 + 1))
            try:
                clip = sample_clip(sc, S=S, stride=stride, rng=rng)
            except Exception:
                clip = None
            if clip is None:
                continue
            img = preprocess_images(clip.images, img_size=504, patch_size=14, device="cpu")[DataField.IMAGES][0]
            d, K = to_model_res(clip.depth, clip.K, img_size=504, patch=14)
            if tuple(d.shape[-2:]) != tuple(img.shape[-2:]):
                continue
            K = K.copy(); K[0, 2] += 0.5; K[1, 2] += 0.5
            c2w = np.linalg.inv(clip.c2w[0])[None] @ clip.c2w
            yield dict(name=f"{sc}_{clip.frames[0]}_s{stride}", image=(img.clamp(0, 1) * 255).round().to(torch.uint8),
                       depth=torch.from_numpy(d.astype(np.float32)), K=torch.from_numpy(K.astype(np.float32)),
                       c2w=torch.from_numpy(c2w.astype(np.float32)))


def to_dev(b, dev):
    return dict(name=b["name"], image=b["image"].to(dev).float()[None] / 255.0,
                gt=dict(depth=b["depth"].to(dev), K=b["K"].to(dev), c2w=b["c2w"].to(dev)))


# ----------------------------------------------------------------------------- rollouts
def rollout(loop, P, clip, mt, K, use_res, grad, Ks=None, bptt=0):
    """grad=True: the first K-b calls without gradient, the last b = min(K, bptt) (all K if bptt = 0) with gradient and a GT loss
    after each; returns (mean loss, loss parts, residual stats).  grad=False: metrics at the calls in Ks."""
    x, rope, (B, S, H, W) = P.init_state(clip["image"])
    x = x.float()
    dec = lambda z: loop.decode(z, rope, H, W)
    stp = lambda z, fp, fc: loop.step(z, fp, fc, rope, S)
    out, losses, parts, stats = {}, [], [], []
    b = K if (not grad or bptt <= 0) else min(K, bptt)
    n0 = K - b if grad else 0
    # no-gradient prefix in its OWN autocast context (stage-3 lesson: a shared context reuses bf16 weight copies made under
    # no_grad, which carry no autograd history -> zero gradient to LoRA / U in the window)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        d, pose = dec(x)
        for _ in range(n0):
            fp, fc, st = loop.features(d, pose, mt, H, W, use=use_res)
            stats.append(st)
            x = stp(x, fp, fc)
            st.update({f"dz_{k}": v for k, v in loop.dz_log.items() if k != "beta"})          # tensors (no sync here)
            d, pose = dec(x)
    x, d, pose = x.detach(), d.detach(), pose.detach()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for k in range(n0 + 1, K + 1):
            fp, fc, st = loop.features(d, pose, mt, H, W, use=use_res)
            stats.append(st)
            x = checkpoint(stp, x, fp, fc, use_reentrant=False) if grad else stp(x, fp, fc)
            st.update({f"dz_{k}": v for k, v in loop.dz_log.items() if k != "beta"})          # forward values of this call
            d, pose = checkpoint(dec, x, use_reentrant=False) if grad else dec(x)
            if grad:
                l, pt = gt_loss(d.float(), pose.float(), clip["gt"], H, W)
                losses.append(l); parts.append(pt)
            elif k in Ks:
                out[k] = metrics(d.float(), pose.float(), clip["gt"], H, W)
                fp2, fc2, st2 = residual_features(d, pose, mt, H, W, use=True)       # residual of the result (always measured)
                out[k]["res_med"] = st2.get("res_med", float("nan"))
    if grad:
        return torch.stack(losses).mean(), {k: float(np.mean([p[k] for p in parts])) for k in parts[0]}, stats
    return out


@torch.no_grad()
def dvlt_schedule(P, loop, clip, mt, K=16):
    x, rope, (B, S, H, W) = P.init_state(clip["image"])
    x = x.float(); ts = torch.linspace(0, 1, K).tolist()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(K):
            x = P.m._interval_step(x, ts[i], ts[i + 1] if i + 1 < K else 1.0, rope, B, S).float()
        d, pose = loop.decode(x, rope, H, W)
    m = metrics(d.float(), pose.float(), clip["gt"], H, W)
    m["res_med"] = residual_features(d, pose, mt, H, W)[2].get("res_med", float("nan"))
    return m


@torch.no_grad()
def input_scales(loop, P, files, dev, calls=16):
    """fixed input scales for --in-norm: mean |input| (patch: over nonzero entries) along the first `calls` calls of the UNTRAINED
    loop (U = 0 at init -> the constant-gate trajectory), on fixed cache clips (deterministic).  calls = 0: initial geometry only."""
    sp, sc = [], []
    for i, f in enumerate(files):
        c = load_clip(f, dev)
        mt = gt_matches(c["gt"]["depth"], c["gt"]["K"], c["gt"]["c2w"], 1000, torch.Generator(device=dev).manual_seed(i))
        x, rope, (B, S, H, W) = P.init_state(c["image"])
        x = x.float()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            d, pose = loop.decode(x, rope, H, W)
            for k in range(calls + 1):
                fp, fc, _ = loop.features(d.float(), pose.float(), mt, H, W)
                if (fp != 0).any():                      # no valid match at a bad early geometry -> all-zero input: skip
                    sp.append(float(fp[fp != 0].abs().mean())); sc.append(float(fc.abs().mean()))
                if k < calls:
                    x = loop.step(x, fp, fc, rope, S)
                    d, pose = loop.decode(x, rope, H, W)
    sc_ = torch.tensor([float(np.mean(sp)), float(np.mean(sc))])
    assert torch.isfinite(sc_).all() and (sc_ > 0).all(), f"bad input scales {sc_.tolist()} ({len(sp)} samples)"
    return sc_


def add_feats(mt, clip, fx):
    """feature residual only: RoMa fine features of the clip's frames, computed once per clip and carried in the match dict"""
    if fx is not None:
        mt["feats"] = fx[0](clip["image"][0], fx[1])
    return mt


@torch.no_grad()
def evaluate(loop, P, clips, Ks, use_res, seed=0, fx=None):
    """inference only: no autograd graph over the K calls (the residual inputs enable grad internally for their own derivative)"""
    loop.eval()
    res = {k: [] for k in Ks}
    for i, c in enumerate(clips):
        gen = torch.Generator(device=c["gt"]["depth"].device).manual_seed(seed + i)
        mt = add_feats(gt_matches(c["gt"]["depth"], c["gt"]["K"], c["gt"]["c2w"], 4000, gen), c, fx)
        o = rollout(loop, P, c, mt, max(Ks), use_res, grad=False, Ks=Ks)
        for k in Ks:
            res[k].append(o[k])
    loop.train()
    return {k: {m: float(np.mean([v[m] for v in vs])) for m in vs[0]} for k, vs in res.items()}


def fmt(ev):
    return " | ".join(f"K{k}: {m['absrel']:.4f} ate {m['ate']:.4f} rot {m['rot']:.2f} res {m['res_med']:.2f}" for k, m in ev.items())


# ----------------------------------------------------------------------------- EMA
class EMA:
    def __init__(self, params, decay):
        self.params, self.decay = params, decay
        self.shadow = [p.detach().clone() for p in params]

    @torch.no_grad()
    def update(self):
        for s, p in zip(self.shadow, self.params):
            s.mul_(self.decay).add_(p.detach(), alpha=1 - self.decay)

    @torch.no_grad()
    def swap(self):
        """exchange live and EMA weights (call twice to restore)"""
        for s, p in zip(self.shadow, self.params):
            tmp = p.detach().clone(); p.copy_(s); s.copy_(tmp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="lora_res")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lr-gates", type=float, default=2e-4)
    ap.add_argument("--kmin", type=int, default=8)
    ap.add_argument("--kmax", type=int, default=24)
    ap.add_argument("--bptt", type=int, default=0, help="calls with gradient (and loss) at the end of each rollout; 0 = all (v1)")
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--u", default="mlp", choices=["mlp", "xattn"], help="U_θ: mlp = train v1, xattn = train v2 (global cross-attention)")
    ap.add_argument("--matches", type=int, default=3000, help="GT matches per ordered frame pair and iteration (upper bound)")
    ap.add_argument("--matches-total", type=int, default=0, help="if > 0: per-pair count = min(matches, total / #pairs)")
    ap.add_argument("--no-residual", action="store_true", help="control: h = 0")
    ap.add_argument("--residual", default="geo", choices=["geo", "feat", "geo+feat"],
                    help="energy behind h: geometric reprojection (v1/v2), RoMa-feature consistency, or both (feat_residual.py; --u xattn)")
    ap.add_argument("--feat-strides", type=int, nargs="*", default=[1], help="RoMa fine-feature strides (1/2/4 = 64/128/256 ch)")
    ap.add_argument("--feat-sigma", type=float, default=0.1, help="Huber scale of |F_b(u') - F_a(u)| (normalised features)")
    ap.add_argument("--feat-weight", type=float, default=1.0)
    ap.add_argument("--data", default="cache", choices=["cache", "scannet"])
    ap.add_argument("--smin", type=int, default=4)
    ap.add_argument("--smax", type=int, default=16)
    ap.add_argument("--stride-min", type=int, default=15)
    ap.add_argument("--stride-max", type=int, default=45)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--ema", type=float, default=0.0, help="EMA decay of the trainable weights (0 = off)")
    ap.add_argument("--max-train", type=int, default=None)
    ap.add_argument("--max-eval", type=int, default=None)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--eval-K", type=int, nargs="*", default=[4, 8, 16, 24, 32, 64])
    ap.add_argument("--ckpt-every", type=int, default=1000)
    # train v3 stabilisers (defaults = v2 behaviour)
    ap.add_argument("--dz-clip", type=float, default=0.0, help="per-token clamp |Δz| <= β|z| (0 = off); initial β if --dz-learn")
    ap.add_argument("--dz-mode", default="hard", choices=["hard", "tanh"], help="hard: min(1, β/ρ); tanh: |Δz| = β|z| tanh(ρ/β)")
    ap.add_argument("--dz-learn", action="store_true", help="β learnable per token type (camera / registers / patches)")
    ap.add_argument("--dz-max", type=float, default=1.0, help="upper bound of a learnable β")
    ap.add_argument("--in-norm", action="store_true", help="divide patch / camera inputs by fixed scales (mean |input| along the "
                    "untrained loop's first --in-norm-calls calls)")
    ap.add_argument("--in-norm-calls", type=int, default=16)
    ap.add_argument("--in-norm-clips", type=int, default=32)
    ap.add_argument("--lr-u", type=float, default=None, help="separate lr of U_θ (default: same as --lr, v2 layout)")
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--diag-log", action="store_true", help="per-step JSONL (diag.jsonl): loss parts, S, K, grad norm per group, "
                    "weight norms, per-call E and |Δz|/|z| (camera median, patch median / max)")
    ap.add_argument("--snap-every", type=int, default=0, help="keep a weights snapshot snap_<step>.pt every N steps (0 = off)")
    ap.add_argument("--skip-spike", type=float, default=0.0, help="skip the update if loss > f x mean of the last 50 (0 = off)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    out = f"{ROOT}/out/reproj_train/{a.run}"
    os.makedirs(out, exist_ok=True)

    P = Probe("nvidia/dvlt", max_frames=None)
    m = P.m
    m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    dev = next(m.parameters()).device
    tr_files = sorted(glob.glob(f"{CACHE}/train/*.npz"))[: a.max_train]
    evs = {sp: [load_clip(f, dev) for f in sorted(glob.glob(f"{CACHE}/{sp}/*.npz"))[: a.max_eval]] for sp in ("val", "ood_bf")}
    if a.data == "scannet":
        from residual_opt.data_scannet import list_scenes
        val_rooms = {str(np.load(f)["image_file"]).split("/")[-1][:9] for f in glob.glob(f"{CACHE}/val/*.npz")}
        scenes = [s for s in list_scenes() if s[:9] not in val_rooms]
        stream = torch.utils.data.DataLoader(ScanNetStream(scenes, a.smin, a.smax, a.stride_min, a.stride_max, a.seed),
                                             batch_size=None, num_workers=a.workers, prefetch_factor=2, persistent_workers=True)
        data_it = iter(stream)
        print(f"on-the-fly ScanNet: {len(scenes)} scans (val rooms excluded: {sorted(val_rooms)}) | frames {a.smin}-{a.smax} | "
              f"stride {a.stride_min}-{a.stride_max}", flush=True)
    print(f"train clips (cache) {len(tr_files)} | " + ", ".join(f"{k}: {len(v)}" for k, v in evs.items()), flush=True)

    # RMS target = mean RMS of DVLT@16 states on 8 training clips (as stage 3)
    rs = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for f in tr_files[:8]:
            c = load_clip(f, dev)
            x, rope, (B, S, H, W) = P.init_state(c["image"])
            x = x.float(); ts = torch.linspace(0, 1, 16).tolist()
            for i in range(16):
                x = m._interval_step(x, ts[i], ts[i + 1] if i + 1 < 16 else 1.0, rope, B, S).float()
            rs.append(float(x.pow(2).mean().sqrt()))
    loop = ResidualLoop(m, lora_rank=a.rank, target_rms=float(np.mean(rs)), u_type=a.u, residual=a.residual, dz_clip=a.dz_clip, dz_mode=a.dz_mode, dz_learn=a.dz_learn, dz_max=a.dz_max,
                        feat_cfg=dict(strides=tuple(a.feat_strides), sigma_f=a.feat_sigma, w_feat=a.feat_weight)).to(dev)
    fx = None
    if a.residual != "geo":
        from reproj_train.feat_residual import RomaFineFeatures
        fx = (RomaFineFeatures().to(dev), tuple(a.feat_strides))
    if a.in_norm and not a.no_residual:
        loop.in_scale.copy_(input_scales(loop, P, tr_files[:a.in_norm_clips], dev, a.in_norm_calls))
    params = [p for g in loop.param_groups(a.lr, a.lr_gates, a.lr_u) for p in g["params"]]
    print(f"U {a.u} | target RMS {loop.stat.target_rms:.3f} | trainable params {sum(p.numel() for p in params) / 1e6:.3f}M | "
          f"residual {'OFF (control)' if a.no_residual else 'ON'} | K {a.kmin}-{a.kmax}, bptt {a.bptt or 'all'} | EMA {a.ema or 'off'} | "
          f"dz-clip {a.dz_clip or 'off'} ({a.dz_mode}{', learnable, max ' + str(a.dz_max) if a.dz_learn else ''}) | input scales {loop.in_scale.tolist()} | lr U {a.lr_u or a.lr} | warmup {a.warmup} | "
          f"skip-spike {a.skip_spike or 'off'}", flush=True)

    opt = torch.optim.AdamW(loop.param_groups(a.lr, a.lr_gates, a.lr_u))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, s / a.warmup) * 0.5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps)))
    ema = EMA(params, a.ema) if a.ema > 0 else None
    rng = np.random.default_rng(a.seed)
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    log, best, start, base = [], None, 1, {}

    def save_weights(path, step):
        torch.save(dict(gates=[loop.stat.g_frame.detach().cpu(), loop.stat.g_global.detach().cpu()], U=loop.U.state_dict(),
                        lora=[p.detach().cpu() for p in loop.lora], target_rms=loop.stat.target_rms, args=vars(a), step=step,
                        in_scale=loop.in_scale.cpu(),
                        dz_theta=loop.dz_theta.detach().cpu() if loop.dz_theta is not None else None), path)

    recent_resumed = []
    if a.resume and os.path.exists(f"{out}/last.pt"):
        ck = torch.load(f"{out}/last.pt", map_location="cpu", weights_only=False)
        with torch.no_grad():
            for p, v in zip(params, ck["params"]):
                p.copy_(v)
        opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        if ema is not None and ck.get("ema") is not None:
            for s, v in zip(ema.shadow, ck["ema"]):
                s.copy_(v)
        rng.bit_generator.state = ck["rng"]; gen.set_state(ck["gen"])
        log, best, start, base = ck["log"], ck["best"], ck["step"] + 1, ck["base"]
        recent_resumed = ck.get("recent", [])
        print(f"resumed from step {ck['step']}", flush=True)
    else:
        for sp, cl in evs.items():
            gen0 = lambda i: torch.Generator(device=dev).manual_seed(i)
            dv = [dvlt_schedule(P, loop, c, add_feats(gt_matches(c["gt"]["depth"], c["gt"]["K"], c["gt"]["c2w"], 4000, gen0(i)), c, fx))
                  for i, c in enumerate(cl)]
            base[sp] = dict(dvlt_K16={k: float(np.mean([v[k] for v in dv])) for k in dv[0]},
                            untrained=evaluate(loop, P, cl, a.eval_K, not a.no_residual, fx=fx))
            b = base[sp]["dvlt_K16"]
            print(f"[{sp}] DVLT schedule K16 (head+depth): absrel {b['absrel']:.4f} ate {b['ate']:.4f} rot {b['rot']:.2f} res {b['res_med']:.2f}", flush=True)
            print(f"[{sp}] untrained constant-gate loop: " + fmt(base[sp]["untrained"]), flush=True)

    t0 = time.time()
    run = dict(loss=0.0, depth=0.0, rot=0.0, trans=0.0, focal=0.0, E0=0.0, Eend=0.0, S=0.0, K=0.0, gn=0.0, dz=0.0, clip=0.0, skip=0.0, n=0)
    recent = list(recent_resumed)
    for step in range(start, a.steps + 1):
        c = to_dev(next(data_it), dev) if a.data == "scannet" else load_clip(tr_files[rng.integers(len(tr_files))], dev)
        S_ = c["image"].shape[1]
        K = int(rng.integers(a.kmin, a.kmax + 1))
        npp = min(a.matches, max(200, a.matches_total // (S_ * (S_ - 1)))) if a.matches_total > 0 else a.matches
        mt = add_feats(gt_matches(c["gt"]["depth"], c["gt"]["K"], c["gt"]["c2w"], npp, gen), c, fx)
        loss, parts, stats = rollout(loop, P, c, mt, K, not a.no_residual, grad=True, bptt=a.bptt)
        opt.zero_grad(set_to_none=True)
        lv = float(loss)
        if a.diag_log:
            diag = dict(step=step, loss=lv, parts=parts, S=S_, K=K, npp=npp,
                        calls=[{k: (float(v) if torch.is_tensor(v) else v) for k, v in st_.items()} for st_ in stats])
        spike = a.skip_spike > 0 and (not math.isfinite(lv) or (len(recent) >= 20 and lv > a.skip_spike * float(np.mean(recent))))
        dzl = {k: float(v) for k, v in loop.dz_log.items() if k != "beta"}                     # last call of the rollout
        if spike:
            del loss                                                            # no update; scheduler still advances
            gn = float("nan")
        else:
            loss.backward()
            if a.diag_log:
                gnorm = lambda ps: float(torch.sqrt(sum((q.grad.float() ** 2).sum() for q in ps if q.grad is not None)))
                diag["grad"] = dict(U=gnorm(list(loop.U.parameters())), lora=gnorm(loop.lora),
                                    gates=gnorm([loop.stat.g_frame, loop.stat.g_global]),
                                    Wo=gnorm([loop.U.Wo.weight]), Wc=gnorm([loop.U.Wc.weight]), We=gnorm([loop.U.We.weight]))
            gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
            if a.skip_spike > 0 and not math.isfinite(gn):                     # non-finite gradient: drop this update
                opt.zero_grad(set_to_none=True); spike = True
            else:
                opt.step()
                if ema is not None:
                    ema.update()
                recent = (recent + [lv])[-50:]
        sched.step()
        if a.diag_log:
            diag.update(gn_total=gn, skipped=bool(spike), lr=sched.get_last_lr()[0],
                        wnorm=dict(Wo=float(loop.U.Wo.weight.norm()), Wq=float(loop.U.Wq.weight.norm()),
                                   Wk=float(loop.U.Wk.weight.norm()), Wv=float(loop.U.Wv.weight.norm()),
                                   loraB_qkv=float(loop.lora[1].norm()), loraB_proj=float(loop.lora[3].norm())))
            with open(f"{out}/diag.jsonl", "a") as fh:
                fh.write(json.dumps(diag) + "\n")
        if a.snap_every and step % a.snap_every == 0:
            save_weights(f"{out}/snap_{step}.pt", step)
        run["loss"] += lv; run["n"] += 1; run["S"] += S_; run["K"] += K; run["skip"] += spike
        run["gn"] += 0.0 if spike else gn; run["dz"] += dzl.get("ratio_med", 0.0); run["clip"] += dzl.get("clipped", 0.0)
        if loop.dz_theta is not None:
            beta_now = (loop.dz_max * torch.sigmoid(loop.dz_theta.detach())).tolist()
        for k, v in parts.items():
            run[k] += v
        if stats and stats[0]:
            run["E0"] += stats[0]["E"]; run["Eend"] += stats[-1]["E"]
        if step == start + 1:
            print(f"peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
        if step % 50 == 0:
            n = max(run["n"], 1)
            print(f"step {step:>5} loss {run['loss']/n:.4f} (depth {run['depth']/n:.4f} rot {run['rot']/n:.4f} trans {run['trans']/n:.4f} "
                  f"focal {run['focal']/n:.4f}) | E first/last call {run['E0']/n:.2f}/{run['Eend']/n:.2f} | mean frames {run['S']/n:.1f} "
                  f"K {run['K']/n:.1f} | lr {sched.get_last_lr()[0]:.1e} | grad norm {run['gn']/max(n - run['skip'], 1):.3f} | "
                  f"|Δz|/|z| last call {run['dz']/n:.4f} clipped {run['clip']/n:.3f}"
                  f"{' | β cam/reg/patch ' + ' '.join(f'{b:.3f}' for b in beta_now) if loop.dz_theta is not None else ''} | skipped {int(run['skip'])} ({time.time() - t0:.0f}s)", flush=True)
            run = {k: 0.0 for k in run}; run["n"] = 0
        if step % a.eval_every == 0 or step == a.steps:
            if ema is not None:
                ema.swap()
            ev = {sp: evaluate(loop, P, cl, a.eval_K, not a.no_residual, fx=fx) for sp, cl in evs.items()}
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
                            ema=[s.cpu() for s in ema.shadow] if ema else None, rng=rng.bit_generator.state, gen=gen.get_state(),
                            log=log, best=best, step=step, base=base, args=vars(a), in_scale=loop.in_scale.cpu(), recent=recent),
                       f"{out}/last.pt.tmp")
            os.replace(f"{out}/last.pt.tmp", f"{out}/last.pt")
    if ema is not None:
        ema.swap(); save_weights(f"{out}/final_ema.pt", a.steps); ema.swap()
    print(f"done; outputs in {out}", flush=True)


if __name__ == "__main__":
    main()
