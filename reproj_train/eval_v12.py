#!/usr/bin/env python3
"""v12 evaluation on the SAME clips / matches / metrics as eval_v10.py, compared with v10 (its summary / JSON).
Per clip: DVLT@16 -> up to --calls v12 calls, each line-searched exactly as in training (α ∈ 1, .5, .25 on the robust reprojection
energy E with DLT cameras refit; first rejection = converged, later calls would repeat it, so metrics are carried forward).
Metrics (eval_v10.decoded_metrics, fp32 decode): official AbsRel / ATE / rot / focal (rays_to_pose), AbsRel on covered / uncovered
pixels (coverage = v10's first LM on DVLT@16, so the split is identical to v10's), DLT-camera ATE / rot, held-out reprojection median.
Splits: val, ood_bf (dense GT matches stride 2, σ 0.5 px, same seeds as eval_v10), s10 (RoMa matches; v12 was trained on GT matches).
python reproj_train/eval_v12.py --ckpt out/reproj_train/v12/final_ema.pt --splits val ood_bf s10"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from dvlt_probe import Probe  # noqa: E402
from reproj_train.eval_v10 import decoded_metrics, fmt_row, gt_match_sets, load_s10  # noqa: E402
from reproj_train.model_v4 import rigid_cameras  # noqa: E402
from reproj_train.model_v5 import decode, dvlt16  # noqa: E402
from reproj_train.model_v10 import explicit  # noqa: E402
from reproj_train.model_v12 import ResidualModule, features, residual_stats  # noqa: E402
from reproj_train.train import CACHE, load_clip  # noqa: E402


@torch.no_grad()
def signal(d, rays, mt):
    k, R, c = rigid_cameras(rays)
    g, Hm, matched, info = residual_stats(d, rays, k, R, c, mt, 0.01 * float(d.median()))
    gmap, cmap = features(g, Hm, matched)
    return gmap, cmap, info


@torch.no_grad()
def rollout(net, m, x, rope, S, H, W, mt, calls, alphas, report, metric_fn):
    """-> list of dict(call, alpha, E, r_mean, dec metrics at report calls), n_accepted"""
    ps = m.patch_start_idx
    z = x.clone()
    d, rays = decode(m, z, rope, H, W)
    sig = signal(d, rays, mt)
    traj, dec, stopped, n_acc = [], None, False, 0
    for call in range(1, calls + 1):
        al = 0.0
        if not stopped:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                dz = net(z, sig[0], sig[1], rope, S, ps).float()
            for a_ in alphas:
                zt = z + a_ * dz
                d_, r_ = decode(m, zt, rope, H, W)
                s_ = signal(d_, r_, mt)
                if s_[2]["E"] < sig[2]["E"]:
                    al, z, d, rays, sig = a_, zt, d_, r_, s_
                    break
            if al == 0.0:
                stopped = True
            else:
                n_acc += 1
                dec = None
        if call in report:
            if dec is None:
                dec = metric_fn(z)
            traj.append(dict(call=call, alpha=al, E=sig[2]["E"], r_mean=sig[2]["r_mean"], stopped=stopped,
                             dz_rel=float((z - x)[:, ps:].norm() / x[:, ps:].norm()), dec=dict(dec)))
    return traj, n_acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=f"{ROOT}/out/reproj_train/v12/final_ema.pt")
    ap.add_argument("--splits", nargs="*", default=["val", "ood_bf", "s10"])
    ap.add_argument("--calls", type=int, default=32)
    ap.add_argument("--report", type=int, nargs="*", default=[1, 2, 3, 5, 10, 20, 32])
    ap.add_argument("--alphas", type=float, nargs="+", default=[1.0, 0.5, 0.25])
    ap.add_argument("--max-clips", type=int, default=None)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--noise", type=float, default=0.5)
    ap.add_argument("--max-matches", type=int, default=6_000_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--v10", default=f"{ROOT}/out/reproj_train/v10_eval")
    ap.add_argument("--out", default=f"{ROOT}/out/reproj_train/v12_eval")
    a = ap.parse_args()
    a.report = sorted(set(q for q in a.report if q <= a.calls))
    os.makedirs(a.out, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    P = Probe("nvidia/dvlt", max_frames=None)
    m = P.m; m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    dev = next(m.parameters()).device
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    ar = ck.get("args", {})
    net = ResidualModule(m.recurrent_blocks[0], layers=ar.get("layers", 2), dv=ar.get("dv", 384)).to(dev).eval()
    rid = {id(p) for p in net.routing_params()}
    params = net.routing_params() + [p for p in net.parameters() if id(p) not in rid]           # order as train_v12
    assert len(params) == len(ck["params"]), (len(params), len(ck["params"]))
    with torch.no_grad():
        for p, v in zip(params, ck["params"]):
            p.copy_(v)
    print(f"v12: {a.ckpt} (step {ck['step']}) | calls {a.calls} α {a.alphas}", flush=True)

    summary = []
    for sp in a.splits:
        res = dict(split=sp, args=vars(a), clips={})
        if sp == "s10":
            cl, mt, mh, _, _ = load_s10(dev)
            items = [(cl, mt, mh)]
            n_items = 1
        else:
            files = sorted(glob.glob(f"{CACHE}/{sp}/*.npz"))[: a.max_clips]
            items, n_items = None, len(files)
        for i in range(n_items):
            if items is None:
                cl = load_clip(files[i], dev)
                mt, mh = gt_match_sets(cl, a, i)
            else:
                cl, mt, mh = items[i]
            gt = cl["gt"]
            S, H, W = gt["depth"].shape
            t0 = time.time()
            x, rope, _ = dvlt16(P, cl["image"])
            x = x.float()
            with torch.no_grad():
                cov0 = explicit(m, x, rope, H, W, mt, 1, bf16=False)["cov"]                 # v10's coverage split
                tau0 = 0.01 * float(decode(m, x, rope, H, W)[0].median())
            metric_fn = lambda z: decoded_metrics(m, z, rope, H, W, gt, cov0, mh, tau0)
            r = dict(S=S, n_match=len(mt["src"]), dvlt16=metric_fn(x))
            r["v12"], r["n_acc"] = rollout(net, m, x, rope, S, H, W, mt, a.calls, a.alphas, a.report, metric_fn)
            torch.cuda.empty_cache()
            res["clips"][cl["name"]] = r
            print(f"[{sp} {i + 1}/{n_items}] {cl['name']} S {S} accepted {r['n_acc']}/{a.calls} ({time.time() - t0:.0f}s)\n"
                  + fmt_row("DVLT@16", r["dvlt16"]) + "\n"
                  + "\n".join(fmt_row(f"v12 c{t['call']}", t["dec"]) for t in r["v12"]), flush=True)
            json.dump(res, open(f"{a.out}/{sp}.json", "w"))
        cls = list(res["clips"].values())
        mean = lambda ds: {q: float(np.nanmean([d_[q] for d_ in ds])) for q in ds[0]}
        res["mean"] = dict(dvlt16=mean([c["dvlt16"] for c in cls]),
                           v12=[dict(call=t["call"], dec=mean([c["v12"][j]["dec"] for c in cls]),
                                     frac_stopped=float(np.mean([c["v12"][j]["stopped"] for c in cls])))
                                for j, t in enumerate(cls[0]["v12"])],
                           n_acc=float(np.mean([c["n_acc"] for c in cls])))
        L = [f"=== {sp}: {len(cls)} clips, v12 up to {a.calls} calls (mean accepted {res['mean']['n_acc']:.1f}) ===",
             fmt_row("DVLT@16", res["mean"]["dvlt16"])]
        L += [fmt_row(f"v12 c{t['call']}", t["dec"]) + f"   [stopped {t['frac_stopped']:.2f}]" for t in res["mean"]["v12"]]
        vj = f"{a.v10}/{sp}.json"
        if os.path.exists(vj):
            v10 = json.load(open(vj))
            names = list(res["clips"].keys())
            same = all(n in v10["clips"] for n in names)
            for meth in ("explicit", "net"):
                if same and meth in v10["clips"][names[0]]:
                    tr = [v10["clips"][n][meth][-1]["dec"] for n in names]
                    L.append(fmt_row(f"v10 {meth} c3", mean(tr)) + f"   (eval_v10, same {len(names)} clips)")
        print("\n".join(L), flush=True)
        summary += L
        json.dump(res, open(f"{a.out}/{sp}.json", "w"))
    open(f"{a.out}/summary.txt", "w").write("\n".join(summary) + "\n")


if __name__ == "__main__":
    main()
