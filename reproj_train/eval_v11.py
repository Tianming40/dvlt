#!/usr/bin/env python3
"""v11-family evaluation (v11nd, v11s1; v11 itself diverged at step 350) on the SAME clips / matches / metrics as eval_v10.py / eval_v12.py.
Per clip: DVLT@16 -> up to --calls calls of model B exactly as in training (correction map from DLT ray cameras -> embed -> call;
NO line search, the v11 runs were trained without one).  Diff form / no-diff form taken from the checkpoint args.
Metrics (eval_v10.decoded_metrics, fp32 decode): official AbsRel / ATE / rot (rays_to_pose), AbsRel on covered / uncovered pixels
(coverage = v10's first LM on DVLT@16), DLT-camera ATE / rot, held-out reprojection median.
python reproj_train/eval_v11.py --run v11nd   (-> out/reproj_train/v11nd_eval/)"""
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
from reproj_train.model_v11 import LoopV11, correction_map  # noqa: E402
from reproj_train.train import CACHE, load_clip  # noqa: E402


@torch.no_grad()
def cmap(d, rays, mt, scales):
    k, R, c = rigid_cameras(rays)
    return correction_map(d, rays, k, R, c, mt, 0.01 * float(d.median()), scales=scales)


@torch.no_grad()
def rollout(loop, m, x, rope, S, H, W, mt, calls, report, metric_fn, scales, bf16_dec):
    ps = m.patch_start_idx
    z = x.clone()
    traj = []
    for call in range(1, calls + 1):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16_dec):
            d, rays = decode(m, z, rope, H, W)
        Cm, info = cmap(d.float(), rays.float(), mt, scales)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = loop.call(z, loop.inject(Cm, ps), rope, S).float()
        if call in report:
            dec = metric_fn(z)
            ok = all(np.isfinite(v) for v in dec.values() if isinstance(v, float))
            traj.append(dict(call=call, r_mean_in=info["r_mean"], dz_rel=float((z - x)[:, ps:].norm() / x[:, ps:].norm()),
                             finite=ok, dec=dict(dec)))
    return traj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="v11nd", help="v11nd | v11s1 | v11")
    ap.add_argument("--ckpt", default=None, help="default: final_ema.pt (v11: last.pt EMA)")
    ap.add_argument("--splits", nargs="*", default=["val", "ood_bf", "s10"])
    ap.add_argument("--calls", type=int, default=32)
    ap.add_argument("--report", type=int, nargs="*", default=[1, 2, 3, 5, 10, 20, 32])
    ap.add_argument("--max-clips", type=int, default=None)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--noise", type=float, default=0.5)
    ap.add_argument("--max-matches", type=int, default=6_000_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--v10", default=f"{ROOT}/out/reproj_train/v10_eval")
    ap.add_argument("--v12", default=f"{ROOT}/out/reproj_train/v12_eval")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    a.report = sorted(set(q for q in a.report if q <= a.calls))
    a.out = a.out or f"{ROOT}/out/reproj_train/{a.run}_eval"
    os.makedirs(a.out, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    P = Probe("nvidia/dvlt", max_frames=None)
    m = P.m; m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    dev = next(m.parameters()).device
    loop = LoopV11(m.recurrent_blocks[0]).to(dev).eval()
    ck_path = a.ckpt or f"{ROOT}/out/reproj_train/{a.run}/" + ("final_ema.pt" if a.run != "v11" else "last.pt")
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    ar = ck.get("args", {})
    if ck.get("stage") == 1:                                                       # v11s1: embedding only, B frozen, diff form
        params = [loop.embed.weight]
        loop.diff = True
        bf16_dec = ar.get("bf16_decode", False)
    else:
        params = [p for g in loop.param_groups(1, 1, 1) for p in g["params"]]     # order as train_v11
        loop.diff = not ar.get("no_diff", False)
        bf16_dec = True
    vals = ck["ema"] if (ck_path.endswith("last.pt") and ck.get("ema") is not None) else ck["params"]
    assert len(params) == len(vals), (len(params), len(vals))
    with torch.no_grad():
        for p, v in zip(params, vals):
            p.copy_(v)
    scales = tuple(ar.get("c_scale", (1.0, 4.0, 4.0)))
    print(f"{a.run}: {ck_path} (step {ck['step']}) | {'diff z + B(z+e) − B(z)' if loop.diff else 'no-diff z ← B(z+e)'} | "
          f"C scales {scales} | decode for C {'bf16' if bf16_dec else 'fp32'} | calls {a.calls}, no line search", flush=True)

    summary = []
    for sp in a.splits:
        res = dict(split=sp, run=a.run, ckpt=ck_path, step=ck["step"], args=vars(a), clips={})
        if sp == "s10":
            cl, mt, mh, _, _ = load_s10(dev)
            items, n_items = [(cl, mt, mh)], 1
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
                cov0 = explicit(m, x, rope, H, W, mt, 1, bf16=False)["cov"]
                tau0 = 0.01 * float(decode(m, x, rope, H, W)[0].median())
            metric_fn = lambda z: decoded_metrics(m, z, rope, H, W, gt, cov0, mh, tau0)
            r = dict(S=S, n_match=len(mt["src"]), dvlt16=metric_fn(x))
            r["net"] = rollout(loop, m, x, rope, S, H, W, mt, a.calls, a.report, metric_fn, scales, bf16_dec)
            torch.cuda.empty_cache()
            res["clips"][cl["name"]] = r
            print(f"[{sp} {i + 1}/{n_items}] {cl['name']} S {S} ({time.time() - t0:.0f}s)\n" + fmt_row("DVLT@16", r["dvlt16"]) + "\n"
                  + "\n".join(fmt_row(f"{a.run} c{t['call']}", t["dec"]) + f"  r_in {t['r_mean_in']:.2f}px" for t in r["net"]),
                  flush=True)
            json.dump(res, open(f"{a.out}/{sp}.json", "w"))
        cls = list(res["clips"].values())
        mean = lambda ds: {q: float(np.nanmean([d_[q] for d_ in ds])) for q in ds[0]}
        res["mean"] = dict(dvlt16=mean([c["dvlt16"] for c in cls]),
                           net=[dict(call=t["call"], dec=mean([c["net"][j]["dec"] for c in cls]),
                                     frac_nonfinite=float(np.mean([not c["net"][j]["finite"] for c in cls])))
                                for j, t in enumerate(cls[0]["net"])])
        L = [f"=== {sp}: {len(cls)} clips, {a.run} (step {ck['step']}) up to {a.calls} calls, no line search ===",
             fmt_row("DVLT@16", res["mean"]["dvlt16"])]
        L += [fmt_row(f"{a.run} c{t['call']}", t["dec"]) + (f"   [non-finite {t['frac_nonfinite']:.2f}]" if t["frac_nonfinite"] else "")
              for t in res["mean"]["net"]]
        names = list(res["clips"].keys())
        for tag, path, key in (("v10", a.v10, "net"), ("v12", a.v12, "v12")):
            vj = f"{path}/{sp}.json"
            if os.path.exists(vj):
                o = json.load(open(vj))
                if all(n in o["clips"] for n in names) and key in o["clips"][names[0]]:
                    tr = o["clips"][names[0]][key]
                    j = len(tr) - 1 if tag == "v10" else next((q for q, t in enumerate(tr) if t["call"] == 10), len(tr) - 1)
                    L.append(fmt_row(f"{tag} {key} c{tr[j]['call']}", mean([o["clips"][n][key][j]["dec"] for n in names]))
                             + f"   (same {len(names)} clips)")
        print("\n".join(L), flush=True)
        summary += L
        json.dump(res, open(f"{a.out}/{sp}.json", "w"))
    open(f"{a.out}/summary.txt", "w").write("\n".join(summary) + "\n")


if __name__ == "__main__":
    main()
