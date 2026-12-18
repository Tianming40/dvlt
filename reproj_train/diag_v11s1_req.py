#!/usr/bin/env python3
"""Is the REQUESTED per-pixel Δl (correction map, cameras fixed) itself GT-directed?  On matched pixels (reproj_loop/README.md).
cos(requested Δl, needed Δl), needed = log GT − log(s·d) (s = median scale over all valid px); raw and median-centred.
Also AbsRel on matched px of d·exp(Δl_req) (requested depth applied alone, own median scale).  States: DVLT@K + n0 stage-1 calls.
python reproj_train/diag_v11s1_req.py --clips 6 --n0 0 4"""
import argparse
import glob
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from dvlt_probe import Probe  # noqa: E402
from reproj_train.model_v4 import rigid_cameras  # noqa: E402
from reproj_train.model_v5 import dvlt16  # noqa: E402
from reproj_train.model_v10 import dense_gt_matches  # noqa: E402
from reproj_train.model_v11 import LoopV11, correction_map  # noqa: E402
from reproj_train.train import CACHE, load_clip  # noqa: E402
from reproj_train.train_v11s1 import dec  # noqa: E402
from reproj_train.diag_v11s1_unm import absrel  # noqa: E402


def cos(a, b):
    return float((a * b).sum() / (a.norm() * b.norm()).clamp_min(1e-30))


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=f"{ROOT}/out/reproj_train/v11s1/last.pt")
    ap.add_argument("--clips", type=int, default=6)
    ap.add_argument("--max-frames", type=int, default=8)
    ap.add_argument("--K", type=int, default=16)
    ap.add_argument("--n0", type=int, nargs="+", default=[0, 4])
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    P = Probe("nvidia/dvlt", max_frames=None)
    m = P.m; m.eval()
    dev = next(m.parameters()).device
    loop = LoopV11(m.recurrent_blocks[0]).to(dev).eval(); loop.diff = True
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    loop.embed.weight.copy_(ck["params"][0].to(dev))
    sc = ck["args"]["c_scale"]
    ps = m.patch_start_idx
    rows = []
    for fi, f in enumerate(sorted(glob.glob(f"{CACHE}/val/*.npz"))[: a.clips]):
        cl = load_clip(f, dev)
        if cl["image"].shape[1] > a.max_frames:
            cl["image"] = cl["image"][:, : a.max_frames]
            cl["gt"] = {k: (v[: a.max_frames] if k in ("depth", "c2w") else v) for k, v in cl["gt"].items()}
        gt = cl["gt"]; gd = gt["depth"]
        S, H, W = gd.shape
        mt = dense_gt_matches(gd, gt["K"], gt["c2w"], torch.Generator(device=dev).manual_seed(fi), 2, 0.5, max_total=6_000_000)
        x0, rope, _ = dvlt16(P, cl["image"], a.K)
        x = x0.float(); done = 0
        for n0 in sorted(a.n0):
            while done < n0:
                d, rays = dec(m, x, rope, H, W, True)
                k, R, c = rigid_cameras(rays)
                Cm, _ = correction_map(d, rays, k, R, c, mt, 0.01 * float(d.median()), scales=sc)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    x = loop.call(x, loop.inject(Cm, ps), rope, S).float()
                done += 1
            d, rays = dec(m, x, rope, H, W, False)
            C0 = rigid_cameras(rays)
            _, info = correction_map(d, rays, *C0, mt, 0.01 * float(d.median()), scales=sc)
            v = gd > 0
            M = info["matched"] & v
            need = gd.clamp_min(1e-6).log() - ((gd[v] / d[v]).median() * d).log()
            req = info["delta"][..., 0]
            rq, nd = req[M], need[M]
            row = dict(clip=cl["name"], n0=n0, cos=cos(rq, nd), cos_c=cos(rq - rq.median(), nd - nd.median()),
                       req_rms=float(rq.pow(2).mean().sqrt()), need_rms=float(nd.pow(2).mean().sqrt()),
                       proj_gain=float((rq * nd).sum() / (rq * rq).sum().clamp_min(1e-30)),
                       ab_before=absrel(d, gd, M, v), ab_req=absrel(d * req.exp(), gd, M, v))
            rows.append(row)
            print(f"  {cl['name']} n0 {n0}: cos {row['cos']:+.3f} (centred {row['cos_c']:+.3f}) | |Δl| req {row['req_rms']:.4f} needed "
                  f"{row['need_rms']:.4f} | AbsRel(M) {row['ab_before']:.4f} -> requested applied {row['ab_req']:.4f}", flush=True)
    for n0 in a.n0:
        R_ = [r for r in rows if r["n0"] == n0]
        g = lambda k: np.mean([r[k] for r in R_])
        print(f"\nn0 = {n0} ({len(R_)} clips, matched px): cos(requested Δl, needed Δl) {g('cos'):+.3f} (median-centred {g('cos_c'):+.3f}) | "
              f"rms requested {g('req_rms'):.4f} needed {g('need_rms'):.4f} | AbsRel {g('ab_before'):.4f} -> requested Δl applied "
              f"{g('ab_req'):.4f}")


if __name__ == "__main__":
    main()
