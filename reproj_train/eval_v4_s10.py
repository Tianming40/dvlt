#!/usr/bin/env python3
"""Test of a train-v4 model on s10 (ScanNet++ DSLR, 27 frames, 336x504) with REAL RoMa v2 matches (no GT matches), against the
original DVLT at the same numbers of steps.
* matches: reproj_loop.explicit_ba.load_matches (RoMa filter: overlap, cycle consistency, predicted std) — unordered frame pairs are
  held out with probability 0.2 (its own seed 0); per directed pair at most --per-pair matches (seeded).  Input matches drive the
  v4 residual; held-out matches only give a GT-free consistency number (mean Huber of the reprojection error, px).
* v4: one rollout to max(K) calls, metrics at every K.   DVLT: its own time-conditioned schedule with K steps, for every K.
* all cameras: DVLT's official rays_to_pose (RANSAC on patch-resolution rays).
python reproj_train/eval_v4_s10.py [--ckpt out/reproj_train/v4/best.pt]  -> out/reproj_train/eval_v4_s10/{summary.txt, result.json}"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from dvlt_probe import Probe  # noqa: E402
from dvlt.util.preprocess import load_sequence, preprocess_images  # noqa: E402
from dvlt.common.constants import DataField  # noqa: E402
from reproj_train.model_v4 import LoopV4, energy, metrics_eval  # noqa: E402
from reproj_train.train_v4 import rollout  # noqa: E402

SC = f"{ROOT}/out/data/gt_00777c41d4_s10"


def s10(dev, per_pair, seed=0):
    from reproj_loop.explicit_ba import load_matches
    frames = load_sequence(f"{SC}/probe_input")[1][:27]
    image = preprocess_images(frames, img_size=504, patch_size=14, device=dev)[DataField.IMAGES]
    H, W = image.shape[-2:]
    z = np.load(f"{SC}/gt.npz"); meta = np.load(f"{SC}/roma/meta.npz")
    gd = F.interpolate(torch.from_numpy(z["depth"])[:, None].float(), size=(H, W), mode="nearest")[:, 0].to(dev)
    c2w = torch.from_numpy(meta["c2w"]).double(); c2w = (torch.linalg.inv(c2w[0])[None] @ c2w).float().to(dev)
    gt = dict(depth=gd, K=torch.from_numpy(meta["K"]).float().to(dev), c2w=c2w)
    M, npair = load_matches()
    g = torch.Generator(device=dev).manual_seed(seed)
    keep = []
    for p in range(npair):
        idx = (M["pair"] == p).nonzero()[:, 0]
        keep.append(idx[torch.randperm(len(idx), generator=g, device=dev)[:per_pair]])
    keep = torch.cat(keep)
    held = M["held"][keep]
    pick = lambda m: dict(src=M["src"][keep][m], tgt=M["tgt"][keep][m], u=M["u"][keep][m])
    return dict(name="s10", image=image, gt=gt), pick(~held), pick(held), npair


@torch.no_grad()
def dvlt_run(P, clip, K, mt_in, mt_held):
    x, rope, (B, S, H, W) = P.init_state(clip["image"])
    with torch.autocast("cuda", dtype=torch.bfloat16):
        x = x.float(); ts = torch.linspace(0, 1, K).tolist()
        for i in range(K):
            x = P.m._interval_step(x, ts[i], ts[i + 1] if i + 1 < K else 1.0, rope, B, S).float()
        ds, rs = [], []
        for j in range(0, S, 4):
            pr = P.m._decode(x[j:j + 4], H, W, 1, len(x[j:j + 4]), rope[j:j + 4])
            ds.append(pr["depth"][0, ..., 0].float()); rs.append(pr["rays"][0].float())
    d, r = torch.cat(ds), torch.cat(rs)
    m = metrics_eval(d, r, clip["gt"])
    with torch.autocast("cuda", enabled=False):
        m["E_held"] = float(energy(d, r, mt_held, H, W, reduce="mean")[0])
        m["E_in"] = float(energy(d, r, mt_in, H, W, reduce="mean")[0])
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=f"{ROOT}/out/reproj_train/v4/best.pt")
    ap.add_argument("--Ks", type=int, nargs="*", default=[4, 8, 16, 32, 64, 128])
    ap.add_argument("--per-pair", type=int, default=500)
    ap.add_argument("--out", default=f"{ROOT}/out/reproj_train/eval_v4_s10")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    P = Probe("nvidia/dvlt", max_frames=None); m = P.m; m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    dev = next(m.parameters()).device
    clip, mt_in, mt_held, npair = s10(dev, a.per_pair)
    S, H, W = clip["gt"]["depth"].shape
    print(f"s10: {S} frames {H}x{W} | RoMa directed pairs {npair} | input matches {len(mt_in['src'])} | held-out {len(mt_held['src'])}", flush=True)

    res = dict(dvlt={}, v4={})
    for K in a.Ks:
        res["dvlt"][K] = dvlt_run(P, clip, K, mt_in, mt_held)
        print(f"DVLT K{K}: " + " ".join(f"{k} {v:.4f}" for k, v in res["dvlt"][K].items()), flush=True)

    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    ar = ck["args"]
    loop = LoopV4(m, lora_rank=ar["rank"], target_rms=ck["target_rms"], r=ar["r"], use_global=not ar["no_global"], dz_clip=ar["dz_clip"],
                  dz_learn=not ar["no_dz_learn"], dz_max=ar["dz_max"], patches_only=not ar["update_special"]).to(dev)
    params = [p for g in loop.param_groups(1e-4, 1e-4, 1e-4) for p in g["params"]]
    with torch.no_grad():
        for p, v in zip(params, ck["params"]):
            p.copy_(v)
    loop.s0 = tuple(ck["s0"]); loop.eval()
    print(f"v4 {a.ckpt}: step {ck['step']} | s0 {loop.s0} | target RMS {ck['target_rms']:.3f}", flush=True)
    out, stats = rollout(loop, P, clip, mt_in, mt_held, max(a.Ks), 0, grad=False, Ks=a.Ks)
    for K in a.Ks:
        res["v4"][K] = dict(out[K], E_held=stats[K - 1]["E_held"], E_in=stats[K - 1]["E_in"], dz=stats[K - 1]["dz_ratio_med"])
        print(f"v4   K{K}: " + " ".join(f"{k} {v:.4f}" for k, v in res["v4"][K].items()), flush=True)
    calls = [dict(E_in=s["E_in"], E_held=s["E_held"], dz=s["dz_ratio_med"], loc=s["dz_loc"], coup=s["dz_coup"]) for s in stats]
    json.dump(dict(ckpt=a.ckpt, step=ck["step"], Ks=a.Ks, res=res, v4_calls=calls, n_in=len(mt_in["src"]), n_held=len(mt_held["src"])),
              open(f"{a.out}/result.json", "w"), indent=1)

    L = [f"s10 (ScanNet++ DSLR, 27 frames {H}x{W}), REAL RoMa v2 matches: input {len(mt_in['src'])}, held-out {len(mt_held['src'])}; "
         f"cameras = official rays_to_pose for both; v4 = {a.ckpt} (step {ck['step']})", "",
         f"{'':6s} {'AbsRel':>16s} {'ATE':>16s} {'rot (°)':>14s} {'focal err':>14s} {'held-out E':>14s}",
         f"{'K':6s} {'DVLT':>7s} {'v4':>8s} {'DVLT':>7s} {'v4':>8s} {'DVLT':>6s} {'v4':>7s} {'DVLT':>6s} {'v4':>7s} {'DVLT':>6s} {'v4':>7s}"]
    for K in a.Ks:
        d, v = res["dvlt"][K], res["v4"][K]
        L.append(f"{K:<6d} {d['absrel']:7.4f} {v['absrel']:8.4f} {d['ate']:7.4f} {v['ate']:8.4f} {d['rot']:6.3f} {v['rot']:7.3f} "
                 f"{d['focal']:6.3f} {v['focal']:7.3f} {d['E_held']:6.2f} {v['E_held']:7.2f}")
    txt = "\n".join(L)
    print(txt, flush=True)
    open(f"{a.out}/summary.txt", "w", encoding="utf-8").write(txt + "\n")


if __name__ == "__main__":
    main()
