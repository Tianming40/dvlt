#!/usr/bin/env python3
"""v10 final evaluation WITH write-back (the training-time eval is geometry only).
Per clip: DVLT@16 -> `calls` × [decode (fp32) -> DLT ray cameras -> 1 LM step -> log-depth target by METHOD -> rigid target on
DVLT's own rays -> CGLS write into patch tokens].  METHOD (how uncovered pixels get their depth correction):
  explicit  none (uncovered pixels keep the decoded depth)       harm  harmonic fill of the per-patch LM Δl (non-learned)
  net       v10 PropNet (--ckpt)
Baselines: DVLT@16 (call 0); v8 / v9 refiners (val / ood_bf: their own eval JSON = same clips, sparse clean GT matches; s10: rollout
here with a 150k subset of the RoMa matches, K in --v89-K).
Splits / matches:  val, ood_bf = reproj_train cache, dense GT matches (stride 2, σ 0.5 px, as training), held-out = independent
dense draw;  s10 = 27-frame scene, RoMa matches (explicit_ba.load_matches, train pairs / held-out pairs).
Metrics after every call: official (metrics_eval: AbsRel, ATE, rot, focal via rays_to_pose), AbsRel on covered / uncovered pixels
(coverage = first LM of the clip), DLT-camera ATE / rot, held-out reprojection median (px); plus the geometry before write-back.
python reproj_train/eval_v10.py --ckpt out/reproj_train/v10/best.pt --splits val ood_bf s10"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from dvlt_probe import Probe  # noqa: E402
from reproj_train import v10_core as vc  # noqa: E402
from reproj_train.model_v4 import metrics_eval  # noqa: E402
from reproj_train.model_v5 import decode, dvlt16  # noqa: E402
from reproj_train.model_v10 import (PropNet, cam_metrics, dense_gt_matches, depth_metrics, explicit, features, propagate)  # noqa: E402
from reproj_train.train import CACHE, load_clip  # noqa: E402

KEYS = ("absrel", "absrel_cov", "absrel_unc", "ate", "rot", "focal", "dlt_ate", "dlt_rot", "held")


# ----------------------------------------------------------------------------- data
def load_s10(dev, n_v89=150_000):
    from reproj_loop.energy_check import SC, H, W, load_sequence, preprocess_images, DataField
    from reproj_loop.explicit_ba import load_matches, S
    frames = load_sequence(f"{SC}/probe_input")[1][:S]
    img = preprocess_images(frames, img_size=504, patch_size=14, device=dev)[DataField.IMAGES]
    meta, zg = np.load(f"{SC}/roma/meta.npz"), np.load(f"{SC}/gt.npz")
    c2w = torch.from_numpy(meta["c2w"]).double(); c2w = (torch.linalg.inv(c2w[0])[None] @ c2w).float().to(dev)
    gd = F.interpolate(torch.from_numpy(zg["depth"])[:, None].to(dev), size=(H, W), mode="nearest")[:, 0]
    M, _ = load_matches()
    has = torch.isfinite(M["ug"]).all(-1)
    tr, te = ((~M["held"]) & has).nonzero()[:, 0], (M["held"] & has).nonzero()[:, 0]
    pick = lambda idx: {k: M[k][idx] for k in ("src", "tgt", "u")}
    g = torch.Generator(device=dev).manual_seed(0)
    sub = lambda idx, n: idx[torch.randperm(len(idx), generator=g, device=dev)[:n]]
    clip = dict(name="s10", image=img, gt=dict(depth=gd, K=torch.from_numpy(meta["K"]).float().to(dev), c2w=c2w))
    return clip, pick(tr), pick(sub(te, 2_000_000)), pick(sub(tr, n_v89)), pick(sub(te, n_v89 // 4))


def gt_match_sets(cl, a, i):
    gt = cl["gt"]
    g1 = torch.Generator(device=gt["depth"].device).manual_seed(a.seed + i)
    g2 = torch.Generator(device=gt["depth"].device).manual_seed(a.seed + 100_000 + i)
    mt = dense_gt_matches(gt["depth"], gt["K"], gt["c2w"], g1, a.stride, a.noise, max_total=a.max_matches)
    mh = dense_gt_matches(gt["depth"], gt["K"], gt["c2w"], g2, a.stride, a.noise, max_total=1_000_000)
    return mt, mh


# ----------------------------------------------------------------------------- metrics
@torch.no_grad()
def held_px(k, R, c, logd, mh, tau):
    r, qz = vc.geo_r(k, R, c, logd, mh["src"], mh["tgt"], mh["u"])
    mm = r.norm(dim=-1)[qz > tau]
    return float(mm.median()) if len(mm) else float("nan")


@torch.no_grad()
def decoded_metrics(m, z, rope, H, W, gt, cov, mh, tau):
    d, rays = decode(m, z, rope, H, W)
    o = metrics_eval(d, rays, gt)
    o.update({q: v for q, v in depth_metrics(d.clamp_min(1e-6).log(), cov, gt["depth"]).items() if q != "absrel"})
    k, R, c = vc.cams_from_rays(rays)
    cm = cam_metrics(k, R, c, gt)
    o.update(dlt_ate=cm["ate"], dlt_rot=cm["rot"], held=held_px(k, R, c, d.clamp_min(1e-6).log(), mh, tau))
    return o


# ----------------------------------------------------------------------------- one method, write-back loop
def run_method(method, net, m, x, rope, H, W, gt, mt, mh, a, cov0=None):
    ps = m.patch_start_idx
    z = x.clone()
    s0 = tau = None
    with torch.no_grad():
        anchor = decode(m, x, rope, H, W)[0].clamp_min(1e-6).log()                 # depth prior anchored at DVLT@16 for all calls
    traj = []
    for call in range(1, a.calls + 1):
        t0 = time.time()
        ex = explicit(m, z, rope, H, W, mt, 1, bf16=False, lam_p=a.lam_p, anchor=anchor)
        if s0 is None:
            s0, tau = float(ex["d0"].median()), ex["tau"]
        if cov0 is None:
            cov0 = ex["cov"]
        if method == "explicit":
            lt = ex["logd_lm"]
        elif method == "harm":
            lt = ex["logd0"] + vc.harmonic_fill(ex["dl"], ex["cov"])
        elif method == "net":
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                lt, _ = propagate(net, z, rope, ex, features(ex, mt), H, W, ps)
            lt = lt.float()
        else:
            raise ValueError(method)
        geo = depth_metrics(lt, cov0, gt["depth"])
        geo.update(cam_metrics(*ex["cams"], gt))
        y_t = vc.rigid_target(ex["rays"], *ex["cams0"], *ex["cams"], lt, s0)
        z, cgr = vc.lift(m, z, rope, y_t, s0, H, W, cg=a.cg, chunk=a.chunk)
        torch.cuda.empty_cache()
        dec = decoded_metrics(m, z, rope, H, W, gt, cov0, mh, tau)
        traj.append(dict(call=call, E=ex["info"]["E"], geo=geo, dec=dec, cg_rel_res=cgr,
                         dz_rel=float((z - x)[:, ps:].norm() / x[:, ps:].norm()), sec=time.time() - t0))
    return traj, cov0


# ----------------------------------------------------------------------------- v8 / v9 baselines
def load_refiner(kind, ckpt, m, dev):
    if kind == "v8":
        from reproj_train.model_v8 import RefinerV8
        ref = RefinerV8(m.recurrent_blocks[0], ps=m.patch_start_idx).to(dev)
        params = [p for g in ref.param_groups(1, 1, 1, 0) for p in g["params"]]
    else:
        from reproj_train.model_v9 import RefinerV9
        ck_args = torch.load(ckpt, map_location="cpu", weights_only=False).get("args", {})
        ref = RefinerV9(m.recurrent_blocks[0], ps=m.patch_start_idx, gamma0=ck_args.get("gamma0", 0.1)).to(dev)
        params = [p for g in ref.param_groups(1, 1, 1, 0, 1) for p in g["params"]]
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    assert len(params) == len(ck["params"]), f"{kind}: {len(params)} params vs {len(ck['params'])} in {ckpt}"
    with torch.no_grad():
        for p, v in zip(params, ck["params"]):
            p.copy_(v)
    ref.eval()
    return ref, ck["step"]


def v89_from_json(path, sp, Ks):
    """train_v8 / v9 eval JSON: mean[split][K] -> {K: metrics}"""
    if not path or not os.path.exists(path):
        return None
    d = json.load(open(path))["mean"].get(sp, {})
    return {str(k): d[str(k)] for k in Ks if str(k) in d}


# ----------------------------------------------------------------------------- main
def mean_traj(trs):
    out = []
    for j in range(len(trs[0])):
        o = {}
        for part in ("geo", "dec"):
            ks = trs[0][j][part].keys()
            o[part] = {q: float(np.nanmean([t[j][part][q] for t in trs])) for q in ks}
        out.append(o)
    return out


def fmt_row(name, q):
    g = lambda k: q.get(k, float("nan"))
    return (f"  {name:<14} AbsRel {g('absrel'):.4f} (cov {g('absrel_cov'):.4f} / unc {g('absrel_unc'):.4f}) ATE {g('ate'):.4f} rot "
            f"{g('rot'):.3f}° focal {g('focal'):.4f} | DLT ATE {g('dlt_ate'):.4f} rot {g('dlt_rot'):.3f}° | held {g('held'):.2f} px")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=f"{ROOT}/out/reproj_train/v10b/best.pt", help="v10 PropNet weights ('' = no net)")
    ap.add_argument("--splits", nargs="*", default=["val", "ood_bf", "s10"])
    ap.add_argument("--methods", nargs="*", default=["explicit", "harm", "net"])
    ap.add_argument("--calls", type=int, default=3)
    ap.add_argument("--cg", type=int, default=20)
    ap.add_argument("--chunk", type=int, default=2)
    ap.add_argument("--lam-p", type=float, default=None, help="LM depth prior (default: the value the net was trained with, else 100)")
    ap.add_argument("--max-clips", type=int, default=None)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--noise", type=float, default=0.5)
    ap.add_argument("--max-matches", type=int, default=6_000_000)
    ap.add_argument("--v8-ckpt", default=f"{ROOT}/out/reproj_train/v8/best.pt")
    ap.add_argument("--v9-ckpt", default=f"{ROOT}/out/reproj_train/v9/snapshots/step002000.pt")
    ap.add_argument("--v8-json", default=f"{ROOT}/out/reproj_train/v8/evals/step006000.json")
    ap.add_argument("--v9-json", default=f"{ROOT}/out/reproj_train/v9/evals/step002000.json")
    ap.add_argument("--v89-K", type=int, nargs="*", default=[16, 32])
    ap.add_argument("--no-v89", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=f"{ROOT}/out/reproj_train/v10_eval")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    P = Probe("nvidia/dvlt", max_frames=None)
    m = P.m; m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    dev = next(m.parameters()).device
    net = None
    if "net" in a.methods:
        ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
        ar = ck.get("args", {})
        net = PropNet(m.recurrent_blocks[0], dv=ar.get("dv", 384), rounds=ar.get("rounds", 2)).to(dev)
        rid = {id(p) for p in net.routing_params()}
        params = net.routing_params() + [p for p in net.parameters() if id(p) not in rid]      # order as train_v10
        assert len(params) == len(ck["params"])
        with torch.no_grad():
            for p, v in zip(params, ck["params"]):
                p.copy_(v)
        net.eval()
        print(f"net: {a.ckpt} (step {ck['step']})", flush=True)
        if a.lam_p is None:
            a.lam_p = ar.get("lam_p", 0.0)
    if a.lam_p is None:
        a.lam_p = 100.0
    print(f"LM depth prior λ_p {a.lam_p}", flush=True)

    summary = []
    for sp in a.splits:
        res = dict(split=sp, args=vars(a), clips={})
        if sp == "s10":
            cl, mt, mh, mt89, mh89 = load_s10(dev)
            items = [(cl, mt, mh)]
        else:
            files = sorted(glob.glob(f"{CACHE}/{sp}/*.npz"))[: a.max_clips]
            items = None
        n_items = 1 if items else len(files)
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
            r = dict(S=S, n_match=len(mt["src"]), n_held=len(mh["src"]))
            cov0 = None
            for meth in a.methods:
                tr, cov0 = run_method(meth, net, m, x, rope, H, W, gt, mt, mh, a, cov0)
                r[meth] = tr
            with torch.no_grad():
                tau0 = 0.01 * float(decode(m, x, rope, H, W)[0].median())
            r["dvlt16"] = decoded_metrics(m, x, rope, H, W, gt, cov0, mh, tau0)
            r["frac_unc"] = float(((gt["depth"] > 0) & ~cov0).sum()) / float((gt["depth"] > 0).sum())
            if sp == "s10" and not a.no_v89:
                from reproj_train.train_v8 import rollout as roll8
                from reproj_train.train_v9 import rollout as roll9
                for kind, ckp, roll in (("v8", a.v8_ckpt, roll8), ("v9", a.v9_ckpt, roll9)):
                    ref, st = load_refiner(kind, ckp, m, dev)
                    _, _, _, o = roll(ref, P, cl, mt89, mh89, max(a.v89_K), 0, grad=False, Ks=tuple(a.v89_K))
                    r[kind] = {str(k): dict(o[k], step=st) for k in a.v89_K}
                    del ref; torch.cuda.empty_cache()
            res["clips"][cl["name"]] = r
            print(f"[{sp} {i + 1}/{n_items}] {cl['name']} S {S} matches {len(mt['src']) / 1e6:.2f}M unc {r['frac_unc']:.2f} "
                  f"({time.time() - t0:.0f}s)\n" + fmt_row("DVLT@16", r["dvlt16"]) + "\n" +
                  "\n".join(fmt_row(f"{meth} c{a.calls}", r[meth][-1]["dec"]) for meth in a.methods), flush=True)
            json.dump(res, open(f"{a.out}/{sp}.json", "w"))
        # ---- split summary
        cls = list(res["clips"].values())
        res["mean"] = dict(dvlt16={q: float(np.nanmean([c["dvlt16"][q] for c in cls])) for q in cls[0]["dvlt16"]},
                           frac_unc=float(np.mean([c["frac_unc"] for c in cls])),
                           **{meth: mean_traj([c[meth] for c in cls]) for meth in a.methods})
        L = [f"=== {sp}: {len(cls)} clips, {a.calls} calls, CG {a.cg}, uncovered fraction {res['mean']['frac_unc']:.2f} "
             f"({'RoMa' if sp == 's10' else f'dense GT stride {a.stride}, σ {a.noise}px'}) ===",
             fmt_row("DVLT@16", res["mean"]["dvlt16"])]
        for meth in a.methods:
            for j, t in enumerate(res["mean"][meth]):
                L.append(fmt_row(f"{meth} c{j + 1}", t["dec"]) + f"   [geo: AbsRel {t['geo']['absrel']:.4f} unc {t['geo']['absrel_unc']:.4f} "
                         f"ATE {t['geo']['ate']:.4f} rot {t['geo']['rot']:.3f}°]")
        if sp == "s10" and not a.no_v89:
            for kind in ("v8", "v9"):
                for k in a.v89_K:
                    L.append(fmt_row(f"{kind} K{k}", cls[0][kind][str(k)]) + "   (no cov/unc/DLT/held split; head metrics in JSON)")
        elif not a.no_v89:
            for kind, jp in (("v8", a.v8_json), ("v9", a.v9_json)):
                d = v89_from_json(jp, sp, a.v89_K)
                if not d:
                    continue
                for k, q in d.items():
                    L.append(fmt_row(f"{kind} K{k}", q) + f"   (from {os.path.basename(jp)}, sparse clean GT matches)")
        print("\n".join(L), flush=True)
        summary += L
        json.dump(res, open(f"{a.out}/{sp}.json", "w"))
    open(f"{a.out}/summary.txt", "w").write("\n".join(summary) + "\n")


if __name__ == "__main__":
    main()
