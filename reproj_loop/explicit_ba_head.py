#!/usr/bin/env python3
"""Explicit BA with OUR energy (the one v7-v9 / pnp_free use), instead of the classical BA energy of explicit_ba.py.

Same as explicit_ba.py: explicit variables (no tokens, no decoder), same RoMa match selection and 20 % held-out frame pairs,
same metrics, Adam + cosine, 1500 iterations.  Differences (= "our energy"):
  start    : depth-head depth + camera-head cameras (pose_enc) of DVLT K16 (not cameras fitted to the rays)
  cameras  : per-frame fx fy from fov, principal point fixed at the image centre, pose (frame 0 fixed)
  energy   : model.reproj_residual (q_z > 0.01 median depth, |r| < 50 px) + plain Huber(|r|, 2), mean over valid; no RoMa Sigma
Variables: per-frame log fx, log fy; pose of frames 1..; per-pixel log depth.
  python reproj_loop/explicit_ba_head.py -> out/reproj_loop/explicit_ba_head/{summary.txt, traj.json}
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from reproj_loop.energy_check import SC, W, H, DEV, Probe, load_sequence, preprocess_images, DataField, sim3_ate  # noqa: E402
from reproj_loop.explicit_ba import load_matches, so3, S  # noqa: E402
from reproj_train.model import head_cameras, reproj_residual, huber  # noqa: E402


def dvlt_head_geometry(K=16):
    P = Probe("nvidia/dvlt", max_frames=S)
    frames = load_sequence(f"{SC}/probe_input")[1][:S]
    images = preprocess_images(frames, img_size=P.img_size, patch_size=14, device=P.acc.device)[DataField.IMAGES]
    with torch.no_grad():
        x, rope, (B, S_, _, _) = P.init_state(images)
        x = x.float(); ts = torch.linspace(0, 1, K).tolist()
        for k in range(K):
            x = P.m._interval_step(x, ts[k], ts[k + 1] if k < K - 1 else 1.0, rope, B, S_).float()
        ds, ps = [], []
        for j in range(0, S, 4):
            pr = P.m._decode(x[j:j + 4], H, W, 1, len(x[j:j + 4]), rope[j:j + 4])
            ds.append(pr["depth"][0, ..., 0].float()); ps.append(pr["pose_enc"][0].float())
    return torch.cat(ds), torch.cat(ps)


class GeoHead:
    def __init__(self, pose, d):
        R, c, fx, fy = head_cameras(pose, H, W)
        self.R0, self.c0, self.f0, self.l0 = R, c, torch.stack([fx, fy], -1), d.clamp_min(1e-6).log()
        self.ext = float((c - c.mean(0)).norm(dim=-1).mean())
        self.dk = torch.zeros(S, 2, device=DEV, requires_grad=True)
        self.w = torch.zeros(S - 1, 3, device=DEV, requires_grad=True)
        self.t = torch.zeros(S - 1, 3, device=DEV, requires_grad=True)
        self.l = self.l0.clone().requires_grad_(True)

    def cams(self):
        f = self.f0 * self.dk.exp()
        R = torch.cat([self.R0[:1], self.R0[1:] @ so3(self.w)])
        c = torch.cat([self.c0[:1], self.c0[1:] + self.t * self.ext])
        return f, R, c

    def pose(self):
        """back to pose_enc (S,9) so that model.reproj_residual is used verbatim"""
        f, R, c = self.cams()
        from dvlt.common.rotation import mat_to_quat
        fw = 2 * torch.atan((W / 2) / f[:, 0]); fh = 2 * torch.atan((H / 2) / f[:, 1])
        return torch.cat([c, mat_to_quat(R), fh[:, None], fw[:, None]], -1)

    def residual(self, M, sel, obs):
        return reproj_residual(self.l.exp(), self.pose(), dict(src=M["src"][sel], tgt=M["tgt"][sel], u=M[obs][sel]), H, W)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=f"{ROOT}/out/reproj_loop/explicit_ba_head")
    ap.add_argument("--iters", type=int, default=1500)
    ap.add_argument("--batch", type=int, default=3_000_000)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    d, pose = dvlt_head_geometry(16)
    torch.cuda.empty_cache()
    M, npair = load_matches()
    has = torch.isfinite(M["ug"]).all(-1)
    train = ((~M["held"]) & has).nonzero()[:, 0]
    test = (M["held"] & has).nonzero()[:, 0]
    nsrc = torch.zeros(S * H * W, device=DEV).index_add_(0, M["src"][train], torch.ones(len(train), device=DEV)).reshape(S, H, W)

    z = np.load(f"{SC}/gt.npz"); meta = np.load(f"{SC}/roma/meta.npz")
    c2w = torch.from_numpy(meta["c2w"]).double(); c2w = (torch.linalg.inv(c2w[0])[None] @ c2w).float().to(DEV)
    gd = F.interpolate(torch.from_numpy(z["depth"])[:, None].to(DEV), size=(H, W), mode="nearest")[:, 0]
    valid = gd > 0
    Kg = meta["K"]
    head = [f"{npair} directed pairs, train {len(train) / 1e6:.1f}M, held-out {len(test) / 1e6:.1f}M | GT fx {Kg[0, 0]:.2f} fy {Kg[1, 1]:.2f} cx {Kg[0, 2]:.2f} cy {Kg[1, 2]:.2f}"]
    print(head[0], flush=True)

    @torch.no_grad()
    def metrics(G):
        f, Rm, cm = G.cams()
        dep = G.l.exp()
        s = (gd[valid] / dep[valid]).median()
        e = (dep * s - gd).abs() / gd.clamp_min(1e-6)
        con, unc = valid & (nsrc > 0), valid & (nsrc == 0)
        rel = lambda X: torch.einsum("aji,bjk->abik", X, X)
        E = torch.einsum("abji,abjk->abik", rel(Rm), rel(c2w[:, :3, :3]))
        ang = torch.rad2deg(torch.acos(((E.diagonal(dim1=2, dim2=3).sum(-1) - 1) / 2).clamp(-1, 1)))
        o = {}
        for n, sel in (("train", train), ("test", test)):
            sb = sel[torch.randperm(len(sel), device=DEV)[:2_000_000]]
            r, v = G.residual(M, sb, "u"); rg, vg = G.residual(M, sb, "ug")
            o[f"{n}_med"] = float(r[v].norm(dim=-1).median()); o[f"{n}_valid"] = float(v.float().mean())
            o[f"{n}_E"] = float(huber(r.norm(dim=-1))[v].mean())
            o[f"{n}_true"] = float(rg[vg].norm(dim=-1).median())
        return dict(absrel=float(e[valid].mean()), absrel_con=float(e[con].mean()), absrel_unc=float(e[unc].mean()),
                    ate=float(sim3_ate(cm, c2w[:, :3, 3])), rot=float(ang[~torch.eye(S, device=DEV).bool()].mean()),
                    fx=float(f[:, 0].mean()), fx_sd=float(f[:, 0].std()), fy=float(f[:, 1].mean()), **o)

    fmt = lambda m: (f"AbsRel {m['absrel']:.4f} (constrained px {m['absrel_con']:.4f}, others {m['absrel_unc']:.4f}) ATE {m['ate']:.4f} rot {m['rot']:.3f}deg | "
                     f"residual train {m['train_med']:.2f} held-out {m['test_med']:.2f} (valid {m['test_valid']:.1%}) | true error held-out {m['test_true']:.2f} px | "
                     f"fx {m['fx']:.1f}±{m['fx_sd']:.1f} fy {m['fy']:.1f}")
    runs = [("cams only", ("w", "t", "dk")), ("depth only", ("l",)), ("cams + depth", ("w", "t", "dk", "l"))]
    lr = dict(w=1e-3, t=1e-3, dk=1e-3, l=3e-3)
    res, L = {}, list(head)
    for name, var in runs:
        torch.manual_seed(0)
        G = GeoHead(pose, d)
        traj = [dict(it=0, **metrics(G))]
        opt = torch.optim.Adam([dict(params=[getattr(G, v)], lr=lr[v]) for v in var])
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.iters)
        t0 = time.time()
        for it in range(1, a.iters + 1):
            sb = train[torch.randint(len(train), (a.batch,), device=DEV)]
            r, v = G.residual(M, sb, "u")
            E = huber(r.norm(dim=-1))[v].mean()
            opt.zero_grad(); E.backward(); opt.step(); sch.step()
            if it % 100 == 0:
                traj.append(dict(it=it, **metrics(G)))
                print(f"  {name} it {it} E {float(E):.3f} " + fmt(traj[-1]), flush=True)
        res[name] = traj
        L += [f"== {name} ({time.time() - t0:.0f}s)", "   start " + fmt(traj[0]), "   end   " + fmt(traj[-1])]
        print("\n".join(L[-3:]), flush=True)
        json.dump(res, open(f"{a.out}/traj.json", "w"))
    open(f"{a.out}/summary.txt", "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
