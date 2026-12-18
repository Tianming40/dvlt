#!/usr/bin/env python3
"""Does a token update move the cameras the way the energy wants?  (v6 energy, DVLT@16, analysis only)

desired : steepest descent of E w.r.t. per-frame camera translation c_f and rotation w_f (R_f exp([w_f]x)), holding the rest
          fixed -> -dE/dc_f, -dE/dw_f   (what an explicit BA step on the cameras would do)
actual  : one token step z' = z - eta |z| g/|g| (g = dE/dz, v6 update), decode, re-extract the cameras -> dc_f, dw_f
compare : cosine(desired, actual) for translation and rotation, all frames stacked, raw and with the global (gauge) mean removed,
          plus per-frame cosines; and the size of the actual change along the desired direction.
  -> out/reproj_loop/camera_step_check/{summary.txt, result.json}
"""
import json
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from reproj_loop.energy_check import SC, W, H, DEV, Probe, load_sequence, preprocess_images, DataField  # noqa: E402
from reproj_loop.explicit_ba import huber, so3  # noqa: E402
from reproj_loop.token_ba_v6 import Scene, rigid_cameras_diff, S  # noqa: E402

OUT = f"{ROOT}/out/reproj_loop/camera_step_check"


def energy_from(sc, k, R, c, d, sel, obs="u"):
    """v6 residual with given cameras (k, R c2w, c) and depth d"""
    M = sc.M
    src, tgt = M["src"][sel], M["tgt"][sel]
    fs, pix = src // (H * W), src % (H * W)
    x, y = (pix % W) + 0.5, (pix // W) + 0.5
    z = d.reshape(-1)[src]
    Xc = torch.stack([(x - k[2]) / k[0] * z, (y - k[3]) / k[1] * z, z], -1)
    X = torch.einsum("nij,nj->ni", R[fs], Xc) + c[fs]
    q = torch.einsum("nji,nj->ni", R[tgt], X - c[tgt])
    v = q[:, 2] > sc.tau
    qz = torch.where(v, q[:, 2], torch.ones_like(q[:, 2]))
    r = torch.stack([k[0] * q[:, 0] / qz + k[2], k[1] * q[:, 1] / qz + k[3]], -1) - M[obs][sel]
    v = v & (r.detach().norm(dim=-1) < sc.r_max)
    return huber(torch.where(v[:, None], r, torch.zeros_like(r)), M["W"][sel])[v].mean()


def rot_log(Rm):
    """(S,3,3) -> axis-angle (S,3)"""
    cos = ((Rm.diagonal(dim1=1, dim2=2).sum(-1) - 1) / 2).clamp(-1, 1)
    ang = torch.acos(cos)
    w = torch.stack([Rm[:, 2, 1] - Rm[:, 1, 2], Rm[:, 0, 2] - Rm[:, 2, 0], Rm[:, 1, 0] - Rm[:, 0, 1]], -1)
    return w * (ang / (2 * torch.sin(ang).clamp_min(1e-12)))[:, None]


def cosines(des, act):
    f = lambda a, b: float((a * b).sum() / (a.norm() * b.norm()).clamp_min(1e-30))
    raw = f(des, act)
    g = f(des - des.mean(0), act - act.mean(0))
    per = ((des * act).sum(-1) / (des.norm(dim=-1) * act.norm(dim=-1)).clamp_min(1e-30))
    along = float((act * des).sum() / des.norm())                        # actual change projected on the desired direction
    return dict(cos_raw=raw, cos_gauge_removed=g, per_frame_median=float(per.median()), per_frame_min=float(per.min()),
                per_frame_frac_positive=float((per > 0).float().mean()), actual_norm=float(act.norm()), along_desired=along)


def main():
    os.makedirs(OUT, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    sc = Scene(0.01, 0.0, 0.0, 50.0)
    P = Probe("nvidia/dvlt", max_frames=S)
    for p in P.m.parameters():
        p.requires_grad_(False)
    frames = load_sequence(f"{SC}/probe_input")[1][:S]
    images = preprocess_images(frames, img_size=P.img_size, patch_size=14, device=P.acc.device)[DataField.IMAGES]

    def decode(x, rope):
        ds, rs = [], []
        for j in range(0, S, 4):
            pr = P.m._decode(x[j:j + 4], H, W, 1, len(x[j:j + 4]), rope[j:j + 4])
            ds.append(pr["depth"][0, ..., 0].float()); rs.append(pr["rays"][0].float())
        return torch.cat(ds), torch.cat(rs)

    res, L = {}, []
    for K_state in (8, 16):
        with torch.no_grad():
            x, rope, (B, S_, _, _) = P.init_state(images)
            x = x.float(); ts = torch.linspace(0, 1, 16).tolist()
            for k in range(1, K_state + 1):
                x = P.m._interval_step(x, ts[k - 1], ts[k] if k < 16 else 1.0, rope, B, S_).float()
            d, rays = decode(x, rope)
            k0, R0, c0 = rigid_cameras_diff(rays)
        torch.manual_seed(0)
        sel = sc.train[torch.randint(len(sc.train), (1_000_000,), device=DEV)]
        # ---- desired: gradient w.r.t. explicit camera perturbations
        dc = torch.zeros(S, 3, device=DEV, requires_grad=True); dw = torch.zeros(S, 3, device=DEV, requires_grad=True)
        E = energy_from(sc, k0, R0 @ so3(dw), c0 + dc, d, sel)
        gc, gw = torch.autograd.grad(E, (dc, dw))
        des_c, des_w = -gc, -gw
        # ---- token gradient (v6 energy through the differentiable camera extraction)
        dl = d.detach().requires_grad_(True); rl = rays.detach().requires_grad_(True)
        kk, RR, cc = rigid_cameras_diff(rl)
        E2 = energy_from(sc, kk, RR, cc, dl, sel)
        gd, gr = torch.autograd.grad(E2, (dl, rl))
        g = torch.zeros_like(x)
        for j in range(0, S, 3):
            xc = x[j:j + 3].detach().requires_grad_(True)
            with torch.enable_grad():
                pr = P.m._decode(xc, H, W, 1, len(xc), rope[j:j + 3])
                s = (pr["depth"][0, ..., 0].float() * gd[j:j + 3]).sum() + (pr["rays"][0].float() * gr[j:j + 3]).sum()
                g[j:j + 3] = torch.autograd.grad(s, xc)[0]
        rec = dict(E=float(E), camera_grad_norm=dict(trans=float(gc.norm()), rot=float(gw.norm())))
        L.append(f"== state DVLT step {K_state}: E {float(E):.3f} | |dE/dc| {float(gc.norm()):.3g} |dE/dw| {float(gw.norm()):.3g}")
        for eta in (1e-4, 1e-3):
            with torch.no_grad():
                x1 = x - eta * x.norm() * g / g.norm()
                d1, r1 = decode(x1, rope)
                k1, R1, c1 = rigid_cameras_diff(r1)
                E1 = float(energy_from(sc, k1, R1, c1, d1, sel))
            act_c = c1 - c0
            act_w = rot_log(R0.transpose(1, 2) @ R1)                         # rotation in the same body-frame convention as R0 exp(w)
            ct, cr = cosines(des_c, act_c), cosines(des_w, act_w)
            rec[f"eta{eta:g}"] = dict(E1=E1, translation=ct, rotation=cr, depth_change_rel=float(((d1 - d).abs() / d).median()))
            L.append(f"  eta {eta:g}: E {float(E):.4f} -> {E1:.4f}")
            for n, cdict in (("translation", ct), ("rotation", cr)):
                L.append(f"    {n:11s}: cos(desired, actual) raw {cdict['cos_raw']:+.3f} | gauge removed {cdict['cos_gauge_removed']:+.3f} | "
                         f"per frame median {cdict['per_frame_median']:+.3f} min {cdict['per_frame_min']:+.3f} positive {cdict['per_frame_frac_positive']:.0%} | "
                         f"|actual| {cdict['actual_norm']:.3g}, along desired {cdict['along_desired']:+.3g}")
        res[f"step{K_state}"] = rec
        print("\n".join(L[-7:]), flush=True)
    open(f"{OUT}/summary.txt", "w").write("\n".join(L) + "\n")
    json.dump(res, open(f"{OUT}/result.json", "w"), indent=1)
    print("saved", OUT)


if __name__ == "__main__":
    main()
