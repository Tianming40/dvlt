#!/usr/bin/env python3
"""Why is the explicit BA not dominated by bad points while token_ba is?  Computation only, no token updates.

Part 1: SAME DVLT K16 geometry, SAME training matches / weights / Huber, two residual forms:
  token form    (token_ba.py): X = o_a + d_a v_a; o_bar, v_bar = Bil(o_b / v_b, u); q1 = A_b (X - o_bar), q2 = A_b v_bar,
                               A_b = DLT fit of b's rays; r = pi(q1) - pi(q2), pi clamps q_z at 1e-6
  explicit form (explicit_ba.py): rigid pinhole per frame (RQ of the same A, shared median intrinsics, centre c_b),
                               z-depth in those cameras; r = K pi(R_b^T (X - c_b)) - u, q_z clamped at 1e-3
  -> mean E, median |r|, fraction with q_z <= 0 / clamped / |r| > 50 px, share of the energy carried by |r| > 50 px,
     mean E without them; for the token-form bad matches: which of q1 / q2 is bad and what the explicit form gives there.
Part 2: explicit BA "cams + depth" (same settings as explicit_ba.py), first --iters iterations, every 10: mean E, bad fraction,
  energy share of bad matches, and how many of the initially bad matches are still bad.
  python reproj_loop/energy_form_check.py -> out/reproj_loop/energy_form_check/{summary.txt, result.json}
"""
import argparse
import json
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from reproj_loop.energy_check import bil, fit_cameras, W, H, DEV  # noqa: E402
from reproj_loop.explicit_ba import dvlt_geometry, load_matches, huber, rq_cameras, Geo, S  # noqa: E402

BAD = 50.0          # px


def token_form(d, rays, A, M, sel):
    src, tgt = M["src"][sel], M["tgt"][sel]
    X = (rays[..., 3:] + rays[..., :3] * d[..., None]).reshape(-1, 3)[src]
    u = M["u"][sel]
    r = torch.empty(len(sel), 2, device=DEV); q1z = torch.empty(len(sel), device=DEV); q2z = torch.empty(len(sel), device=DEV)
    for t in range(S):
        m = (tgt == t).nonzero()[:, 0]
        if len(m) == 0:
            continue
        rb = bil(rays[t].permute(2, 0, 1), u[m])
        q1 = (X[m] - rb[:, 3:]) @ A[t].T; q2 = rb[:, :3] @ A[t].T
        r[m] = q1[:, :2] / q1[:, 2:].clamp_min(1e-6) - q2[:, :2] / q2[:, 2:].clamp_min(1e-6)
        q1z[m] = q1[:, 2]; q2z[m] = q2[:, 2]
    return r, q1z, q2z


def explicit_form(G, M, sel):
    """same as Geo.residual, also returns q_z"""
    k, R, c = G.cams()
    src, tgt = M["src"][sel], M["tgt"][sel]
    fs, pix = src // (H * W), src % (H * W)
    x, y = (pix % W) + 0.5, (pix // W) + 0.5
    z = G.l[src].exp()
    X = torch.stack([(x - k[2]) / k[0] * z, (y - k[3]) / k[1] * z, z], -1)
    X = (R[fs] @ X[..., None])[..., 0] + c[fs] - c[tgt]
    q = (R[tgt].transpose(1, 2) @ X[..., None])[..., 0]
    zc = q[:, 2].clamp_min(1e-3)
    return torch.stack([k[0] * q[:, 0] / zc + k[2], k[1] * q[:, 1] / zc + k[3]], -1) - M["u"][sel], q[:, 2]


def stats(r, qz, Wm, clamp):
    e = huber(r, Wm); n = r.norm(dim=-1); bad = n > BAD
    return dict(E_mean=float(e.mean()), E_median=float(e.median()), r_median=float(n.median()),
                frac_qz_le0=float((qz <= 0).float().mean()), frac_clamped=float((qz <= clamp).float().mean()),
                frac_bad=float(bad.float().mean()), n_bad=int(bad.sum()), E_share_bad=float(e[bad].sum() / e.sum()),
                E_mean_without_bad=float(e[~bad].mean()), r_max=float(n.max()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=f"{ROOT}/out/reproj_loop/energy_form_check")
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--batch", type=int, default=3_000_000)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    d, rays = dvlt_geometry(16)
    torch.cuda.empty_cache()
    M, _ = load_matches()
    has = torch.isfinite(M["ug"]).all(-1)
    train = ((~M["held"]) & has).nonzero()[:, 0]
    A, c, fe, _ = fit_cameras(rays)
    k4, R = rq_cameras(A); k4 = k4.median(0).values
    pts = rays[..., 3:] + rays[..., :3] * d[..., None]
    zc = torch.einsum("sji,shwj->shwi", R, pts - c[:, None, None])[..., 2].clamp_min(1e-4)
    G = Geo(k4, R, c, zc.log())
    L = [f"DVLT K16, {len(train) / 1e6:.2f}M training matches (all used), camera fit error {fe:.2f} px, bad = |r| > {BAD:.0f} px"]
    out = {}

    # ---------------- part 1
    with torch.no_grad():
        rt, q1z, q2z, re, qe = [], [], [], [], []
        for j in range(0, len(train), 2_000_000):
            sl = train[j:j + 2_000_000]
            r, a1, a2 = token_form(d, rays, A, M, sl); rt.append(r); q1z.append(a1); q2z.append(a2)
            r, q = explicit_form(G, M, sl); re.append(r); qe.append(q)
        rt, q1z, q2z, re, qe = map(torch.cat, (rt, q1z, q2z, re, qe))
        Wm = M["W"][train]
        st, se = stats(rt, q1z, Wm, 1e-6), stats(re, qe, Wm, 1e-3)
        bt = rt.norm(dim=-1) > BAD
        cross = dict(token_bad_q1z_le0=float((q1z[bt] <= 0).float().mean()) if bt.any() else 0.0,
                     token_bad_q1z_tiny=float(((q1z[bt] > 0) & (q1z[bt] <= 1e-2)).float().mean()) if bt.any() else 0.0,
                     token_bad_q2z_le0=float((q2z[bt] <= 0).float().mean()) if bt.any() else 0.0,
                     explicit_r_median_on_token_bad=float(re[bt].norm(dim=-1).median()) if bt.any() else 0.0,
                     explicit_bad_among_token_bad=float((re[bt].norm(dim=-1) > BAD).float().mean()) if bt.any() else 0.0,
                     q1z_quantiles_all=[float(v) for v in torch.quantile(q1z[::50], torch.tensor([.001, .01, .5], device=DEV))],
                     qz_explicit_quantiles_all=[float(v) for v in torch.quantile(qe[::50], torch.tensor([.001, .01, .5], device=DEV))])
        out["part1"] = dict(token=st, explicit=se, cross=cross)
        f = lambda s: (f"E mean {s['E_mean']:.1f} | E median {s['E_median']:.3f} | |r| median {s['r_median']:.2f} px, max {s['r_max']:.3g} | "
                       f"q_z<=0 {s['frac_qz_le0']:.2e} | clamped {s['frac_clamped']:.2e} | bad {s['frac_bad']:.2e} ({s['n_bad']}) carry "
                       f"{s['E_share_bad']:.0%} of E | E mean without bad {s['E_mean_without_bad']:.2f}")
        L += ["== part 1: same geometry, two residual forms", "token form   : " + f(st), "explicit form: " + f(se),
              "token-form bad matches: " + ", ".join(f"{k} {v:.3g}" if not isinstance(v, list) else f"{k} {[round(x, 4) for x in v]}" for k, v in cross.items())]
        print("\n".join(L), flush=True)
        bad0 = re.norm(dim=-1) > BAD

    # ---------------- part 2: explicit BA cams + depth, bad matches over iterations
    torch.manual_seed(0)
    lr = dict(w=1e-3, t=1e-3, dk=1e-3, l=3e-3)
    opt = torch.optim.Adam([dict(params=[getattr(G, v)], lr=lr[v]) for v in ("w", "t", "dk", "l")])
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 1500)       # same schedule as explicit_ba.py
    traj = []
    L.append("== part 2: explicit BA (cams + depth), all training matches evaluated")
    for it in range(0, a.iters + 1):
        if it % 10 == 0:
            with torch.no_grad():
                re = torch.cat([explicit_form(G, M, train[j:j + 2_000_000])[0] for j in range(0, len(train), 2_000_000)])
                e = huber(re, M["W"][train]); n = re.norm(dim=-1); bad = n > BAD
                rec = dict(it=it, E_mean=float(e.mean()), r_median=float(n.median()), frac_bad=float(bad.float().mean()),
                           E_share_bad=float(e[bad].sum() / e.sum()), still_bad_of_initial=float(bad[bad0].float().mean()) if bad0.any() else 0.0)
                traj.append(rec)
                if it % 50 == 0:
                    L.append(f"it {it:4d} | E mean {rec['E_mean']:.2f} | |r| median {rec['r_median']:.2f} | bad {rec['frac_bad']:.2e} carry "
                             f"{rec['E_share_bad']:.0%} of E | initially bad still bad {rec['still_bad_of_initial']:.0%}")
                    print(L[-1], flush=True)
        if it == a.iters:
            break
        sb = train[torch.randint(len(train), (a.batch,), device=DEV)]
        E = huber(explicit_form(G, M, sb)[0], M["W"][sb]).mean()
        opt.zero_grad(); E.backward(); opt.step(); sch.step()
    out["part2"] = traj
    json.dump(out, open(f"{a.out}/result.json", "w"), indent=1)
    open(f"{a.out}/summary.txt", "w").write("\n".join(L) + "\n")
    print("saved", a.out)


if __name__ == "__main__":
    main()
