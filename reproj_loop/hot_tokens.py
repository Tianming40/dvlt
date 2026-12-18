#!/usr/bin/env python3
"""Which matches produce the extremely concentrated token gradient at DVLT@16 (scale diagnostics: 98 % of |g|^2 in 1 % of the
tokens, top tokens frame 26 / 315, 316, 351, 280)?  Analysis only, no update.

State: DVLT K16 (original schedule), v4 residual (patch-local camera of b at u, exclusion local depth / q_z <= tau), ALL training
matches.  Per match i the gradient of its own Huber term w.r.t. its own inputs is independent of the other matches, so one
backward pass on per-match leaf tensors gives |dE_i/dX_i| (a side: depth / ray of the source pixel) and |dE_i/d o_bar_i|,
|dE_i/d v_bar_i| (b side: bilinear ray of b at u).  Also the per-pixel geometry gradient h = dE/d(depth, rays) of frame 26.
Matches that touch the hot tokens: source pixel inside a hot patch of frame 26 (a side) or u inside a hot patch of frame 26 (b side).
  -> out/reproj_loop/hot_tokens/{summary.txt, hot_matches.json, hot_tokens.png}
"""
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from reproj_loop.energy_check import bil, SC, W, H, DEV, Probe, load_sequence, preprocess_images, DataField  # noqa: E402
from reproj_loop.explicit_ba import huber  # noqa: E402
from reproj_loop.token_ba_v4 import Scene, cameras, S  # noqa: E402

PS, NPW = 14, 36
FRAME = 26
HOT = [315, 316, 351, 280]                  # token ids (patch = token - 5)
OUT = f"{ROOT}/out/reproj_loop/hot_tokens"


def patch_of(px, py):
    return (py // PS).long() * NPW + (px // PS).long()


def main():
    os.makedirs(OUT, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    sc = Scene(0.01, 0.0, 0.0)
    M = sc.M
    P = Probe("nvidia/dvlt", max_frames=S)
    frames = load_sequence(f"{SC}/probe_input")[1][:S]
    images = preprocess_images(frames, img_size=P.img_size, patch_size=14, device=P.acc.device)[DataField.IMAGES]
    with torch.no_grad():
        x, rope, (B, S_, _, _) = P.init_state(images)
        x = x.float(); ts = torch.linspace(0, 1, 16).tolist()
        for k in range(1, 17):
            x = P.m._interval_step(x, ts[k - 1], ts[k] if k < 16 else 1.0, rope, B, S_).float()
        ds, rs = [], []
        for j in range(0, S, 4):
            pr = P.m._decode(x[j:j + 4], H, W, 1, len(x[j:j + 4]), rope[j:j + 4])
            ds.append(pr["depth"][0, ..., 0].float()); rs.append(pr["rays"][0].float())
        d, rays = torch.cat(ds), torch.cat(rs)
    cam = cameras(rays)[0]; A = cam[3]
    train = sc.train
    n = len(train)

    # ---- per-match quantities on ALL training matches (chunks), per-match leaves
    cols = {k: [] for k in ("e", "r", "valid", "depth_loc", "q1z", "q2z", "gX", "go", "gv", "w")}
    hmap = torch.zeros(S, H, W, 7, device=DEV)                           # per-pixel geometry gradient (sum over matches), / n later
    for c0 in range(0, n, 2_000_000):
        sel = train[c0:c0 + 2_000_000]
        src, tgt = M["src"][sel], M["tgt"][sel]
        dl = d.clone().requires_grad_(True); rl = rays.clone().requires_grad_(True)
        X = (rl[..., 3:] + rl[..., :3] * dl[..., None]).reshape(-1, 3)[src]
        Xl = X.detach().requires_grad_(True)
        u = M["u"][sel]
        ob = torch.zeros(len(sel), 3, device=DEV); vb = torch.zeros(len(sel), 3, device=DEV)
        for t in range(S):
            m = (tgt == t).nonzero()[:, 0]
            if len(m):
                rb = bil(rays[t].permute(2, 0, 1), u[m]); ob[m] = rb[:, 3:]; vb[m] = rb[:, :3]
        obl, vbl = ob.requires_grad_(True), vb.requires_grad_(True)
        dx = Xl - obl
        depth = (dx * vbl).sum(-1) / vbl.norm(dim=-1)
        At = A[tgt]
        q1, q2 = torch.einsum("nij,nj->ni", At, dx), torch.einsum("nij,nj->ni", At, vbl)
        v = (depth > sc.tau) & (q1[:, 2] > 0) & (q2[:, 2] > 0)
        z1 = torch.where(v, q1[:, 2], torch.ones_like(q1[:, 2])); z2 = torch.where(v, q2[:, 2], torch.ones_like(q2[:, 2]))
        r = q1[:, :2] / z1[:, None] - q2[:, :2] / z2[:, None]
        r = torch.where(v[:, None], r, torch.zeros_like(r))
        e = huber(r, M["W"][sel]) * v
        gX, go, gv = torch.autograd.grad(e.sum(), (Xl, obl, vbl))
        # per-pixel a-side geometry gradient (via X) for the map
        gdl, grl = torch.autograd.grad((X * gX).sum(), (dl, rl))
        hmap[..., 0] += gdl; hmap[..., 1:] += grl
        for k, val in (("e", e), ("r", r.norm(dim=-1)), ("valid", v), ("depth_loc", depth), ("q1z", q1[:, 2]), ("q2z", q2[:, 2]),
                       ("gX", gX.norm(dim=-1)), ("go", go.norm(dim=-1)), ("gv", gv.norm(dim=-1)),
                       ("w", M["W"][sel][:, [0, 2]].abs().max(-1).values)):
            cols[k].append(val.detach())
    C = {k: torch.cat(v_) for k, v_ in cols.items()}
    src, tgt = M["src"][train], M["tgt"][train]
    fs, pix = src // (H * W), src % (H * W)
    spx, spy = pix % W, pix // W
    u = M["u"][train]
    hot_p = torch.tensor([t - 5 for t in HOT], device=DEV)
    a_hot = (fs == FRAME) & torch.isin(patch_of(spx, spy), hot_p)
    upx, upy = u[:, 0].clamp(0, W - 1), u[:, 1].clamp(0, H - 1)
    b_hot = (tgt == FRAME) & torch.isin(patch_of(upx, upy), hot_p)
    g2 = C["gX"] ** 2 + C["go"] ** 2 + C["gv"] ** 2                     # per-match gradient energy at the geometry level
    L = [f"DVLT@16, v4 residual, {n} training matches, valid {float(C['valid'].float().mean()):.6f}, mean E {float(C['e'].sum() / C['valid'].sum()):.3f}",
         f"hot tokens frame {FRAME}: {HOT} (patches {[t - 5 for t in HOT]}: rows/cols {[((t - 5) // NPW, (t - 5) % NPW) for t in HOT]})"]
    for name, mask in (("a side (source pixel in a hot patch)", a_hot), ("b side (u in a hot patch of frame 26)", b_hot)):
        L.append(f"{name}: {int(mask.sum())} matches = {float(mask.float().mean()):.2e} of all, carry {float(g2[mask].sum() / g2.sum()):.1%} "
                 f"of the per-match gradient energy, {float(C['e'][mask].sum() / C['e'].sum()):.1%} of E")
    order = g2.argsort(descending=True)
    top = order[:2000]
    L.append(f"top 2000 matches by gradient energy carry {float(g2[top].sum() / g2.sum()):.1%}; of these {int(a_hot[top].sum())} a-side hot, "
             f"{int(b_hot[top].sum())} b-side hot; top 100 carry {float(g2[order[:100]].sum() / g2.sum()):.1%}")
    qs = lambda t: [round(float(x_), 4) for x_ in torch.quantile(t.float(), torch.tensor([0.5, 0.9, 0.99], device=DEV))]
    for name, mask in (("all valid", C["valid"]), ("top 2000", torch.zeros_like(C["valid"]).index_fill_(0, top, True)), ("a-side hot", a_hot & C["valid"]),
                       ("b-side hot", b_hot & C["valid"])):
        if mask.sum() == 0:
            continue
        L.append(f"  {name:11s}: |r| px median/p90/p99 {qs(C['r'][mask])} | local depth {qs(C['depth_loc'][mask])} | q1z {qs(C['q1z'][mask])} | "
                 f"weight {qs(C['w'][mask])}")
    rec = []
    for i in order[:40].tolist():
        rec.append(dict(src_frame=int(fs[i]), src_px=[int(spx[i]), int(spy[i])], src_token=int(patch_of(spx[i:i + 1], spy[i:i + 1])) + 5,
                        tgt_frame=int(tgt[i]), u=[round(float(u[i, 0]), 1), round(float(u[i, 1]), 1)],
                        u_token=int(patch_of(upx[i:i + 1], upy[i:i + 1])) + 5, r_px=float(C["r"][i]), e=float(C["e"][i]),
                        local_depth=float(C["depth_loc"][i]), q1z=float(C["q1z"][i]), q2z=float(C["q2z"][i]),
                        gX=float(C["gX"][i]), go=float(C["go"][i]), gv=float(C["gv"][i]), a_hot=bool(a_hot[i]), b_hot=bool(b_hot[i])))
    L.append("top 15 matches by gradient energy (src frame/px/token -> tgt frame/u/token | |r| px | local depth | q1z | |gX| |go| |gv|):")
    for t in rec[:15]:
        L.append(f"  {t['src_frame']:2d} {t['src_px']} tok {t['src_token']:3d} -> {t['tgt_frame']:2d} {t['u']} tok {t['u_token']:3d} | "
                 f"{t['r_px']:8.2f} | {t['local_depth']:.4f} | {t['q1z']:.4f} | {t['gX']:.3g} {t['go']:.3g} {t['gv']:.3g}"
                 + (" A-HOT" if t["a_hot"] else "") + (" B-HOT" if t["b_hot"] else ""))
    open(f"{OUT}/summary.txt", "w").write("\n".join(L) + "\n"); print("\n".join(L), flush=True)
    json.dump(rec, open(f"{OUT}/hot_matches.json", "w"), indent=1)
    hm = (hmap[FRAME] / n).norm(dim=-1).cpu().numpy()
    np.savez(f"{OUT}/hot_tokens.npz", hmap26=hm, r=C["r"].cpu().numpy(), depth_loc=C["depth_loc"].cpu().numpy(), g2=g2.cpu().numpy(),
             valid=C["valid"].cpu().numpy(), a_hot=a_hot.cpu().numpy(), b_hot=b_hot.cpu().numpy())

    # ---- figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    img = plt.imread(sorted(os.path.join(dp, f) for dp, _, fl in os.walk(f"{SC}/probe_input") for f in fl)[FRAME])
    fig, ax = plt.subplots(1, 3, figsize=(20, 5.6))
    ax[0].imshow(img); ax[0].set_title(f"frame {FRAME}, hot patches (red)", loc="left")
    im = ax[1].imshow(np.log10(hm + 1e-12), cmap="magma"); fig.colorbar(im, ax=ax[1], fraction=0.03)
    ax[1].set_title(f"frame {FRAME}: log10 |dE/d(depth, rays)| per pixel (a side)", loc="left")
    for a in ax[:2]:
        for t in HOT:
            p = t - 5; r0, c0 = (p // NPW) * PS, (p % NPW) * PS
            a.add_patch(plt.Rectangle((c0 * img.shape[1] / W if a is ax[0] else c0, r0 * img.shape[0] / H if a is ax[0] else r0),
                                      PS * (img.shape[1] / W if a is ax[0] else 1), PS * (img.shape[0] / H if a is ax[0] else 1),
                                      fill=False, ec="red", lw=1.5))
        a.set_xticks([]); a.set_yticks([])
    vv = C["valid"].cpu().numpy(); sub = np.flatnonzero(vv)[:: max(1, int(vv.sum()) // 300000)]
    dl_, g2_ = C["depth_loc"].cpu().numpy(), g2.cpu().numpy()
    ax[2].scatter(dl_[sub], g2_[sub], s=1, color="#9a9a9a", label="all matches (subsample)", rasterized=True)
    for mask, c_, lab in ((a_hot, "#257de0", "a side hot"), (b_hot, "#f47230", "b side hot")):
        mm = mask.cpu().numpy() & vv
        ax[2].scatter(dl_[mm], g2_[mm], s=6, color=c_, label=lab)
    ax[2].set_xscale("log"); ax[2].set_yscale("log"); ax[2].axvline(0.01, color="k", ls=":", lw=1)
    ax[2].set_xlabel("depth of X along b's local ray (exclusion at 0.01)"); ax[2].set_ylabel("per-match gradient energy")
    ax[2].legend(frameon=False, fontsize=9); ax[2].set_title("which matches carry the gradient", loc="left")
    fig.tight_layout(); fig.savefig(f"{OUT}/hot_tokens.png", dpi=110); print("saved", OUT)


if __name__ == "__main__":
    main()
