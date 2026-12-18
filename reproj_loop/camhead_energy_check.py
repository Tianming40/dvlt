#!/usr/bin/env python3
"""Energy check for the geometry "camera head + depth" (no rays):  X = c_a + d_a R_a K^-1 x~,  r = K pi(R_b^T (X - c_b)) - u,
with (R, c, K) from DVLT's camera head (pose_enc: T, quat, fov; principal point at the image centre).  Compared with the same
residual for: rigid cameras fitted to the decoded rays + depth (v6 / explicit-BA start), GT cameras + GT depth, and hybrids.
Data: stage-1 step_decode dumps (K16 every step, K64 selected), RoMa-only training+held-out matches.  No model run.
  -> out/reproj_loop/camhead_energy_check/{summary.txt, camhead_energy.png}"""
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from reproj_loop.energy_check import SC, W, H, DEV  # noqa: E402
from reproj_loop.explicit_ba import load_matches, huber  # noqa: E402
from reproj_loop.camhead_vs_rays import quat_to_mat, rq  # noqa: E402
from reproj_loop.viz_rays import dlt  # noqa: E402

S = 27
OUT = f"{ROOT}/out/reproj_loop/camhead_energy_check"


def residual(k, R, c, d, M, sel):
    src, tgt = M["src"][sel], M["tgt"][sel]
    fs, pix = src // (H * W), src % (H * W)
    x, y = (pix % W) + 0.5, (pix // W) + 0.5
    z = d.reshape(-1)[src]
    Xc = torch.stack([(x - k[2]) / k[0] * z, (y - k[3]) / k[1] * z, z], -1)
    X = torch.einsum("nij,nj->ni", R[fs], Xc) + c[fs]
    q = torch.einsum("nji,nj->ni", R[tgt], X - c[tgt])
    v = q[:, 2] > 1e-6
    r = torch.stack([k[0] * q[:, 0] / q[:, 2].clamp_min(1e-6) + k[2], k[1] * q[:, 1] / q[:, 2].clamp_min(1e-6) + k[3]], -1) - M["u"][sel]
    return r, v


def stats(r, v, Wm):
    n = r.norm(dim=-1)
    e = huber(r[v], Wm[v])
    return dict(med=float(n[v].median()), lt1=float((n[v] < 1).float().mean()), E=float(e.mean()),
                E_capped=float(huber(r[v & (n < 50)], Wm[v & (n < 50)]).mean()), behind=float((~v).float().mean()))


def head_cams(pe):
    pe = torch.from_numpy(pe.astype(np.float64))
    R = torch.from_numpy(quat_to_mat(pe[:, 3:7].numpy())).float()
    fx = (W / 2) / torch.tan(pe[:, 8] / 2); fy = (H / 2) / torch.tan(pe[:, 7] / 2)
    k = torch.tensor([float(fx.mean()), float(fy.mean()), W / 2, H / 2])
    return k.to(DEV), R.to(DEV), pe[:, :3].float().to(DEV)


def ray_cams(rays):
    Ks, Rs = [], []
    for f in range(S):
        Kf, Rf = rq(dlt(rays[f, ..., :3].astype(np.float64))); Ks.append([Kf[0, 0], Kf[1, 1], Kf[0, 2], Kf[1, 2]]); Rs.append(Rf)
    k = torch.tensor(np.median(np.array(Ks), 0), dtype=torch.float32)
    c = torch.from_numpy(rays[..., 3:].reshape(S, -1, 3).astype(np.float64).mean(1)).float()
    return k.to(DEV), torch.from_numpy(np.array(Rs)).float().to(DEV), c.to(DEV)


def main():
    os.makedirs(OUT, exist_ok=True)
    M, _ = load_matches()
    has = torch.isfinite(M["ug"]).all(-1)
    sets = {"train": ((~M["held"]) & has).nonzero()[:, 0], "held-out": (M["held"] & has).nonzero()[:, 0]}
    z = np.load(f"{SC}/gt.npz"); meta = np.load(f"{SC}/roma/meta.npz")
    gd = F.interpolate(torch.from_numpy(z["depth"])[:, None].float(), size=(H, W), mode="nearest")[:, 0].to(DEV)
    c2w = torch.from_numpy(meta["c2w"]).double(); c2w = (torch.linalg.inv(c2w[0])[None] @ c2w).float().to(DEV)
    Kg = meta["K"]; kg = torch.tensor([Kg[0, 0], Kg[1, 1], Kg[0, 2], Kg[1, 2]], dtype=torch.float32, device=DEV)
    gt = (kg, c2w[:, :3, :3], c2w[:, :3, 3])
    L = []
    for n, sel in sets.items():
        L.append(f"[{n}] GT cameras + GT depth: " + " ".join(f"{a} {b:.4g}" for a, b in stats(*residual(*gt, gd, M, sel), M["W"][sel]).items()))
    res = {}
    for K, steps in ((16, list(range(1, 17))), (64, [4, 6, 8, 10, 12, 16, 24, 32, 64])):
        D = f"{ROOT}/out/stage1_2_collapse/stepdecode_s10_K{K}"
        rows = []
        for st in steps:
            q = np.load(f"{D}/step_{st - 1:02d}.npz")
            d = torch.from_numpy(q["depth"][..., 0].astype(np.float32)).to(DEV)
            hc, rc = head_cams(q["pose_enc"]), ray_cams(q["rays"].astype(np.float32))
            row = dict(step=st)
            for n, sel in sets.items():
                for name, cams in (("head", hc), ("rays", rc)):
                    row[f"{name}_{n}"] = stats(*residual(*cams, d, M, sel), M["W"][sel])
            row["head_cams_gt_depth"] = stats(*residual(*hc, gd * 0 + gd, M, sets["held-out"]), M["W"][sets["held-out"]]) if False else None
            rows.append(row)
            L.append(f"K{K} step {st:2d} | held-out median |r| px: head+depth {row['head_held-out']['med']:.3f} rays+depth {row['rays_held-out']['med']:.3f} | "
                     f"<1px {row['head_held-out']['lt1']:.2f} / {row['rays_held-out']['lt1']:.2f} | E(capped 50px) {row['head_held-out']['E_capped']:.2f} / "
                     f"{row['rays_held-out']['E_capped']:.2f} | behind {row['head_held-out']['behind']:.1e} / {row['rays_held-out']['behind']:.1e}")
            print(L[-1], flush=True)
        res[K] = rows
    # hybrids at K16 step 16: head cameras + GT depth needs a common scale -> per-frame median depth scale to GT
    q = np.load(f"{ROOT}/out/stage1_2_collapse/stepdecode_s10_K16/step_15.npz")
    d = torch.from_numpy(q["depth"][..., 0].astype(np.float32)).to(DEV)
    for name, cams in (("head", head_cams(q["pose_enc"])), ("rays", ray_cams(q["rays"].astype(np.float32)))):
        s = float((gd[gd > 0] / d[gd > 0]).median())
        L.append(f"K16 step 16 hybrid: {name} cameras (translations x{s:.3f}) + GT depth, held-out: " +
                 " ".join(f"{a} {b:.4g}" for a, b in stats(*residual(cams[0], cams[1], cams[2] * s, gd, M, sets["held-out"]), M["W"][sets["held-out"]]).items()))
        L.append(f"K16 step 16 hybrid: GT cameras + DVLT depth (x{s:.3f}) [{name} row only once], held-out: " +
                 " ".join(f"{a} {b:.4g}" for a, b in stats(*residual(*gt, d * s, M, sets["held-out"]), M["W"][sets["held-out"]]).items())) if name == "head" else None
    open(f"{OUT}/summary.txt", "w").write("\n".join(l for l in L if l) + "\n"); print("\n".join(l for l in L if l))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(18, 5.2))
    gmed = stats(*residual(*gt, gd, M, sets["held-out"]), M["W"][sets["held-out"]])["med"]
    for i, K in enumerate((16, 64)):
        rows = res[K]; s = [r["step"] for r in rows]
        a = ax[i]
        a.plot(s, [r["head_held-out"]["med"] for r in rows], color="#f47230", lw=2, marker="o", ms=3, label="camera head + depth")
        a.plot(s, [r["rays_held-out"]["med"] for r in rows], color="#257de0", lw=2, marker="o", ms=3, label="cameras fitted to rays + depth")
        a.axhline(gmed, color="#222222", ls=(0, (2, 3)), lw=1); a.text(s[0], gmed, " GT cameras + GT depth", va="bottom", fontsize=9)
        a.set_yscale("log"); a.set_xlabel("loop step"); a.set_ylabel("median |r| on held-out pairs [px]"); a.legend(frameon=False)
        a.set_title(f"K{K}: reprojection residual of the geometry", loc="left"); a.grid(color="#e6e6e6", which="both")
    a = ax[2]; rows = res[16]; s = [r["step"] for r in rows]
    a.plot(s, [r["head_held-out"]["lt1"] for r in rows], color="#f47230", lw=2, label="camera head + depth")
    a.plot(s, [r["rays_held-out"]["lt1"] for r in rows], color="#257de0", lw=2, label="cameras fitted to rays + depth")
    a.set_xlabel("loop step"); a.set_ylabel("fraction of held-out matches with |r| < 1 px"); a.legend(frameon=False)
    a.set_title("K16: share of well-explained matches", loc="left"); a.grid(color="#e6e6e6")
    for a in ax:
        a.spines["top"].set_visible(False); a.spines["right"].set_visible(False)
    fig.suptitle("Can 'camera head + depth' carry a BA?  RoMa reprojection residual of the two rigid-camera geometries", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.93)); fig.savefig(f"{OUT}/camhead_energy.png", dpi=110); print("saved", OUT)


if __name__ == "__main__":
    main()
