"""v10 = explicit LM (reproj_train/v10_core.py, no parameters) + a small learned PROPAGATION network.
The LM step corrects log depth only where there are matches; the network spreads that correction to the unmatched pixels.

  covered (S,H,W)    pixel lies in a 2×2 cell that holds a matched (LM source) pixel; LM Δl is filled within the cell by the cell mean
  φ (S,P,4)          per patch: [mean Δl_LM on covered pixels, log(1+#matches), covered fraction, log(1+mean |r| after LM)]
  PropNet(z, φ)      2 frame-attention rounds on the patch tokens build a context h (attention weights from z: DVLT loop block's
                     frame-attn LN₁ + q/k + q/k-norm + 2D RoPE, copied, trainable at a small lr; values from φ); read-out = one more
                     attention (same z routing + key bias from h, sources = covered patches, + a null slot) over Δl̄_LM, gains from h
                     -> per patch a plane (a, b, c), Δl_net(u, v) = a + b·du + c·dv.  LINEAR in Δl̄_LM, no bias -> stationary
                     (Δl_LM = 0 ⇒ Δl_net = 0); gains zero-init (untrained = pure explicit)
  Δl                 = covered ? Δl_LM : Δl_net
Loss: scale-invariant log-depth L1 (scale = median over covered GT-valid pixels), unmatched (= not covered) pixels + 0.1 · all pixels.
Training matches: dense GT (stride-2 grid, every frame pair, occlusion test) + Gaussian pixel noise."""
import copy
import math
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from reproj_train import v10_core as vc  # noqa: E402
from reproj_train.model import umeyama  # noqa: E402

PS = 14


# ----------------------------------------------------------------------------- dense GT matches
@torch.no_grad()
def dense_gt_matches(gd, K, c2w, gen, stride=2, noise=0.5, rel_tol=0.05, max_total=None):
    """all ordered pairs; source pixels on a stride grid (random offset) with valid GT depth, projected with GT depth / pose, kept if
    inside the target, in front and consistent with the target's GT depth (occlusion); u += N(0, noise²) px.
    gd (S,H,W) m, K (3,3) corner convention, c2w (S,4,4).  -> dict(src (m,) flat a·N + pix, tgt (m,), u (m,2))"""
    S, H, W = gd.shape
    N, dev = H * W, gd.device
    Kinv = torch.linalg.inv(K)
    off = torch.randint(stride, (2,), generator=gen, device=dev)
    yy, xx = torch.meshgrid(torch.arange(int(off[0]), H, stride, device=dev), torch.arange(int(off[1]), W, stride, device=dev), indexing="ij")
    grid = (yy * W + xx).reshape(-1)
    srcs, tgts, us = [], [], []
    for a in range(S):
        pix = grid[gd[a].reshape(-1)[grid] > 0]
        if len(pix) == 0:
            continue
        x, y = (pix % W).float() + 0.5, (pix // W).float() + 0.5
        z = gd[a].reshape(-1)[pix]
        Xw = ((torch.stack([x, y, torch.ones_like(x)], -1) @ Kinv.T) * z[:, None]) @ c2w[a, :3, :3].T + c2w[a, :3, 3]
        bs = torch.tensor([b for b in range(S) if b != a], device=dev)
        q = torch.einsum("bnj,bji->bni", Xw[None] - c2w[bs, None, :3, 3], c2w[bs, :3, :3])            # (S-1, n, 3) camera b
        uv = (q @ K.T)[..., :2] / q[..., 2:].clamp_min(1e-3)
        ok = (q[..., 2] > 1e-3) & (uv[..., 0] >= 0) & (uv[..., 0] < W) & (uv[..., 1] >= 0) & (uv[..., 1] < H)
        ix, iy = uv[..., 0].clamp(0, W - 1).long(), uv[..., 1].clamp(0, H - 1).long()
        db = gd[bs[:, None], iy, ix]
        ok &= (db > 0) & ((q[..., 2] - db).abs() < rel_tol * db)
        bi, ni = ok.nonzero(as_tuple=True)
        srcs.append(a * N + pix[ni]); tgts.append(bs[bi]); us.append(uv[bi, ni])
    mt = dict(src=torch.cat(srcs), tgt=torch.cat(tgts), u=torch.cat(us))
    if noise > 0:
        mt["u"] = mt["u"] + noise * torch.randn(mt["u"].shape, generator=gen, device=dev)
    if max_total is not None and len(mt["src"]) > max_total:
        keep = torch.randperm(len(mt["src"]), generator=gen, device=dev)[:max_total]
        mt = {k: v[keep] for k, v in mt.items()}
    return mt


# ----------------------------------------------------------------------------- explicit part
@torch.no_grad()
def densify(dl, matched, cell=2):
    """covered = 2×2 cell holds a matched pixel; Δl on covered unmatched pixels = cell mean of the matched ones"""
    S, H, W = dl.shape
    mf = matched.float()[:, None]
    cnt = F.avg_pool2d(mf, cell, ceil_mode=True)
    mean = F.avg_pool2d(dl[:, None] * mf, cell, ceil_mode=True) / cnt.clamp_min(1e-12)
    up = lambda t: t.repeat_interleave(cell, 2).repeat_interleave(cell, 3)[:, 0, :H, :W]
    cov = up(cnt) > 0
    return torch.where(matched, dl, torch.where(cov, up(mean), torch.zeros_like(dl))), cov


@torch.no_grad()
def explicit(m, x, rope, H, W, mt, lm_steps=1, chunk=4, bf16=True, lam_p=0.0, anchor=None):
    """DVLT state -> decode -> DLT ray cameras -> `lm_steps` LM iterations.  -> dict(d0 (S,H,W), rays, cams0, cams (k,R,c), logd0,
    logd_lm, dl (densified LM Δl), cov (S,H,W) bool, info).  lam_p / anchor: LM depth prior (anchor default = decoded log depth)"""
    from reproj_train.model_v5 import decode
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):         # eval: bf16=False (fp32 decode, as the write-back)
        d0, rays = decode(m, x, rope, H, W, chunk)
    k, R, c = vc.cams_from_rays(rays)
    logd0 = d0.clamp_min(1e-6).log()
    tau = 0.01 * float(d0.median())
    k2, R2, c2, l2, info = vc.lm(k, R, c, logd0, mt, tau, steps=lm_steps, lam_p=lam_p, anchor=anchor)
    dl, cov = densify(l2 - logd0, info["matched"])
    return dict(d0=d0, rays=rays, cams0=(k, R, c), cams=(k2, R2, c2), logd0=logd0, logd_lm=logd0 + dl, dl=dl, cov=cov, tau=tau, info=info)


@torch.no_grad()
def features(ex, mt):
    k, R, c = ex["cams"]
    phi = vc.patch_features(ex["dl"], ex["cov"], mt, k, R, c, ex["logd_lm"], ps=PS)
    return phi * torch.tensor([20.0, 0.25, 1.0, 1.0], device=phi.device)                               # O(1) inputs


# ----------------------------------------------------------------------------- propagation network
class PropNet(nn.Module):
    def __init__(self, block, dv=384, rounds=2, out_scale=0.05):
        super().__init__()
        fa = block.frame_attn
        C = fa.attn.qkv.in_features
        self.h, self.dh, self.dv, self.out_scale = fa.attn.num_heads, C // fa.attn.num_heads, dv, out_scale
        self.ln1 = copy.deepcopy(fa.norm1)
        self.qk = nn.Linear(C, 2 * C)
        with torch.no_grad():
            self.qk.weight.copy_(fa.attn.qkv.weight.float()[: 2 * C]); self.qk.bias.copy_(fa.attn.qkv.bias.float()[: 2 * C])
        self.qn, self.kn = copy.deepcopy(fa.attn.q_norm), copy.deepcopy(fa.attn.k_norm)
        object.__setattr__(self, "rope", fa.attn.rope)                                                    # parameter-free
        self.inp = nn.Sequential(nn.Linear(4, dv), nn.GELU(), nn.Linear(dv, dv))
        self.rounds = nn.ModuleList()
        for _ in range(rounds):
            self.rounds.append(nn.ModuleDict(dict(ln=nn.LayerNorm(dv), v=nn.Linear(dv, dv), o=nn.Linear(dv, dv), ln2=nn.LayerNorm(dv),
                                                  mlp=nn.Sequential(nn.Linear(dv, 2 * dv), nn.GELU(), nn.Linear(2 * dv, dv)))))
        # stationary read-out: Δl_net is LINEAR in the covered patches' Δl̄_LM (no bias path) -> Δl_LM = 0 gives Δl_net = 0 exactly
        self.ln_out = nn.LayerNorm(dv)
        self.key_bias = nn.Linear(dv, self.h)                    # per-key logit bias from the context (trust), zero-init
        self.null = nn.Parameter(torch.zeros(self.h))            # per-head "no source" logit (value 0)
        self.gain = nn.Linear(dv, self.h * 3)                    # per query patch: plane coefficients per head, zero-init
        for lin in (self.key_bias, self.gain):
            nn.init.zeros_(lin.weight); nn.init.zeros_(lin.bias)
        for p in self.parameters():
            p.requires_grad_(True)
        self.log = {}

    def routing_params(self):
        return [p for mod in (self.ln1, self.qk, self.qn, self.kn) for p in mod.parameters()]

    def forward(self, zp, pos, phi):
        """zp (S,P,C) patch tokens of z16; pos (S,P,2) RoPE positions; phi (S,P,4) -> plane (S,P,3)"""
        S, P, C = zp.shape
        qk = self.qk(self.ln1(zp)).reshape(S, P, 2, self.h, self.dh).permute(2, 0, 3, 1, 4)
        q, k = self.rope(self.qn(qk[0]), pos), self.rope(self.kn(qk[1]), pos)
        hcur = self.inp(phi)
        for r in self.rounds:
            v = r["v"](r["ln"](hcur)).reshape(S, P, self.h, self.dv // self.h).transpose(1, 2)
            o = F.scaled_dot_product_attention(q.to(v.dtype), k.to(v.dtype), v)
            hcur = hcur + r["o"](o.transpose(1, 2).reshape(S, P, self.dv))
            hcur = hcur + r["mlp"](r["ln2"](hcur))
        hn = self.ln_out(hcur)
        dbar = phi[..., 0] / 20.0                                 # mean Δl_LM of the covered pixels of each patch (0 if none)
        logit = torch.einsum("shpd,shqd->shpq", q.float(), k.float()) / math.sqrt(self.dh)
        logit = logit + self.key_bias(hn).float().permute(0, 2, 1)[:, :, None, :]
        logit = logit.masked_fill(~(phi[..., 2] > 0)[:, None, None, :], float("-inf"))   # sources = covered patches only
        logit = torch.cat([logit, self.null.float()[None, :, None, None].expand(S, self.h, P, 1)], -1)
        att = torch.softmax(logit, -1)[..., :P]                   # (S, h, P, P), rows sum <= 1 (rest -> null, value 0)
        msg = torch.einsum("shpq,sq->sph", att, dbar.float())    # (S, P, h)
        G = self.gain(hn).float().reshape(S, P, self.h, 3)
        self.log = dict(null_w=float(1 - att.sum(-1).mean()))
        return torch.einsum("sph,sphj->spj", msg, G)


def propagate(net, x, rope, ex, phi, H, W, ps_idx):
    """-> log depth after LM + network (S,H,W), Δl_net (S,H,W)"""
    abc = net(x[:, ps_idx:].detach(), rope[:, ps_idx:], phi)
    dln = vc.plane_to_pixels(abc.float(), H, W, PS)
    return torch.where(ex["cov"], ex["logd_lm"], ex["logd_lm"] + dln), dln


# ----------------------------------------------------------------------------- loss / metrics
def si_log_l1(logd, cov, gd, w_all=0.1):
    """scale-invariant log-depth L1: scale from covered valid pixels (median), loss on uncovered valid + w_all · all valid"""
    v = gd > 0
    lg = gd.clamp_min(1e-6).log()
    sc = v & cov
    s = (lg[sc] - logd[sc]).median().detach() if sc.any() else (lg[v] - logd[v]).median().detach()
    e = (logd + s - lg).abs()
    un = v & ~cov
    l_un = e[un].mean() if un.any() else e.sum() * 0
    l_all = e[v].mean()
    return l_un + w_all * l_all, dict(l_un=float(l_un), l_all=float(l_all), frac_un=float(un.sum()) / max(int(v.sum()), 1))


@torch.no_grad()
def depth_metrics(logd, cov, gd):
    """AbsRel (median scale over all valid) on all / covered / uncovered valid pixels"""
    v = gd > 0
    d = logd.exp()
    s = (gd[v] / d[v]).median()
    e = (d * s - gd).abs() / gd.clamp_min(1e-6)
    f = lambda msk: float(e[msk].mean()) if msk.any() else float("nan")
    return dict(absrel=f(v), absrel_cov=f(v & cov), absrel_unc=f(v & ~cov))


@torch.no_grad()
def cam_metrics(k, R, c, gt):
    Kg, c2wg = gt["K"], gt["c2w"]
    Rg, cg = c2wg[:, :3, :3].double(), c2wg[:, :3, 3].double()
    sc, Ra, ta = umeyama(c.double(), cg)
    ate = float(((sc * c.double() @ Ra.T + ta - cg).norm(dim=-1).pow(2).mean().sqrt()) / (cg - cg.mean(0)).norm(dim=-1).mean())
    S = len(R)
    E = torch.einsum("aji,bjk->abik", R.double(), R.double()).transpose(-1, -2) @ torch.einsum("aji,bjk->abik", Rg, Rg)
    ang = torch.rad2deg(torch.acos(((E.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2).clamp(-1, 1)))
    rot = float(ang[~torch.eye(S, dtype=torch.bool, device=ang.device)].mean())
    focal = float(((k[0] / Kg[0, 0] - 1).abs() + (k[1] / Kg[1, 1] - 1).abs()) / 2)
    return dict(ate=ate, rot=rot, focal=focal)
