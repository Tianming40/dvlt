"""v12 = residual module that processes ONLY the residual signal, routed by the state (design: reproj_loop/README.md "v12").

Model A = DVLT (frozen, own K-step schedule) -> z_K.  One call (no DVLT block any more):
  decode z_t (frozen) -> DLT ray cameras -> per pixel (matched) g = Σ w Jᵀr (3), H = Σ w JᵀJ (3×3) in the local basis
  [d·dir, ρ t₁, ρ t₂] (no grad)
  value map  g̃ = g / √(diag H + μ), μ = MU_REL · median_matched(diag H) per direction   (S,3,H,W)   (LM-style damping)
  ctx map    [log(1+diag H)/10 (3), corr(H) (3), matched (1)]  (S,7,H,W)
  v⁰  = PatchEmbed14(g̃)  (588 -> 384, NO bias), 5 zero tokens in front (camera + registers)        (S,977,384)
  ctx = z_t + PatchEmbed14(ctx map) (1372 -> 768, zero-init), fixed across layers                    (S,977,768)
  L × [ frame attn (RoPE) -> gate -> global attn -> gate ]:
     attn:  v += W_o · softmax(q kᵀ/8) · W_v v       q, k from ctx with the DVLT loop block's norm1 / q,k rows / q-k norm (copied)
     gate:  v += W₂ (σ(W_g LN(ctx)) ⊙ W₁ v)          (W₁, W₂ no bias)
  Δz = W_out v  (384 -> 768, no bias, ZERO-init);   z_{t+1} = z_t + Δz -> decode
Line search (train_v12.py): E = mean robust (Huber δ 2px, capped at RMAX, invalid -> cap) reprojection energy over ALL matches;
a call is accepted with the first α ∈ (1, .5, .25) for which E(z + αΔz) < E(z), else rejected (z unchanged).
The value path is LINEAR in g (no bias, no norm on v)  =>  g = 0 ⇒ Δz = 0 exactly (stationary); state / H only route and gate."""
import copy
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

PS = 14
DELTA, RMAX = 2.0, 50.0
GCLAMP = 50.0
MU_REL = 1e-2


# ----------------------------------------------------------------------------- residual statistics
@torch.no_grad()
def residual_stats(d, rays, k, R, c, mt, tau, chunk=2_000_000):
    """d (S,H,W), rays (S,H,W,6), DLT cameras k (4,) R c2w (S,3,3) c (S,3); mt dict(src flat a·N+pix, tgt, u (m,2) corner px).
    -> g (S,H,W,3), Hm (S,H,W,3,3) in the local basis [d·dir, ρ t₁, ρ t₂], matched (S,H,W) bool, info"""
    S, H, W = d.shape
    N = H * W
    dirs = rays[..., :3].reshape(-1, 3).float()
    org = rays[..., 3:].reshape(-1, 3).float()
    dd = d.reshape(-1).float()
    Hm = torch.zeros(S * N, 3, 3, device=d.device)
    gm = torch.zeros(S * N, 3, device=d.device)
    n_valid, r_sum, e_sum = 0, 0.0, 0.0
    hub = lambda x: torch.where(x < DELTA, 0.5 * x ** 2, DELTA * (x - 0.5 * DELTA))
    for j in range(0, len(mt["src"]), chunk):
        src, tgt, u = mt["src"][j:j + chunk], mt["tgt"][j:j + chunk], mt["u"][j:j + chunk]
        fs = src // N
        di, zi = dirs[src], dd[src]
        X = org[src] + zi[:, None] * di
        Rb = R[tgt]
        q = torch.einsum("mji,mj->mi", Rb, X - c[tgt])
        qz = q[:, 2]
        qs = torch.where(qz.abs() > 1e-9, qz, torch.full_like(qz, 1e-9))
        r = torch.stack([k[0] * q[:, 0] / qs + k[2], k[1] * q[:, 1] / qs + k[3]], -1) - u
        mm = r.norm(dim=-1)
        ok = (qz > tau) & (mm < RMAX) & torch.isfinite(mm)
        w = torch.where(mm < DELTA, torch.ones_like(mm), DELTA / mm.clamp_min(1e-12)) * ok
        z0 = torch.zeros_like(qz)
        Pm = torch.stack([torch.stack([k[0] / qs, z0, -k[0] * q[:, 0] / qs ** 2], -1),
                          torch.stack([z0, k[1] / qs, -k[1] * q[:, 1] / qs ** 2], -1)], -2)
        JX = Pm @ Rb.transpose(-1, -2)
        dh = di / di.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        ex = R[fs][:, :, 0]
        t1 = ex - (ex * dh).sum(-1, keepdim=True) * dh
        t1 = t1 / t1.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        t2 = torch.cross(dh, t1, dim=-1)
        rho = zi * di.norm(dim=-1)
        A = torch.stack([zi[:, None] * di, rho[:, None] * t1, rho[:, None] * t2], -1)
        J = JX @ A
        r = torch.where(ok[:, None], r, torch.zeros_like(r))
        J = torch.where(ok[:, None, None], J, torch.zeros_like(J))
        Hm.index_add_(0, src, w[:, None, None] * J.transpose(-1, -2) @ J)
        gm.index_add_(0, src, w[:, None] * (J.transpose(-1, -2) @ r[..., None])[..., 0])
        n_valid += int(ok.sum()); r_sum += float((mm * ok).sum())
        valid = (qz > tau) & torch.isfinite(mm)
        e_sum += float(hub(torch.where(valid, mm.clamp(max=RMAX), torch.full_like(mm, RMAX))).sum())   # dropped matches cost the cap
    matched = Hm.diagonal(dim1=-2, dim2=-1)[:, 0] > 0
    return (gm.reshape(S, H, W, 3), Hm.reshape(S, H, W, 3, 3), matched.reshape(S, H, W),
            dict(n_valid=n_valid, r_mean=r_sum / max(n_valid, 1), E=e_sum / max(len(mt["src"]), 1)))


@torch.no_grad()
def features(g, Hm, matched, mu_rel=MU_REL):
    """-> value map g̃ = g/√(diag H + μ) (S,3,H,W), ctx map (S,7,H,W)"""
    dg = Hm.diagonal(dim1=-2, dim2=-1)                                     # (S,H,W,3)
    sq = dg.clamp_min(0).sqrt()
    mu = mu_rel * dg[matched].median(0).values if matched.any() else torch.zeros(3, device=g.device)
    gt = torch.where(dg > 1e-12, g / (dg.clamp_min(0) + mu).sqrt().clamp_min(1e-12), torch.zeros_like(g)).clamp(-GCLAMP, GCLAMP)
    den = lambda i, j: (sq[..., i] * sq[..., j]).clamp_min(1e-12)
    corr = torch.stack([Hm[..., 0, 1] / den(0, 1), Hm[..., 0, 2] / den(0, 2), Hm[..., 1, 2] / den(1, 2)], -1)
    corr = torch.where(matched[..., None], corr.clamp(-1, 1), torch.zeros_like(corr))
    ctx = torch.cat([torch.log1p(dg.clamp_min(0)) / 10.0, corr, matched[..., None].float()], -1)
    return gt.permute(0, 3, 1, 2).contiguous(), ctx.permute(0, 3, 1, 2).contiguous()


# ----------------------------------------------------------------------------- residual module
class QK(nn.Module):
    """q, k of a DVLT DepthScaledAttentionBlock (norm1 + q/k rows of qkv + q/k norm + RoPE), copied"""

    def __init__(self, blk):
        super().__init__()
        a = blk.attn
        C = a.qkv.in_features
        self.h, self.hd = a.num_heads, a.head_dim
        self.norm1 = copy.deepcopy(blk.norm1)
        self.q, self.k = nn.Linear(C, C), nn.Linear(C, C)
        with torch.no_grad():
            self.q.weight.copy_(a.qkv.weight[:C]); self.k.weight.copy_(a.qkv.weight[C:2 * C])
            if a.qkv.bias is not None:
                self.q.bias.copy_(a.qkv.bias[:C]); self.k.bias.copy_(a.qkv.bias[C:2 * C])
            else:
                self.q.bias.zero_(); self.k.bias.zero_()
        self.q_norm, self.k_norm = copy.deepcopy(a.q_norm), copy.deepcopy(a.k_norm)
        self.rope = a.rope

    def forward(self, ctx, pos=None):
        B, N, C = ctx.shape
        x = self.norm1(ctx)
        q = self.q_norm(self.q(x).reshape(B, N, self.h, self.hd).transpose(1, 2))
        k = self.k_norm(self.k(x).reshape(B, N, self.h, self.hd).transpose(1, 2))
        if self.rope is not None and pos is not None:
            q, k = self.rope(q, pos), self.rope(k, pos)
        return q, k


class VAttn(nn.Module):
    """values from the residual stream only (no bias), routing from ctx"""

    def __init__(self, blk, dv=384):
        super().__init__()
        self.qk = QK(blk)
        self.dv = dv
        self.wv = nn.Linear(dv, dv, bias=False)
        self.wo = nn.Linear(dv, dv, bias=False)

    def forward(self, v, ctx, pos=None):
        B, N, _ = v.shape
        q, k = self.qk(ctx, pos)
        vh = self.wv(v).reshape(B, N, self.qk.h, self.dv // self.qk.h).transpose(1, 2)
        o = F.scaled_dot_product_attention(q.to(vh.dtype), k.to(vh.dtype), vh)
        return self.wo(o.transpose(1, 2).reshape(B, N, self.dv))


class Gate(nn.Module):
    """v += W₂ (σ(W_g LN(ctx)) ⊙ W₁ v): linear in v, modulated by the state / H"""

    def __init__(self, dv=384, dc=768, hidden=768):
        super().__init__()
        self.norm = nn.LayerNorm(dc)
        self.wg = nn.Linear(dc, hidden)
        nn.init.zeros_(self.wg.bias)
        self.w1 = nn.Linear(dv, hidden, bias=False)
        self.w2 = nn.Linear(hidden, dv, bias=False)

    def forward(self, v, ctx):
        return v + self.w2(torch.sigmoid(self.wg(self.norm(ctx))) * self.w1(v))


class ResidualModule(nn.Module):
    def __init__(self, loop_block, layers=2, dv=384, dc=768, init_std=0.02):
        super().__init__()
        self.gemb = nn.Conv2d(3, dv, PS, stride=PS, bias=False)
        self.hemb = nn.Conv2d(7, dc, PS, stride=PS, bias=False)
        self.blocks = nn.ModuleList()
        for _ in range(layers):
            self.blocks.append(nn.ModuleList([VAttn(loop_block.frame_attn, dv), Gate(dv, dc),
                                              VAttn(loop_block.global_attn, dv), Gate(dv, dc)]))
        self.out = nn.Linear(dv, dc, bias=False)
        for mod in self.modules():
            if isinstance(mod, (nn.Linear, nn.Conv2d)) and not any(mod is q for b in self.blocks for va in (b[0], b[2])
                                                                   for q in (va.qk.q, va.qk.k)):
                nn.init.trunc_normal_(mod.weight, std=init_std)
        nn.init.zeros_(self.hemb.weight)
        nn.init.zeros_(self.out.weight)
        for b in self.blocks:
            for gt in (b[1], b[3]):
                nn.init.zeros_(gt.wg.bias)

    def routing_params(self):
        return [p for b in self.blocks for va in (b[0], b[2]) for p in va.qk.parameters()]

    def forward(self, z, gmap, cmap, rope, S, pstart):
        """z (S,T,C) state, gmap (S,3,H,W), cmap (S,7,H,W), rope (S,T,2) -> Δz (S,T,C)"""
        T, C = z.shape[1], z.shape[2]
        v = F.pad(self.gemb(gmap).flatten(2).transpose(1, 2), (0, 0, pstart, 0))
        ctx = z + F.pad(self.hemb(cmap).flatten(2).transpose(1, 2), (0, 0, pstart, 0)).to(z.dtype)
        cg = ctx.reshape(1, S * T, C)
        for fa, g1, ga, g2 in self.blocks:
            v = v + fa(v, ctx, rope)
            v = g1(v, ctx)
            v = v + ga(v.reshape(1, S * T, -1), cg).reshape(S, T, -1)
            v = g2(v, ctx)
        return self.out(v)
