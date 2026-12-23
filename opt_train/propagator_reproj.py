"""Reprojection-error-driven propagator: writes e1 (intra-frame) and e2 (inter-frame, per target frame) into DVLT's tokens.

Inputs (ray_residual/reproj_error.py, pixels):
    e1 (S,H,W,2) = π_f(X_i) − p_i  (valid v1)                          -> frame attention
    g  (S_A,S_B,H,W,3) = [e2(2), has(1)],  e2 = π_A(X_B(u)) − π_A(X_A,i)  -> global attention, kept per target frame B
  both pass  e ← clamp(e, ±clip) / scale  (fixed, robust to outliers; e2 max ≈ 180 px vs median ≈ 2 px)

    c1        = [0 ×5 | E1 · patchify(e1 · v1)]                 E1 = Conv2d(2 → 768, 14, 14), no bias
    a₁        = Attn_frame(Q, K from LN(z) + 2-D RoPE + qk_norm;  V = W_v1 · c1)               all 977 tokens of each frame
    c2[A,B,P] = E2 · patchify(e2[A,B])                          E2 = Conv2d(2 → 768, 14, 14), no bias; 0 for special tokens
    global    : α = softmax over all S·977 keys (Q, K from LN(z) + qk_norm, no RoPE), per head h
                a₂[A,P] = Σ_Q α_PQ · W_v2 a₁_Q  +  Σ_B α_{P→B} · c2[A,B,P],      α_{P→B} = Σ_{Q ∈ frame B} α_PQ
                (the attention decides how much each target frame's error is trusted; per-head mass, c2 split by heads;
                 computed in ONE SDPA call by appending a one-hot frame indicator to V)
    z ← z + W_o · a₂                                            W_o no bias, ZERO-initialised

  * no bias / no norm on the V paths  =>  e1 = e2 = 0 gives exactly z' = z; for fixed z the update is linear in (e1, e2)
    (up to the clamp)
  * masks never enter V; key bias: the 5 special tokens get log(eps) ≈ −6.9 in both attentions (hardly used as sources), patches 0
  * ALL tokens are queries and are updated; RoPE positions as DVLT (specials (0, 0), patches (y+1, x+1))
  * random init (trunc-normal 0.02, W_o = 0)
"""
import math

import torch
import torch.nn.functional as F
from torch import nn

from dvlt.model_components.layers.rope import PositionGetter, RotaryPositionEmbedding2D


class ReprojPropagator(nn.Module):
    def __init__(self, dim=768, heads=12, patch=14, patch_start=5, eps=1e-3, clip=16.0, scale=2.0):
        super().__init__()
        self.dim, self.h, self.hd = dim, heads, dim // heads
        self.patch, self.patch_start, self.eps, self.clip, self.scale = patch, patch_start, eps, clip, scale
        self.embed1 = nn.Conv2d(2, dim, patch, stride=patch, bias=False)
        self.embed2 = nn.Conv2d(2, dim, patch, stride=patch, bias=False)
        self.rope = RotaryPositionEmbedding2D(frequency=100)
        self.pos = PositionGetter()
        # frame attention
        self.f_norm, self.f_qk = nn.LayerNorm(dim), nn.Linear(dim, 2 * dim)
        self.f_qn, self.f_kn = nn.LayerNorm(self.hd), nn.LayerNorm(self.hd)
        self.f_v = nn.Linear(dim, dim, bias=False)
        # global attention
        self.g_norm, self.g_qk = nn.LayerNorm(dim), nn.Linear(dim, 2 * dim)
        self.g_qn, self.g_kn = nn.LayerNorm(self.hd), nn.LayerNorm(self.hd)
        self.g_v = nn.Linear(dim, dim, bias=False)
        self.out = nn.Linear(dim, dim, bias=False)
        self.apply(self._init)
        nn.init.zeros_(self.out.weight)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Conv2d)):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def _qk(self, z, norm, qk, qn, kn):
        B, N, C = z.shape
        q, k = qk(norm(z)).reshape(B, N, 2, self.h, self.hd).permute(2, 0, 3, 1, 4)
        return qn(q), kn(k)

    def _emb(self, e, conv):
        """e (n,H,W,2) px -> (n, Np, C) patch tokens"""
        x = (e.clamp(-self.clip, self.clip) / self.scale).to(conv.weight.dtype)
        return conv(x.permute(0, 3, 1, 2)).flatten(2).transpose(1, 2)

    def forward(self, z, e1, v1, g):
        """z (S,T,C), e1 (S,H,W,2), v1 (S,H,W) bool, g (S,S,H,W,3) -> z' (S,T,C), info"""
        S, T, C = z.shape
        H, W = e1.shape[1:3]
        Hp, Wp = H // self.patch, W // self.patch
        Np, ps = Hp * Wp, self.patch_start
        assert T == ps + Np, (T, Hp, Wp)
        dt = z.dtype if not torch.is_autocast_enabled() else torch.get_autocast_gpu_dtype()
        kb = torch.cat([z.new_full((S, ps), math.log(self.eps)), z.new_zeros(S, Np)], 1)          # (S, T) key bias

        # ---- frame attention: V = W_v1 · c1
        c1 = self._emb(e1 * v1[..., None], self.embed1)
        c1 = torch.cat([c1.new_zeros(S, ps, C), c1], 1)                                              # (S, T, C)
        q, k = self._qk(z, self.f_norm, self.f_qk, self.f_qn, self.f_kn)
        pos = self.pos(S, Hp, Wp, z.device) + 1
        pos = torch.cat([pos.new_zeros(S, ps, 2), pos], 1)
        q, k = self.rope(q.to(dt), pos), self.rope(k.to(dt), pos)
        v = self.f_v(c1).reshape(S, T, self.h, self.hd).transpose(1, 2).to(dt)
        a1 = F.scaled_dot_product_attention(q, k, v, attn_mask=kb[:, None, None, :].to(dt).expand(S, self.h, T, T))
        a1 = a1.transpose(1, 2).reshape(S, T, C)

        # ---- global attention: V = [W_v2 · a1 | one-hot frame of the key]  (frame mass α_{P→B} per head)
        q, k = self._qk(z.reshape(1, S * T, C), self.g_norm, self.g_qk, self.g_qn, self.g_kn)        # (1, h, S·T, hd)
        v = self.g_v(a1).reshape(1, S * T, self.h, self.hd).transpose(1, 2).to(dt)
        oh = torch.eye(S, device=z.device, dtype=dt).repeat_interleave(T, 0)                         # (S·T, S)
        pad = (-(self.hd + S)) % 8
        v = torch.cat([v, oh[None, None].expand(1, self.h, S * T, S), v.new_zeros(1, self.h, S * T, pad)], -1)
        zp = q.new_zeros(1, self.h, S * T, S + pad).to(dt)
        q, k = torch.cat([q.to(dt), zp], -1), torch.cat([k.to(dt), zp], -1)                          # zero pad: same logits
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=kb.reshape(1, 1, 1, -1).to(dt).expand(1, self.h, S * T, S * T),
                                           scale=1.0 / math.sqrt(self.hd))
        a2 = o[..., :self.hd]                                                                         # (1, h, S·T, hd)
        mass = o[..., self.hd:self.hd + S].reshape(self.h, S, T, S)[:, :, ps:]                       # (h, A, Np, B)
        c2 = self._emb(g[..., :2].reshape(S * S, H, W, 2), self.embed2)                               # (A·B, Np, C)
        c2 = c2.reshape(S, S, Np, self.h, self.hd).to(dt)
        a2e = torch.einsum("hapb,abphd->hapd", mass, c2)                                              # Σ_B α_{P→B} c2[A,B,P]
        a2 = a2.reshape(self.h, S, T, self.hd)
        a2 = torch.cat([a2[:, :, :ps], a2[:, :, ps:] + a2e], 2)
        a2 = a2.permute(1, 2, 0, 3).reshape(S, T, C)
        dz = self.out(a2)
        return z + dz, dict(dz_rel=float(dz.norm() / z.norm().clamp_min(1e-12)),
                            dz_special_rel=float(dz[:, :ps].norm() / dz.norm().clamp_min(1e-12)),
                            mass_frames=float(mass.sum(-1).mean()))
