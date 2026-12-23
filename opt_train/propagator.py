"""Residual-driven propagator: writes the per-pixel 8-dim corrections into DVLT's tokens (all 977 per frame).

    c  = [0 ×5 | E · patchify(corr[..., :7])]     E = Conv2d(7 → 768, 14, stride 14), NO bias  (δo, δdir, δd only);
                                                  camera + 4 register tokens get a ZERO correction token
    a₁ = Attn_frame (Q, K from LN(z) + 2-D RoPE + qk_norm;  V = W_v1 · c,  no bias)     all 977 tokens of each frame
    a₂ = Attn_global(Q, K from LN(z) + qk_norm;             V = W_v2 · a₁, no bias)     all tokens of all frames
    z ← z + W_o · a₂                              W_o no bias, ZERO-initialised

  * the mask (channel 7) enters ONLY as key-side logit bias: logit_ij += log(match fraction of key patch j + eps) in both
    attentions (patches without matches are hardly used as sources).  It must NOT enter V: a matched pixel with zero residual
    (δ = 0, mask = 1) would otherwise still produce a non-zero update.
  * c → update is bias-free, no LayerNorm on the V path, no MLP  =>  δ ≡ 0 gives exactly no change (z ← z) whatever the mask, and
    for fixed z and mask the update is linear in δ:  z ← z + A(z, mask)·δ
  * ALL tokens are queries and get updated (camera / register tokens gather corrections from the patches, so the decoders see a
    consistent state); as keys the 5 special tokens have match fraction 0 -> bias log(eps) ≈ −6.9, i.e. hardly used as sources
  * RoPE positions as DVLT: special tokens at (0, 0), patches at (y+1, x+1)
  * random init (DVLT-style trunc-normal 0.02 for projections, W_o = 0)

incr=True (incremental form, prop_v6): every attention adds its result to the original correction tokens, and the global attention
  reads the correction tokens directly (parallel instead of serial):
    a₁ = c + Attn_frame(V = W_v1 · c),     a₂ = a₁ + Attn_global(V = W_v2 · c),     z ← z + W_o · a₂
  (same Q / K / key bias; still bias-free on the V path => δ = 0 gives z' = z exactly and the update is linear in δ)

corr layout (S,H,W,8) = [δo(3), δdir(3), δd(1), has_match(1)] as ray_residual.ray_correction.pixel_correction; it is multiplied by
the buffer `in_scale` (7,) before the embedding (default ones; set it to bring δo/δdir/δd to comparable magnitude).
"""
import math

import torch
import torch.nn.functional as F
from torch import nn

from dvlt.model_components.layers.rope import PositionGetter, RotaryPositionEmbedding2D


class CleanAttention(nn.Module):
    """multi-head attention whose Q, K come from the state z and whose V comes from a separate (correction) stream"""

    def __init__(self, dim=768, heads=12, rope=None):
        super().__init__()
        self.h, self.hd = heads, dim // heads
        self.norm = nn.LayerNorm(dim)                         # on z only (Q/K side)
        self.qk = nn.Linear(dim, 2 * dim, bias=True)
        self.q_norm = nn.LayerNorm(self.hd)
        self.k_norm = nn.LayerNorm(self.hd)
        self.v = nn.Linear(dim, dim, bias=False)              # V path: no bias, no norm
        self.rope = rope

    def forward(self, z, val, key_bias, pos=None):
        """z, val (B,N,C); key_bias (B,N) additive logit bias per key; pos (B,N,2) for RoPE or None -> (B,N,C)"""
        B, N, C = z.shape
        q, k = self.qk(self.norm(z)).reshape(B, N, 2, self.h, self.hd).permute(2, 0, 3, 1, 4)
        q, k = self.q_norm(q).to(val.dtype), self.k_norm(k).to(val.dtype)
        if self.rope is not None:
            q, k = self.rope(q, pos), self.rope(k, pos)
        v = self.v(val).reshape(B, N, self.h, self.hd).transpose(1, 2)
        bias = key_bias[:, None, None, :].to(q.dtype).expand(B, self.h, N, N)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        return out.transpose(1, 2).reshape(B, N, C)


class CorrectionPropagator(nn.Module):
    def __init__(self, dim=768, heads=12, in_ch=7, patch=14, patch_start=5, eps=1e-3, incr=False):
        super().__init__()
        self.incr = incr
        self.patch, self.patch_start, self.eps = patch, patch_start, eps
        self.embed = nn.Conv2d(in_ch, dim, patch, stride=patch, bias=False)
        self.rope = RotaryPositionEmbedding2D(frequency=100)   # same as DVLT
        self.pos = PositionGetter()
        self.frame_attn = CleanAttention(dim, heads, rope=self.rope)
        self.global_attn = CleanAttention(dim, heads, rope=None)
        self.out = nn.Linear(dim, dim, bias=False)
        self.register_buffer("in_scale", torch.ones(in_ch))
        self.apply(self._init)
        nn.init.zeros_(self.out.weight)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Conv2d)):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, z, corr):
        """z (S,T,C) DVLT state (T = patch_start + Hp·Wp), corr (S,H,W,8) -> z' (S,T,C), info"""
        S, T, C = z.shape
        H, W = corr.shape[1:3]
        Hp, Wp = H // self.patch, W // self.patch
        assert T == self.patch_start + Hp * Wp, (T, Hp, Wp)
        x = (corr[..., :7] * self.in_scale).to(z.dtype)                                  # δ only; mask goes to the key bias
        cp = self.embed(x.permute(0, 3, 1, 2)).flatten(2).transpose(1, 2)                 # (S, N, C) patch correction tokens
        c = torch.cat([cp.new_zeros(S, self.patch_start, C), cp], 1)                       # special tokens: zero correction
        frac = F.avg_pool2d(corr[..., 7][:, None].float(), self.patch).flatten(1)         # (S, N) match fraction per patch
        kb = torch.log(torch.cat([frac.new_zeros(S, self.patch_start), frac], 1) + self.eps)
        pos = self.pos(S, Hp, Wp, z.device) + 1                                           # as DVLT: patches (y+1, x+1),
        pos = torch.cat([pos.new_zeros(S, self.patch_start, 2), pos], 1)                  # special tokens (0, 0)
        a1 = self.frame_attn(z, c, kb, pos)                                               # within each frame, all tokens
        if self.incr:                                                                     # incremental: c + frame + global(c)
            a1 = c + a1
            a2 = a1.reshape(1, S * T, C) + self.global_attn(z.reshape(1, S * T, C), c.reshape(1, S * T, C), kb.reshape(1, -1))
        else:
            a2 = self.global_attn(z.reshape(1, S * T, C), a1.reshape(1, S * T, C), kb.reshape(1, -1))
        dz = self.out(a2).reshape(S, T, C)
        return z + dz, dict(dz_rel=float(dz.norm() / z.norm().clamp_min(1e-12)), match_frac=float(frac.mean()),
                            dz_special_rel=float(dz[:, :self.patch_start].norm() / dz.norm().clamp_min(1e-12)))
