"""v11 = residual-driven OPTIMIZER loop on top of DVLT (design: reproj_loop/README.md "v11 design").

  Model A   original DVLT (frozen, gated), its own K-step schedule (K ∈ {8,16,24,32}) -> start state z_K
  Model B   copy of A's loop block (frame attn + global attn), FULL fine-tune; gates removed = folded at depth_scale(1,1) into
            trainable constant vectors (s_attn, s_mlp, s_out per sub-block); drop-path off
  Embed     Conv2d(3, 768, 14, stride 14, no bias), zero-init: correction map C (S,3,H,W) -> e (S,P,768), added to the PATCH tokens only
  One call  decode (frozen) -> DLT ray cameras -> C (no grad) -> e = Embed(C) -> z ← z + [B(z + e) − B(z)]   (e = 0 ⇒ Δz = 0)

Correction map, per source pixel i (closed form, all its matches; unmatched pixels = 0):
  X = o + d·dir (own decoded ray), target = rigid DLT camera b:  q = R_bᵀ(X − c_b),  r = K π(q) − u
  J_X = diag(fx, fy) (1/q_z) [[1,0,−q_x/q_z],[0,1,−q_y/q_z]] R_bᵀ ;  A_i = [d·dir, ρ t₁, ρ t₂]  (ρ = d‖dir‖, t₁ = source camera x-axis
  ⟂ ray, t₂ = d̂ × t₁)  ->  J = J_X A_i (2×3) ;  H_i = Σ w JᵀJ,  g_i = Σ w Jᵀr  (Huber IRLS weight w, valid: q_z > τ, |r| < 50)
  [Δl, Δα₁, Δα₂] = −(H_i + μ_i I)⁻¹ g_i  (μ_i = 1e-3 · mean diag H_i, clamped)
  C_c = s_c · Δ_c · log(1 + H_i,cc)   (confidence only MODULATES; s_c fixed input scales)
Loss: DVLT's own MultiTaskLoss (dvlt-large config: pmap / depth / ray / cam, normalize) on the decoded state; the camera term uses
the differentiable DLT ray cameras packed as a pose encoding (the camera head is not used)."""
import copy
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from reproj_train.model_v4 import rigid_cameras  # noqa: E402
from reproj_train.model_v7 import gt_rays  # noqa: E402

PS = 14
DELTA, RMAX = 2.0, 50.0
CMAX = (0.3, 0.05, 0.05)              # per-call clamp of (Δl, Δα₁, Δα₂)


# ----------------------------------------------------------------------------- model B
class _Sub(nn.Module):
    """DepthScaledAttentionBlock with the time gates folded into constant vectors"""

    def __init__(self, blk, t_pair):
        super().__init__()
        self.norm1, self.attn, self.ls1 = copy.deepcopy(blk.norm1), copy.deepcopy(blk.attn), copy.deepcopy(blk.ls1)
        self.norm2, self.mlp, self.ls2 = copy.deepcopy(blk.norm2), copy.deepcopy(blk.mlp), copy.deepcopy(blk.ls2)
        with torch.no_grad():
            s = blk.depth_scale(t_pair)[0].float()
        C = s.shape[0] // 3
        self.s_attn = nn.Parameter(s[:C].clone())
        self.s_mlp = nn.Parameter(s[C:2 * C].clone())
        self.s_out = nn.Parameter(s[2 * C:].clone())

    def forward(self, x, pos=None):
        x = x + self.s_attn * self.ls1(self.attn(self.norm1(x), pos=pos))
        x = x + self.s_mlp * self.ls2(self.mlp(self.norm2(x)))
        return self.s_out * x

    def gates(self):
        return [self.s_attn, self.s_mlp, self.s_out]


class LoopV11(nn.Module):
    def __init__(self, loop_block, dim=768):
        super().__init__()
        assert loop_block.frame_attn.gate_mode == "gated"
        dev = next(loop_block.parameters()).device
        t = torch.tensor([[1.0, 1.0]], device=dev)
        self.fa = _Sub(loop_block.frame_attn, t)
        self.ga = _Sub(loop_block.global_attn, t)
        self.embed = nn.Conv2d(3, dim, PS, stride=PS, bias=False)
        nn.init.zeros_(self.embed.weight)

    def block(self, x, rope, B, S):
        _, P, C = x.shape
        x = self.fa(x.reshape(B * S, P, C), pos=rope.reshape(B * S, P, 2))
        x = self.ga(x.reshape(B, S * P, C))
        return x.reshape(B * S, P, C)

    def inject(self, Cmap, pstart):
        """C (S,3,H,W) -> e (S, pstart + P, C) (zeros on camera / register tokens)"""
        e = self.embed(Cmap).flatten(2).transpose(1, 2)
        return F.pad(e, (0, 0, pstart, 0))

    def call(self, x, e, rope, S):
        """diff (default): z ← z + B(z + e) − B(z)   (e = 0 ⇒ Δz = 0);   no-diff: z ← B(z + e)   (one block pass; not stationary)"""
        if not getattr(self, "diff", True):
            return self.block(x + e.to(x.dtype), rope, 1, S)
        return x + self.block(x + e.to(x.dtype), rope, 1, S) - self.block(x, rope, 1, S)

    def param_groups(self, lr_block, lr_gates, lr_embed, wd_embed=0.01):
        gates = self.fa.gates() + self.ga.gates()
        gid = {id(p) for p in gates} | {id(self.embed.weight)}
        block = [p for p in self.parameters() if id(p) not in gid]
        return [dict(name="block", params=block, lr=lr_block, weight_decay=0.0),
                dict(name="gates", params=gates, lr=lr_gates, weight_decay=0.0),
                dict(name="embed", params=[self.embed.weight], lr=lr_embed, weight_decay=wd_embed)]


# ----------------------------------------------------------------------------- correction map
@torch.no_grad()
def correction_map(d, rays, k, R, c, mt, tau, scales=(1.0, 1.0, 1.0), mu_rel=1e-3, chunk=2_000_000, return_H=False):
    """d (S,H,W), rays (S,H,W,6), DLT cameras k (4,) R c2w (S,3,3) c (S,3); mt dict(src flat a·N+pix, tgt, u (m,2) corner px).
    -> C (S,3,H,W), info dict (raw Δ, diag H, matched mask, residual stats)"""
    S, H, W = d.shape
    N = H * W
    dirs = rays[..., :3].reshape(-1, 3).float()
    org = rays[..., 3:].reshape(-1, 3).float()
    dd = d.reshape(-1).float()
    Hm = torch.zeros(S * N, 3, 3, device=d.device)
    gm = torch.zeros(S * N, 3, device=d.device)
    n_valid, r_sum = 0, 0.0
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
                          torch.stack([z0, k[1] / qs, -k[1] * q[:, 1] / qs ** 2], -1)], -2)            # (m,2,3) d(uv)/dq
        JX = Pm @ Rb.transpose(-1, -2)                                                                    # d(uv)/dX (q = R_bᵀ(X−c_b))
        dh = di / di.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        ex = R[fs][:, :, 0]
        t1 = ex - (ex * dh).sum(-1, keepdim=True) * dh
        t1 = t1 / t1.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        t2 = torch.cross(dh, t1, dim=-1)
        rho = zi * di.norm(dim=-1)
        A = torch.stack([zi[:, None] * di, rho[:, None] * t1, rho[:, None] * t2], -1)                   # (m,3,3) columns
        J = JX @ A                                                                                        # (m,2,3)
        r = torch.where(ok[:, None], r, torch.zeros_like(r))
        J = torch.where(ok[:, None, None], J, torch.zeros_like(J))
        Hm.index_add_(0, src, w[:, None, None] * J.transpose(-1, -2) @ J)
        gm.index_add_(0, src, w[:, None] * (J.transpose(-1, -2) @ r[..., None])[..., 0])
        n_valid += int(ok.sum()); r_sum += float((mm * ok).sum())
    dg = Hm.diagonal(dim1=-2, dim2=-1)
    matched = dg[:, 0] > 0
    delta = torch.zeros(S * N, 3, device=d.device)
    if matched.any():
        Hs, gs, ds = Hm[matched], gm[matched], dg[matched]
        mu = mu_rel * ds.mean(-1) + 1e-9
        Hs = Hs + torch.diag_embed(mu[:, None].expand(-1, 3) + 1e-6 * ds)
        sol = -torch.linalg.solve(Hs.double(), gs.double()[..., None])[..., 0].float()
        sol = torch.where(torch.isfinite(sol), sol, torch.zeros_like(sol))
        delta[matched] = torch.max(torch.min(sol, sol.new_tensor(CMAX)), -sol.new_tensor(CMAX))
    sc = torch.tensor(scales, device=d.device)
    Cm = delta * torch.log1p(dg) * sc
    Cm = Cm.reshape(S, H, W, 3).permute(0, 3, 1, 2).contiguous()
    info = dict(matched=matched.reshape(S, H, W), delta=delta.reshape(S, H, W, 3), logH=torch.log1p(dg).reshape(S, H, W, 3),
                n_valid=n_valid, r_mean=r_sum / max(n_valid, 1))
    if return_H:
        info["H"] = Hm.reshape(S, H, W, 3, 3)           # undamped Σ w JᵀJ in the A-basis (pixel² per unit Δ)
    return Cm, info


# ----------------------------------------------------------------------------- DVLT original loss
def make_loss():
    from dvlt.model_components.loss import CameraLoss, DepthLoss, PointLoss, RayLoss
    from dvlt.model_components.loss.base import MultiTaskLoss
    return MultiTaskLoss(dict(
        pmap=dict(loss_class=PointLoss, weight=1.0, kwargs=dict(grad_loss=None, disable_conf=True)),
        depth=dict(loss_class=DepthLoss, weight=1.0, kwargs=dict(grad_loss="edge", disable_conf=True)),
        ray=dict(loss_class=RayLoss, weight=1.0, kwargs={}),
        cam=dict(loss_class=CameraLoss, weight=1.0, kwargs={})), skip_missing=False, normalize=True)


@torch.no_grad()
def gt_batch(gt, image):
    """our clip -> DVLT batch dict (B = 1); poses already relative to frame 0; ScanNet = real (is_synthetic False)"""
    from dvlt.common.constants import DataField as DF
    gd, K, c2w = gt["depth"], gt["K"], gt["c2w"]
    S, H, W = gd.shape
    r, _, valid = gt_rays(gt)
    X = r[..., 3:] + r[..., :3] * gd[..., None]
    return {DF.IMAGES: image.reshape(1, S, 3, H, W), DF.DEPTHS: gd[None], DF.EXTRINSICS_C2W: c2w[None].float(),
            DF.INTRINSICS: K[None, None].expand(1, S, 3, 3).float(), DF.WORLD_POINTS: X[None], DF.WORLD_RAYS: r[None],
            DF.POINT_MASKS: valid[None], DF.IS_SYNTHETIC: torch.zeros(1, dtype=torch.bool, device=gd.device)}


def dlt_pose_enc(rays, H, W):
    """differentiable DLT ray cameras -> pose encoding (1,S,9) [c | quat | fov_h, fov_w] (c2w), + cameras"""
    from dvlt.model_components.pose_encoding import extri_intri_to_pose_enc
    k, R, c = rigid_cameras(rays)
    S = R.shape[0]
    ext = torch.cat([R, c[:, :, None]], -1)
    Km = torch.zeros(S, 3, 3, device=rays.device)
    Km[:, 0, 0], Km[:, 1, 1], Km[:, 0, 2], Km[:, 1, 2], Km[:, 2, 2] = k[0], k[1], k[2], k[3], 1.0
    return extri_intri_to_pose_enc(ext, Km, (H, W))[None], (k, R, c)


def dvlt_loss(LOSS, d, rays, batch):
    """d (S,H,W), rays (S,H,W,6) float, with grad -> total, parts dict (floats)"""
    S, H, W = d.shape
    pe, _ = dlt_pose_enc(rays, H, W)
    ones = torch.ones(1, S, H, W, device=d.device)
    pred = dict(world_points=(rays[..., 3:] + rays[..., :3] * d[..., None])[None], world_points_conf=ones,
                depth=d[None, ..., None], depth_conf=ones, rays=rays[None], pose_enc=pe)
    total, pbar, tr = LOSS(pred, batch)
    parts = {kk: float(v) for kk, v in pbar.items()}
    for kk in ("cam_loss_T", "cam_loss_R", "cam_loss_fl"):
        if kk in tr:
            parts[kk] = float(tr[kk])
    return total, parts
