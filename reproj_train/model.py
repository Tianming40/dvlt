"""Residual-driven stationary DVLT loop (stage-4 training; design in reproj_loop/README.md "LoRA training - agreed structure").

One call:  z_{k+1} = RMS( M_θ( z_k + U_θ(z_k, h(z_k)) ) )
  * geometry of a state z = DVLT depth (per pixel) + DVLT CAMERA HEAD (per frame: centre T, rotation q, fov) ("head + depth")
  * residual E = robust reprojection energy of the matches with that geometry
  * h = geometry-level gradients of E (inputs only, no second order): ∂E/∂log d per pixel -> the patch token owning the pixels,
        ∂E/∂pose_enc per frame -> the frame's camera token
  * U_θ v1 ("mlp"): two zero-initialised MLPs (patch tokens / camera token), register tokens untouched
  * U_θ v2 ("xattn", train v2): residual TOKENS (patch: 196 summed ∂E/∂log d, camera: 9 summed ∂E/∂pose_enc; signed-log
        compressed, bias-free embeddings) + ONE global cross-attention layer: q = W_q LN(z) for all state tokens, k = W_k[LN(z_pos), e],
        v = W_v e (residual only, bias-free), W_o zero-init and bias-free  ->  no residual  =>  Δz = 0 exactly
  * M_θ: DVLT loop block with learnable CONSTANT gates (stage-3 StationaryLoop, init depth_scale(0.5,0.5)) + LoRA on the GLOBAL
        attention (qkv, proj); RMS normalisation of the whole state after every call (target = RMS of DVLT@16)
"""
import math
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from residual_opt.train_stationary import StationaryLoop  # noqa: E402
from dvlt.common.rotation import quat_to_mat  # noqa: E402

PS = 14


# ----------------------------------------------------------------------------- LoRA
class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank=8, alpha=8.0):
        super().__init__()
        self.base = base
        self.A = nn.Parameter(torch.randn(rank, base.in_features) / math.sqrt(base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, rank))
        self.scale = alpha / rank

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(x, self.A), self.B) * self.scale


def add_lora(attn, rank=8):
    attn.qkv = LoRALinear(attn.qkv, rank)
    attn.proj = LoRALinear(attn.proj, rank)
    return [attn.qkv.A, attn.qkv.B, attn.proj.A, attn.proj.B]


# ----------------------------------------------------------------------------- geometry "camera head + depth"
def head_cameras(pose, H, W):
    """pose (S,9) = [T(3) | quat xyzw (4) | fov_h, fov_w] -> R c2w (S,3,3), c (S,3), fx (S,), fy (S,); principal point = centre"""
    R = quat_to_mat(F.normalize(pose[:, 3:7], dim=-1))
    fh = pose[:, 7].clamp(1e-3, math.pi - 1e-3); fw = pose[:, 8].clamp(1e-3, math.pi - 1e-3)
    return R, pose[:, :3], (W / 2) / torch.tan(fw / 2), (H / 2) / torch.tan(fh / 2)


def huber(m, delta=2.0):
    return torch.where(m < delta, 0.5 * m ** 2, delta * (m - 0.5 * delta))


def reproj_residual(d, pose, mt, H, W, tau_rel=0.01, r_max=50.0):
    """d (S,H,W), pose (S,9) (may require grad); mt: dict src (n,) flat pixel index, tgt (n,) frame, u (n,2) corner px.
    returns r (n,2) px, valid (n,) bool.  X = c_a + d_a R_a K_a^-1 x~ ;  r = K_b pi(R_b^T (X - c_b)) - u"""
    R, c, fx, fy = head_cameras(pose, H, W)
    src, tgt, u = mt["src"], mt["tgt"], mt["u"]
    fs, pix = src // (H * W), src % (H * W)
    x, y = (pix % W).float() + 0.5, (pix // W).float() + 0.5
    z = d.reshape(-1)[src]
    Xc = torch.stack([(x - W / 2) / fx[fs] * z, (y - H / 2) / fy[fs] * z, z], -1)
    X = torch.einsum("nij,nj->ni", R[fs], Xc) + c[fs]
    q = torch.einsum("nji,nj->ni", R[tgt], X - c[tgt])
    tau = tau_rel * d.detach().median()
    v = q[:, 2] > tau
    qz = torch.where(v, q[:, 2], torch.ones_like(q[:, 2]))
    r = torch.stack([fx[tgt] * q[:, 0] / qz + W / 2, fy[tgt] * q[:, 1] / qz + H / 2], -1) - u
    v = v & (r.detach().norm(dim=-1) < r_max)
    return torch.where(v[:, None], r, torch.zeros_like(r)), v


def residual_energy(d, pose, mt, H, W, sigma=1.0):
    r, v = reproj_residual(d, pose, mt, H, W)
    e = huber(r.norm(dim=-1) / sigma)
    return e[v].mean() if v.any() else e.sum() * 0, r, v


def residual_features(d, pose, mt, H, W, use=True):
    """h at the current geometry (no graph): patch features (S, Np, 196+2), camera features (S, 9+2), stats"""
    S = d.shape[0]
    gh, gw = H // PS, W // PS
    if not use or mt is None:
        return torch.zeros(S, gh * gw, PS * PS + 2, device=d.device), torch.zeros(S, 11, device=d.device), {}
    with torch.enable_grad(), torch.autocast("cuda", enabled=False):
        dl = d.detach().float().clamp_min(1e-6).requires_grad_(True)
        pl = pose.detach().float().requires_grad_(True)
        E, r, v = residual_energy(dl, pl, mt, H, W)
        gd, gp = torch.autograd.grad(E, (dl, pl))
    gl = (gd * dl.detach())                                            # dE/dlog d: scene-scale invariant
    gp = gp.clone(); gp[:, :3] = gp[:, :3] * dl.detach().median()      # translation gradient x scene scale
    blk = gl.reshape(S, gh, PS, gw, PS).permute(0, 1, 3, 2, 4).reshape(S, gh * gw, PS * PS)
    nb = blk.norm(dim=-1, keepdim=True)
    logE = torch.log(E.detach().clamp_min(1e-6))
    fp = torch.cat([blk / nb.clamp_min(1e-12), torch.log(nb.clamp_min(1e-12)) - torch.log(nb.mean().clamp_min(1e-12)),
                    logE.expand(S, gh * gw, 1)], -1)
    nc = gp.norm(dim=-1, keepdim=True)
    fc = torch.cat([gp / nc.clamp_min(1e-12), torch.log(nc.clamp_min(1e-12)) - torch.log(nc.mean().clamp_min(1e-12)),
                    logE.expand(S, 1)], -1)
    return fp, fc, dict(E=float(E), res_med=float(r[v].norm(dim=-1).median()) if v.any() else float("nan"),
                        valid=float(v.float().mean()))


def residual_inputs_v2(d, pose, mt, H, W, use=True):
    """train v2 inputs (no graph): patch values g~ (S, Np, 196), camera values h~ (S, 9), stats.
    g = d(Σ_matches ρ)/d log d (SUM over matches -> independent of their number; several matches of a pixel add up),
    h = d(Σρ)/d pose_enc with the translation part x median depth;  both compressed sign(x)·log(1+|x|), magnitude kept."""
    S = d.shape[0]
    gh, gw = H // PS, W // PS
    if not use or mt is None:
        return torch.zeros(S, gh * gw, PS * PS, device=d.device), torch.zeros(S, 9, device=d.device), {}
    with torch.enable_grad(), torch.autocast("cuda", enabled=False):
        dl = d.detach().float().clamp_min(1e-6).requires_grad_(True)
        pl = pose.detach().float().requires_grad_(True)
        r, v = reproj_residual(dl, pl, mt, H, W)
        e = huber(r.norm(dim=-1))
        Esum = e[v].sum()
        gd, gp = torch.autograd.grad(Esum, (dl, pl))
    comp = lambda t: torch.sign(t) * torch.log1p(t.abs())
    gl = gd * dl.detach()
    gp = gp.clone(); gp[:, :3] = gp[:, :3] * dl.detach().median()
    blk = gl.reshape(S, gh, PS, gw, PS).permute(0, 1, 3, 2, 4).reshape(S, gh * gw, PS * PS)
    n = int(v.sum())
    return comp(blk), comp(gp), dict(E=float(Esum) / max(n, 1), res_med=float(r[v].norm(dim=-1).median()) if n else float("nan"),
                                      valid=float(v.float().mean()))


class CrossAttnUpdater(nn.Module):
    """train v2 U: global cross-attention from all state tokens (queries) to residual tokens (keys = [state at the same position,
    residual], values = residual only).  All linear maps that touch the values or the output are bias-free and W_o is zero-init,
    so a zero residual gives exactly Δz = 0 for any state."""

    def __init__(self, d=768, heads=12):
        super().__init__()
        self.h, self.dh = heads, d // heads
        self.We = nn.Linear(PS * PS, d, bias=False)
        self.Wc = nn.Linear(9, d, bias=False)
        self.ln_q, self.ln_k = nn.LayerNorm(d), nn.LayerNorm(d)
        self.Wq = nn.Linear(d, d)
        self.Wk = nn.Linear(2 * d, d)
        self.Wv = nn.Linear(d, d, bias=False)
        self.Wo = nn.Linear(d, d, bias=False)
        nn.init.zeros_(self.Wo.weight)

    def forward(self, x, gp, hc, pstart):
        S, T, C = x.shape
        e = torch.cat([self.Wc(hc.to(x.dtype))[:, None], self.We(gp.to(x.dtype))], 1)            # (S, 1+Np, C) residual tokens
        zpos = torch.cat([x[:, :1], x[:, pstart:]], 1)                                          # state tokens at those positions
        q = self.Wq(self.ln_q(x)).reshape(1, S * T, self.h, self.dh).transpose(1, 2)
        k = self.Wk(torch.cat([self.ln_k(zpos), e], -1)).reshape(1, -1, self.h, self.dh).transpose(1, 2)
        v = self.Wv(e).reshape(1, -1, self.h, self.dh).transpose(1, 2)
        o = F.scaled_dot_product_attention(q, k, v)                                             # global over all frames, no PE
        return self.Wo(o.transpose(1, 2).reshape(S, T, C))


# ----------------------------------------------------------------------------- update module U
class Updater(nn.Module):
    def __init__(self, d=768, hp=512, hc=256):
        super().__init__()
        self.ln_p, self.ln_c = nn.LayerNorm(d), nn.LayerNorm(d)
        self.p1, self.p2 = nn.Linear(d + PS * PS + 2, hp), nn.Linear(hp, d)
        self.c1, self.c2 = nn.Linear(d + 11, hc), nn.Linear(hc, d)
        for l in (self.p2, self.c2):
            nn.init.zeros_(l.weight); nn.init.zeros_(l.bias)

    def forward(self, x, fp, fc, pstart):
        """x (S, T, C) state; returns delta (S, T, C): camera token <- c-branch, patch tokens <- p-branch, registers 0"""
        dp = self.p2(F.gelu(self.p1(torch.cat([self.ln_p(x[:, pstart:]), fp.to(x.dtype)], -1))))
        dc = self.c2(F.gelu(self.c1(torch.cat([self.ln_c(x[:, 0]), fc.to(x.dtype)], -1))))
        return torch.cat([dc[:, None], torch.zeros_like(x[:, 1:pstart]), dp], 1)


def trust_region(dz, zn, beta, eps=1e-12):
    """smooth per-token trust region: |Δz_t| = β_t |z_t| tanh(ρ_t/β_t), direction kept, Δz = 0 -> 0.
    ρ_t = |Δz_t| / |z_t| (RMS over channels).  eps INSIDE the sqrt: d sqrt(u)/du is infinite at u = 0 and Δz = 0 exactly at init
    (W_o = 0) -> without it the gradient is 0 * inf = NaN."""
    ratio = (dz.float().pow(2).mean(-1) + eps).sqrt() / zn
    r = ratio / beta
    f = torch.where(r < 1e-4, torch.ones_like(r), torch.tanh(r) / r.clamp_min(1e-4))                    # tanh(r)/r -> 1 at 0
    return dz * f[..., None].to(dz.dtype), ratio, r


# ----------------------------------------------------------------------------- the loop
class ResidualLoop(nn.Module):
    def __init__(self, m, lora_rank=8, target_rms=None, u_type="mlp", residual="geo", feat_cfg=None, dz_clip=0.0,
                 dz_mode="hard", dz_learn=False, dz_max=1.0):
        super().__init__()
        self.m = m
        # train v3 stabilisers (defaults = v2): per-token clamp |Δz| <= dz_clip * |z| (0 = off); fixed input scales (patch, camera)
        self.dz_clip = dz_clip
        # dz_mode "hard": Δz_t <- Δz_t min(1, β/ρ_t);  "tanh": |Δz_t| = β|z_t| tanh(ρ_t/β), direction kept (smooth trust region),
        # ρ_t = |Δz_t|/|z_t| per token.  dz_learn: β per token type (camera, registers, patches) = dz_max sigmoid(θ), init dz_clip
        self.dz_mode, self.dz_max = dz_mode, dz_max
        if dz_learn and dz_clip > 0:
            self.dz_theta = nn.Parameter(torch.full((3,), math.log(dz_clip / (dz_max - dz_clip))))
        else:
            self.dz_theta = None
        self.register_buffer("in_scale", torch.ones(2), persistent=False)
        self.dz_log = {}
        self.residual, self.feat_cfg = residual, feat_cfg or {}      # "geo" | "feat" | "geo+feat" (feat_residual.py; v2 inputs only)
        assert residual == "geo" or u_type == "xattn"
        self.stat = StationaryLoop(m, use_r=False)                    # learnable constant gates g_frame / g_global
        self.stat.target_rms = target_rms
        self.lora = add_lora(m.recurrent_blocks[0].global_attn.attn, lora_rank) if lora_rank > 0 else []
        self.u_type = u_type
        self.U = CrossAttnUpdater(768) if u_type == "xattn" else Updater(m.embed_dim if hasattr(m, "embed_dim") else 768)
        self.pstart = m.patch_start_idx

    def param_groups(self, lr, lr_gates, lr_u=None):
        """lr_u None: the v1/v2 two-group layout (U and LoRA share lr; keeps old optimizer states loadable); a learnable β joins
        the gate group (appended last -> old checkpoints keep their parameter order)"""
        g = [dict(params=[self.stat.g_frame, self.stat.g_global] + ([self.dz_theta] if self.dz_theta is not None else []),
                  lr=lr_gates, weight_decay=0.0)]
        if lr_u is None:
            return g + [dict(params=list(self.U.parameters()) + list(self.lora), lr=lr, weight_decay=0.01)]
        return g + [dict(params=list(self.U.parameters()), lr=lr_u, weight_decay=0.01),
                    dict(params=list(self.lora), lr=lr, weight_decay=0.01)]

    def features(self, d, pose, mt, H, W, use=True):
        """inputs of U at the current geometry: v1 -> residual_features, v2 -> residual_inputs_v2 (or the feature residual)"""
        if self.residual != "geo":
            from reproj_train.feat_residual import residual_inputs_feat
            fp, fc, st = residual_inputs_feat(d, pose, mt, H, W, use=use, mode=self.residual, **self.feat_cfg)
            return fp / self.in_scale[0], fc / self.in_scale[1], st
        if self.u_type == "xattn":
            fp, fc, st = residual_inputs_v2(d, pose, mt, H, W, use=use)
            return fp / self.in_scale[0], fc / self.in_scale[1], st
        return (residual_inputs_v2 if self.u_type == "xattn" else residual_features)(d, pose, mt, H, W, use=use)

    def step(self, x, fp, fc, rope, S):
        dz = self.U(x, fp, fc, self.pstart)
        zn = x.float().pow(2).mean(-1).sqrt().clamp_min(1e-8).detach()                                      # (S, T)
        if self.dz_clip > 0 and self.dz_mode == "tanh":
            beta = self.beta_tokens(x.shape[1], x.device)                                                   # (T,)
            dz, ratio, r = trust_region(dz, zn, beta)
            ratio = ratio.detach()
            self.dz_log = dict(ratio_med=ratio[:, self.pstart:].median(), clipped=(r.detach() > 1).float().mean(),
                               beta=beta.detach()[[0, 1, -1]] if self.dz_theta is not None else beta.detach()[:1])
        else:
            ratio = dz.detach().float().pow(2).mean(-1).sqrt() / zn
            if self.dz_clip > 0:
                sc = (self.dz_clip / ratio.clamp_min(1e-12)).clamp(max=1.0)                               # per-token, no grad
                dz = dz * sc[..., None].to(dz.dtype)
            self.dz_log = dict(ratio_med=ratio[:, self.pstart:].median(),
                               clipped=(ratio > self.dz_clip).float().mean() if self.dz_clip > 0 else torch.zeros((), device=x.device))
        self.dz_log["cam_med"] = ratio[:, 0].median()                        # ratio = |Δz|/|z| BEFORE the clamp, per token
        self.dz_log["patch_max"] = ratio[:, self.pstart:].max()
        x = x + dz
        return self.stat.call(x, x, rope, 1, S).float()

    def beta_tokens(self, T, dev):
        """β per token: learnable per type (camera | registers | patches) or the constant dz_clip"""
        if self.dz_theta is None:
            return torch.full((T,), self.dz_clip, device=dev)
        b = self.dz_max * torch.sigmoid(self.dz_theta)
        return torch.cat([b[:1], b[1:2].expand(self.pstart - 1), b[2:].expand(T - self.pstart)])

    def decode(self, x, rope, H, W, chunk=4):
        """-> depth (S,H,W), pose_enc (S,9)"""
        ds, ps = [], []
        S = x.shape[0]
        for j in range(0, S, chunk):
            pr = self.m._decode(x[j:j + chunk], H, W, 1, len(x[j:j + chunk]), rope[j:j + chunk])
            ds.append(pr["depth"][0, ..., 0].float()); ps.append(pr["pose_enc"][0].float())
        return torch.cat(ds), torch.cat(ps)


# ----------------------------------------------------------------------------- GT matches, loss, metrics
def gt_matches(gd, K, c2w, n_per_pair, gen, rel_tol=0.05):
    """GT correspondences for all ordered frame pairs: valid-depth pixels of a, back-projected with GT depth / pose, projected into
    b, kept if inside b and consistent with b's GT depth (occlusion test).  gd (S,H,W) m, K (3,3) corner convention, c2w (S,4,4)."""
    S, H, W = gd.shape
    Kinv = torch.linalg.inv(K)
    srcs, tgts, us = [], [], []
    for a in range(S):
        va = (gd[a] > 0).reshape(-1).nonzero()[:, 0]
        if len(va) == 0:
            continue
        for b in range(S):
            if a == b:
                continue
            pix = va[torch.randint(len(va), (min(n_per_pair * 2, len(va)),), generator=gen, device=gd.device)]
            x, y = (pix % W).float() + 0.5, (pix // W).float() + 0.5
            z = gd[a].reshape(-1)[pix]
            Xc = (torch.stack([x, y, torch.ones_like(x)], -1) @ Kinv.T) * z[:, None]
            Xw = Xc @ c2w[a, :3, :3].T + c2w[a, :3, 3]
            q = (Xw - c2w[b, :3, 3]) @ c2w[b, :3, :3]
            ok = q[:, 2] > 1e-3
            uv = (q @ K.T)[:, :2] / q[:, 2:].clamp_min(1e-3)
            ok &= (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
            ix, iy = uv[:, 0].clamp(0, W - 1).long(), uv[:, 1].clamp(0, H - 1).long()
            db = gd[b, iy, ix]
            ok &= (db > 0) & ((q[:, 2] - db).abs() < rel_tol * db)
            idx = ok.nonzero()[:, 0][:n_per_pair]
            srcs.append(a * H * W + pix[idx]); tgts.append(torch.full_like(idx, b)); us.append(uv[idx])
    return dict(src=torch.cat(srcs), tgt=torch.cat(tgts), u=torch.cat(us))


def umeyama(p, g):
    """similarity aligning p -> g (both (S,3)), no grad"""
    mp, mg = p.mean(0), g.mean(0)
    P_, G_ = p - mp, g - mg
    U, Dg, Vt = torch.linalg.svd(G_.T @ P_ / len(p))
    Sg = torch.eye(3, device=p.device, dtype=p.dtype)
    if torch.det(U) * torch.det(Vt) < 0:
        Sg[2, 2] = -1
    R = U @ Sg @ Vt
    s = (Dg * Sg.diagonal()).sum() / ((P_ ** 2).sum() / len(p)).clamp_min(1e-12)
    return s, R, mg - s * R @ mp


def gt_loss(d, pose, gt, H, W, w_rot=1.0, w_t=1.0, w_f=0.5):
    """depth: scale-aligned log-depth L1 on valid GT pixels; camera head: chordal relative-rotation error, Sim3-aligned centre error
    (alignment detached, normalised by the GT trajectory radius), log-focal error."""
    gd, K, c2w = gt["depth"], gt["K"], gt["c2w"]
    m = gd > 0
    ld = torch.log(d.clamp_min(1e-6))
    s = (torch.log(gd[m]) - ld[m]).median().detach()
    l_d = (ld[m] + s - torch.log(gd[m])).abs().mean()
    R, c, fx, fy = head_cameras(pose, H, W)
    Rg, cg = c2w[:, :3, :3], c2w[:, :3, 3]
    rel = lambda X: torch.einsum("aji,bjk->abik", X, X)
    l_r = (rel(R) - rel(Rg)).pow(2).sum((-1, -2)).add(1e-12).sqrt().mean()
    with torch.no_grad():
        sc, Ra, ta = umeyama(c.detach().double(), cg.double())
    ca = sc.float() * c @ Ra.float().T + ta.float()
    rad = (cg - cg.mean(0)).norm(dim=-1).mean().clamp_min(1e-6)
    l_t = (ca - cg).norm(dim=-1).mean() / rad
    l_f = (torch.log(fx) - torch.log(K[0, 0])).abs().mean() + (torch.log(fy) - torch.log(K[1, 1])).abs().mean()
    loss = l_d + w_rot * l_r + w_t * l_t + w_f * l_f
    return loss, dict(depth=float(l_d), rot=float(l_r), trans=float(l_t), focal=float(l_f))


@torch.no_grad()
def metrics(d, pose, gt, H, W):
    gd, K, c2w = gt["depth"], gt["K"], gt["c2w"]
    m = gd > 0
    s = (gd[m] / d[m]).median()
    absrel = float(((d[m] * s - gd[m]).abs() / gd[m]).mean())
    R, c, fx, fy = head_cameras(pose, H, W)
    Rg, cg = c2w[:, :3, :3].double(), c2w[:, :3, 3].double()
    sc, Ra, ta = umeyama(c.double(), cg)
    ate = float(((sc * c.double() @ Ra.T + ta - cg).norm(dim=-1).pow(2).mean().sqrt()) / (cg - cg.mean(0)).norm(dim=-1).mean())
    S = len(R)
    E = torch.einsum("aji,bjk->abik", R.double(), R.double()).transpose(-1, -2) @ torch.einsum("aji,bjk->abik", Rg, Rg)
    ang = torch.rad2deg(torch.acos(((E.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2).clamp(-1, 1)))
    rot = float(ang[~torch.eye(S, dtype=torch.bool, device=ang.device)].mean())
    focal = float(((fx / K[0, 0] - 1).abs().mean() + (fy / K[1, 1] - 1).abs().mean()) / 2)
    return dict(absrel=absrel, ate=ate, rot=rot, focal=focal)
