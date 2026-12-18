"""reproj_train v4 (design: reproj_loop/README.md "U_θ design proposal v4").

One call:  z_{k+1} = RMS( M_θ( z_k + Δz ) ),   Δz = trust_region( −P_θ(z_k) ĝ_k )
  * geometry of a state = depth head + ONE rigid camera per frame fitted to the decoded rays (differentiable DLT -> RQ, shared
    intrinsics, centre = mean ray origin); the camera head / camera token play no role (they were a shortcut in v2)
  * E_in = Σ Huber(|r|) over the INPUT matches;  g = ∂E_in/∂z pulled back through the frozen decoder (vector-Jacobian products per
    frame chunk) -> (S, T, 768), split into the two paths  g = g_d (through the depth head) + g_r (through the ray head, i.e. the
    camera fit);  each normalised x̂ = x / (RMS_frame,patches(x) + s0_x);  camera / register tokens: no gradient, no update
  * P_θ ≈ token-space H⁻¹, two parallel branches, both linear in ĝ for a fixed state, no bias on the gradient path (ĝ = 0 => Δz = 0):
      local   (diagonal):  W_bᵀ ( softplus(W_a [LN z_i, n_i, |ĝ_d,i|, |ĝ_r,i|] + b_a) ⊙ W_b ĝ_i ) on the TOTAL ĝ -> symmetric PSD ->
                           descent direction; the split only enters the gain
      coupling (off-diag): frame attention on the CAMERA part (h1 = A_f W_v1 ĝ_r, "shared camera of a frame") -> global attention on
                           the DEPTH part (h2 = A_g W_v2 (ĝ_d + h1), "same 3-D point across frames"); Q, K from the STATE (init from
                           the DVLT loop block), V from the gradients; out = W_o1 h1 + W_o2 h2 (zero-init)
  * M_θ = DVLT loop block, learnable constant gates + LoRA on the global attention; RMS normalisation after every call
"""
import copy
import math
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from residual_opt.train_stationary import StationaryLoop  # noqa: E402
from reproj_train.model import PS, add_lora, huber, trust_region, umeyama  # noqa: E402


# ----------------------------------------------------------------------------- geometry: rays -> rigid cameras
def rigid_cameras(rays):
    """differentiable rigid cameras fitted to the rays (= evaluate.rigid_cameras / token_ba_v6): DLT normal matrix over all pixels
    -> eigh -> RQ; intrinsics shared over the frames (mean); centre = mean ray origin.
    rays (S,H,W,6) [direction | origin] -> k (4,) = (fx, fy, cx, cy) corner-convention px, R c2w (S,3,3), c (S,3)"""
    Sf, H, W = rays.shape[:3]
    yy, xx = torch.meshgrid(torch.arange(H, device=rays.device) + 0.5, torch.arange(W, device=rays.device) + 0.5, indexing="ij")
    d = rays[..., :3].reshape(Sf, -1, 3).double(); d = d / d.norm(dim=-1, keepdim=True)
    un, vn = (xx.reshape(-1) * 2 / W - 1).double(), (yy.reshape(-1) * 2 / H - 1).double()
    DD = torch.einsum("sni,snj->sij", d, d)
    DU = torch.einsum("n,sni,snj->sij", un, d, d); DV = torch.einsum("n,sni,snj->sij", vn, d, d)
    DW = torch.einsum("n,sni,snj->sij", un ** 2 + vn ** 2, d, d)
    Z = torch.zeros_like(DD)
    MtM = torch.cat([torch.cat([DD, Z, -DU], -1), torch.cat([Z, DD, -DV], -1), torch.cat([-DU, -DV, DW], -1)], -2)
    V = torch.linalg.eigh(MtM)[1][..., 0].reshape(Sf, 3, 3)
    T = torch.tensor([[W / 2, 0, W / 2], [0, H / 2, H / 2], [0, 0, 1.0]], device=rays.device, dtype=torch.float64)
    A = T @ V
    A = A * torch.sign(torch.einsum("sj,snj->sn", A[:, 2], d).median(1).values)[:, None, None].detach()
    q, r = torch.linalg.qr(A.flip(-2).transpose(-1, -2))
    K = r.transpose(-1, -2).flip(-2).flip(-1); Rt = q.transpose(-1, -2).flip(-2)
    Dg = torch.sign(torch.diagonal(K, dim1=-2, dim2=-1)).detach()
    K = K * Dg[:, None, :]; Rt = Dg[:, :, None] * Rt
    Rt = Rt * torch.sign(torch.linalg.det(Rt)).detach()[:, None, None]
    K = K / K[:, 2:3, 2:3]
    k = torch.stack([K[:, 0, 0], K[:, 1, 1], K[:, 0, 2], K[:, 1, 2]], -1).mean(0)
    return k.float(), Rt.transpose(-1, -2).float(), rays[..., 3:].reshape(Sf, -1, 3).mean(1).float()


def reproj_residual_cams(d, k, R, c, mt, H, W, tau_rel=0.01, r_max=50.0):
    """reprojection residual with fitted pinhole cameras: X = c_a + R_a [(x−cx)/fx z, (y−cy)/fy z, z],  q = R_bᵀ(X − c_b),
    r = (fx qx/qz + cx, fy qy/qz + cy) − u.  Excluded (r = 0): q_z ≤ tau_rel·median(d) or |r| > r_max (detached tests)."""
    fx, fy, cx, cy = k[0], k[1], k[2], k[3]
    src, tgt, u = mt["src"], mt["tgt"], mt["u"]
    fs, pix = src // (H * W), src % (H * W)
    x, y = (pix % W).float() + 0.5, (pix // W).float() + 0.5
    z = d.reshape(-1)[src]
    Xc = torch.stack([(x - cx) / fx * z, (y - cy) / fy * z, z], -1)
    X = torch.einsum("nij,nj->ni", R[fs], Xc) + c[fs]
    q = torch.einsum("nji,nj->ni", R[tgt], X - c[tgt])
    v = q[:, 2].detach() > tau_rel * d.detach().median()
    qz = torch.where(v, q[:, 2], torch.ones_like(q[:, 2]))
    r = torch.stack([fx * q[:, 0] / qz + cx, fy * q[:, 1] / qz + cy], -1) - u
    v = v & (r.detach().norm(dim=-1) < r_max)
    return torch.where(v[:, None], r, torch.zeros_like(r)), v


def energy(d, rays, mt, H, W, reduce="sum"):
    k, R, c = rigid_cameras(rays)
    r, v = reproj_residual_cams(d, k, R, c, mt, H, W)
    e = huber(r.norm(dim=-1))[v]
    if len(e) == 0:
        return d.sum() * 0, r, v
    return (e.sum() if reduce == "sum" else e.mean()), r, v


def gt_loss_cams(d, k, R, c, gt, w_rot=1.0, w_t=1.0, w_f=0.5):
    """as model.gt_loss but with the ray-fitted cameras (k shared intrinsics, R c2w, c centres)"""
    gd, K, c2w = gt["depth"], gt["K"], gt["c2w"]
    m = gd > 0
    ld = torch.log(d.clamp_min(1e-6))
    s = (torch.log(gd[m]) - ld[m]).median().detach()
    l_d = (ld[m] + s - torch.log(gd[m])).abs().mean()
    Rg, cg = c2w[:, :3, :3], c2w[:, :3, 3]
    rel = lambda X: torch.einsum("aji,bjk->abik", X, X)
    l_r = (rel(R) - rel(Rg)).pow(2).sum((-1, -2)).add(1e-12).sqrt().mean()
    with torch.no_grad():
        sc, Ra, ta = umeyama(c.detach().double(), cg.double())
    ca = sc.float() * c @ Ra.float().T + ta.float()
    rad = (cg - cg.mean(0)).norm(dim=-1).mean().clamp_min(1e-6)
    l_t = (ca - cg).norm(dim=-1).mean() / rad
    l_f = (torch.log(k[0]) - torch.log(K[0, 0])).abs() + (torch.log(k[1]) - torch.log(K[1, 1])).abs()
    loss = l_d + w_rot * l_r + w_t * l_t + w_f * l_f
    return loss, dict(depth=float(l_d), rot=float(l_r), trans=float(l_t), focal=float(l_f))


@torch.no_grad()
def official_cameras(rays, patch_size=14):
    """DVLT's own inference pose (DVLT._postprocess_predictions): rays_to_pose = RANSAC fit on patch-resolution rays, uniform
    confidence (use_depth_conf_for_pose = False), per-frame intrinsics.  rays (S,H,W,6) -> c2w (S,4,4), K (S,3,3)"""
    from dvlt.common.rays import rays_to_pose
    S, H, W = rays.shape[:3]
    with torch.autocast("cuda", enabled=False):
        c2w, K = rays_to_pose(rays[None].float(), torch.ones(1, S, H, W, device=rays.device), H, W, patch_size)
    return c2w[0], K[0]


@torch.no_grad()
def metrics_eval(d, rays, gt):
    """EVALUATION metrics with DVLT's official ray -> pose (RANSAC), NOT the differentiable DLT fit (training only):
    AbsRel (median-scaled depth head), ATE (Sim3-aligned centres / trajectory radius), mean relative rotation error (deg), focal error"""
    gd, Kg, c2wg = gt["depth"], gt["K"], gt["c2w"]
    m = gd > 0
    s = (gd[m] / d[m]).median()
    absrel = float(((d[m] * s - gd[m]).abs() / gd[m]).mean())
    c2w, K = official_cameras(rays)
    R, c = c2w[:, :3, :3].double(), c2w[:, :3, 3].double()
    Rg, cg = c2wg[:, :3, :3].double(), c2wg[:, :3, 3].double()
    sc, Ra, ta = umeyama(c, cg)
    ate = float(((sc * c @ Ra.T + ta - cg).norm(dim=-1).pow(2).mean().sqrt()) / (cg - cg.mean(0)).norm(dim=-1).mean())
    S = len(R)
    E = torch.einsum("aji,bjk->abik", R, R).transpose(-1, -2) @ torch.einsum("aji,bjk->abik", Rg, Rg)
    ang = torch.rad2deg(torch.acos(((E.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2).clamp(-1, 1)))
    rot = float(ang[~torch.eye(S, dtype=torch.bool, device=ang.device)].mean())
    focal = float(((K[:, 0, 0] / Kg[0, 0] - 1).abs().mean() + (K[:, 1, 1] / Kg[1, 1] - 1).abs().mean()) / 2)
    return dict(absrel=absrel, ate=ate, rot=rot, focal=focal)


@torch.no_grad()
def metrics_cams(d, rays, gt):
    """[training-side diagnostic only; evaluation uses metrics_eval]  AbsRel (median-scaled depth head), ATE (Sim3-aligned centres / trajectory radius), mean relative rotation error (deg), focal
    error -- cameras fitted to the rays (= how DVLT's pose is obtained at inference, up to RANSAC)"""
    gd, K, c2w = gt["depth"], gt["K"], gt["c2w"]
    m = gd > 0
    s = (gd[m] / d[m]).median()
    absrel = float(((d[m] * s - gd[m]).abs() / gd[m]).mean())
    k, R, c = rigid_cameras(rays.float())
    Rg, cg = c2w[:, :3, :3].double(), c2w[:, :3, 3].double()
    sc, Ra, ta = umeyama(c.double(), cg)
    ate = float(((sc * c.double() @ Ra.T + ta - cg).norm(dim=-1).pow(2).mean().sqrt()) / (cg - cg.mean(0)).norm(dim=-1).mean())
    S = len(R)
    E = torch.einsum("aji,bjk->abik", R.double(), R.double()).transpose(-1, -2) @ torch.einsum("aji,bjk->abik", Rg, Rg)
    ang = torch.rad2deg(torch.acos(((E.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2).clamp(-1, 1)))
    rot = float(ang[~torch.eye(S, dtype=torch.bool, device=ang.device)].mean())
    focal = float(((k[0] / K[0, 0] - 1).abs() + (k[1] / K[1, 1] - 1).abs()) / 2)
    return dict(absrel=absrel, ate=ate, rot=rot, focal=focal)


# ----------------------------------------------------------------------------- U_θ v4
class _StateAttn(nn.Module):
    """attention whose weights come from the STATE (LN -> q, k with q/k-norm, optional RoPE), copied from a DVLT attention block and
    trainable; the values are supplied by the caller (gradient stream)"""

    def __init__(self, blk, heads=12, use_rope=True):
        super().__init__()
        d = blk.attn.qkv.in_features
        self.h, self.dh = heads, d // heads
        self.ln = copy.deepcopy(blk.norm1)
        self.qk = nn.Linear(d, 2 * d)
        with torch.no_grad():
            self.qk.weight.copy_(blk.attn.qkv.weight[: 2 * d]); self.qk.bias.copy_(blk.attn.qkv.bias[: 2 * d])
        self.qn, self.kn = copy.deepcopy(blk.attn.q_norm), copy.deepcopy(blk.attn.k_norm)
        object.__setattr__(self, "rope", blk.attn.rope if use_rope else None)       # parameter-free, not registered

    def forward(self, z, v, pos=None):
        """z (B, N, d) state, v (B, N, d) values -> (B, N, d)"""
        B, N, C = z.shape
        qk = self.qk(self.ln(z)).reshape(B, N, 2, self.h, self.dh).permute(2, 0, 3, 1, 4)
        q, k = self.qn(qk[0]), self.kn(qk[1])
        if self.rope is not None and pos is not None:
            q, k = self.rope(q, pos), self.rope(k, pos)
        vv = v.reshape(B, N, self.h, self.dh).transpose(1, 2)
        o = F.scaled_dot_product_attention(q.to(vv.dtype), k.to(vv.dtype), vv)
        return o.transpose(1, 2).reshape(B, N, C)


class UV4(nn.Module):
    def __init__(self, loop_block, d=768, r=256, use_global=True, a_bias=-8.0):
        super().__init__()
        # branch 1: local, P_i = W_bᵀ diag(a_i) W_b (PSD)
        self.ln_a = nn.LayerNorm(d)
        self.Wa = nn.Linear(d + 3, r)                                            # [LN z, n, |ĝ_d|, |ĝ_r|]
        nn.init.zeros_(self.Wa.weight); nn.init.constant_(self.Wa.bias, a_bias)       # a ≈ 3e-4 at init: near-zero start
        self.Wb = nn.Linear(d, r, bias=False)
        nn.init.normal_(self.Wb.weight, std=1.0 / math.sqrt(d))
        # branch 2: coupling, serial frame -> global attention routed by the state
        self.fa = _StateAttn(loop_block.frame_attn, use_rope=True)
        self.Wv1, self.Wo1 = nn.Linear(d, d, bias=False), nn.Linear(d, d, bias=False)
        self.use_global = use_global
        if use_global:
            self.ga = _StateAttn(loop_block.global_attn, use_rope=False)
            self.Wv2, self.Wo2 = nn.Linear(d, d, bias=False), nn.Linear(d, d, bias=False)
        with torch.no_grad():
            for W in [self.Wv1] + ([self.Wv2] if use_global else []):
                W.weight.copy_(torch.eye(d))
            for W in [self.Wo1] + ([self.Wo2] if use_global else []):
                W.weight.zero_()

    def forward(self, z, gh, gdh, grh, feat, n, rope, S):
        """z, gh (total), gdh (depth path), grh (camera / ray path): (S, T, d); feat (S, T, 2) = |ĝ_d|, |ĝ_r| per token; n (S, T)
        evidence; rope (S, T, 2) -> Δz (S, T, d) (descent sign applied), stats"""
        a = F.softplus(self.Wa(torch.cat([self.ln_a(z), n[..., None].to(z.dtype), feat.to(z.dtype)], -1)))
        loc = F.linear(a * self.Wb(gh), self.Wb.weight.t())
        h1 = self.fa(z, self.Wv1(grh), rope)                                                  # camera part, within each frame
        coup = self.Wo1(h1)
        if self.use_global:
            T = z.shape[1]
            h2 = self.ga(z.reshape(1, S * T, -1), self.Wv2(gdh + h1).reshape(1, S * T, -1)).reshape(S, T, -1)  # depth part, across frames
            coup = coup + self.Wo2(h2)
        return -(loc + coup), dict(loc=loc.detach().float().pow(2).mean().sqrt(), coup=coup.detach().float().pow(2).mean().sqrt())


# ----------------------------------------------------------------------------- the loop
class LoopV4(nn.Module):
    def __init__(self, m, lora_rank=8, target_rms=None, r=256, use_global=True, dz_clip=0.1, dz_learn=True, dz_max=1.0,
                 patches_only=True):
        super().__init__()
        self.m = m
        self.stat = StationaryLoop(m, use_r=False)
        self.stat.target_rms = target_rms
        self.U = UV4(m.recurrent_blocks[0], r=r, use_global=use_global)        # BEFORE LoRA wraps the global qkv (copies its weights)
        self.lora = add_lora(m.recurrent_blocks[0].global_attn.attn, lora_rank) if lora_rank > 0 else []
        self.pstart = m.patch_start_idx
        self.dz_clip, self.dz_max = dz_clip, dz_max
        self.dz_theta = nn.Parameter(torch.full((3,), math.log(dz_clip / (dz_max - dz_clip)))) if (dz_learn and dz_clip > 0) else None
        self.s0 = (1.0, 1.0, 1.0)                                                  # scales of total, depth-path, ray-path gradients
        self.dz_log = {}
        # patches_only: camera / register tokens neither feed their gradient into U nor receive Δz (their gradients are 4–5x
        # larger than the patches' -> would dominate the coupling values, the v2 failure); they still route attention (Q, K)
        self.patches_only = patches_only

    def param_groups(self, lr, lr_gates, lr_u):
        g = [dict(params=[self.stat.g_frame, self.stat.g_global] + ([self.dz_theta] if self.dz_theta is not None else []),
                  lr=lr_gates, weight_decay=0.0),
             dict(params=list(self.U.parameters()), lr=lr_u, weight_decay=0.01)]
        if self.lora:
            g.append(dict(params=list(self.lora), lr=lr, weight_decay=0.01))
        return g

    def beta_tokens(self, T, dev):
        if self.dz_theta is None:
            return torch.full((T,), self.dz_clip, device=dev)
        b = self.dz_max * torch.sigmoid(self.dz_theta)
        return torch.cat([b[:1], b[1:2].expand(self.pstart - 1), b[2:].expand(T - self.pstart)])

    def decode(self, x, rope, H, W, chunk=4):
        """-> depth (S,H,W), rays (S,H,W,6)"""
        ds, rs = [], []
        for j in range(0, x.shape[0], chunk):
            pr = self.m._decode(x[j:j + chunk], H, W, 1, len(x[j:j + chunk]), rope[j:j + chunk])
            ds.append(pr["depth"][0, ..., 0].float()); rs.append(pr["rays"][0].float())
        return torch.cat(ds), torch.cat(rs)

    def token_grad(self, x, d, rays, mt, rope, H, W, chunk=4):
        """g = ∂E_in/∂z split by path, no graph: (1) ∂E/∂depth, ∂E/∂rays at the given decode, (2) vector-Jacobian products through the
        frozen depth head and ray head separately, per frame chunk.  Returns g_d, g_r (S, T, 768) float, stats"""
        with torch.enable_grad(), torch.autocast("cuda", enabled=False):
            dl = d.detach().float().requires_grad_(True)
            rl = rays.detach().float().requires_grad_(True)
            E, r, v = energy(dl, rl, mt, H, W, reduce="sum")
            n = int(v.sum())
            if n == 0:
                zz = torch.zeros_like(x, dtype=torch.float32)
                return zz, zz.clone(), dict(E_in=0.0, valid_in=0.0, res_in=float("nan"))
            gD, gR = torch.autograd.grad(E, (dl, rl))
        gds, grs = [], []
        with torch.enable_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for j in range(0, x.shape[0], chunk):
                zj = x[j:j + chunk].detach().requires_grad_(True)
                pr = self.m._decode(zj, H, W, 1, len(zj), rope[j:j + chunk])
                od, orr = pr["depth"][0, ..., 0], pr["rays"][0]
                gds.append(torch.autograd.grad(od, zj, grad_outputs=gD[j:j + chunk].to(od.dtype), retain_graph=True)[0].float())
                grs.append(torch.autograd.grad(orr, zj, grad_outputs=gR[j:j + chunk].to(orr.dtype))[0].float())
        gd, gr = torch.cat(gds), torch.cat(grs)
        pp = slice(self.pstart, None)
        st = dict(E_in=float(E) / n, valid_in=float(v.float().mean()), res_in=float(r[v].norm(dim=-1).median()),
                  g_d=float(gd[:, pp].pow(2).mean().sqrt()), g_r=float(gr[:, pp].pow(2).mean().sqrt()))
        return gd, gr, st

    def _norm(self, g, s0):
        if self.patches_only:
            g = torch.cat([torch.zeros_like(g[:, :self.pstart]), g[:, self.pstart:]], 1)
        rms = g[:, self.pstart:].pow(2).mean((1, 2), keepdim=True).sqrt()
        return g / (rms + s0)

    def norm_grads(self, gd, gr):
        """-> ĝ (total, for the PSD local branch), ĝ_d, ĝ_r (separately normalised, for the coupling), feat (S, T, 2) = |ĝ_d|, |ĝ_r|"""
        gh = self._norm(gd + gr, self.s0[0])
        gdh, grh = self._norm(gd, self.s0[1]), self._norm(gr, self.s0[2])
        feat = torch.stack([gdh.pow(2).mean(-1).sqrt(), grh.pow(2).mean(-1).sqrt()], -1)
        return gh, gdh, grh, feat

    def step(self, x, gh, gdh, grh, feat, n, rope, S):
        dz, ust = self.U(x, gh, gdh, grh, feat, n, rope, S)
        if self.patches_only:
            dz = torch.cat([torch.zeros_like(dz[:, :self.pstart]), dz[:, self.pstart:]], 1)
        zn = x.float().pow(2).mean(-1).sqrt().clamp_min(1e-8).detach()
        beta = self.beta_tokens(x.shape[1], x.device)
        if self.dz_clip > 0:
            dz, ratio, rr = trust_region(dz, zn, beta)
            clipped = (rr.detach() > 1).float().mean()
        else:
            ratio = (dz.detach().float().pow(2).mean(-1) + 1e-12).sqrt() / zn; clipped = torch.zeros((), device=x.device)
        ratio = ratio.detach()
        self.dz_log = dict(ratio_med=ratio[:, self.pstart:].median(), cam_med=ratio[:, 0].median(), patch_max=ratio[:, self.pstart:].max(),
                           clipped=clipped, loc=ust["loc"], coup=ust["coup"])
        x = x + dz
        return self.stat.call(x, x, rope, 1, S).float()
