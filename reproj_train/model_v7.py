"""reproj_train v7 = refiner on top of DVLT@16 with the CAMERA-HEAD read-out (design: reproj_loop/README.md, v7 sections).

Per call (z fixed during the call):
  decode z -> depth (depth head), pose_enc (camera head on the ray decoder's camera-token features), rays (ray head; loss only)
  E = Σ_matches Huber(|r|) · S / n          r = reprojection residual with depth + camera-head cameras (model.reproj_residual);
                                             S / n = 1 / (matches per frame) -> per-token size independent of the match density
  g_d = c · ∂E/∂z through the depth head, g_c = c · ∂E/∂z through camera head -> ray-decoder blocks; ALL tokens (camera, registers,
        patches), nothing zeroed, no curvature step (η); c = one global constant (set at smoke so that |g|/|z| on patches ≈ v6)
  values:  FA: W_vᶠ (λ_c^FA g_c + λ_d^FA g_d)      GA: W_vᴳ (λ_c^GA g_c + λ_d^GA g_d)     λ init 1 (= the total gradient), learned
  m: FA -> MLP_F (difference form) -> GA -> MLP_G (difference form), Q / K from the state (frozen), as v5 / v6 without the local branch
  z ← z + α_type m   (three learned step sizes: camera token / registers / patches, all init 0.01; inputs NOT rescaled per type)
g = 0 => m = 0 exactly.  Training loss: depth + camera-head camera (model.gt_loss) + DVLT RayLoss (ray_loss).  Evaluation: official
rays_to_pose (metrics_eval) + camera-head metrics (model.metrics)."""
import os
import sys

import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from reproj_train.model import gt_loss, huber, metrics, reproj_residual  # noqa: E402,F401
from reproj_train.model_v5 import _Sub, dvlt16, metrics_eval  # noqa: E402,F401
from dvlt.common.rays import compute_world_rays  # noqa: E402


class RefinerV7(nn.Module):
    LAM = ("c_fa", "d_fa", "c_ga", "d_ga")

    def __init__(self, block, alpha0=0.01, ps=5):
        super().__init__()
        self.ps = ps                                              # patch_start_idx (1 camera + registers)
        self.fa = _Sub(block.frame_attn, use_rope=True)
        self.ga = _Sub(block.global_attn, use_rope=False)
        self.alpha = nn.Parameter(torch.full((3,), float(alpha0)))   # α_cam, α_reg, α_patch
        self.lam = nn.Parameter(torch.ones(4))                    # λ_c^FA, λ_d^FA, λ_c^GA, λ_d^GA
        self.log = {}

    def forward(self, z, gc, gd, rope, S):
        """z (S, T, C) state; gc, gd (S, T, C) scaled gradients through camera head / depth head; rope (S, T, 2) -> z + α m"""
        _, T, C = z.shape
        lam = self.lam.to(gc.dtype)
        vf = lam[0] * gc + lam[1] * gd
        vg = lam[2] * gc + lam[3] * gd
        base_f, base_g = self.fa.mlp(z), self.ga.mlp(z)
        m_fa = self.fa.attn_msg(z, vf, rope)
        m = m_fa
        m_mf = self.fa.mlp(z + m) - base_f
        m = m + m_mf
        x = (z + m).reshape(1, S * T, C)
        m_ga = self.ga.attn_msg(x, vg.reshape(1, S * T, C)).reshape(S, T, C)
        m = m + m_ga
        m_mg = self.ga.mlp(z + m) - base_g
        m = m + m_mg
        ps = self.ps
        a_tok = torch.cat([self.alpha[0:1], self.alpha[1:2].expand(ps - 1), self.alpha[2:3].expand(T - ps)]).to(m.dtype)
        with torch.no_grad():
            zn = z.float().norm()
            rel = lambda t: float(t.float().norm() / zn)
            dsc = -(gc + gd).float()
            cos = lambda t: float((t.float() * dsc).sum() / (t.float().norm() * dsc.norm()).clamp_min(1e-30))
            self.log = dict(m=rel(m), m_fa=rel(m_fa), m_mf=rel(m_mf), m_ga=rel(m_ga), m_mg=rel(m_mg),
                            cos_m=cos(m), cos_fa=cos(m_fa), cos_ga=cos(m_ga), alpha=float(self.alpha[2]),
                            alpha_cam=float(self.alpha[0]), alpha_reg=float(self.alpha[1]), alpha_patch=float(self.alpha[2]),
                            dz_cam=float((self.alpha[0] * m[:, 0]).float().norm() / z[:, 0].float().norm().clamp_min(1e-12)),
                            dz_patch=float((self.alpha[2] * m[:, ps:]).float().norm() / z[:, ps:].float().norm().clamp_min(1e-12)),
                            m_patch_max=float((m.float().norm(dim=-1) / z.float().norm(dim=-1).clamp_min(1e-12)).max()),
                            m_cam=float(m[:, 0].float().norm() / z[:, 0].float().norm().clamp_min(1e-12)),
                            # value inputs per path and attention (|λ g| / |z|): which gradient each attention actually uses
                            v_fa_c=rel(lam[0] * gc), v_fa_d=rel(lam[1] * gd), v_ga_c=rel(lam[2] * gc), v_ga_d=rel(lam[3] * gd),
                            **{f"lam_{k}": float(v) for k, v in zip(self.LAM, self.lam)})
            # leak: share of the patch-token attention message that comes from the CAMERA TOKEN's value (attention is linear in the
            # values at fixed weights) -> |msg(values only at the camera token)| / |msg| on the patches, FA and GA
            cm = torch.zeros(1, T, 1, device=z.device, dtype=vf.dtype); cm[:, 0] = 1
            lf = self.fa.attn_msg(z, vf * cm, rope)[:, ps:]
            lg = self.ga.attn_msg(x, (vg * cm).reshape(1, S * T, C)).reshape(S, T, C)[:, ps:]
            self.log.update(leak_fa=float(lf.float().norm() / m_fa[:, ps:].float().norm().clamp_min(1e-30)),
                            leak_ga=float(lg.float().norm() / m_ga[:, ps:].float().norm().clamp_min(1e-30)))
        return z + a_tok[None, :, None] * m

    def param_groups(self, lr_base, lr_folded, lr_alpha):
        base, folded = [], []
        for s in (self.fa, self.ga):
            base += [s.wv.weight] + list(s.ln2.parameters()) + list(s.fc1.parameters())
            folded += [s.wo.weight] + list(s.fc2.parameters())
        return [dict(params=base, lr=lr_base, weight_decay=0.0, name="base"),
                dict(params=folded, lr=lr_folded, weight_decay=0.0, name="folded"),
                dict(params=[self.alpha, self.lam], lr=lr_alpha, weight_decay=0.0, name="alpha")]


# ----------------------------------------------------------------------------- decode / energy / gradient
def decode_all(m, x, rope, H, W, chunk=4):
    """-> depth (S,H,W), rays (S,H,W,6), pose_enc (S,9), float (DVLTModel._decode per chunk of frames; camera head is per frame)"""
    ds, rs, ps = [], [], []
    for j in range(0, x.shape[0], chunk):
        pr = m._decode(x[j:j + chunk], H, W, 1, len(x[j:j + chunk]), rope[j:j + chunk])
        ds.append(pr["depth"][0, ..., 0].float()); rs.append(pr["rays"][0].float()); ps.append(pr["pose_enc"][0].float())
    return torch.cat(ds), torch.cat(rs), torch.cat(ps)


def energy_head(d, pose, mt, H, W):
    """-> E = Σ Huber(|r|) · S / n (per-frame normalised sum), mean per match, n valid"""
    r, v = reproj_residual(d, pose, mt, H, W)
    n = int(v.sum())
    e = huber(r.norm(dim=-1))[v]
    if n == 0:
        z = d.sum() * 0 + pose.sum() * 0
        return z, 0.0, 0
    return e.sum() * d.shape[0] / n, float(e.mean()), n


def token_grad_v7(m, x, d, pose, mt, rope, H, W, c, chunk=4):
    """no graph.  -> g_c, g_d (S, T, C) float (already × c), stats"""
    S = x.shape[0]
    with torch.enable_grad(), torch.autocast("cuda", enabled=False):
        dl = d.detach().float().requires_grad_(True)
        pl = pose.detach().float().requires_grad_(True)
        E, Emean, n = energy_head(dl, pl, mt, H, W)
        if n == 0:
            zz = torch.zeros_like(x, dtype=torch.float32)
            return zz, zz.clone(), dict(E_in=0.0, n_in=0)
        gD, gP = torch.autograd.grad(E, (dl, pl))
    gcs, gds = [], []
    with torch.enable_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for j in range(0, S, chunk):
            zj = x[j:j + chunk].detach().requires_grad_(True)
            pr = m._decode(zj, H, W, 1, len(zj), rope[j:j + chunk])
            od, op = pr["depth"][0, ..., 0], pr["pose_enc"][0]
            gds.append(torch.autograd.grad(od, zj, grad_outputs=gD[j:j + chunk].to(od.dtype), retain_graph=True)[0].float())
            gcs.append(torch.autograd.grad(op, zj, grad_outputs=gP[j:j + chunk].to(op.dtype))[0].float())
    gc, gd = torch.cat(gcs) * c, torch.cat(gds) * c
    with torch.no_grad():
        ps = m.patch_start_idx
        xf = x.float()
        zr = xf[:, ps:].pow(2).mean().sqrt()
        rms = lambda t: float(t.pow(2).mean().sqrt())
        st = dict(E_in=Emean, n_in=n, z_rms=float(zr),
                  gc_patch=rms(gc[:, ps:]) / float(zr), gd_patch=rms(gd[:, ps:]) / float(zr),
                  gc_cam=rms(gc[:, :1]) / rms(xf[:, :1]), gd_cam=rms(gd[:, :1]) / rms(xf[:, :1]),
                  gc_reg=rms(gc[:, 1:ps]) / rms(xf[:, 1:ps]), gd_reg=rms(gd[:, 1:ps]) / rms(xf[:, 1:ps]))
    return gc, gd, st


# ----------------------------------------------------------------------------- DVLT RayLoss on our clips
def gt_rays(gt):
    """GT world rays in DVLT's convention: first camera = world frame (c2w_0^-1 c2w_i), unnormalised directions K^-1 [u+.5, v+.5, 1]
    (z = 1), origins = camera centres; + GT world points and their normalisation scale (mean |X| over valid pixels).
    -> rays (S,H,W,6), scale (scalar), valid (S,H,W)"""
    gd, K, c2w = gt["depth"], gt["K"], gt["c2w"]
    S, H, W = gd.shape
    c2w_r = torch.linalg.inv(c2w[0].double())[None] @ c2w.double()
    r = compute_world_rays(c2w_r[None].float(), K[None, None].expand(1, S, 3, 3).float(), H, W)[0]
    valid = gd > 0
    X = r[..., 3:] + r[..., :3] * gd[..., None]
    scale = (X.norm(dim=-1) * valid).sum() / (valid.sum() + 1e-3)
    return r, scale.clamp(1e-3, 1e3), valid


def ray_loss(rays, d, gt, max_loss=100.0):
    """DVLT RayLoss (loss/ray.py) for one clip: per-view L1 over (H, W, 6) with the origins divided by the scene scale (pred scale from
    predicted world points origin + d · dir, GT scale from GT points, both over GT-valid pixels; normalize: true), clamp, mean over
    views with > 100 valid pixels.  GT rays cached in gt["_rays"]."""
    if "_rays" not in gt:
        gt["_rays"] = gt_rays(gt)
    rg, sg, valid = gt["_rays"]
    Xp = rays[..., 3:] + rays[..., :3] * d[..., None]
    sp = ((Xp.norm(dim=-1) * valid).sum() / (valid.sum() + 1e-3)).clamp(1e-3, 1e3)
    pr = torch.cat([rays[..., :3], rays[..., 3:] / sp], -1)
    g = torch.cat([rg[..., :3], rg[..., 3:] / sg], -1)
    lv = (pr - g).abs().mean(dim=(-1, -2, -3)).clamp(max=max_loss)
    vv = (valid.sum(dim=(-1, -2)) > 100).float()
    return (lv * vv).sum() / vv.sum().clamp_min(1)


def train_loss(d, pose, rays, gt, H, W, w_ray=1.0):
    """depth + camera-head camera (rot, trans, 0.5 focal) + w_ray · RayLoss -> loss, parts"""
    l, pt = gt_loss(d, pose, gt, H, W)
    lr = ray_loss(rays, d, gt)
    pt["ray"] = float(lr)
    return l + w_ray * lr, pt
