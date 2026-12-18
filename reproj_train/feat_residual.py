"""Feature-consistency (featuremetric) residual for the reproj_train loop, aligned 1:1 with the geometric reprojection residual.

Same geometry as model.reproj_residual ("camera head + depth"), same pixels (the source pixels of the matches mt), same validity
(in front of the target camera, |u' - u_match| < r_max); only the compared QUANTITY changes:
    geometric : r_geo  = u' - u_match                          (2-d, pixels)
    feature   : r_feat = F^_b(u') - F^_a(u)                     (C-d per scale; F^ = channel-L2-normalised RoMa v2 fine features)
with u' = K_b pi(R_b^T (c_a + d_a(u) R_a K_a^-1 u~ - c_b)).  F^_b(u') is read bilinearly, so r_feat is differentiable in u' and hence
in depth and camera; F^_a(u) is a constant.  Energy E_feat = sum_matches sum_s w_s huber(|r_feat,s| / sigma_f)  (scalar), and the
loop input is again (dE/dlog d per patch (S,Np,196), dE/dpose (S,9)) -> U_θ v2 needs no change.

Features: RoMa v2 refiner features = VGG19-BN layers [:27] with RoMa's trained weights (taken from romav2.0.1.pt, no romav2 import),
run once per clip on the DVLT-resolution image; strides 1 / 2 / 4 with 64 / 128 / 256 channels (outputs before each max-pool).
"""
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

from reproj_train.model import PS, head_cameras, huber

ROMA_CKPT = os.environ.get("ROMA_CKPT", "/storage/user/zhtia/.cache/torch/hub/checkpoints/romav2.0.1.pt")
CHANNELS = {1: 64, 2: 128, 4: 256}


class RomaFineFeatures(nn.Module):
    """frozen RoMa v2 fine features.  forward(img (S,3,H,W) in [0,1]) -> {stride: (S,C,H/stride,W/stride) channel-normalised fp32}"""

    def __init__(self, ckpt=ROMA_CKPT):
        super().__init__()
        self.layers = nn.ModuleList(torchvision.models.vgg19_bn(weights=None).features[:27])
        w = torch.load(ckpt, map_location="cpu", weights_only=True)
        self.load_state_dict({k[len("refiner_features."):]: v for k, v in w.items() if k.startswith("refiner_features.")})
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.eval().requires_grad_(False)

    @torch.no_grad()
    def forward(self, img, strides=(1, 2, 4)):
        x = (img.float() - self.mean) / self.std
        out, s = {}, 1
        with torch.autocast("cuda", enabled=False):
            for layer in self.layers:
                if isinstance(layer, nn.MaxPool2d):
                    if s in strides:
                        out[s] = F.normalize(x, dim=1)
                    s *= 2
                    if s > max(strides):
                        break
                x = layer(x)
        return out

    def train(self, mode=True):                      # always eval (BatchNorm running stats)
        return super().train(False)


def project(d, pose, mt, H, W, tau_rel=0.01):
    """the projection part of model.reproj_residual: u' (n,2) corner px in the target frame, in-front mask (n,)"""
    R, c, fx, fy = head_cameras(pose, H, W)
    src, tgt = mt["src"], mt["tgt"]
    fs, pix = src // (H * W), src % (H * W)
    x, y = (pix % W).float() + 0.5, (pix // W).float() + 0.5
    z = d.reshape(-1)[src]
    Xc = torch.stack([(x - W / 2) / fx[fs] * z, (y - H / 2) / fy[fs] * z, z], -1)
    X = torch.einsum("nij,nj->ni", R[fs], Xc) + c[fs]
    q = torch.einsum("nji,nj->ni", R[tgt], X - c[tgt])
    v = q[:, 2] > tau_rel * d.detach().median()
    qz = torch.where(v, q[:, 2], torch.ones_like(q[:, 2]))
    up = torch.stack([fx[tgt] * q[:, 0] / qz + W / 2, fy[tgt] * q[:, 1] / qz + H / 2], -1)
    return up, v, torch.stack([x, y], -1)


def sample_per_frame(Fm, frame, uv, H, W):
    """Fm (S,C,h,w); frame (n,); uv (n,2) corner px at the DVLT resolution (H,W) -> (n,C), bilinear, differentiable in uv.
    align_corners=False normalised coordinates are resolution independent, so every stride uses the same uv."""
    g = torch.stack([uv[:, 0] / W * 2 - 1, uv[:, 1] / H * 2 - 1], -1)
    parts, idx = [], []
    for b in frame.unique().tolist():
        i = (frame == b).nonzero()[:, 0]
        parts.append(F.grid_sample(Fm[b:b + 1], g[i][None, :, None], mode="bilinear", align_corners=False)[0, :, :, 0].T)
        idx.append(i)
    return torch.cat(parts)[torch.argsort(torch.cat(idx))]


def feat_residual(d, pose, mt, H, W, strides=(1,), r_max=50.0):
    """-> {stride: r_feat (n,C)}, valid (n,), r_geo (n,2).  Same pixels and validity as the geometric residual
    (plus u' inside the target image); invalid rows are zeroed."""
    up, v, uv_src = project(d, pose, mt, H, W)
    r_geo = up - mt["u"]
    inside = (up[:, 0] > 0) & (up[:, 0] < W) & (up[:, 1] > 0) & (up[:, 1] < H)
    v = v & inside & (r_geo.detach().norm(dim=-1) < r_max)
    fs = mt["src"] // (H * W)
    feats, out = mt["feats"], {}
    for s in strides:
        fa = sample_per_frame(feats[s], fs, uv_src, H, W)                         # constant
        fb = sample_per_frame(feats[s], mt["tgt"], up, H, W)                      # differentiable in u'
        out[s] = torch.where(v[:, None], fb - fa, torch.zeros_like(fb))
    return out, v, torch.where(v[:, None], r_geo, torch.zeros_like(r_geo))


def residual_inputs_feat(d, pose, mt, H, W, use=True, mode="feat", strides=(1,), sigma_f=0.1, w_feat=1.0):
    """same output as model.residual_inputs_v2 (patch (S,Np,196), camera (S,9), stats), energy replaced / extended:
    mode "feat": E = w_feat Σ_s Σ huber(|r_feat,s| / sigma_f);  "geo+feat": E = Σ huber(|r_geo|) + that."""
    S = d.shape[0]
    gh, gw = H // PS, W // PS
    if not use or mt is None:
        return torch.zeros(S, gh * gw, PS * PS, device=d.device), torch.zeros(S, 9, device=d.device), {}
    with torch.enable_grad(), torch.autocast("cuda", enabled=False):
        dl = d.detach().float().clamp_min(1e-6).requires_grad_(True)
        pl = pose.detach().float().requires_grad_(True)
        rf, v, rg = feat_residual(dl, pl, mt, H, W, strides)
        Ef = sum(huber(rf[s].norm(dim=-1) / sigma_f)[v].sum() for s in strides) * w_feat
        Eg = huber(rg.norm(dim=-1))[v].sum()
        E = Ef + Eg if mode == "geo+feat" else Ef
        gd, gp = torch.autograd.grad(E, (dl, pl))
    comp = lambda t: torch.sign(t) * torch.log1p(t.abs())
    gl = gd * dl.detach()
    gp = gp.clone(); gp[:, :3] = gp[:, :3] * dl.detach().median()
    blk = gl.reshape(S, gh, PS, gw, PS).permute(0, 1, 3, 2, 4).reshape(S, gh * gw, PS * PS)
    n = max(int(v.sum()), 1)
    return comp(blk), comp(gp), dict(E=float(E) / n, E_feat=float(Ef) / n, E_geo=float(Eg) / n,
                                      res_med=float(rg[v].norm(dim=-1).median()) if v.any() else float("nan"),
                                      valid=float(v.float().mean()))
