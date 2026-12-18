"""reproj_train v8 = two half-steps per call on top of DVLT@16 (design: reproj_loop/README.md, "v8 proposal" + "v8 depth half REVISED").

Per call (frozen DVLT decoders; Q/K/LN₁ frozen copies of the loop block):
① camera half (state z, cached decode d, pose of z):
   E = Σ ρ · S / n (camera-head cameras)   ->  g_c = VJP of ∂E/∂pose through camera head + ray decoder, ALL tokens
   ĝ_c = g_c / rms_{frame, type}(g_c)      (type = camera token / registers / patches)
   φ_f = [log E_f, log E_f/E_f^prev, log rms_cam, log rms_patch]   (E_f = mean ρ over matches with frame f as source or target)
   FA(values W_v ĝ_c) -> MLP_F diff -> GA(values W_v ĝ_c, Q/K from z+m) -> MLP_G diff -> m_c
   z' = z + s_{f,type} · W_out m_c,   s = softplus(MLP_s(φ_f)) (init 1),  W_out zero-init
② depth half (state z'):  decode z' (no grad: depth decoder + ray decoder -> camera head) -> E -> g_d = VJP of ∂E/∂d through the depth
   decoder, PATCHES only.   ĝ_d = g_d / rms_f(g_d)
   φ_p = [log(E_p+ε), log ratio vs previous call, log(1+n_p), log(|g_p|/rms_f)]   (E_p over matches whose source pixel is in patch p)
   Δz_d = W_o^d( softplus(W_s [LN(z'_p); φ_p]) ⊙ W_i ĝ_d,p )  +  s_p · W_out^FA · FA(Q/K from z', RoPE, values W_v ĝ_d)
   s_p = softplus(MLP_p([φ_p; P LN(z'_p)])) (init 1);  W_o^d, W_out^FA zero-init;  only patch tokens are updated
   z ← z' + Δz_d
g = 0 => Δz = 0 in both halves; no α."""
import math
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from reproj_train.model import PS, huber, metrics, reproj_residual  # noqa: E402,F401
from reproj_train.model_v5 import _Sub, dvlt16, metrics_eval  # noqa: E402,F401
from reproj_train.model_v7 import decode_all, energy_head, train_loss  # noqa: E402,F401
from dvlt.model_components.head_activations import activate_head  # noqa: E402

SP_INV1 = math.log(math.e - 1.0)       # softplus^-1(1)
EPS_E = 1e-3


def _init_one(lin):
    nn.init.zeros_(lin.weight); nn.init.constant_(lin.bias, SP_INV1)


class RefinerV8(nn.Module):
    def __init__(self, block, ps=5, r=256, hid=64, zdim=32):
        super().__init__()
        self.ps = ps
        # ① camera half
        self.fa = _Sub(block.frame_attn, use_rope=True)
        self.ga = _Sub(block.global_attn, use_rope=False)
        C = self.fa.C
        self.w_out = nn.Linear(C, C, bias=False); nn.init.zeros_(self.w_out.weight)
        self.mlp_s = nn.Sequential(nn.Linear(4, hid), nn.SiLU(), nn.Linear(hid, 3)); _init_one(self.mlp_s[2])
        # ② depth half
        self.fd = _Sub(block.frame_attn, use_rope=True)                         # only W_v / W_o used (+ frozen Q/K)
        for mod in (self.fd.ln2, self.fd.fc1, self.fd.fc2):
            for p in mod.parameters():
                p.requires_grad_(False)
        self.ln_d = nn.LayerNorm(C)
        self.ws = nn.Linear(C + 4, r)
        self.wi = nn.Linear(C, r, bias=False)
        self.wod = nn.Linear(r, C, bias=False); nn.init.zeros_(self.wod.weight)
        self.w_out_fa = nn.Linear(C, C, bias=False); nn.init.zeros_(self.w_out_fa.weight)
        self.zp = nn.Linear(C, zdim)
        self.mlp_p = nn.Sequential(nn.Linear(4 + zdim, hid), nn.SiLU(), nn.Linear(hid, 1)); _init_one(self.mlp_p[2])
        self.log_c, self.log_d = {}, {}

    # ------------------------------------------------------------------ ① camera half
    def cam_half(self, z, gh, phi_f, rope, S, g_raw=None):
        """z (S,T,C); gh (S,T,C) normalised g_c; phi_f (S,4) -> z'"""
        _, T, C = z.shape
        ps = self.ps
        base_f, base_g = self.fa.mlp(z), self.ga.mlp(z)
        m_fa = self.fa.attn_msg(z, gh, rope)
        m = m_fa
        m_mf = self.fa.mlp(z + m) - base_f
        m = m + m_mf
        x = (z + m).reshape(1, S * T, C)
        m_ga = self.ga.attn_msg(x, gh.reshape(1, S * T, C)).reshape(S, T, C)
        m = m + m_ga
        m_mg = self.ga.mlp(z + m) - base_g
        m = m + m_mg
        s = F.softplus(self.mlp_s(phi_f.to(self.mlp_s[0].weight.dtype)))                 # (S,3)
        s_tok = torch.cat([s[:, 0:1], s[:, 1:2].expand(S, ps - 1), s[:, 2:3].expand(S, T - ps)], 1)
        dz = s_tok[..., None].to(m.dtype) * self.w_out(m)
        with torch.no_grad():
            lg = dict(m_fa=_rel(m_fa, z), m_mf=_rel(m_mf, z), m_ga=_rel(m_ga, z), m_mg=_rel(m_mg, z),
                      s_cam=float(s[:, 0].mean()), s_reg=float(s[:, 1].mean()), s_patch=float(s[:, 2].mean()),
                      s_patch_min=float(s[:, 2].min()), s_patch_max=float(s[:, 2].max()),
                      dz_cam=_rel(dz[:, :1], z[:, :1]), dz_reg=_rel(dz[:, 1:ps], z[:, 1:ps]), dz_patch=_rel(dz[:, ps:], z[:, ps:]))
            if g_raw is not None:
                lg.update(cos=_cos(dz, -g_raw), cos_cam=_cos(dz[:, :1], -g_raw[:, :1]), cos_patch=_cos(dz[:, ps:], -g_raw[:, ps:]))
            cm = torch.zeros(1, T, 1, device=z.device, dtype=gh.dtype); cm[:, 0] = 1
            lf = self.fa.attn_msg(z, gh * cm, rope)[:, ps:]
            lg["leak_fa"] = float(lf.float().norm() / m_fa[:, ps:].float().norm().clamp_min(1e-30))
            self.log_c = lg
        return z + dz

    # ------------------------------------------------------------------ ② depth half
    def depth_half(self, z1, gh, phi_p, rope, S, g_raw=None):
        """z1 (S,T,C); gh (S,T,C) normalised g_d (special tokens 0); phi_p (S,Np,4) -> z_new (only patches change)"""
        ps = self.ps
        zp = z1[:, ps:]
        lnz = self.ln_d(zp)
        phi = phi_p.to(lnz.dtype)
        gate = F.softplus(self.ws(torch.cat([lnz, phi], -1)))
        loc = self.wod(gate * self.wi(gh[:, ps:].to(lnz.dtype)))
        m_fa = self.fd.attn_msg(z1, gh, rope)[:, ps:]
        s_p = F.softplus(self.mlp_p(torch.cat([phi, self.zp(lnz)], -1)))                  # (S,Np,1)
        fat = s_p * self.w_out_fa(m_fa)
        dz = loc + fat
        with torch.no_grad():
            lg = dict(dz_patch=_rel(dz, zp), loc=_rel(loc, zp), fa=_rel(fat, zp), m_fa=_rel(m_fa, zp),
                      share_loc=float(loc.float().norm() / (loc.float().norm() + fat.float().norm()).clamp_min(1e-30)),
                      s_p=float(s_p.mean()), s_p_min=float(s_p.min()), s_p_max=float(s_p.max()), gate=float(gate.float().mean()))
            if g_raw is not None:
                gp = -g_raw[:, ps:]
                lg.update(cos=_cos(dz, gp), cos_loc=_cos(loc, gp), cos_fa=_cos(fat, gp))
            self.log_d = lg
        return torch.cat([z1[:, :ps], zp + dz.to(z1.dtype)], 1)

    def param_groups(self, lr_base, lr_folded, lr_new, wd_new=0.01):
        base, folded = [], []
        for s in (self.fa, self.ga):
            base += [s.wv.weight] + list(s.ln2.parameters()) + list(s.fc1.parameters())
            folded += [s.wo.weight] + list(s.fc2.parameters())
        base += [self.fd.wv.weight]; folded += [self.fd.wo.weight]
        new = [self.w_out.weight] + list(self.mlp_s.parameters()) + list(self.ln_d.parameters()) + list(self.ws.parameters()) + \
              [self.wi.weight, self.wod.weight, self.w_out_fa.weight] + list(self.zp.parameters()) + list(self.mlp_p.parameters())
        return [dict(params=base, lr=lr_base, weight_decay=0.0, name="base"),
                dict(params=folded, lr=lr_folded, weight_decay=0.0, name="folded"),
                dict(params=new, lr=lr_new, weight_decay=wd_new, name="new")]


def _rel(a, b):
    return float(a.float().norm() / b.float().norm().clamp_min(1e-12))


def _cos(a, b):
    a, b = a.float(), b.float()
    return float((a * b).sum() / (a.norm() * b.norm()).clamp_min(1e-30))


# ----------------------------------------------------------------------------- energies / features (no graph)
def match_stats(d, pose, mt, H, W):
    """per-match ρ (0 if invalid), valid; per-frame E_f (mean ρ, src or tgt), per-patch E_p / n_p (source pixel in patch)"""
    S = d.shape[0]
    gw = W // PS
    Np = (H // PS) * gw
    r, v = reproj_residual(d, pose, mt, H, W)
    vf = v.float()
    rho = huber(r.norm(dim=-1)) * vf
    src, tgt = mt["src"], mt["tgt"]
    fs, pix = src // (H * W), src % (H * W)
    num = torch.zeros(S, device=d.device).index_add_(0, fs, rho).index_add_(0, tgt, rho)
    cnt = torch.zeros(S, device=d.device).index_add_(0, fs, vf).index_add_(0, tgt, vf)
    pid = fs * Np + ((pix // W) // PS) * gw + (pix % W) // PS
    nump = torch.zeros(S * Np, device=d.device).index_add_(0, pid, rho)
    cntp = torch.zeros(S * Np, device=d.device).index_add_(0, pid, vf)
    return dict(rho=rho, v=v, n=int(v.sum()), E_f=num / cnt.clamp_min(1), n_f=cnt,
                E_p=(nump / cntp.clamp_min(1)).reshape(S, Np), n_p=cntp.reshape(S, Np))


def _energy(d, pose, mt, H, W):
    r, v = reproj_residual(d, pose, mt, H, W)
    n = int(v.sum())
    return huber(r.norm(dim=-1))[v].sum() * d.shape[0] / max(n, 1), n


def cam_grad(m, x, d, pose, mt, rope, H, W, chunk=4):
    """g_c = ∂E/∂z through camera head + ray decoder (all tokens), float, no graph"""
    S = x.shape[0]
    with torch.enable_grad(), torch.autocast("cuda", enabled=False):
        pl = pose.detach().float().requires_grad_(True)
        E, n = _energy(d.detach().float(), pl, mt, H, W)
        if n == 0:
            return torch.zeros_like(x, dtype=torch.float32)
        gP = torch.autograd.grad(E, pl)[0]
    out = []
    with torch.enable_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for j in range(0, S, chunk):
            zj = x[j:j + chunk].detach().requires_grad_(True)
            _, feat = m.ray_decoder(zj, H=H, W=W, patch_start_idx=m.patch_start_idx, pos=rope[j:j + chunk])
            op = m.camera_head(feat[:, 0], 1, len(zj))[0]
            out.append(torch.autograd.grad(op, zj, grad_outputs=gP[j:j + chunk].to(op.dtype))[0].float())
    return torch.cat(out)


def _depth_out(m, zj, H, W, rj):
    o, _ = m.depth_decoder(zj, H=H, W=W, patch_start_idx=m.patch_start_idx, pos=rj)
    return activate_head(o, activation="exp_clamped", conf_activation="exp_plus_one")[0][..., 0]


def decode_dp(m, x, rope, H, W, chunk=4):
    """no grad: depth (depth decoder) + pose_enc (ray decoder -> camera head); no ray head output needed"""
    ds, ps_ = [], []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for j in range(0, x.shape[0], chunk):
            zj, rj = x[j:j + chunk], rope[j:j + chunk]
            ds.append(_depth_out(m, zj, H, W, rj).float())
            _, feat = m.ray_decoder(zj, H=H, W=W, patch_start_idx=m.patch_start_idx, pos=rj)
            ps_.append(m.camera_head(feat[:, 0], 1, len(zj))[0].float())
    return torch.cat(ds), torch.cat(ps_)


def depth_grad(m, x, d, pose, mt, rope, H, W, chunk=4):
    """g_d = ∂E/∂z through the depth decoder, patches only (special tokens 0), float, no graph"""
    S = x.shape[0]
    with torch.enable_grad(), torch.autocast("cuda", enabled=False):
        dl = d.detach().float().requires_grad_(True)
        E, n = _energy(dl, pose.detach().float(), mt, H, W)
        if n == 0:
            return torch.zeros_like(x, dtype=torch.float32)
        gD = torch.autograd.grad(E, dl)[0]
    out = []
    with torch.enable_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for j in range(0, S, chunk):
            zj = x[j:j + chunk].detach().requires_grad_(True)
            od = _depth_out(m, zj, H, W, rope[j:j + chunk])
            out.append(torch.autograd.grad(od, zj, grad_outputs=gD[j:j + chunk].to(od.dtype))[0].float())
    g = torch.cat(out)
    g[:, :m.patch_start_idx] = 0
    return g


def _lg(t, eps=1e-12):
    return torch.log(t.clamp_min(eps))


def cam_features(gc, ms, prev, ps):
    """ĝ_c (per frame × token type rms), φ_f (S,4)"""
    rms = lambda t: t.pow(2).mean(dim=(1, 2), keepdim=True).sqrt()
    r_cam, r_reg, r_pat = rms(gc[:, :1]), rms(gc[:, 1:ps]), rms(gc[:, ps:])
    gh = torch.cat([gc[:, :1] / r_cam.clamp_min(1e-30), gc[:, 1:ps] / r_reg.clamp_min(1e-30), gc[:, ps:] / r_pat.clamp_min(1e-30)], 1)
    le = _lg(ms["E_f"] + EPS_E)
    ratio = le - prev if prev is not None else torch.zeros_like(le)
    phi = torch.stack([le, ratio, _lg(r_cam.flatten()), _lg(r_pat.flatten())], -1)
    return gh, phi, le


def depth_features(gd, ms, prev, ps):
    """ĝ_d (per frame rms over patches), φ_p (S,Np,4)"""
    gp = gd[:, ps:]
    nrm = gp.norm(dim=-1)                                               # (S,Np)
    rf = nrm.pow(2).mean(dim=1, keepdim=True).sqrt()                    # rms_f of the per-token norm
    gh = gd / rf[..., None].clamp_min(1e-30)
    le = _lg(ms["E_p"] + EPS_E)
    ratio = le - prev if prev is not None else torch.zeros_like(le)
    phi = torch.stack([le, ratio, torch.log1p(ms["n_p"]), _lg(nrm / rf.clamp_min(1e-30), 1e-6)], -1)
    return gh, phi, le


def refine_call(ref, m, x, d, pose, mt, rope, H, W, S, prev, ckpt=False):
    """one v8 call.  x state, d / pose its decode (detached).  prev = (log E_f prev, log E_p prev) or None.
    -> x_new (graph through ref if grad enabled), new prev, stats"""
    from torch.utils.checkpoint import checkpoint
    ps = m.patch_start_idx
    call = (lambda f, *a: checkpoint(f, *a, use_reentrant=False)) if ckpt else (lambda f, *a: f(*a))
    # ① camera half
    with torch.no_grad(), torch.autocast("cuda", enabled=False):
        ms0 = match_stats(d.float(), pose.float(), mt, H, W)
    gc = cam_grad(m, x, d, pose, mt, rope, H, W)
    with torch.no_grad():
        ghc, phif, lef = cam_features(gc, ms0, prev[0] if prev else None, ps)
    x1 = call(ref.cam_half, x, ghc, phif, rope, S, gc).float()
    lc = dict(ref.log_c)
    # ② depth half
    d1, p1 = decode_dp(m, x1.detach(), rope, H, W)
    with torch.no_grad(), torch.autocast("cuda", enabled=False):
        ms1 = match_stats(d1, p1, mt, H, W)
    gd = depth_grad(m, x1.detach(), d1, p1, mt, rope, H, W)
    with torch.no_grad():
        ghd, phip, lep = depth_features(gd, ms1, prev[1] if prev else None, ps)
    x2 = call(ref.depth_half, x1, ghd, phip, rope, S, gd).float()
    ldd = dict(ref.log_d)
    with torch.no_grad():
        zr = float(x[:, ps:].float().pow(2).mean().sqrt())
        rms = lambda t: float(t.pow(2).mean().sqrt())
        nn_ = max(ms0["n"], 1)
        st = dict(E_in=float(ms0["rho"].sum() / nn_), n_in=ms0["n"], E_mid=float(ms1["rho"].sum() / max(ms1["n"], 1)),
                  rho_f=float((lef - prev[0]).exp().mean()) if prev else 1.0,
                  gc_patch=rms(gc[:, ps:]) / zr, gc_cam=rms(gc[:, :1]) / rms(x[:, :1].float()), gd_patch=rms(gd[:, ps:]) / zr,
                  frac_patch_matched=float((ms1["n_p"] > 0).float().mean()))
        st.update({f"c_{k}": v for k, v in lc.items()}); st.update({f"d_{k}": v for k, v in ldd.items()})
    return x2, (lef, lep), st
