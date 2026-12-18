"""reproj_train v5 = refiner on top of DVLT@16 (design: reproj_loop/README.md "Refiner architecture — FINAL simplified version" + the
"MLP decision" line after it).

Per sample DVLT runs 16 steps of its own schedule (frozen, no grad) -> z16.  The refiner is then called K times; one call:
  decode -> E_in (Huber reprojection energy, ray-fitted rigid cameras, as v4) -> g_d, g_r = VJP through the frozen depth / ray head
  -> step length along each path (exact Gauss-Newton / Cauchy step): g̃ = η g,  η = |g|² / |J g|²  (J g by finite difference)
  -> with z fixed during the call and m = 0:
       FA:    m += W_oᶠ softmax(QKᵀ/8) W_vᶠ g̃_r                 Q, K from LN₁(z+m), frozen; per frame, RoPE
       MLP_F: m += MLP_F(LN₂(z+m)) − MLP_F(LN₂ z)
       GA:    m += W_oᴳ softmax(QKᵀ/8) W_vᴳ g̃_d                 Q, K from LN₁(z+m), frozen; all frames
       MLP_G: m += MLP_G(LN₂(z+m)) − MLP_G(LN₂ z) + W_oᵍ(softplus(W_s h) ⊙ W_iᵍ [g̃_d; g̃_r])   (h = MLP_G hidden at z+m)
     z ← z + α m
  No bias on any path that carries g̃  =>  g̃ = 0 gives m = 0 exactly (the refiner is stationary by construction).
Weights from DVLT's loop block: W_v = the value rows of qkv; W_o = diag(LayerScale γ₁ · s_attn(1,1)) · proj; fc2 = diag(γ₂ · s_mlp(1,1))
· fc2 (the time gates are folded at DVLT's last step (t_now, t_next) = (1, 1); s_out is dropped).  Q / K / q-k norm / LN₁ frozen;
W_v, W_o, LN₂, fc1, fc2 fully trainable; new: W_iᵍ, W_s, W_oᵍ (zero-init), α (init 0.01).
"""
import copy
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from reproj_train.model_v4 import energy, gt_loss_cams, metrics_eval, reproj_residual_cams, rigid_cameras  # noqa: E402,F401


# ----------------------------------------------------------------------------- one DVLT sublayer pair, refiner form
class _Sub(nn.Module):
    """attention (weights from the state, values from the gradient) + MLP of one DepthScaledAttentionBlock"""

    def __init__(self, blk, use_rope):
        super().__init__()
        C = blk.attn.qkv.in_features
        self.h, self.dh, self.C = blk.attn.num_heads, C // blk.attn.num_heads, C
        dev = blk.attn.qkv.weight.device
        with torch.no_grad():
            s = blk.depth_scale(torch.tensor([[1.0, 1.0]], device=dev)).float()[0]
            s_attn, s_mlp = s[:C], s[C:2 * C]
            g1 = blk.ls1.gamma.float() if hasattr(blk.ls1, "gamma") else torch.ones(C, device=dev)
            g2 = blk.ls2.gamma.float() if hasattr(blk.ls2, "gamma") else torch.ones(C, device=dev)
        # frozen routing: LN₁, q / k projection, q / k norm (RoPE is parameter-free)
        self.ln1 = copy.deepcopy(blk.norm1)
        self.qk = nn.Linear(C, 2 * C)
        self.qn, self.kn = copy.deepcopy(blk.attn.q_norm), copy.deepcopy(blk.attn.k_norm)
        # trainable value / output on the gradient path: NO bias (g̃ = 0 -> message 0)
        self.wv = nn.Linear(C, C, bias=False)
        self.wo = nn.Linear(C, C, bias=False)
        # trainable MLP (difference form, biases cancel)
        self.ln2 = copy.deepcopy(blk.norm2)
        self.fc1 = copy.deepcopy(blk.mlp.fc1)
        self.act = copy.deepcopy(blk.mlp.act)
        self.fc2 = copy.deepcopy(blk.mlp.fc2)
        with torch.no_grad():
            W = blk.attn.qkv.weight.float()
            self.qk.weight.copy_(W[: 2 * C]); self.qk.bias.copy_(blk.attn.qkv.bias.float()[: 2 * C])
            self.wv.weight.copy_(W[2 * C:])
            self.wo.weight.copy_((g1 * s_attn)[:, None] * blk.attn.proj.weight.float())
            self.fc2.weight.copy_((g2 * s_mlp)[:, None] * blk.mlp.fc2.weight.float())
            self.fc2.bias.copy_(g2 * s_mlp * blk.mlp.fc2.bias.float())
        object.__setattr__(self, "rope", blk.attn.rope if use_rope else None)        # parameter-free, not registered
        for mod in (self.ln1, self.qk, self.qn, self.kn):
            for p in mod.parameters():
                p.requires_grad_(False)
        for mod in (self.wv, self.wo, self.ln2, self.fc1, self.fc2):       # copies of frozen DVLT weights -> switch training on
            for p in mod.parameters():
                p.requires_grad_(True)

    def attn_msg(self, x, gval, pos=None):
        """x (B, N, C) state for Q / K; gval (B, N, C) gradient values -> message (B, N, C)"""
        B, N, C = x.shape
        qk = self.qk(self.ln1(x)).reshape(B, N, 2, self.h, self.dh).permute(2, 0, 3, 1, 4)
        q, k = self.qn(qk[0]), self.kn(qk[1])
        if self.rope is not None and pos is not None:
            q, k = self.rope(q, pos), self.rope(k, pos)
        v = self.wv(gval).reshape(B, N, self.h, self.dh).transpose(1, 2)
        o = F.scaled_dot_product_attention(q.to(v.dtype), k.to(v.dtype), v)
        return self.wo(o.transpose(1, 2).reshape(B, N, C))

    def hidden(self, x):
        return self.act(self.fc1(self.ln2(x)))

    def mlp(self, x):
        return self.fc2(self.hidden(x))


class Refiner(nn.Module):
    def __init__(self, block, r=256, alpha0=0.01, open_cam=False, use_loc=True):
        super().__init__()
        self.open_cam = open_cam                                   # v6: the camera token's own gradient is fed in (token_grad_v5)
        self.fa = _Sub(block.frame_attn, use_rope=True)
        self.ga = _Sub(block.global_attn, use_rope=False)
        C, Hd = self.fa.C, self.ga.fc1.out_features
        self.use_loc = use_loc                                     # v6: False = no local branch (trace: it was 97 % of the step)
        if use_loc:
            self.wi = nn.Linear(2 * C, r, bias=False)              # W_iᵍ on [g̃_d; g̃_r]
            self.ws = nn.Linear(Hd, r)                             # W_s on the MLP_G hidden -> per-token gain
            self.wog = nn.Linear(r, C, bias=False)                 # W_oᵍ, zero-init
            nn.init.zeros_(self.wog.weight)
        self.alpha = nn.Parameter(torch.tensor(float(alpha0)))
        if open_cam:                                               # v6: gates on the camera token's g̃ (depth, ray), zero-init
            self.cam_gate = nn.Parameter(torch.zeros(2))           #   -> at init exactly the v5 refiner
        self.log = {}

    def forward(self, z, gd, gr, rope, S):
        """z (S, T, C) state (fixed during the call); gd, gr (S, T, C) curvature-scaled gradients (0 on special tokens);
        rope (S, T, 2) -> z + α m"""
        _, T, C = z.shape
        if self.open_cam:                                          # camera token (index 0) values scaled by the learned gates
            cm = torch.zeros(1, T, 1, device=z.device, dtype=gd.dtype); cm[:, 0] = 1
            gd = gd * (1 - cm) + gd * cm * self.cam_gate[0].to(gd.dtype)
            gr = gr * (1 - cm) + gr * cm * self.cam_gate[1].to(gr.dtype)
        base_f, base_g = self.fa.mlp(z), self.ga.mlp(z)
        m_fa = self.fa.attn_msg(z, gr, rope)                                                   # FA (m = 0 before)
        m = m_fa
        m_mf = self.fa.mlp(z + m) - base_f                                                     # MLP_F
        m = m + m_mf
        x = (z + m).reshape(1, S * T, C)
        m_ga = self.ga.attn_msg(x, gd.reshape(1, S * T, C)).reshape(S, T, C)                  # GA
        m = m + m_ga
        h = self.ga.hidden(z + m)
        loc = self.wog(F.softplus(self.ws(h)) * self.wi(torch.cat([gd, gr], -1))) if self.use_loc else torch.zeros_like(m)
        m_mg = self.ga.fc2(h) - base_g
        m = m + m_mg + loc                                                                     # MLP_G
        with torch.no_grad():                                                                  # per-call diagnostics (relative to |z|)
            zn = z.float().norm()
            rel = lambda t: float(t.float().norm() / zn)
            dsc = -(gd + gr).float()                                                           # the proposed GN steps of both paths
            cos = lambda t: float((t.float() * dsc).sum() / (t.float().norm() * dsc.norm()).clamp_min(1e-30))
            self.log = dict(m=rel(m), m_fa=rel(m_fa), m_mf=rel(m_mf), m_ga=rel(m_ga), m_mg=rel(m_mg), loc=rel(loc),
                            cos_m=cos(m), cos_fa=cos(m_fa), cos_ga=cos(m_ga), alpha=float(self.alpha),
                            m_patch_max=float((m.float().norm(dim=-1) / z.float().norm(dim=-1).clamp_min(1e-12)).max()),
                            m_cam=float(m[:, 0].float().norm() / z[:, 0].float().norm().clamp_min(1e-12)))
            if self.open_cam:
                self.log.update(cam_gate_d=float(self.cam_gate[0]), cam_gate_r=float(self.cam_gate[1]))
            if getattr(self, "keep_parts", False):                                             # analysis only (trace_v5_s10.py)
                self.parts = {k: (self.alpha * v).detach().float() for k, v in
                              dict(fa=m_fa, mf=m_mf, ga=m_ga, mg=m_mg, loc=loc).items()}
        return z + self.alpha * m

    def param_groups(self, lr_base, lr_folded, lr_new, lr_alpha):
        base, folded = [], []
        for s in (self.fa, self.ga):
            base += [s.wv.weight] + list(s.ln2.parameters()) + list(s.fc1.parameters())
            folded += [s.wo.weight] + list(s.fc2.parameters())
        new = list(self.wi.parameters()) + list(self.ws.parameters()) + list(self.wog.parameters()) if self.use_loc else []
        return [g for g in [dict(params=base, lr=lr_base, weight_decay=0.0, name="base"),
                dict(params=folded, lr=lr_folded, weight_decay=0.0, name="folded"),
                dict(params=new, lr=lr_new, weight_decay=0.01, name="new"),
                dict(params=[self.alpha] + ([self.cam_gate] if self.open_cam else []), lr=lr_alpha, weight_decay=0.0, name="alpha")]
                if g["params"]]


# ----------------------------------------------------------------------------- DVLT plumbing
@torch.no_grad()
def dvlt16(P, image, K=16):
    """original DVLT, its own K-step schedule -> state (S, T, C) float, rope, (B, S, H, W)"""
    x, rope, (B, S, H, W) = P.init_state(image)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        x = x.float(); ts = torch.linspace(0, 1, K).tolist()
        for i in range(K):
            x = P.m._interval_step(x, ts[i], ts[i + 1] if i + 1 < K else 1.0, rope, B, S).float()
    return x, rope, (B, S, H, W)


def decode(m, x, rope, H, W, chunk=4):
    """-> depth (S,H,W), rays (S,H,W,6), float"""
    ds, rs = [], []
    for j in range(0, x.shape[0], chunk):
        pr = m._decode(x[j:j + chunk], H, W, 1, len(x[j:j + chunk]), rope[j:j + chunk])
        ds.append(pr["depth"][0, ..., 0].float()); rs.append(pr["rays"][0].float())
    return torch.cat(ds), torch.cat(rs)


def decode_head(m, x, rope, H, W, which, chunk=4):
    """one decoder head only (as DVLTModel._decode): 'depth' -> (S,H,W), 'rays' -> (S,H,W,6), float"""
    from dvlt.model_components import activate_head
    outs = []
    for j in range(0, x.shape[0], chunk):
        f, p = x[j:j + chunk], rope[j:j + chunk]
        kw = dict(H=H, W=W, patch_start_idx=m.patch_start_idx, pos=p)
        if which == "depth":
            o, _ = m.depth_decoder(f, **kw)
            o, _ = activate_head(o, activation="exp_clamped", conf_activation="exp_plus_one")
            outs.append(o.reshape(len(f), H, W).float())
        else:
            o, _ = m.ray_decoder(f, **kw)
            o, _ = activate_head(o, activation="identity", conf_activation=None)
            outs.append(o.reshape(len(f), H, W, 6).float())
    return torch.cat(outs)


def token_grad_v5(m, x, d, rays, mt, rope, H, W, pstart, fd_rel=1e-3, delta=2.0, chunk=4, open_cam=False):
    """no graph.  g = dE_in/dz through the frozen depth head (g_d) and ray head (g_r) separately (as v4), each scaled by the exact
    Gauss-Newton step length along it (Cauchy step):  eta = |g|^2 / sum_n w_n |J_n g|^2,  w = Huber IRLS weight,  J g by a forward
    finite difference in fp32 (z + h g through THAT head only, the other head's output kept; h·|g| = fd_rel·|z| on the patches;
    only matches valid at both points).  g~ = eta g;  camera / register tokens -> 0.  Returns g~_d, g~_r (S, T, C) float, stats"""
    S, T, C = x.shape
    with torch.enable_grad(), torch.autocast("cuda", enabled=False):
        dl = d.detach().float().requires_grad_(True)
        rl = rays.detach().float().requires_grad_(True)
        E, r, v = energy(dl, rl, mt, H, W, reduce="sum")
        n = int(v.sum())
        if n == 0:
            zz = torch.zeros_like(x, dtype=torch.float32)
            return zz, zz.clone(), dict(E_in=0.0, n_in=0)
        gD, gR = torch.autograd.grad(E, (dl, rl))
    gds, grs = [], []
    with torch.enable_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for j in range(0, S, chunk):
            zj = x[j:j + chunk].detach().requires_grad_(True)
            pr = m._decode(zj, H, W, 1, len(zj), rope[j:j + chunk])
            od, orr = pr["depth"][0, ..., 0], pr["rays"][0]
            gds.append(torch.autograd.grad(od, zj, grad_outputs=gD[j:j + chunk].to(od.dtype), retain_graph=True)[0].float())
            grs.append(torch.autograd.grad(orr, zj, grad_outputs=gR[j:j + chunk].to(orr.dtype))[0].float())
    gd, gr = torch.cat(gds), torch.cat(grs)
    gcam = (gd[:, :1].clone(), gr[:, :1].clone())                  # camera-token gradient (v6), scaled separately below
    gd[:, :pstart] = 0; gr[:, :pstart] = 0
    st = dict(E_in=float(E) / n, n_in=n)
    with torch.no_grad(), torch.autocast("cuda", enabled=False):
        xf = x.detach().float()
        d0, r0 = decode_head(m, xf, rope, H, W, "depth"), decode_head(m, xf, rope, H, W, "rays")
        k0, R0, c0 = rigid_cameras(r0)
        res0, v0 = reproj_residual_cams(d0, k0, R0, c0, mt, H, W)
        rn = res0.norm(dim=-1)
        w = torch.where(rn < delta, torch.ones_like(rn), delta / rn.clamp_min(1e-12)) * v0.float()
        zr = xf[:, pstart:].pow(2).mean().sqrt()
        out = []
        for name, g in (("d", gd), ("r", gr)):
            gn2 = g[:, pstart:].pow(2).sum()
            grms = g[:, pstart:].pow(2).mean().sqrt()
            if grms <= 0:
                out.append(torch.zeros_like(g)); st[f"eta_{name}"] = 0.0; continue
            h = fd_rel * zr / grms
            xp = xf + h * g
            if name == "d":
                dp = decode_head(m, xp, rope, H, W, "depth"); kp, Rp, cp = k0, R0, c0
            else:
                dp = d0; kp, Rp, cp = rigid_cameras(decode_head(m, xp, rope, H, W, "rays"))
            resp, vp = reproj_residual_cams(dp, kp, Rp, cp, mt, H, W)
            ok = (v0 & vp).float()
            Jg = (resp - res0) / h
            curv = (w * ok * Jg.pow(2).sum(-1)).sum()
            eta = gn2 / curv if curv > 0 else torch.zeros((), device=g.device)
            out.append(eta * g)
            st[f"g_{name}"] = float(grms); st[f"eta_{name}"] = float(eta); st[f"gt_{name}"] = float(eta * grms)
            st[f"pred_dE_{name}"] = float(-0.5 * eta * gn2) / n          # predicted energy decrease per match (GN model)
        if open_cam:          # camera token: its own exact GN step length along its own gradient (scales differ ~7x from patches)
            zc = xf[:, :1].pow(2).mean().sqrt()
            for i, (name, gc_) in enumerate(zip(("d", "r"), gcam)):
                gfull = torch.zeros_like(xf); gfull[:, :1] = gc_
                gn2 = gc_.pow(2).sum(); grms = gc_.pow(2).mean().sqrt()
                if grms <= 0:
                    st[f"eta_cam_{name}"] = 0.0; continue
                h = fd_rel * zc / grms
                xp = xf + h * gfull
                if name == "d":
                    dp = decode_head(m, xp, rope, H, W, "depth"); kp, Rp, cp = k0, R0, c0
                else:
                    dp = d0; kp, Rp, cp = rigid_cameras(decode_head(m, xp, rope, H, W, "rays"))
                resp, vp = reproj_residual_cams(dp, kp, Rp, cp, mt, H, W)
                ok = (v0 & vp).float()
                Jg = (resp - res0) / h
                curv = (w * ok * Jg.pow(2).sum(-1)).sum()
                eta = gn2 / curv if curv > 0 else torch.zeros((), device=gc_.device)
                out[i] = out[i] + eta * gfull
                st[f"g_cam_{name}"] = float(grms); st[f"eta_cam_{name}"] = float(eta); st[f"gt_cam_{name}"] = float(eta * grms)
                st[f"pred_dE_cam_{name}"] = float(-0.5 * eta * gn2) / n
        st["z_rms"] = float(zr)
    return out[0], out[1], st
