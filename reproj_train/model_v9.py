"""reproj_train v9 = v8 + anchor to z16 (design: reproj_loop/README.md, "v9").

Per call:  z_{k+1} = z_k + Δz_v8(z_k) + γ_type · (z16 − z_k)
  Δz_v8 = v8 camera half + depth half (unchanged, model_v8.refine_call); z16 = DVLT@16 state (fixed, = the prior's answer);
  γ = sigmoid(θ) per token type (camera / registers / patches), init 0.1, learned.
  E_prior = γ/2 |z − z16|² (a true gradient) -> fixed point = balance of data step and anchor; kills drift in energy-invisible directions.
Training (train_v9): K ~ U{32..96} calls without gradient, backprop through the last b calls, GT loss ONLY on the last call (truncated DEQ)."""
import math
import os
import sys

import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from reproj_train.model_v8 import (RefinerV8, decode_all, dvlt16, energy_head, metrics, metrics_eval, refine_call,  # noqa: E402,F401
                                   train_loss)


class RefinerV9(RefinerV8):
    def __init__(self, block, ps=5, gamma0=0.1, **kw):
        super().__init__(block, ps=ps, **kw)
        self.gamma_logit = nn.Parameter(torch.full((3,), math.log(gamma0 / (1 - gamma0))))

    def gamma(self):
        return torch.sigmoid(self.gamma_logit)

    def gamma_tok(self, T):
        g = self.gamma()
        return torch.cat([g[0:1], g[1:2].expand(self.ps - 1), g[2:3].expand(T - self.ps)])

    def param_groups(self, lr_base, lr_folded, lr_new, wd_new=0.01, lr_gamma=1e-3):
        return super().param_groups(lr_base, lr_folded, lr_new, wd_new) + [
            dict(params=[self.gamma_logit], lr=lr_gamma, weight_decay=0.0, name="gamma")]


def refine_call_v9(ref, m, x, z16, d, pose, mt, rope, H, W, S, prev, ckpt=False):
    """one v9 call = v8 call + γ (z16 − x).  -> x_new, prev, stats"""
    ps = m.patch_start_idx
    x2, prev, st = refine_call(ref, m, x, d, pose, mt, rope, H, W, S, prev, ckpt=ckpt)
    g = ref.gamma_tok(x.shape[1]).to(x2.dtype)
    anc = g[None, :, None] * (z16 - x)
    xn = x2 + anc
    with torch.no_grad():
        rel = lambda a, b: float(a.float().norm() / b.float().norm().clamp_min(1e-12))
        gv = ref.gamma()
        dd = x2 - x
        st.update(gamma_cam=float(gv[0]), gamma_reg=float(gv[1]), gamma_patch=float(gv[2]),
                  anc_patch=rel(anc[:, ps:], x[:, ps:]), anc_cam=rel(anc[:, :1], x[:, :1]),
                  data_patch=rel(dd[:, ps:], x[:, ps:]), data_cam=rel(dd[:, :1], x[:, :1]),
                  step_patch=rel((xn - x)[:, ps:], x[:, ps:]), step_cam=rel((xn - x)[:, :1], x[:, :1]),
                  dist16_patch=rel((x - z16)[:, ps:], z16[:, ps:]), dist16_cam=rel((x - z16)[:, :1], z16[:, :1]),
                  cos_data_anc=float((dd.float() * anc.float()).sum() / (dd.float().norm() * anc.float().norm()).clamp_min(1e-30)))
    return xn, prev, st
