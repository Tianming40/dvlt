#!/usr/bin/env python3
"""Cheap check before v5: start from DVLT@16 (own schedule) on s10, then keep calling the SAME block with g = 0 (no data) and
the time-conditioned gates replaced, 16 more calls.  Variants:
  ones      s_attn = s_mlp = s_out = 1                       (gates simply removed)
  last      s_attn, s_mlp, s_out = gate net at (1, 1)          (= repeating DVLT's last step)
  last_no   s_attn, s_mlp at (1, 1), s_out = 1                (gates folded into LayerScale, s_out removed)
  last_pin  last_no + per-frame patch RMS pinned to its z16 value after every call
Per call: AbsRel / ATE / rot / focal (official rays_to_pose cameras), held-out RoMa energy, |Δz|/|z| (patches), patch RMS.
python reproj_train/gateless_check.py -> out/reproj_train/gateless_check/{result.json, summary.txt}"""
import json
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from dvlt_probe import Probe  # noqa: E402
from reproj_train.eval_v4_s10 import s10  # noqa: E402
from reproj_train.model_v4 import energy, metrics_eval  # noqa: E402

OUT = f"{ROOT}/out/reproj_train/gateless_check"
N_CALLS = 16


def sub(blk, x, s, pos):
    """DepthScaledAttentionBlock forward with given gate vectors s = (s_attn, s_mlp, s_out) (None -> 1)."""
    s_attn, s_mlp, s_out = s
    b = blk.ls1(blk.attn(blk.norm1(x), pos=pos))
    x = x + (b if s_attn is None else s_attn * b)
    b = blk.ls2(blk.mlp(blk.norm2(x)))
    x = x + (b if s_mlp is None else s_mlp * b)
    return x if s_out is None else s_out * x


def call(block, x, gates, rope, S):
    BS, P, C = x.shape
    x = sub(block.frame_attn, x, gates["frame"], rope)
    x = sub(block.global_attn, x.reshape(1, S * P, C), gates["global"], None)
    return x.reshape(S, P, C)


@torch.no_grad()
def decode_metrics(m, x, rope, H, W, clip, mt_held):
    S = x.shape[0]
    ds, rs = [], []
    for j in range(0, S, 4):
        pr = m._decode(x[j:j + 4], H, W, 1, len(x[j:j + 4]), rope[j:j + 4])
        ds.append(pr["depth"][0, ..., 0].float()); rs.append(pr["rays"][0].float())
    d, r = torch.cat(ds), torch.cat(rs)
    out = metrics_eval(d, r, clip["gt"])
    with torch.autocast("cuda", enabled=False):
        out["E_held"] = float(energy(d, r, mt_held, H, W, reduce="mean")[0])
    return out


@torch.no_grad()
def main():
    os.makedirs(OUT, exist_ok=True)
    P = Probe("nvidia/dvlt", max_frames=None); m = P.m; m.eval()
    dev = next(m.parameters()).device
    clip, mt_in, mt_held, _ = s10(dev, 500)
    x, rope, (B, S, H, W) = P.init_state(clip["image"])
    ps = m.patch_start_idx
    block = m.recurrent_blocks[0]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        x = x.float(); ts = torch.linspace(0, 1, 16).tolist()
        for i in range(16):
            x = m._interval_step(x, ts[i], ts[i + 1] if i + 1 < 16 else 1.0, rope, B, S).float()
    z16 = x.clone()
    rms16 = z16[:, ps:].pow(2).mean((1, 2), keepdim=True).sqrt()          # per frame
    tp = torch.tensor([[1.0, 1.0]], device=dev)
    sf = block.frame_attn.depth_scale(tp).unsqueeze(1).float().chunk(3, -1)
    sg = block.global_attn.depth_scale(tp).unsqueeze(1).float().chunk(3, -1)
    gstat = {f"{n}_{k}": dict(mean=float(v.mean()), min=float(v.min()), max=float(v.max()))
             for n, s in (("frame", sf), ("global", sg)) for k, v in zip(("attn", "mlp", "out"), s)}
    variants = {
        "ones": dict(frame=(None, None, None), global_=(None, None, None), pin=False),
        "last": dict(frame=sf, global_=sg, pin=False),
        "last_no": dict(frame=(sf[0], sf[1], None), global_=(sg[0], sg[1], None), pin=False),
        "last_pin": dict(frame=(sf[0], sf[1], None), global_=(sg[0], sg[1], None), pin=True),
    }
    res = dict(gates_at_1_1=gstat, z16=None, runs={})
    with torch.autocast("cuda", dtype=torch.bfloat16):
        res["z16"] = decode_metrics(m, z16, rope, H, W, clip, mt_held)
    print("z16", res["z16"], flush=True)
    for name, v in variants.items():
        g = dict(frame=v["frame"], **{"global": v["global_"]})
        x = z16.clone(); per = []
        for k in range(1, N_CALLS + 1):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                xn = call(block, x, g, rope, S).float()
            if v["pin"]:
                r = xn[:, ps:].pow(2).mean((1, 2), keepdim=True).sqrt()
                xn = torch.cat([xn[:, :ps], xn[:, ps:] * (rms16 / r)], 1)
            dz = float((xn - x)[:, ps:].norm() / x[:, ps:].norm())
            x = xn
            row = dict(call=k, dz=dz, rms=float(x[:, ps:].pow(2).mean().sqrt()), drift=float((x - z16)[:, ps:].norm() / z16[:, ps:].norm()))
            if k in (1, 2, 4, 8, 12, 16):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    row.update(decode_metrics(m, x, rope, H, W, clip, mt_held))
            per.append(row)
            print(name, {a: round(b, 4) for a, b in row.items()}, flush=True)
        res["runs"][name] = per
    json.dump(res, open(f"{OUT}/result.json", "w"), indent=1)
    L = [f"s10, start = DVLT@16 (own schedule), then {N_CALLS} calls of the same block with g = 0; z16 RMS(patch) "
         f"{float(z16[:, ps:].pow(2).mean().sqrt()):.3f}", "gate vectors at (t_now, t_next) = (1, 1): " +
         "; ".join(f"{k} mean {v['mean']:.3f} [{v['min']:.2f}, {v['max']:.2f}]" for k, v in gstat.items()), "",
         f"{'':10s} {'call':>4s} {'AbsRel':>7s} {'ATE':>7s} {'rot°':>6s} {'focal':>6s} {'E_held':>7s} {'|Δz|/|z|':>9s} {'drift':>7s} {'RMS':>6s}",
         f"{'z16':10s} {0:4d} {res['z16']['absrel']:7.4f} {res['z16']['ate']:7.4f} {res['z16']['rot']:6.3f} {res['z16']['focal']:6.3f} "
         f"{res['z16']['E_held']:7.2f}"]
    for name, per in res["runs"].items():
        for r in per:
            if "absrel" in r:
                L.append(f"{name:10s} {r['call']:4d} {r['absrel']:7.4f} {r['ate']:7.4f} {r['rot']:6.3f} {r['focal']:6.3f} {r['E_held']:7.2f} "
                         f"{100 * r['dz']:8.3f}% {100 * r['drift']:6.2f}% {r['rms']:6.3f}")
    txt = "\n".join(L); print(txt)
    open(f"{OUT}/summary.txt", "w").write(txt + "\n")


if __name__ == "__main__":
    main()
