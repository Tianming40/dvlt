#!/usr/bin/env python3
"""Why does train v1 fail on s10?  Inference-only ablations on s10 (27 frames) and on 8-frame windows of s10 (frames 0-7, 9-16,
18-25, averaged), real RoMa matches:
  DVLT schedule K16 | untrained constant-gate loop without / with RMS | trained lora_res: full, LoRA only (U zeroed),
  U only (LoRA zeroed), full without RMS.  Also prints the RMS of DVLT@16's state on s10 vs the training RMS target.
  -> out/reproj_train/diag_s10/{summary.txt, diag.json}"""
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from dvlt_probe import Probe  # noqa: E402
from reproj_train.model import ResidualLoop  # noqa: E402
from reproj_train.evaluate import s10_data, run_loop, run_dvlt, load_trained  # noqa: E402
from types import SimpleNamespace  # noqa: E402

OUT = f"{ROOT}/out/reproj_train/diag_s10"
KS = [4, 8, 16, 24, 32]
WINDOWS = [list(range(0, 8)), list(range(9, 17)), list(range(18, 26))]


def subset(image, gt, mt, idx, H, W):
    dev = image.device
    idx_t = torch.tensor(idx, device=dev)
    remap = torch.full((image.shape[1],), -1, dtype=torch.long, device=dev); remap[idx_t] = torch.arange(len(idx), device=dev)
    fs, pix = mt["src"] // (H * W), mt["src"] % (H * W)
    keep = (remap[fs] >= 0) & (remap[mt["tgt"]] >= 0)
    m2 = dict(src=remap[fs[keep]] * H * W + pix[keep], tgt=remap[mt["tgt"][keep]], u=mt["u"][keep])
    c2w = gt["c2w"][idx_t]; c2w = torch.linalg.inv(c2w[0])[None] @ c2w
    return image[:, idx_t], dict(depth=gt["depth"][idx_t], K=gt["K"], c2w=c2w), m2


def unwrap(m):
    attn = m.recurrent_blocks[0].global_attn.attn
    if hasattr(attn.qkv, "base"):
        attn.qkv, attn.proj = attn.qkv.base, attn.proj.base


def main():
    os.makedirs(OUT, exist_ok=True)
    P = Probe("nvidia/dvlt", max_frames=None); m = P.m; m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    dev = next(m.parameters()).device
    image, gt, roma, _ = s10_data(dev, P.img_size, 3000)
    H, W = image.shape[-2:]
    sets = {"s10_27": [(image, gt, roma)], "s10_8x3": [subset(image, gt, roma, w, H, W) for w in WINDOWS]}
    ck = torch.load(f"{ROOT}/out/reproj_train/lora_res/best.pt", map_location="cpu")
    tgt_rms = ck["target_rms"]
    # RMS of DVLT@16 on s10 vs the training target
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        x, rope, (B, S, _, _) = P.init_state(image)
        x = x.float(); x0rms = float(x.pow(2).mean().sqrt()); ts = torch.linspace(0, 1, 16).tolist()
        for i in range(16):
            x = m._interval_step(x, ts[i], ts[i + 1] if i + 1 < 16 else 1.0, rope, B, S).float()
    L = [f"RMS of the state on s10: x0 {x0rms:.3f}, DVLT@16 {float(x.pow(2).mean().sqrt()):.3f} | training RMS target (ScanNet DVLT@16) {tgt_rms:.3f}"]
    print(L[-1], flush=True)

    mean = lambda ds: {k: float(np.mean([d[k] for d in ds])) for k in ds[0]}
    res = {}

    def configs():
        unwrap(m)
        yield "untrained_noRMS", ResidualLoop(m, lora_rank=0, target_rms=None).to(dev)
        yield "untrained_RMS", ResidualLoop(m, lora_rank=0, target_rms=tgt_rms).to(dev)
        unwrap(m); loop, _ = load_trained(m, f"{ROOT}/out/reproj_train/lora_res/best.pt", dev)
        yield "trained_full", loop
        loop.stat.target_rms = None
        yield "trained_full_noRMS", loop
        loop.stat.target_rms = tgt_rms
        with torch.no_grad():
            saved = [p.clone() for p in (loop.U.p2.weight, loop.U.p2.bias, loop.U.c2.weight, loop.U.c2.bias)]
            for p in (loop.U.p2.weight, loop.U.p2.bias, loop.U.c2.weight, loop.U.c2.bias):
                p.zero_()
        yield "trained_LoRA_only", loop
        with torch.no_grad():
            for p, s in zip((loop.U.p2.weight, loop.U.p2.bias, loop.U.c2.weight, loop.U.c2.bias), saved):
                p.copy_(s)
            for p in (loop.lora[1], loop.lora[3]):
                p.zero_()
        yield "trained_U_only", loop

    for name, items in sets.items():
        b = mean([run_dvlt(P, SimpleNamespace(m=m), im, g, mt) for im, g, mt in items])
        res.setdefault(name, {})["dvlt_K16"] = b
        L.append(f"[{name}] DVLT K16: absrel {b['absrel']:.4f} | rays ATE {b['ate_rays']:.4f} rot {b['rot_rays']:.2f} | head ATE {b['ate']:.4f} "
                 f"rot {b['rot']:.2f} | res {b['res_med']:.2f}")
        print(L[-1], flush=True)
    for cname, loop in configs():
        use = cname.startswith("trained")
        for name, items in sets.items():
            outs = [run_loop(loop, P, im, g, mt, KS, use) for im, g, mt in items]
            r = {k: mean([o[k] for o in outs]) for k in KS}
            res[name][cname] = r
            for k in KS:
                q = r[k]
                L.append(f"[{name}] {cname} K{k}: absrel {q['absrel']:.4f} | rays ATE {q['ate_rays']:.4f} rot {q['rot_rays']:.2f} | "
                         f"head ATE {q['ate']:.4f} rot {q['rot']:.2f} | res {q['res_med']:.2f}")
            print("\n".join(L[-len(KS):]), flush=True)
    open(f"{OUT}/summary.txt", "w").write("\n".join(L) + "\n")
    json.dump(res, open(f"{OUT}/diag.json", "w"), indent=1)
    print("saved", OUT, flush=True)


if __name__ == "__main__":
    main()
