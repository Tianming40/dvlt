#!/usr/bin/env python3
"""Per-pixel GT for the stage-3 clips (the stage-3 cache only holds patch-level GT).

For every clip file of /storage/user/zhtia/resopt_cache/{large/train, small/val, small/ood_bf} re-read the raw depth, poses and
intrinsics of the SAME frames (scene + frame ids stored in the file) from ScanNet / BundleFusion, apply DVLT's preprocessing
(to_model_res: longest side -> 504, centre crop to a multiple of 14), so the depth is pixel-aligned with the cached image.
Saved per clip (corner pixel convention like the RoMa matches: pixel centre = index + 0.5):
  depth (S,H,W) fp16 metres (0 = invalid) | K (3,3) float32 (cx, cy shifted by +0.5) | c2w (S,4,4) float32, frame 0 = identity
  | image_file (path of the cached clip holding the image)
Sanity check: per-patch mean log depth vs the cached patch-level x_gt[..., 0] (should agree up to the nearest-neighbour resize).
  python reproj_train/prep_gt.py [split ...]  (skips clips already done) -> /storage/user/zhtia/reproj_train_cache/{train,val,ood_bf}/<clip>.npz
"""
import glob
import os
import sys

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from residual_opt.data_scannet import SCANNET, BUNDLEFUSION, _pose, _bf_intrinsics, to_model_res  # noqa: E402

SRC = "/storage/user/zhtia/resopt_cache"
DST = "/storage/user/zhtia/reproj_train_cache"
SPLITS = {"train": f"{SRC}/large/train", "val": f"{SRC}/small/val", "ood_bf": f"{SRC}/small/ood_bf"}
PS = 14


def read_raw(scene, frames, bf):
    if bf:
        d = os.path.join(BUNDLEFUSION, scene, scene)
        K = _bf_intrinsics(d)
        depth = np.stack([np.asarray(Image.open(os.path.join(d, f"frame-{i:06d}.depth.png")), dtype=np.float32) / 1000.0 for i in frames])
        poses = [_pose(os.path.join(d, f"frame-{i:06d}.pose.txt")) for i in frames]
    else:
        d = os.path.join(SCANNET, scene)
        K = np.loadtxt(os.path.join(d, "intrinsic", "intrinsic_depth.txt"), dtype=np.float32)[:3, :3]
        depth = np.stack([np.asarray(Image.open(os.path.join(d, "depth", f"{i}.png")), dtype=np.float32) / 1000.0 for i in frames])
        poses = [_pose(os.path.join(d, "pose", f"{i}.txt")) for i in frames]
    return depth, np.stack(poses), K


def main():
    only = sys.argv[1:] or list(SPLITS)
    for split, src in SPLITS.items():
        if split not in only:
            continue
        os.makedirs(f"{DST}/{split}", exist_ok=True)
        files = sorted(glob.glob(f"{src}/*.npz"))
        errs = []
        for n, f in enumerate(files):
            if os.path.exists(f"{DST}/{split}/{os.path.basename(f)}"):
                continue
            z = np.load(f)
            scene, frames = str(z["scene"]), z["frames"].tolist()
            depth, c2w, K = read_raw(scene, frames, split == "ood_bf")
            dm, Km = to_model_res(depth, K, img_size=504, patch=PS)
            S, H, W = dm.shape
            assert (H, W) == tuple(z["image"].shape[-2:]), (f, dm.shape, z["image"].shape)
            Km = Km.copy(); Km[0, 2] += 0.5; Km[1, 2] += 0.5                       # -> corner convention
            rel = np.linalg.inv(c2w[0])[None] @ c2w
            # sanity: per-patch mean log depth vs cached x_gt (patches with >= 50 % valid depth)
            gh, gw = H // PS, W // PS
            blk = dm.reshape(S, gh, PS, gw, PS).transpose(0, 1, 3, 2, 4).reshape(S, gh * gw, PS * PS)
            val = blk > 0
            ok = val.mean(-1) >= 0.5
            mlog = np.where(val, np.log(np.clip(blk, 1e-6, None)), 0).sum(-1) / np.maximum(val.sum(-1), 1)
            errs.append(float(np.median(np.abs(mlog[ok] - z["x_gt"][..., 0][ok]))) if ok.any() else float("nan"))
            np.savez(f"{DST}/{split}/{os.path.basename(f)}", depth=dm.astype(np.float16), K=Km.astype(np.float32),
                     c2w=rel.astype(np.float32), image_file=f)
            if n % 100 == 0:
                print(f"[{split}] {n}/{len(files)} {os.path.basename(f)} {scene} {frames[0]}..{frames[-1]} | valid {float((dm > 0).mean()):.2f} | "
                      f"|patch log depth - cached x_gt| median {errs[-1]:.4f}", flush=True)
        print(f"[{split}] done: {len(files)} clips -> {DST}/{split} | median |log depth - x_gt| over clips {np.nanmedian(errs):.4f} "
              f"(max {np.nanmax(errs):.4f})", flush=True)


if __name__ == "__main__":
    main()
