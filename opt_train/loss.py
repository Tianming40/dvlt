"""DVLT's original loss on a (corrected) state z, with DVLT's own camera head.

decode_full: DVLT's _decode on all 977 tokens per frame -> depth (S,H,W), rays (S,H,W,6), pose_enc (1,S,9) from the camera head
             (SimpleCameraHead on the ray decoder's camera-token output; per frame, so chunked decoding is exact)
dvlt_loss  : MultiTaskLoss as dvlt-large.yaml — pmap (‖X̂−X‖₂), depth (|d̂−d| + edge term, the latter synthetic-only -> off on
             ScanNet), ray (L1 on [dir, o/s]), cam (L1 on camera-head pose_enc: T/s, quat, 0.5·fov), normalize=True
             (pred / GT each divided by its mean point distance), frame-0 convention, no alignment.
"""
import torch

from reproj_train.model_v11 import gt_batch, make_loss  # noqa: F401  (same MultiTaskLoss config, same GT batch)


def decode_full(m, z, rope, H, W, chunk=4):
    """z (S,T,C), rope (S,T,2) -> depth (S,H,W), rays (S,H,W,6), pose_enc (1,S,9) (camera head), all float"""
    ds, rs, ps = [], [], []
    for j in range(0, z.shape[0], chunk):
        n = len(z[j:j + chunk])
        pr = m._decode(z[j:j + chunk], H, W, 1, n, rope[j:j + chunk])
        ds.append(pr["depth"][0, ..., 0].float())
        rs.append(pr["rays"][0].float())
        ps.append(pr["pose_enc"][0].float())
    return torch.cat(ds), torch.cat(rs), torch.cat(ps)[None]


def dvlt_loss(LOSS, d, rays, pose_enc, batch):
    """-> total (scalar, with grad), parts dict (floats)"""
    S, H, W = d.shape
    ones = torch.ones(1, S, H, W, device=d.device)
    pred = dict(world_points=(rays[..., 3:] + rays[..., :3] * d[..., None])[None], world_points_conf=ones,
                depth=d[None, ..., None], depth_conf=ones, rays=rays[None], pose_enc=pose_enc)
    total, pbar, tr = LOSS(pred, batch)
    parts = {k: float(v) for k, v in pbar.items()}
    for k in ("cam_loss_T", "cam_loss_R", "cam_loss_fl"):
        if k in tr:
            parts[k] = float(tr[k])
    return total, parts
