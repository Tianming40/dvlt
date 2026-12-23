"""Two-level reprojection errors of decoded per-pixel segments (o, dir, d), in pixels.

Step 0 (per frame, DVLT's own ray -> camera, rays_to_pose): rays bilinearly downsampled to patch resolution (align_corners),
    origin T_f = mean of patch-resolution origins (uniform confidence), R_f, K_f from the RANSAC homography on directions.
    -> one pinhole camera per frame, projection  π_f(X) = dehom(K_f R_fᵀ (X − T_f))  in pixel-corner convention
       (pixel centre of column x is x + 0.5, as DVLT's rays and the match u).

e1 (intra-frame, EVERY pixel i of frame f; goes to frame attention):
    X_i = o_i + d_i dir_i,     e1_i = π_f(X_i) − p_i            p_i = (x + 0.5, y + 0.5)
    = how far the frame's own 3-D point lands from its pixel once all rays of the frame share one origin.

e2 (inter-frame, per match m = (pixel i of frame A, target frame B, position u in B); goes to global attention):
    e2_m = π_A(X_B(u)) − π_A(X_A,i)        X_B(u) bilinear at u
    = inter-frame inconsistency only (the intra-frame part e1_i is removed:  π_A(X_B) − p_i = e2_m + e1_i).
    Kept SEPARATE per target frame: pair_grid scatters it to (A, B, H, W, 3) = [e2(2), has(1)]  (mean if several matches share (i, B)).

Conventions as ray_correction.py: rays (S,H,W,6) = [dir(3), origin(3)], d (S,H,W), X = o + d·dir; matches dict(src (m,) flat
s·H·W + y·W + x, tgt (m,), u (m,2) corner convention).

Usage:
    from ray_residual.reproj_error import frame_cameras, reproj_errors, pair_grid
    cam = frame_cameras(rays)                                      # dict(c2w (S,4,4), K (S,3,3))  DVLT rays_to_pose
    r = reproj_errors(d, rays, matches, cam)                       # e1 (S,H,W,2), v1 (S,H,W), e2 (m,2), v2 (m,)
    g = pair_grid(r["e2"], r["v2"], matches, S, H, W)              # (S_A, S_B, H, W, 3) = [e2(2), has(1)]
"""
import torch

from ray_residual.ray_correction import interp

Z_MIN = 1e-6


@torch.no_grad()
def frame_cameras(rays, patch_size=14):
    """DVLT's inference ray -> camera (dvlt.common.rays.rays_to_pose, uniform confidence). rays (S,H,W,6) -> dict(c2w, K)"""
    from dvlt.common.rays import rays_to_pose
    S, H, W = rays.shape[:3]
    with torch.autocast("cuda", enabled=False):
        c2w, K = rays_to_pose(rays[None].float(), torch.ones(1, S, H, W, device=rays.device), H, W, patch_size)
    return dict(c2w=c2w[0], K=K[0])


def project(X, f, cam):
    """π_f(X): X (m,3) world points, f (m,) frame index per point -> uv (m,2) pixel-corner convention, z (m,) camera depth"""
    R, T, K = cam["c2w"][f, :3, :3], cam["c2w"][f, :3, 3], cam["K"][f]
    xc = torch.einsum("mji,mj->mi", R, X - T)                      # Rᵀ (X − T)
    z = xc[:, 2]
    p = torch.einsum("mij,mj->mi", K, xc)
    uv = p[:, :2] / z.clamp_min(Z_MIN)[:, None]
    return uv, z


@torch.no_grad()
def reproj_errors(d, rays, matches, cam, chunk=2_000_000):
    """-> dict(e1 (S,H,W,2), v1 (S,H,W) valid (in front of the camera), e2 (m,2), v2 (m,) valid)"""
    S, H, W = d.shape
    d, rays = d.float(), rays.float()
    X = rays[..., 3:] + d[..., None] * rays[..., :3]
    Xf = X.reshape(-1, 3)
    fr = torch.arange(S, device=d.device).repeat_interleave(H * W)
    uv, z = project(Xf, fr, cam)                                   # π_f(X_i), own frame
    ys, xs = torch.meshgrid(torch.arange(H, device=d.device), torch.arange(W, device=d.device), indexing="ij")
    pix = torch.stack([xs, ys], -1).float().add(0.5).reshape(1, H * W, 2).expand(S, -1, -1).reshape(-1, 2)
    e1 = (uv - pix).reshape(S, H, W, 2)
    v1 = (z > Z_MIN).reshape(S, H, W)
    e2s, v2s = [], []
    for j in range(0, len(matches["src"]), chunk):
        src, tgt, u = matches["src"][j:j + chunk], matches["tgt"][j:j + chunk], matches["u"][j:j + chunk]
        a = src // (H * W)
        XB = interp(Xf, H, W, tgt, u)
        uvB, zB = project(XB, a, cam)                              # π_A(X_B(u))
        e2s.append(uvB - uv[src])                                  # − π_A(X_A,i)
        v2s.append((zB > Z_MIN) & (z[src] > Z_MIN))
    e2 = torch.cat(e2s) if e2s else Xf.new_zeros(0, 2)
    v2 = torch.cat(v2s) if v2s else torch.zeros(0, dtype=torch.bool, device=d.device)
    return dict(e1=e1, v1=v1, e2=e2, v2=v2)


@torch.no_grad()
def pair_grid(e2, v2, matches, S, H, W):
    """e2 per match -> dense per (source frame A, target frame B, pixel of A): (S, S, H, W, 3) = [mean e2 (2), has (1)];
    pairs without a match (incl. A = B) are 0 with has = 0"""
    N = H * W
    src, tgt = matches["src"][v2], matches["tgt"][v2]
    a, pix = src // N, src % N
    key = (a * S + tgt) * N + pix
    acc = e2.new_zeros(S * S * N, 3)
    acc.index_add_(0, key, torch.cat([e2[v2], torch.ones_like(e2[v2, :1])], -1))
    cnt = acc[:, 2:].clamp_min(1)
    out = torch.cat([acc[:, :2] / cnt, (acc[:, 2:] > 0).float()], -1)
    return out.reshape(S, S, H, W, 3)
