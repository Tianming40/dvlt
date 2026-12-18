# reproj_loop — real reprojection residuals inside the DVLT loop

Stage 4 (from 2026-11-23). Stage 3 showed that the loop can be made stable with an anchor (constant gates + pull to x0,
see `residual_opt/`), but accuracy stays at the prior. This folder asks the next question.

## Question
A looped transformer iterates in a purely latent space — a black box whose steps correspond to no physical quantity.
**If we open the loop (every step, or every few steps), decode the current tokens into geometry, compare that geometry
with REAL observations through a reprojection residual, and feed the residual back — does the loop get better?**
- regime 1: prevent / repair the collapse past the trained budget (K = 64, 128): large errors, strong signal expected;
- regime 2: beat DVLT@16 inside the budget: remaining error ≈ 1.3 px, comparable to matcher noise — the hard case.

Base model: the ORIGINAL DVLT (no pull, no R from stage 3), so any gain can only come from the residual.

## What counts as a meaningful observation
1. **fixed** — independent of the current estimate, does not change during the loop;
2. **tied to geometry by a known rule** — the projection, not a learned comparison;
3. **discriminative before anything is trained** — its energy must be clearly lower for GT than for DVLT, on almost every
   clip (photometric BA failed exactly here: E(GT) only 4–6 % below E(DVLT)).

Candidate: RoMa v2 dense sub-pixel matches with per-pixel precision Σ⁻¹ (arXiv 2511.15706; ScanNet++ v2 EPE 4.0 px,
45.5 % within 1 px) — to be filtered by certainty, used with a robust kernel.

## Residual
For a match (u_a in frame a, u_b in frame b) and the decoded per-pixel depth d and rays (origin o, direction v):
X = o_a + d·v_a / (v_a·axis_a), then either
- pixel reprojection: project X with the camera of frame b (fitted from its rays) → r = û_b − u_b, E = Σ ρ(rᵀ Σ⁻¹ r);
- angular form (no intrinsics): r = ∠(v_b(u_b), X − o_b).
Both directions (a→b, b→a). Invariant to the similarity gauge.

## Routes (to be decided step by step)
- **Route 1 — residual → tokens (no training):** z ← z − η ∇_z E through the decoder, every (few) step(s); compare
  none / RoMa residual / GT residual (upper bound, = the stage-2 oracle) at K = 16 and K = 64.
- **Route 2 — residual → weights:** test-time adaptation of a few parameters per scene (gates, LoRA), or E as a
  self-supervised training loss.
- (later) learned update U(h, φ(r)) beside the global MLP (BA-T / DROID style), on top of the stage-3 stable loop.

## Step 0 (before any of the above): energy check, no training
On the analysis scene (and later the cached clips): E for GT geometry, DVLT@16, DVLT@64 (collapsed).
E(collapsed) ≫ E(DVLT@16) → regime 1 is feasible; E(GT) clearly < E(DVLT@16) on almost every pair/clip → regime 2 is feasible.
Also measure RoMa's actual error on our data: ‖u_b − u_b_gt‖ with GT-projected matches (u_b_gt from GT depth + poses).

---
# Design notes (discussion 2026-11-23, not final)

## Data
- **Analysis scene: the 27-frame s10 scene** used throughout stages 1–3 (ScanNet++ 00777c41d4, every 10th DSLR frame),
  now in `out/data/gt_00777c41d4_s10/` (`probe_input/` 27 images, `gt.npz` per-pixel GT) — results comparable with all
  earlier analyses, per-pixel GT available. 27 frames → 351 pairs (702 directed); filter pairs by RoMa overlap / frame gap.
- **Training data (only if training is needed later):** `/storage/user/zhtia/resopt_cache/{small,large}` — ScanNet 8-frame
  clips (stride 30), 378×504 DVLT images, PATCH-level x_dvlt / x_gt (+ tokens in `small`); val 20 clips, OOD BundleFusion
  32 clips. Missing for reprojection: per-pixel GT (reload from ScanNet via scene + frame ids, `residual_opt/data_scannet.py`)
  and RoMa matches (1196 clips × 56 directed pairs). ScanNet is inside DVLT's training set → BundleFusion is the honest test.
- Results go to `out/reproj_loop/<experiment>/`.

## RoMa v2 (observation provider) — computed ONCE per frame pair, offline
- Code: `third_party/RoMaV2` (user's fork of Parskatt/RoMaV2, commit 95c9968). Env: conda `romav2` (py3.12, torch 2.8 cu128,
  torchvision 0.23, editable install, `--no-deps` + einops/rich/tqdm). Weights cached in `/storage/user/zhtia/.cache/torch/hub/`.
- The fused local-corr CUDA kernel is NOT installed (PyPI wheel built for CUDA 13); the native torch fallback is used.
  Local A2000 (shared, 12 GB): `base` setting works (1.5 s/pair, 3.2 GB); `precise` OOMs → run on 48 GB cluster GPUs.
- Input: an image pair (0–1). Output (dense): `warp_AB` (H,W,2) in [-1,1] (pixel x = (x+1)/2·W, pixel-centre convention),
  `overlap_AB` (sigmoid), `precision_AB` (H,W,2,2) = Σ⁻¹ (new in v2), and the BA direction if bidirectional.
  Settings: precise 800→1280 bidirectional (default), base 640, fast 512, turbo 320.
  `sample()` returns only one row of the precision matrix in the non-bidirectional path → read Σ⁻¹ from the dense map ourselves.
  `geometry.warp_and_overlap_from_depth` gives GT warps from depth + K + pose.
- Matches never depend on the current estimate (no geometry-guided re-matching — that would make the observation
  self-consistent like BA-T). Recompute only for new frames (new pairs) or a changed preprocessing.
- **What to store per scene/clip:** directed pair indices (a,b); N≈5000 matches per direction: u_a, u_b in DVLT 378×504
  pixel coordinates (state the pixel-centre convention), overlap, Σ⁻¹ of u_b in DVLT pixel units; GT for diagnostics:
  per-pixel GT depth at DVLT resolution, K, poses rel. to frame 0, GT-projected u_b_gt + visibility; metadata (frame ids,
  RoMa setting, original vs DVLT input, resize/crop mapping). Not the dense warps (~85 MB per 8-frame clip).
  Coordinates must follow DVLT's preprocessing exactly (long side 504, centre crop to multiples of 14).

## Residual formulation — depth-parameterised, pairwise (DROID-SLAM style), no shared 3-D points
- DVLT decodes each frame separately → for a match two points X_a (depth of a along ray of a) and X_b (depth of b along
  ray of b), both already in the world (frame-0) frame. They are NOT merged; each frame's depth is checked against the
  observation separately:  r_a→b = π_b(X_a) − u_b  and  r_b→a = π_a(X_b) − u_a  (or the angular form with v_b(u_b)).
  r_a→b constrains depth_a, camera_a, camera_b. Many pairs → all frames pulled to mutual and observed consistency.
- Rejected: 3-D point-to-point X_a − X_b (shrinking the scene makes it vanish → trivial consistent-but-wrong solution;
  metric units, not matched to RoMa's pixel precision). Variant kept in mind: triangulate X* from both rays, compare depths.
- Worked example (2 frames, f=500, baseline 0.2 m, true X=(0.4,0,2), u_a=(420,240), u_b=(370,240)): DVLT depths 2.2 / 1.9 →
  r_a→b = +4.5 px, r_b→a = +2.6 px; Gauss–Newton on each depth (du/dd = 20.7 / −27.7 px/m) → 1.98 / 1.994 → both → 2.0;
  a 5 cm camera-baseline error alone gives r_a→b = −12.5 px. Classical BA on the same pair: ONE shared X (3 DOF) moved to
  the ray intersection in ~2 GN steps. Ours = per-frame (inverse-)depth parameterisation as in DSO / DROID-SLAM; the
  variables are TOKENS (decoder = parameterisation) — a change of one token moves a region of depth and the camera.
- Energy: E = Σ_pairs Σ_matches overlap · ρ(rᵀ Σ⁻¹ r), Huber ρ, occlusion test (depth of X in b vs DVLT depth at u_b).
- Apply from loop step ~4 on: A2 (stage 3) shows the loop CONTRACTS in steps 0–2 (g = 0.76–0.95), g ≈ 1 at step 3,
  and AMPLIFIES from step 4 (peak ×1.09 at step 6–7 for K16, ×1.13 at step 7–8 for K64).

## What can be modified (options; order to be decided)
No training (per scene, test time):
1. tokens (state) — cleanest test of whether the residual carries information; must be applied every step (one-shot
   edits are erased); direct comparison with the stage-2 oracle;
2. gates (per-step s_attn/s_mlp/s_out) — step size / stopping only, not direction;
3. register + camera token initial values (5×768, "prompt tuning", cf. Test3R) — few params, effect persists;
4. the input z0 (shooting through all K steps — expensive, start information decays);
5. attention guided by the matches (GT-visibility masks failed before, but those were coarse, not precise matches).
Training (offline, or test-time training with E as the loss and no GT):
- global attention (cross-view exchange, matching heads 0/9) — e.g. LoRA; most directly related to reprojection;
- global MLP — learned update rule U(h, φ(r)) at the stage-3 R slot;
- frame attention — single-view prior, little relation to reprojection; gate network — magnitude only;
- decoder heads — AVOID alone: they can make the output consistent while the loop state stays ungrounded.
Tentative order: tokens → few-parameter test-time adaptation (gates / register+camera tokens) → LoRA on global attention
or a trained U.

## Open questions
residual form (angular vs pixel); RoMa input (original resolution vs DVLT 378×504); pair selection on 27 frames;
where to store matches (`/storage/user/zhtia/reproj_cache/` vs `out/data/`); which modification to start with.

## Status
2026-11-23: folder + design notes; `romav2` env ready and smoke-tested; nothing implemented yet.

2026-11-25: RoMa v2 matches of the 27-frame scene computed (`compute_matches.py`, precise, all 351 pairs, both directions):
- `out/data/gt_00777c41d4_s10/roma/` (3.7 GB): DVLT grid 504x336 - u, overlap, precision, spread (edge flag), GT match + visibility;
  `summary.txt`, `summary.npz` (27x27 matrices), `meta.npz` (K, c2w, corner convention).
- `/storage/user/zhtia/reproj_cache/s10_roma_raw/` (18 GB): lossless 1280x1280 RoMa output (warp f32, overlap/precision f16).
- Error vs GT (DVLT px; pixels GT-visible and overlap > 0.5; median over directed pairs): GT-visible fraction 0.2-0.4:
  median 0.48 px, 76 % < 1 px; 0.4-0.6: 0.36 px, 85 %; > 0.6: 0.28 px, 90 %; < 0.05: 1.59 px, 28 %.
  325 of 702 directed pairs have >= 20 % GT-visible pixels. GT itself (laser mesh + COLMAP poses) is not error-free.
  Wrong matches on pixels that are NOT GT-visible are not counted here.
- Precision matrices are roughly calibrated (median r^T P r = 1.2-1.7 for pairs with >= 20 % visibility, ideal 1.39).

2026-11-25: **energy check PASSED** (`energy_check.py`, `out/reproj_loop/energy_check/{summary.txt,energy.json,energy.png}`; one scene,
336 directed pairs, 16.9M fixed matches: overlap > 0.5, forward-backward < 2 px, pair overlap >= 20 %, GT depth present). Median
residual px (ray form): GT 0.36 | DVLT K16 1.80 (GT lower on 99 % of pairs) | K8 1.97 | K32 2.53 | K64 163.8. Hybrids at K16:
DVLT depth + GT cameras 0.73, GT depth + DVLT cameras 1.64 -> the residual is dominated by the CAMERA (DVLT's fitted focal is
1.6 % too long: 135.7 vs 133.5). r explains the true error with R^2 0.86 at K16 (median cos 0.99; RoMa error 0.34 px vs true 1.78 px).
Along K16 the energy falls monotonically with AbsRel / ATE; along K64 energy, AbsRel and ATE all turn at step 6.
Not shown by this check: that descending the energy through the decoder improves the geometry (the photometric lesson).

2026-11-25: RoMa-only match selection (`match_filter.py`): overlap > 0.5 + forward-backward < 1 px + RoMa std < 0.5 px + pair overlap
>= 5 % -> 14.7M matches, 501 directed pairs, 92 % patch coverage, 1 % of the matches > 3 px off (overlap alone: 10 %).

2026-11-25: **explicit BA works** (`explicit_ba.py`, `out/reproj_loop/explicit_ba/`; no tokens, start DVLT K16, 1500 Adam its, 20 % of the
pairs held out). cams + depth: ATE .0083 -> .0025, rotation .516 -> .065 deg, AbsRel .0333 -> .0255 (pixels with a match .0221 -> .0120,
others .0857 -> .0883), held-out residual 1.60 -> 0.19 px, fx 135.7 -> 133.7 (GT 133.5). cams only: ATE .0046, rot .212, AbsRel unchanged.
depth only: AbsRel gets WORSE (.0355; wrong cameras are absorbed into depth) -> cameras and depth must be updated jointly.
GT matches (upper bound): ATE .0001, rot .007, AbsRel .0212. Start AbsRel is .0333 instead of DVLT's .0309 because z-depth is taken in
fitted pinhole cameras. One scene; filter thresholds were chosen on this scene; points need GT depth (~2 % removed).
=> energy and observations are good enough; next: write the residual into tokens (K16, then K64) with a decode BEFORE and AFTER every
token update (user request), everything stored.

### Explicit BA — method details (2026-11-26)
- Start: DVLT K16 rays fitted to pinhole cameras (shared intrinsics = median of per-frame RQ fits, fit error 0.67 px), z-depth of
  DVLT's points in those cameras (hence start AbsRel .0333 vs DVLT's .0309). No tokens / decoder / loop afterwards.
- Variables: f = f0·exp(Δf), c = c0 + 100·Δc (shared); R_s = R_s0·exp([ω_s]x), c_s = c_s0 + e·t_s (frame 0 fixed, e = mean
  trajectory radius); z_{s,p} = exp(l_{s,p}) for every pixel (27×504×336).
- Residual: X = R_a z (( x−cx)/fx, (y−cy)/fy, 1) + c_a;  q = R_bᵀ(X − c_b);  û_b = (fx qx/qz + cx, fy qy/qz + cy);  r = û_b − u_b.
  m = sqrt(rᵀ (Σ_RoMa + 0.2² I)⁻¹ r);  ρ = Huber(δ = 2);  E = mean ρ over a random batch of 3M training matches.
  Adam (ω, t, Δf, Δc: 1e-3; l: 3e-3), cosine schedule, 1500 iterations; converges after ~200.
- Configurations = which variables are free (cams / cams with GT intrinsics / depth / cams + depth / cams + depth with GT
  intrinsics) and the observation (RoMa, or GT projection = upper bound).
- Held-out check: each unordered frame pair is held out with probability 0.2 (seed 0, both directions together); all matches
  form one list with a `held` flag; the energy samples ONLY from the training indices, so held-out matches never enter E or
  its gradient (the frames themselves are still optimised through their other pairs). Every 100 iterations: median |r| on
  held-out matches (GT-free), and the true error median |û_b − u_b*| (GT matches) on the same points.
- Metrics (GT, scoring only): AbsRel after one global median scale, split into pixels with / without a training match;
  ATE = Sim(3)-aligned centre RMSE / mean trajectory radius; rotation = mean over frame pairs of the angle of
  (R_sᵀR_t)ᵀ(R_s*ᵀR_t*).
- Figures (`plot_explicit_ba.py`): `curves.png` (6 configurations over iterations), `before_after.png` (cams + depth: depth
  error maps of the frames with largest / median / smallest gain, per-frame camera errors 1.52 → 0.47 cm and 0.35 → 0.05 deg,
  residual arrows ×10 on the held-out pair 19→18: median 0.99 → 0.26 px). DVLT's 14×14 patch pattern in the depth error
  disappears where matches exist; unmatched regions (windows, thin rods, mirrors, borders) do not change; open: frame 24
  floor gets worse although matched.
- Interpretation: the explicit BA is a BASELINE ("DVLT + RoMa + BA"), not our method. Camera gains are largest because ~6 DOF
  per frame are constrained by 10^5 matches, while each depth pixel has only a few. The token route has to add something BA
  cannot: unmatched pixels, preventing the collapse, earlier steps, persistence in the state for streaming.
- Held-out pairs do NOT freeze frames: e.g. pair 18–19 is held out (overlap 0.65 / 0.81), but frame 18 is still optimised through
  18 training partners (0,1,3,5,7,8,9,11–17,20,21,23,26) and frame 19 through 18 (0–7,11–17,21,22,26); shared
  partners (e.g. 18–17 and 17–19) tie them into one frame indirectly; the unused 18↔19 matches then test that consistency.
- Same physical point, different per-frame points: the residual never compares X_a with X_b. Each direction uses only the
  SOURCE frame's depth: r_ab = π_b(X_a) − u_b (depth_a, camera_a, camera_b), r_ba = π_a(X_b) − u_a (depth_b, camera_b, camera_a).
  r_ab = 0 puts X_a on b's ray through u_b; r_ba = 0 puts X_b on a's ray through u_a; both lie on their own rays already, so both
  end at the ray intersection = one point (worked example: depths 2.2 / 1.9 → 2.0). Limits: weak at small parallax (rays nearly
  parallel — the parked log-depth consistency term would help); a→b and b→a use different pixel grids, so agreement is
  statistical over neighbouring points, not per point.

### Token BA v1 — result and diagnosis (2026-11-26, discussion; nothing changed in the code yet)
- Setup (`token_ba.py`, `out/reproj_loop/token_ba/{K16,K64}_v1_failed_clamp/`): original schedule; from step 4 on, 10 inner token updates per step
  z' = z − η‖z‖ g/‖g‖ (η0 0.01, accept if E drops on the same batch, ≤ 5 halvings); g = VJP of dE/d(depth, rays) through the decoder
  (3-frame chunks); A_b refitted (DLT) and detached; modes none / roma / gtm / random; decode before and after every step.
  Residual (ray form): X = o_a + d_a v_a; ō, v̄ = Bil(o_b / v_b, u); q₁ = A_b(X − ō), q₂ = A_b v̄; π(q) = q_xy / max(q_z, 1e-6);
  r = π(q₁) − π(q₂). Schematic: `out/reproj_loop/figures/residual_schematic.png` (`plot_residual_schematic.py`).
- Result: NOT conclusive. Accepted steps lower E but worsen ATE; E means of 300–7000 (K64 10⁷–10⁸).
- Cause 1, the energy form: points behind / near camera b's plane (q_z ≤ ~0) are clamped to 1e-6 → |r| 10⁵–10⁷ px; weight ≤ 25 and
  linear Huber do not bound them; a few hundred of 10⁶ dominate the MEAN and (dπ/dq ~ 1/q_z) the gradient. Evidence from the
  `none` run (no injection): step 4 median 6.97 px / mean E 4648; step 16 median **1.53 px** (same as explicit BA's start, 1.56;
  ATE .008 vs .0083) but mean E still **2065** → even at the end of the loop this form is outlier-dominated, so "start at 16"
  alone would not fix it. The explicit BA projects into ONE rigid pinhole camera per frame (clamp 1e-3), the token form uses
  per-pixel interpolated ō, v̄ from the ray map + a DLT fit A_b (fit error 0.7 px at K16, 2.1 px at step 4). Not yet measured:
  explicit BA's mean E / bad-point fraction at its start (only the median was logged) → check by computing both forms on the
  same step-16 output (computation only).
- Cause 2, coarser start: at step 4 median 7 px, ATE 0.10, camera fit error 2 px → more bad points, less reliable A_b.
- Cause 3, (specific to tokens, absent in explicit BA) the loop continues: after an update at step 4 DVLT still runs steps 5–16;
  attention may erase, amplify or redirect the change, so a good update now does not imply a better step-16 output. The explicit
  BA edits the FINAL geometry directly. Also: per-pixel / per-camera variables with Adam (per-parameter normalisation) keep an
  outlier's gradient local, while tokens couple 14×14 pixels and the global step normalisation g/‖g‖ lets the largest terms
  set the direction; cameras are free variables in explicit BA but only indirect (via rays) in token BA.
- Causes 1–2 are energy problems (fix: bad-point handling). Cause 3 is the actual question of the token route: does a real
  residual update SURVIVE the subsequent loop steps? Clean separation (after fixing the energy): (a) update tokens only after
  step 16, no further loop steps — should reproduce part of the explicit BA; (b) update from an intermediate step and keep looping.
  (a) works and (b) fails → the loop is the problem.
- Open design choices (to agree before rerunning): bad-point definition (q_z ≤ 0 / too near / residual threshold), exclude vs
  cap, kernel (truncated Huber vs Cauchy), mean vs median; log excluded fraction and median E; finite-difference gradient check.
- 2026-11-26 `energy_form_check.py` (same K16 geometry, both forms; details in `residual_forms.md`): the two forms have the SAME bad
  matches (4161 vs 4157 with |r| > 50 px, 98 % overlap; ~155 with q_z ≤ 0) and the same median / mean-without-bad (8.8 vs 9.6).
  Mean E 2771 vs 14.1 comes ONLY from the clamp (1e-6 vs 1e-3 at similar q_z scales: max |r| 1.8e8 vs 2.8e5 px) → in the token form
  ~155 behind-camera matches carry ~100 % of E. The explicit BA's E is also bad-point dominated (32 % at start, 77–89 % during
  its iterations; 33 % of the initial bad matches still bad at it 300) and it still works → E value ≠ gradient (Huber gradient
  bounded per match). Fix for token_ba: drop / bound the q_z ≤ 0 matches (the clamp), accept updates on the cleaned E.

### Token BA v2 — clean energy (2026-11-26; `token_ba_v2.py`, `out/reproj_loop/token_ba_v2/{K16,K16_start16,K64}/`, `plot_token_ba_v2.py` → `curves.png`)
- Changes to v1 ONLY in energy / camera (update rule z ← z − η‖z‖g/‖g‖ with halving, inner 5, batch 1M, start 4 unchanged):
  cameras fitted per inner iteration from the current rays exactly as in explicit_ba (DLT → RQ, shared median K, c_b = mean ray
  origin), detached, fixed for gradient + acceptance; residual X = o_a + d_a v_a (differentiable), q = R_bᵀ(X − c_b),
  r = K π(q) − u (target = RoMa u); matches with q_z ≤ τ = 0.01 EXCLUDED (no clamp); accept iff E drops AND the excluded count does
  not grow; finite-difference gradient check at the first injection. Jobs 2048054 (K16 none/roma/gtm/random), 2048055 (K16 roma,
  only after step 16), 2048061 (K64 none/roma).
- Energy is clean now: K16 none step 16 E 9.95 (v1 form ≈ 2065), excluded 1.4e-5; random control changes nothing.
- K16, end of loop (step 16) — residual train / held-out [px], true error, AbsRel, ATE, rot:
  none 1.62/1.58, 1.66, .0309, .0083, .516° | roma (from 4) 1.38/1.67, 1.68, .0308, .0088, .613° | gtm 1.47/1.75, 1.74, .0305,
  .0090, .636° | random 1.64/1.61, 1.68, .0311, .0083, .514° | roma only after 16 1.43/1.69, 1.72, .0306, .0078, .521° |
  explicit BA 0.12/0.19, 0.26, .0255 (from .0333), .0025, .065°.
  → token updates lower the TRAINING residual but RAISE the held-out residual / true error (fit the used matches, geometry not
  more consistent); ATE jumps up after every injection (curve above none). gtm (perfect observations) behaves the same → not an
  observation problem. Only-after-16 behaves the same → not (only) "the later loop erases it"; the update itself does not move the
  geometry the way explicit BA does.
- K64: no change before step 6; from step 7–8 roma is WORSE than none (ATE .19 → .42 at step 8 vs none ~.06; rotation erratic).
  Step 64: held-out residual roma 171 vs none 262 px, but AbsRel 1.11 vs .36, ATE .85 vs .86, rot 97° vs 93°, excluded 13 % (max
  19 %) vs 0.65 % → the lower residual is not real (hardest matches excluded; the excluded count grows through the loop and camera
  refits, the acceptance only guards single iterations). The injection does not prevent the collapse and destroys the cameras earlier.
- Gradient check (finite difference / analytic, h = 1e-3‖z‖): random direction 0.94 / 1.07 / ~0.9 (ok); gradient direction K16
  step 4 0.91, K16 step 16 **0.10**, K64 step 4 **0.37** (same at h = 1e-4) → along the gradient the linear model fails;
  guess (untested): the gradient is concentrated in a few tokens / channels where E is strongly non-linear at that step size.
- Observed oddity: in K16 roma step 5 every inner step was accepted but the snapshot E rose 32.7 → 42.5 (cameras are refitted
  each inner iteration, so the per-iteration decreases are not measured against one fixed reference) — not investigated.
- Status: with a clean energy, writing the real residual into the tokens (frozen DVLT, gradient step on z) does not improve the
  geometry at K16 and accelerates the collapse at K64. Open for discussion — no further runs started.

### Why token BA does not behave like BA — discussion 2026-11-26/27 (no new runs; analysis of saved maps only)
- All direct token edits so far (same update z ← z − η‖z‖g/‖g‖): ABSOLUTE residuals work — stage-2 photodiag GT depth
  (.0336 → .0273), stage-1/2 rescue GT depth + GT camera on K64 (.36 → .08), stage-3 b4oracle (.026 @16); RELATIVE / consistency
  residuals do not — stage-2 photo, stage-3 b5consistency (energy −85 %, AbsRel unchanged), token BA v2 with RoMa AND with GT
  matches (gtm). ⇒ the mechanism can move tokens towards GT; the reprojection gradient in token space does not point there.
- Reprojection minimisation ≡ approaching GT only if the geometry is parameterised so that the minimiser is unique: explicit BA =
  rigid camera (6 DoF/frame, ~10⁵ matches) + depth along the pinhole ray (1 DoF/point, 2 equations per match) → over-determined,
  GT matches give ATE .0001. DVLT: X = o(p) + d(p) v(p) with origin / direction / depth all decoded per patch → a point can move in
  3-D; a pixel with 1–2 partners keeps free directions (e.g. slide along b's ray through u) at zero residual → many non-GT minima;
  matches the pattern "training residual ↓, held-out ↑" and gtm failing too. Away from the minimum the descent direction is the
  locally cheapest one, not the one towards GT. ~25 % of pixels have no training match (unconstrained).
- `K16_start16` (no loop afterwards) fails as well → not the gates / later loop steps: only 5 tiny steps (η halved to 0.0006,
  ‖Δz‖/‖z‖ ≈ 0.06 %; E 10.0 → 8.5 vs explicit BA 15 → 0.3 in 1500 Adam its); gradient check along g fd/analytic 0.10; camera fit
  error did NOT grow (0.675 → 0.662 px), so a global "less pinhole" deformation is not visible (local deformation untested).
- DVLT's decoded rays (`viz_rays.py` → `figures/dvlt_rays.png`, `viz_rays_3d.py` → `figures/dvlt_rays_3d.png`; frame 13, K16 none):
  rays are PER PIXEL (S,336,504,6) but decoded from patch tokens. Origins are essentially one per 14×14 patch (within-patch
  variation 0.0010 / 0.0007 vs between patches 0.0142 / 0.0040 at steps 4 / 16), visible as blocks in the maps; directions vary
  smoothly per pixel (≈ 4.3° across a patch, consistent with the ~120° FoV). The bundle does NOT meet in one point: origin offset
  median 1.6 % → 0.5 % of depth, distance of the ray LINES to the least-squares common point 0.88 % → 0.32 %, direction vs best
  pinhole (DLT) 1.86 → 0.60 px (p95 4.5 → 1.9), largest at borders/corners, patch-periodic stripes. ⇒ DVLT is "one small pinhole
  per patch", only approximately aligned into one camera; the camera is distributed over the patch tokens (cf. stage-3 camswap),
  so a token gradient can move individual patches' start points / directions instead of a rigid frame camera — the candidate
  mechanism for fitting the training matches without a more consistent geometry. At step 16 the non-pinhole part (0.6 px) is of
  the same order as the reprojection residual (~1.5 px).
- User's idea under discussion: open (some of) DVLT's parameters (gates or weights) instead of editing tokens; my note: shared
  weights cannot bend single patches for single matches (change must hold for the whole scene), gates alone are unlikely to help
  (start16 has no loop after the update). Nothing decided.

### Token BA v3 / v4 / v5 (2026-11-26/27; all K16 scene s10, RoMa unless stated)
Figures: `token_ba_v3/K16_start16_login/{v3_vs_v2.png, rays_3d_v3.png}`, `token_ba_v4/versions_start16.png`,
`token_ba_v5/K0_stat128/curves.png`; ray pictures `figures/dvlt_rays.png`, `figures/dvlt_rays_3d.png`.
- **v3** (`token_ba_v3.py`) = v2 + ray-bundle terms per frame, invariant to rigid motion / intrinsics: E_origin = mean|o − mean o|²
  (mean not detached), E_dir = λ_min(MᵀM)/rows of the DLT of the directions; each normalised to E_reproj at the first
  injection (w = 1). start16 (login node, 2.5 GB RAM, 3 min): rays become more pinhole (origin spread .0038 → .0021, fit .67 → .32
  px), held-out no longer worse (1.58 → 1.56, true 1.66 → 1.61) but ATE .0083 → .0122, rot .516 → .607°, AbsRel unchanged; most of
  the E decrease is the ray terms. ATE with the mean origin vs the least-squares ray intersection c*: before .0083/.0089, v2
  .0078/.0084, v3 .0122/.0125 (|mean − c*| ≈ 0.001) → the v3 ATE loss is real, not a centre-definition artefact.
- **v4** (`token_ba_v4.py`, user's idea): b's camera = its PATCH-LOCAL ray at u (v1's ray form: ō = Bil(o_b,u), v̄ = Bil(v_b,u),
  A_b detached only converts the angle to px), gradient into both sides, exclusion of local depth ≤ 0.01 / q_z ≤ 0 (what v1
  lacked); evaluation still in the rigid form. start16: train 1.62 → 1.21, **held-out 1.58 → 1.30, true 1.66 → 1.37**, AbsRel
  (matched) .0198 → .0193, rot .516 → .466°, ATE .0088 (3 accepted steps). + ray terms: train 1.11, **held-out 1.13, true 1.21**,
  matched AbsRel .0191, rot .481°, ATE .0103 (4 steps). Gradient check along g: v2 0.10, v3 0.79, v4 0.65, v4+ray 0.88. First
  version where held-out residual, true error and rotation improve together ⇒ the fitted rigid camera of v2/v3 was hurting; the
  gain comes from comparing with b's own local ray, not from making the rays pinhole (v4 alone leaves the origins unchanged).
  Still tiny vs explicit BA (held-out 0.19, ATE .0025), ATE not better, one scene.
- **v5** (`token_ba_v5.py`, user's design "residual instead of the linear pull"; job 2048506): variant A = start from the encoder
  output x0 (like stage 3), stationary block with constant gates depth_scale(0.5,0.5), NO R, NO pull; after every call ONE v4
  token update (η = 0.002 fixed, no acceptance), 128 calls. (A first try started from DVLT@16 with the same mid-schedule gates:
  the state is pushed away at once, held-out 1.59 → 2.61 in 2 calls → abandoned.) Held-out residual / AbsRel / ATE at calls
  16 · 64 · 128: none 2.80/.0384/.0131 · 8.57/.102/.073 · 99.3/.327/.567 | pull (0.05(z − x0), stage 3) 4.15/.0433/.0203 ·
  4.80/.048/.023 · 5.03/.050/.024 | roma 2.30/.0366/.0124 · 6.67/.091/.047 · 96.9/.326/.481 | gtm ≈ roma. ‖z‖: none = roma = gtm
  (20 → 160, identical curves), pull stays ≈ 21. ⇒ with frozen weights one small residual step per call does not replace the
  pull: slightly better than none early (best around call 10–16), then the same drift/collapse; the latent norm is untouched
  (cf. stage-2 rescue: injection acts on the output, not the state); none reaches DVLT@16 (1.58 / .0309 / .0083). Gradient check
  at call 1 (state at x0, residual ~160 px) meaningless.
- Discussion (2026-11-27): the frozen weights limit the "BA mechanism" — the loop operator was trained with time-dependent gates,
  never learned to keep an external correction, and the frozen decoder fixes what geometry tokens can express. Agreed direction:
  TRAIN the loop to use the residual; constant gates kept (just fixed scalings, no gating mechanism, no gate/stop head, no time
  conditioning). Candidate design (not decided): z_{k+1} = M(z_k) + U_θ(z_k, sg[∇_z E_reproj]) with a zero-initialised update module
  U_θ (Solv3R = same form with the forcing c = inj(LN(x0)) → replace the prior forcing by a residual forcing); train U_θ (+ the
  constant gates, then LoRA on global attention if needed), decoder frozen; GT patch-level loss with TBPTT as in stage 3; data:
  GT matches + noise/outliers to simulate RoMa (RoMa at test); option: start from Solv3R's stable block and train only U_θ.
  Solv3R trains: the loop block (fine-tuned from DéjàView) + constant gates g_frame/g_global + inj (z0 injection) + target_rms;
  encoder / heads frozen; loss L_geo + distillation of DVLT@16 + stability training.

### Token BA 2026-11-27 (afternoon): scale diagnostics, outliers, r_max, step-wise runs, v6
- **Scale diagnostics** (`token_ba_v5.py --dump-steps`, `K0_stat128_scale/`, `K16_stat1_scale/scale_roma.json`): at DVLT@16 98 % of
  |g|² sits in 1 % of the tokens (frame 26 tokens 315/316/351/280); with the global normalisation those tokens change by 9–26 % of
  their norm per update while the median patch token changes by 1.6e-4 → linear model fails, steps get halved. At x0 the gradient
  is entirely on cam / register tokens (update 110–190 % of their small norm). Mid v5 (calls 10–40): loop step changes the state by
  1.5–3.5 % per call, the injection by 0.08–0.1 % on patch tokens (20–40× smaller). |cos(g_i, z_i)| ≈ 0.005 everywhere (gradient ⟂
  token → cannot control the norm). Massive channels: 215 (|z| ~12–15 vs median 0.3), 459, 104/254; the gradient lives elsewhere.
- v5 re-analysis: from call ~10 every fixed-η injection RAISES E on its own batch (13.1 → 18.7 at call 10): η = 0.002 is too
  large once the geometry is good; the loop step then partly repairs it. roma vs none: −25 % held-out / −40 % ATE around calls
  40–100, but the same collapse.
- **Hot tokens** (`hot_tokens.py`, `out/reproj_loop/hot_tokens/`): with the v4 residual on all 11.8M training matches the top 100
  matches carry ~100 % of the per-match gradient energy: near-plane points (q_z 3e-4 – 1e-2 but > 0, local depth > 0.01 so NOT
  excluded) projecting to |r| = 4·10³ – 2·10⁵ px; 8 of the top 15 come from frame 26 px x≈311–321, y≈101–119 → frame 8 (= the hot
  tokens). Normal matches: |r| median 1.5, p99 9.5 px.
- **r_max 50** (`token_ba_v4.py --r-max`; exclude |r| > 50 px): gradient check along g becomes exact at h = 1e-4 (0.99/1.00) but
  NOT fewer rejections: start16 v4 held-out 1.42 (vs 1.30 without), + ray terms 1.24 (vs 1.13). Rejections were partly "E ↑" and
  partly the excluded-count rule (r_max exclusions cross 50 px). Acceptance changed to count only geometric exclusions (q_z /
  local depth): only the ray-terms run gains one step (held-out 1.15, true 1.20). ⇒ step size is limited by the token-space
  non-linearity, not by the outliers.
- **Step-wise v4 + ray terms + r_max 50, injection every step from 4** (`K16/K64_start4_rmax50_geoacc_rayterms/`, plot
  `token_ba_v4/steps_K{16,64}.png`): K16 step 16 vs none: train −25 %, held-out −27 %, true −27 %, AbsRel (matched) −7 % (−10…−12 %
  at steps 8–14), unmatched 0, **ATE +31 %, rotation +13 %**, pinhole fit −31 %. Held-out/true −25…−31 % at every step 4–16. K64:
  better than none until ~step 35, collapse delayed a few steps, then worse than none (held-out 631 vs 261 px at 64); depth never
  destroyed (unlike v2).
- Discussion: v4 is a BA with ~864 patch cameras per frame and NO rig constraint (each patch camera ~4° FoV → rotation/translation/
  depth nearly indistinguishable; no intra-frame coupling) → residual absorbed locally, cameras get worse. Ray terms = soft rig.
- **v6** (`token_ba_v6.py`, hard rig): per frame a rigid camera extracted DIFFERENTIABLY from the current rays (DLT normal matrix
  accumulated over ALL pixels in closed form → eigh → batched RQ via QR, shared K = mean, c = mean origin; matches the detached fit
  to 0.06°), explicit-BA residual X = c_a + d_a R_a K⁻¹x̃, r = K π(R_bᵀ(X − c_b)) − u, r_max 50, geometric acceptance, no ray terms.
  Checks: gradient fd/analytic 0.99 even at h = 1e-2; top 1 % pixels carry 13 % of the ray gradient (with st = 6 sampling it was
  89 % → switched to all pixels). Results: K16 start16 held-out 1.59 → 1.32, true 1.35, ATE .0083 → .0082, rot .516 → .457° (1
  accepted step). K16 every step from 4, step 16 vs none: train −21 %, held-out −19 %, true −20 %, AbsRel matched −2 %, **ATE
  +12 %, rotation −13 %** (better than none from step ~9 on), pinhole fit unchanged. K64: best of all versions at steps 6–16
  (held-out 6.2 vs 8.7 at 6, rotation 6.7° vs 11° at 16) but ATE 25–35 % worse at steps 6–10; follows none from ~24 and collapses;
  never worse than none late (281 vs 261 at 64). ⇒ first version where residual, true error AND rotation improve together; v4's
  larger residual drop partly came from local ray bending. Camera centres (ATE) still do not improve; untested guess: translating
  a frame (moving the mean of ~170k origins) is hard to express in token space.
- Weights discussion (user): fine-tune on top of DVLT with CONSTANT gates, LoRA first. Proposed first version: LoRA (rank 8) on the
  loop block's global attention + U_θ (zero-init per-token MLP on [z, sg(g)]) + gate constants; encoder / frame attention / MLP /
  decoder frozen. Open: gate constants frozen or learnable (suggested learnable), scale control by per-step RMS normalisation
  (suggested; no x0 information, unlike the pull), energy form for training (v6 if it holds), training data (per-pixel GT depth +
  poses needed to synthesise GT matches + noise; stage-3 cache holds patch-level GT only - to be checked).

### Camera head (2026-11-27) and SUMMARY of stage 4 so far
- **Camera head** (`SimpleCameraHead`, heads.py:259): input = the cam token AFTER the ray decoder's 2 attention blocks (a per-frame
  summary), MLP 384→384→384 → 9 numbers: T (3, camera centre, c2w), quaternion (4), fov_h / fov_w (ReLU) → fx, fy; principal point
  fixed at the image centre. Trained with CameraLoss (weight 1); NOT used at inference (pose from rays via RANSAC; geometry from rays).
- **Head vs ray-fitted camera** (`camhead_vs_rays.py` on the stage-1 step_decode dumps, `out/reproj_loop/camhead_vs_rays/`): K16
  from step 4 on they agree (rotation 0.4–1.5°, centre 1–3 % of the trajectory radius, fx 135.9 vs 135.4 at 16, GT 133.5), but the
  rays are more accurate (step 16 ATE .0122 head vs .0080 rays, rotation .71° vs .49°). K64: agree until ~10, then diverge (13° at
  16, 25–40° later; head fx 143 → 305); during the collapse (14–24) the head's rotation is worse than the rays'.
- **Energy check "camera head + depth"** (`camhead_energy_check.py`, `out/reproj_loop/camhead_energy_check/`): X = c_a + d_a R_a
  K⁻¹x̃, r = K π(R_bᵀ(X − c_b)) − u with head cameras. K16 step 16 held-out median |r|: GT 0.37 | rays-fitted + depth 1.48 | head +
  depth 2.35 (< 1 px: 88 % / 31 % / 19 %); decreases monotonically over K16 (108 → 2.35); behind-camera 4.4e-5. Hybrids (step 16,
  common scale): GT cams + DVLT depth 0.58, ray cams + GT depth 1.36, head cams + GT depth 2.36 → the gap is the CAMERA. ⇒ the
  head geometry separates GT clearly (6×) and can carry a BA; its start is ~60 % worse than the ray-fitted cameras, and exactly the
  camera is what a BA should fix.

**Summary (user + me, 2026-11-27).** Explicit BA from DVLT@16 works because DVLT only provides the initialisation and the BA
optimises an explicit parameterisation (one rigid camera per frame + per-pixel depth) → over-determined. Inside the tokens the
camera is NOT an explicit variable: it is spread over the 864 patch rays of a frame (official pose = non-differentiable RANSAC
post-processing; ours = DLT, detached in v2–v5). v1 failed by the clamp (engineering), v2 (rigid detached) gave no camera gradient
and let a's per-pixel rays bend (held-out ↑), v3 (soft rig) stopped the held-out increase but hurt the cameras, v4 (patch-local
cameras = 864 small cameras per frame without rig) lowered the residual by local absorption while the cameras got worse, v5 (residual
instead of the pull) could not stop the drift of the frozen loop, v6 (hard rig, differentiable rigid camera per frame) let the
gradient reach the camera: residual −20 % and rotation −13 % together, but ATE still worse and tiny accepted steps. Diagnostics: local
quantities (depth, patch rays) have a clear token owner, the global camera does not; token-space descent is badly conditioned
(concentrated gradients, ⟂ to the token, outlier-driven, non-linear). ⇒ Next: TRAIN (LoRA on DVLT, constant gates) and use the
CAMERA HEAD as the per-frame camera (9 differentiable numbers, gradient lands on the per-frame cam token = a global slot), with the
geometry "head camera + depth" for the residual, the loss and the evaluation (rays not used, so the representation is consistent).

### LoRA training — agreed structure (2026-11-27, design only, NO code yet)
Decided by the user: fine-tune ON TOP OF DVLT (not Solv3R); start from the encoder output x0 and inject the residual from the FIRST
call on (one uniform loop); gates = learnable CONSTANTS (no time / state dependence, no gating mechanism, no stop head); RMS
normalisation of the state after every call (scale only, no x0 information; the linear pull stays excluded); LoRA first; residual
input = option C (geometry-level gradients, see below); camera = DVLT's CAMERA HEAD (geometry "head camera + depth", rays unused).

One call (Solv3R form with the prior forcing inj(LN(x0)) replaced by a residual forcing, injected BEFORE the block):
  z_{k+1} = RMS( M_θ( z_k + U_θ(z_k, h(z_k)) ) )
  1. decode z_k: per-pixel depth d, camera head per frame -> (T, quaternion, fov) -> R_f, c_f, K
  2. residual with "head camera + depth": X = c_a + d_a R_a K⁻¹x̃, r = K π(R_bᵀ(X − c_b)) − u, robust weighted energy E
     (exclusions q_z ≤ τ and |r| > r_max as in v6)
  3. geometry-level gradients, used as INPUTS (stop-gradient, no second order, no decoder backward):
     h_d   = ∂E/∂d per pixel  -> each PATCH token gets the 196 values of its 14×14 pixels (normalised within the patch + norm scalar)
     h_cam = ∂E/∂(T, q, fov) per frame (9 values, normalised + norm) -> the frame's CAMERA token
  4. U_θ: patch tokens  Δz = MLP_p([LN(z_patch), φ(h_d)])   (shared over patches)
          camera token  Δz = MLP_c([LN(z_cam),   φ(h_cam)]) (shared over frames)
          register tokens: no correction; last layers zero-initialised
  5. M_θ = DVLT loop block with learnable constant gates and LoRA (rank 8) on the GLOBAL attention (qkv + output projection),
     shared over calls; encoder, frame attention, MLPs, decoder, camera head frozen.  LoRA + U_θ zero-init -> at the start the
     network equals "constant-gate DVLT".
  Rationale: local quantities (depth) go to the tokens that own those pixels, the global quantity (camera) goes to the one
  per-frame global slot (cam token); spreading the camera correction to all patches / across frames is left to the (LoRA)
  attention. Avoids the token-space gradient problems found in token BA (concentration, ⟂ to the token, outlier-driven, extra
  decoder backward).
Training: TBPTT (window b = 4–8) reusing residual_opt/train_stationary.py (incl. the autocast-cache fix); GT loss at every call of
the window: scale-aligned log-depth + camera-head camera (relative rotation, aligned centre, focal); optional auxiliary GT-match
reprojection term. Data: training clips with GT-projected matches + RoMa-like noise (~0.3–0.5 px) + outliers (~5 %); test on s10
with real RoMa, stage-3 val and OOD clips (TO CHECK: does the stage-3 cache contain per-pixel GT depth and poses?).
CONTROL (essential): identical training with h ≡ 0 (no residual) - only the difference to it is the residual's contribution.
Evaluation every call: AbsRel, ATE / rotation (camera head), reprojection residual; K = 16/32/64/128; compare with DVLT@16,
stage-3 statA4, Solv3R and the h ≡ 0 control.
Open: special handling of the first calls from x0 (geometry ~100 px off, h meaningless) - proposed: none (normalised inputs +
zero-init U_θ can learn to ignore it); not yet confirmed by the user.
- **Training procedure decided (user, 2026-11-27)**: keep it simple - NO state perturbations, NO random no-grad prefix, NO
  truncation. Every iteration: start from x0, run K calls with K drawn uniformly from [8, 24] (raise to 32 if memory allows;
  memory ∝ K, gradient checkpointing per call), GT loss after EVERY call, averaged over the K calls (the point is to learn how to
  use the residual to reduce the error at every step), full backpropagation through all K calls. Side effect noted: early calls
  appear in every iteration, late ones only sometimes → early calls effectively weighted more (accepted; re-weight later if needed).
- **Matches for training (my recommendation, not yet decided)**: train with REAL RoMa matches precomputed once for all training
  clips (same RoMa-only filter as s10): GT-synthesised matches have a different error structure (RoMa errors are spatially
  structured, outliers come in patches), no RoMa precision Σ for the weights, leak GT through h, and cover different pixels.
  Cost: ~1 s per pair on an A6000 (s10: 351 pairs in 5–6 min) → small cache 300 clips × 28 pairs ≈ 2.5 h, large cache 1196 clips ≈
  10 h; storage of filtered matches only (~17 % of pixels, fp16) ≈ 30 GB for the large cache. GT-synthesised matches (+ noise)
  as the "perfect observation" control (like gtm); h ≡ 0 as the no-residual control.
- **Data check (2026-11-27)**: the stage-3 cache (`/storage/user/zhtia/resopt_cache/{small,large}`, 300 / 1196 train clips of 8
  frames, 378×504) holds only PATCH-level GT (x_gt: log depth, ray dir, origin) + mask, but each file stores scene + frame ids;
  per-pixel depth (640×480, m), poses and intrinsics can be re-read from `/storage/group/dataset_mirrors/scannet/scans` with
  `residual_opt/data_scannet.py` (+ `to_model_res`), BundleFusion from `/storage/group/dataset_mirrors/dai2017bundlefusion`.
- **Truncation in related work (read 2026-11-27)**: Solv3R: from z0 16–40 calls without gradient, then 8 differentiable calls,
  supervision ONLY at the last call (so the supervised call lies anywhere in 24–48), p = 0.15 perturbation (noise σ·‖z‖_RMS,
  σ ~ U[0, 0.5], or reset ≤ half of the views to z0), 4–64 views; trains shared block + gates + inj projection, lr 2e-5 / 2e-4
  (gates), EMA 0.999, loss L_geo + 0.5 distillation of DVLT@16. Huginn: random depth, backprop through the last 8 iterations.
  Parcae: depth ~ Poisson per sequence, backprop through ⌈μ_rec/2⌉; sampling must be parameterised by μ_rec, not μ_bwd.
  Looped Models Done Right II: TBPTT = first b terms of the Neumann series of the implicit gradient (I − J⋆)⁻¹B⋆, exact for the
  last b steps from any state, converges to the fixed-point gradient; "truncation alone shapes fixed points" (b = 2 extrapolates,
  full BPTT at fixed depth 5 does not). Yang et al.: truncated LOSS window over the last T loops; larger b and T → fixed point that
  does not diverge past training depth. DEQ / Attractor Models: implicit gradient, phantom gradient (k = 3) or one-step.
  Our own stage-3 lesson: a truncated window cannot see long-horizon benefits (learned pull α stayed ≈ 0).
- **Matches for training: DECIDED (user, 2026-11-27) = GT matches first.** Defaults (to confirm): for every frame pair of a clip,
  back-project source pixels with valid GT depth using GT depth + GT poses, project into the target frame; keep only if inside
  the image and consistent with the target's GT depth (relative difference < 5 %, occlusion test); NO added noise (keep it
  simple); one common weight for all matches (no RoMa Σ); a random subset per pair and iteration (e.g. 20k). Test on s10 with REAL
  RoMa matches to measure the GT→RoMa gap; risk: GT leaks into h through the matches → if the gap is large, train with RoMa next.

### LoRA training — FIRST RESULTS (runs finished 2026-11-27, `reproj_train/`, `out/reproj_train/{lora_res,lora_nores}/`, figure `out/reproj_train/compare.png`)
Code: `reproj_train/prep_gt.py` (per-pixel GT re-read from ScanNet / BundleFusion for the stage-3 clips → `/storage/user/zhtia/
reproj_train_cache/{train,val,ood_bf}`; alignment verified: patch log depth − cached x_gt = log(scale) of the clip exactly, rest
≤ 1e-4), `model.py`, `train.py`, `smoke.py`, `plot_results.py`; scripts `scriptandtool/reproj_train/{prep_gt,train,smoke}.sbatch`
(training chained with --dependency=afterok on the prep job). Smoke test: GT depth + GT cameras in the head parameterisation give
median 0.55 px (principal point forced to the centre); K = 24 forward+backward 8.9 s, 6.7 GiB; all groups receive gradients.
Setup: 1196 train clips, GT matches (3000 per ordered pair, occlusion test, no noise), K ~ U{8..24}, loss after every call, full
BPTT with checkpointing, 6000 steps, lr 1e-4 (gates 2e-4), LoRA rank 8 on the global attention, ~1.3M trainable parameters; jobs
2050072 (with residual) / 2050073 (h ≡ 0 control), ~5–6 h each. Metrics with the CAMERA HEAD cameras for every method.
- ScanNet val (20 unseen rooms), step 6000 — AbsRel / ATE / rotation / reprojection residual:
  DVLT schedule K16 .0160 / .0557 / 1.61° / 4.26 px | untrained constant-gate loop K16 .0203 / .0634 / 2.04° / 5.94
  | no residual K16 .0175 / .0594 / 1.49° / 5.99, K24 .0192 / .0584 / 1.56° / 5.74
  | WITH residual K16 .0177 / .0508 / 1.26° / 3.81, K24 .0195 / .0471 / 1.28° / 3.46
- BundleFusion OOD (32): DVLT K16 .0218 / .1000 / 1.92° / 4.42 | no residual K16 .0253 / .1103 / 1.95° / 6.04 | WITH residual K16
  .0248 / .0920 / 1.78° / 3.82, K24 .0273 / .0938 / 1.81° / 3.69.
- ⇒ (1) The network USES the residual: vs the identical h ≡ 0 control, ATE −14…−19 % and rotation −15…−18 % on val, ATE −17 %
  OOD, reprojection residual ~6 → ~3.5–3.8 px. (2) Cameras beat DVLT@16 for the first time (val ATE .047–.051 vs .056, rotation
  1.26–1.28° vs 1.61°; OOD ATE .092 vs .100, rotation 1.78° vs 1.92°). (3) Depth does not benefit (with ≈ without residual) and
  stays worse than DVLT@16 (.0177 vs .0160 val, .0248 vs .0218 OOD). (4) No stationary fixed point: both best at K16–24, worse from
  K32, K64 AbsRel .054–.056 (trained only up to K24); with residual K24 slightly better than K16 on cameras, no continued gain.
  (5) Over training the residual run's camera metrics and residual still decrease at step 6000 (not saturated); the control
  plateaus from ~3000.
- Caveat: "beats DVLT@16" holds with the camera-HEAD cameras for every method; DVLT's official cameras come from the rays, which on
  s10 are ~35 % better than its head (ATE .0080 vs .0122) → compare with ray-fitted DVLT cameras separately.
- Not done yet: s10 with real RoMa matches, switching h off at inference in the trained model, comparison with the ray-fitted DVLT
  cameras, longer training / larger K range for stationarity.
- Training configuration "train v1" (the first, deliberately simplified training) is documented as a list of all switches with
  their v1 values and alternatives in `out/reproj_train/train_configs.md` (2026-11-30).

### train v1 on s10 + diagnosis (2026-11-30; `reproj_train/evaluate.py` → `out/reproj_train/eval/{summary.txt,eval.json,eval.png}`, `reproj_train/diag_s10.py` → `out/reproj_train/diag_s10/`)
- Evaluation incl. cameras FITTED TO THE RAYS (DLT over all pixels → RQ, mean origin; DVLT's official cameras also come from rays).
  DVLT@16: val head/rays ATE .0559/.0559, OOD .0982/.0966, but s10 .0121/.0081 (rays ~33 % better on s10 only).
  lora_res K16 rays-cameras: val ATE .0529 rot 1.51° (DVLT .0559 / 1.66°), OOD .0945 (DVLT .0966) → the gain over DVLT holds
  with the stricter ray cameras too, but is smaller (training supervises / feeds only the head).
- **s10 (ScanNet++ DSLR, 27 frames, real RoMa) FAILS**: lora_res K8/K16 AbsRel .051/.066, rays ATE .091/.117, rot 4.1°/4.4° vs
  DVLT@16 .0309 / .0081 / 0.49°; lora_nores equally bad; GT matches on s10 give the same → not a RoMa problem; collapse from K32.
  The untrained constant-gate loop on s10 is fine (call 16: AbsRel .038, ATE ~.013) → the TRAINING made s10 worse.
  NB: s10 is ScanNet++ (DSLR ~120° FoV, laser GT), NOT ScanNet (Kinect); DVLT itself was trained on 29 datasets (ScanNet 6.2 %,
  ScanNet++ 4.0 %) with 2–18 random views; train v1 used ScanNet only with 8 frames.
- **Diagnosis (inference ablations on s10, 27 frames and three 8-frame windows)**: RMS of the state on s10 x0 0.997, DVLT@16 0.926
  vs training target 0.831. K16, 27 frames — AbsRel / rays ATE / rays rot: DVLT .0309/.0082/0.50 | untrained no RMS .0383/.0132/
  0.74 | untrained + RMS .0376/.0137/0.85 | trained full .0655/.1169/4.37 | full without RMS .0734/.1413/5.29 | **LoRA only (U
  zeroed) .0397/.0174/1.17** | **U only (LoRA zeroed) .0655/.1151/4.55**. 8-frame windows: full ATE .083, LoRA only .028, U only
  .078 (DVLT .0143, untrained+RMS .0175).
  ⇒ not RMS, not the frame count; the culprit is U_θ. Since the h ≡ 0 control fails the same way, it is U's state-dependent part
  (LN(z) → Δz, applied to every token at every call even without residual) that learned a ScanNet-specific "prior correction"
  and pushes ScanNet++ states the wrong way. LoRA generalises (close to the untrained loop).
- Design implications (to discuss): make U's correction vanish structurally without residual (e.g. Δz = f(z,h) − f(z,0), or scale by
  the residual magnitude) or let U read only h (+ few geometric features), so the prior stays with DVLT (+ LoRA) and U only turns
  observations into corrections; diversify training data (at least ScanNet++), random frame counts.

### U_θ v2 — global cross-attention update (design agreed 2026-11-30, NO code yet)
Motivation: train v1's U (two per-token MLPs on [LN(z), h]) has no token interaction and produces a correction from LN(z) alone
(even with h = 0) → learned a ScanNet-specific prior correction (s10 failure, see diagnosis). New U: residual TOKENS + one GLOBAL
cross-attention layer whose VALUES come only from the residual, so "no residual ⇒ Δz = 0" holds structurally.
- **Residual tokens** (per frame, aligned with the state tokens minus registers):
  patch residual token e_i = W_e g̃_i (196 → 768, NO bias), g_i = the 196 pixel values of ∂(Σ_matches ρ)/∂log d of patch i
  (SUM over matches, not mean → independent of the number of matches; several matches of one pixel are SUMMED, decided to keep
  the plain sum like BA's gradient - no extra "disagreement"/count features); camera residual token e_f^cam = W_c h̃_f (9 → 768,
  no bias), h_f = ∂(Σρ)/∂(camera-head outputs T, q, fov) of frame f (translation × median depth). Magnitude KEPT: g̃ = sign(g)·
  log(1 + |g|) (no per-patch unit normalisation as in v1).
- **Cross-attention** (one layer, 12 heads × 64, NO positional encoding - like DVLT's global attention; position / content are
  already in the state tokens):
    q_j = W_q LN(z_j)                       for ALL state tokens of ALL frames (camera, registers, patches)
    k_i = W_k [LN(z_π(i)) ⊕ e_i]            residual token + the state token at the same position (frame/content for matching)
    v_i = W_v e_i                           residual ONLY
    Δz_j = W_o concat_h Σ_i softmax_i(q_j·k_i/√64) v_i      (W_o zero-initialised), global over all frames
  State decides WHERE to read (q, k); the residual decides WHAT to correct (v). All e = 0 ⇒ v = 0 ⇒ Δz = 0 for any z.
  Registers are queries (receive corrections) but have no residual token (stage 2: camera-residual gradients landed mostly on
  cam + register tokens). Sizes: train 8 × 977 = 7816 queries vs 8 × 973 = 7784 residual tokens; s10 27 × 869 vs 27 × 865;
  ~3M parameters (W_k input 1536).
- Then as before z_{k+1} = RMS(M_θ(z_k + Δz)). Examples of what it can learn: a camera token aggregates its frame's residuals;
  a patch reads residuals of the corresponding regions in other frames (DVLT's state already encodes correspondences).
- Plan (user, 2026-11-30): this IS **train v2** = train v1 settings with ONLY U replaced by the cross-attention U (to isolate the
  effect), plus the h ≡ 0 control (no separate v2a / v2b; training-configuration changes come later as their own version).

### train v2 — settings as submitted (2026-11-30, jobs 2057710 `v2_res` / 2057711 `v2_nores`; first submission 2057703/2057704 OOM-ed in the initial eval (no torch.no_grad), fixed)
Changes vs train v1 (decided with the user 2026-11-30):
- U_θ = global cross-attention on residual tokens (see "U_θ v2"; values only from the residual → no residual ⇒ Δz = 0; residual
  inputs = SUM-over-matches gradients, sign·log1p compressed; registers receive corrections). 3.15M trainable parameters.
- Data: clips sampled ON THE FLY from all ScanNet scans except the 10 val rooms (1493 scans; val rooms scene0013, 0026, 0165,
  0195, 0227, 0311, 0479, 0679, 0684, 0687), random frame count 4–16, random stride 15–45 frames, same preprocessing as the
  stage-3 cache; 3 loader workers. GT matches, total ≈ 150k per clip (per pair = min(3000, 150k / #pairs)).
- Rollout: K ~ U{8..64}; the first K − b calls WITHOUT gradient (residual still injected, own autocast context), the last
  b = min(K, 16) calls with gradient and a GT loss after EACH of them (mean); gradient checkpointing per call.
- 20 000 steps (v1: 6000), EMA 0.999 of the trainable weights (used for evaluation, best.pt and final_ema.pt), evaluation every
  2000 steps (val 20 + BundleFusion 32, K 4/8/16/24/32/64), checkpoint last.pt every 1000 steps with --resume.
- Unchanged from v1: LoRA rank 8 on the global attention (qkv, proj), learnable constant gates, RMS normalisation (target 0.831),
  camera head + depth geometry, GT loss terms and weights, AdamW lr 1e-4 (gates 2e-4), warmup 200 + cosine, clip 1.0, bf16.
- Control `v2_nores`: identical with h ≡ 0 → U outputs exactly 0, i.e. only LoRA + gates are trained.
Smoke test (job 2057694, 30 + 10 resumed steps): data stream OK, peak GPU memory 22.7 GiB (frames up to 16), ~7–8 s / step →
~45 h for 20k steps; resume works. Jobs: `scriptandtool/reproj_train/train_long.sbatch` (3 days, GPUs with ≥ 48 GB and bf16:
constraint "(GPU_CC:8.6|8.9|9.0)&(GPU_MEM:48|96)"; the NORMAL partition allows up to 14 days, so no job chaining needed).
Command: `train.py --run v2_res --u xattn --data scannet --steps 20000 --kmin 8 --kmax 64 --bptt 16 --ema 0.999
--matches-total 150000 --eval-every 2000 --ckpt-every 1000 --resume` (+ `--no-residual` for v2_nores).
After training: `evaluate.py` on s10 (real RoMa) incl. ray-fitted cameras, to see whether v1's s10 failure is gone.

### Feature-consistency residual — code (2026-11-30, not trained yet)
`reproj_train/feat_residual.py`: same geometry / pixels / validity as the reprojection residual, only the compared quantity
changes: r_feat = F^_b(u') − F^_a(u), F^ = channel-normalised RoMa v2 refiner features (VGG19-BN[:27] with RoMa weights from
romav2.0.1.pt; strides 1/2/4 = 64/128/256 ch), computed once per clip at DVLT resolution, read bilinearly at u' (differentiable).
E_feat = w Σ huber(|r_feat|/σ_f) is a scalar -> U_θ v2 inputs (S,Np,196)/(S,9) unchanged. Switch: `train.py --residual geo|feat|geo+feat
--feat-strides --feat-sigma --feat-weight` (default geo = v2 unchanged; requires --u xattn).
Code check (CPU, 1 cached ScanNet clip, 4 frames, GT geometry, GT matches): true correspondences |r_feat| median 0.10 (s1) /
0.55 (s2) / 0.54 (s4) vs random pixel pairs 0.24 / 0.91 / 0.91 -> true matches only ~2.4x (s1) / ~1.7x (s2, s4) closer than random.
Check 1 (`reproj_train/feat_check.py`, val 20 clips, 181k GT matches, GT geometry; out/reproj_train/feat_check/):
feature distance D(δ) = |F^_b(m(u)+δ) − F^_a(u)| around the true correspondence is almost FLAT — relative to D(0):
+1 % at 1 px, +4 % (s1) / +3 % (s2) / +2 % (s4) at 2 px, +19 % / +16 % / +14 % at 10 px. Localisation (argmin within 1 px of the truth)
is BELOW chance for windows ±2 / ±3 px (s1 0.25 / 0.17 vs chance 0.36 / 0.18) and only ~2–4x chance at ±10 px.
=> raw L2 distance of the RoMa refiner features does not localise the correspondence at pixel level (RoMa uses them only through
its learned refiner / local correlation). Pipeline not yet validated by a self-match test (a = b, should give D(0)=0 and a sharp minimum).

### train v2 divergence — Δz trace of the last healthy weights (step 1000, raw), val 20 clips, K 64 (`reproj_train/dz_trace.py`)
v2_res (job 2057710) diverged at step ~1100–1150 (loss 0.27 -> 2.7–3.0, E last call ≈ E first call ≈ 60); v2_nores stable.
Step-1000 checkpoint kept as out/reproj_train/v2_res/step1000_before_divergence.pt. Trace (out/reproj_train/dz_trace/):
- call 1: camera token |Δz|/|z| median 9.2 (overwritten), registers p90 6.6, ALL patches ~0.34 (median = p90 = p99 -> one
  near-uniform update for every patch, probably carried by the large camera residual tokens through the global attention;
  camera input |h~| 9–15 vs patch 0.03–0.35).
- calls 2–4: camera still 0.5–0.6; from call 8 on all medians < 1–2 %, but patch p99 stays 0.08–0.12 and max 0.3–0.45 at every call.
- E per match: 65.5 (c1) -> 13.2 (c16, minimum) -> 19–21 (c24–48) -> 26.9 (c64); geometry best at c16 (AbsRel 0.021, ATE 0.081,
  rot 2.4°) and drifts after (c64: 0.056 / 0.219 / 8.7°; untrained constant-gate loop c64: 0.049 / 0.102 / 3.5°).
=> already at step 1000 the loop is not stationary beyond ~16 calls: small updates, slow drift (no oscillating blow-up yet).

### train v3 — settings as submitted (2026-11-30, job 2058282 `v3_res` -> NaN from step 0 (patch input scale = mean over an empty set when a clip has no valid match at x0), fixed and resubmitted)
= train v2 + stabilisers (all new flags of reproj_train/train.py; defaults = v2):
- trust region on Δz, per token: |Δz_t| = β|z_t| tanh(ρ_t/β), ρ_t = |Δz_t|/|z_t|, direction kept, 0 -> 0 (`--dz-mode tanh`);
  β learnable per token type (camera / registers / patches) = 1.0·sigmoid(θ), init 0.1 (`--dz-clip 0.1 --dz-learn --dz-max 1.0`)
- input normalisation: patch / camera gradient inputs divided by fixed scales = mean |input| along the first 16 calls of the
  untrained loop on 32 train cache clips (`--in-norm --in-norm-calls 16`); magnitude information kept
- lr U_θ 3e-5 (LoRA 1e-4, gates + β 2e-4), warmup 1000 (`--lr-u 3e-5 --warmup 1000`)
- skip the update if loss > 3 x mean of the last 50 (`--skip-spike 3`)
- log: grad norm, |Δz|/|z| (last call, patches, before the clamp), clamped share, β per type
Unchanged: data (on-the-fly ScanNet, 4–16 frames, stride 15–45, ~150k GT matches), K 8–64 with the last 16 calls with gradient
and loss, losses, LoRA r8, EMA 0.999, 20k steps. Not addressed: drift after ~16 calls (no anchor), unsupervised prefix.
No v3 control: with h = 0 the clamp / input scales / lr_u have no effect -> v2_nores is the control.
Comparison, same step 1000, same 20 val clips, K 64 (out/reproj_train/dz_trace/nores/step1000.txt; v2_nores: U never trained, Δz ≡ 0):
call   E nores / res     AbsRel nores / res   ATE nores / res    rot° nores / res
  8    13.8 / 20.0       0.025 / 0.030        0.082 / 0.117      2.1 / 3.1
 16    10.0 / 13.2       0.019 / 0.021        0.062 / 0.081      1.6 / 2.4
 32    10.4 / 20.3       0.020 / 0.031        0.061 / 0.152      1.6 / 4.5
 64    12.9 / 26.9       0.033 / 0.056        0.073 / 0.219      2.0 / 8.7
=> the loop WITHOUT the residual path (LoRA + gates only) is better at every call ≥ 4 and nearly stationary in cameras up to 64
(mild depth drift); the residual path (U_θ) makes the result worse and causes most of the drift after call 16 -> "no anchor in
M_θ" is not the main cause; U_θ v2 itself pushes the state away.
v3 resubmission 2059768 -> every update skipped (non-finite grad norm): d sqrt(u)/du = inf at Δz = 0 (W_o = 0 at init) in the
trust region -> NaN gradient; fixed with eps inside the sqrt (model.trust_region, unit-tested), resubmitted.

### train v2 divergence — reproduction with per-step diagnostics (2026-12-01, job 2059810 `v2_res_diag`)
Resumed v2_res from the step-1000 checkpoint (optimizer / scheduler / rng restored; the data stream differs, it is time-seeded),
v2 settings, `--diag-log --snap-every 50` (out/reproj_train/v2_res_diag/{diag.jsonl, snap_*.pt}); new train.py flags, default off.
Per step: loss parts, S, K, grad norm per group (U, Wo, Wc, We, LoRA, gates), weight norms, per call E and |Δz|/|z| (before the clamp).
Findings (steps 1001–1196):
- U_θ gradient spikes, LoRA gradient calm: U grad median 0.3–2.7 but single steps 10–30 already at 1004–1048, then a burst
  1061–1100 (63, 239, 1264, 765, 725) while the loss stayed 0.15–0.9 -> sensitivity, not error. LoRA grad 0.1–0.9 (max 42 in the burst).
- spikes come from the first-call camera rewrite: camera token |Δz|/|z| at call 1 = 4–13 on almost every step. U grad by K:
  K ≤ 16 (call 1 inside the gradient window) median 7.3, 89 % of steps > 3; K 17–24 median 1.5 / 47 %; K > 24 median 0.4 / 10 %.
  In the burst also K > 24 steps spiked and single patch tokens reached |Δz|/|z| ≈ 1 at the last call (otherwise 0.01–0.03)
  -> the per-call gain of the loop approaches / exceeds 1 (exploding gradient through the recurrence).
- |W_o| grows monotonically 1.502 -> 1.670 (~+0.001 / step); LoRA B qkv 0.630 -> ~0.65.
- ~16 % of steps have NO valid match at call 1 (all |r| > 50 px at x0): no first-call update, often a high final E (29–45) and the
  largest losses (step 1018: 2.26).
- the divergence did NOT reproduce up to step 1196: after the burst the gradients fell back to 13–31 and the loss stayed 0.16–0.35.
=> v2 sits at the edge of instability (first-call camera rewrite makes U_θ extremely sensitive, W_o keeps growing); whether it
diverges depends on the sequence of clips during a spike (gradient clipping usually rescues it). Not a deterministic step.
v3 relaunched with `--diag-log` as job 2059847 (earlier 2059795 without per-step logging cancelled at step ~100).

### U_θ design proposal "v4" — discussed 2026-12-01, NOT implemented yet
Motivation (findings of v2/v3 + discussion): (i) the camera-head path is a shortcut (U rewrites the camera token 4–13× at call 1,
head readout changes without the rays; DVLT itself only uses the head as a supervised readout and fits the pose from rays at
inference); (ii) gradient-only processing cannot compute H⁻¹ (H = JᵀJ depends on the current geometry -> the state must take part);
(iii) the core failure is "injected gradient does not become a descent step" (step 1000: E at call 16 is 13.2 with the residual
vs 10.0 without); (iv) explicit BA on s10 shows a large ceiling (ATE −70 %, rot −87 %, AbsRel matched px −46 %), but needs ~200
Adam iterations with per-group step sizes -> each loop call must do the work of many BA iterations (preconditioning matters).

1. Geometry for residual AND camera loss = ray-fitted rigid camera per frame (differentiable DLT -> RQ, as in token_ba_v6 /
   evaluate.rigid_cameras) + depth head; the camera head / camera token play no role. E(depth, rays) = Σ Huber(|r|) over matches.
   Camera information reaches the patches through the rays (each pixel 7 values: depth 1, ray origin 3, ray direction 3; the 6 ray
   values only carry the frame's 9-DOF camera information, spread over all pixels by the DLT fit). Depth-only would absorb camera
   errors into depth (explicit BA depth-only: AbsRel .0333 -> .0355).
2. Token gradient by pull-back through the frozen decoder (no learned embedding): g = ∂E/∂z, shape (S, 977, 768), = J_depthᵀ ∂E/∂d +
   J_rayᵀ ∂E/∂ray (two paths of one total derivative, not double counting). = the token-BA gradient, but used as INPUT to a learned
   preconditioner, not as a step. Cost: one extra backward through the decoder per call.
3. Normalisation: ĝ = g / (‖g‖_frame + s₀) (linear for small g -> vanishes at the optimum; bounded for large g); per-token evidence
   n_i = log(1 + #valid matches in the patch) (distinguishes "good" from "no match").
4. U_θ ≈ token-space H⁻¹ (LM view: Δz = −(J_zᵀJ_z + λI)⁻¹ J_zᵀ r, zero update in the null space), two PARALLEL branches:
   - branch 1, local (diagonal of H⁻¹), per token, no attention: a_i = softplus(W_a [LN(z_i), n_i]) (769->256), b_i = W_b ĝ_i (768->256,
     no bias), Δz_i^local = W_bᵀ (a_i ⊙ b_i). P_i = W_bᵀ diag(a_i) W_b is symmetric PSD -> guaranteed descent direction; guarantees that
     every token uses its OWN gradient (attention cannot guarantee this: no absolute positions, softmax dilution).
   - branch 2, coupling (off-diagonal), SERIAL frame attention (2-D RoPE; "shared camera") -> global attention (no PE; "shared 3-D
     point"): Q, K from the state only (LN(z)), V from the gradient only (bias-free), residual connection on the gradient stream
     (ĝ' = ĝ + A_frame W_v ĝ, ĝ'' = ĝ' + A_global W_v' ĝ'), W_o zero-init, bias-free; Q/K optionally initialised from the DVLT loop
     block's attention (matching heads h0/h9). Serial = two-hop coupling (pixel -> own camera -> other frame); further hops come from
     the loop iterations. Linear in ĝ for a fixed state; descent NOT guaranteed -> training objective.
   - Δz = −(Δz^local + Δz^coupling) -> tanh trust region (β per token type, learnable) -> inject.
   Properties: zero gradient => zero update (no bias on the gradient path, no state-only output path => no learned prior, the v1
   failure); bounded steps; no gradient-driven attention routing (the v2 camera-token domination).
5. Injection BEFORE the loop block (unchanged), now with a reason: the gradient is taken w.r.t. z_k, so Δz is added to z_k:
   z_{k+1} = RMS(M(z_k − P(z_k)∇E(z_k))) = plug-and-play proximal gradient (data step by U_θ, prior step by the DVLT block as the
   learned "denoiser"); PnP stability needs a non-expansive prior map (v2_nores: M alone nearly stationary) and a bounded descent
   data step (trust region + branch 1). After the block / inside the block would apply the gradient at a different point.
6. Training objective (agreed direction): GT losses + an energy-decrease term on HELD-OUT matches (not the ones fed to U; avoids the
   token-BA overfit), GT-free.
Open decisions: descent guarantee also for branch 2 (symmetrised attention) or via the objective only; Q/K init from DVLT vs scratch;
whether the global layer is needed; s₀; diagonal GN-step / valid channels as extra inputs; anchor z0 and perturbation training later.

### train v4 — implemented and submitted (2026-12-01, job 2060159 `v4` -> restarted as the job below with official-pose evaluation)
Code: reproj_train/model_v4.py, reproj_train/train_v4.py, scriptandtool/reproj_train/{train_v4,smoke_v4}.sbatch. Implements the v4
proposal above with the decisions taken since:
- camera / register tokens get NO gradient input and NO update (patches only; their pulled-back gradients are 4–5x larger and would
  dominate); they still route attention (Q, K).
- the token gradient is split by path: g_d (depth head) and g_r (ray head = camera fit); unit check: patch RMS g_d 7.9 vs g_r 118
  (camera path ~15x larger, almost orthogonal: cos −0.03); g_d + g_r matches finite differences (2.104e5 vs 2.141e5).
  Local PSD branch on the TOTAL normalised gradient (descent kept), gain gets |ĝ_d|, |ĝ_r|; frame attention carries ĝ_r ("shared
  camera"), global attention carries ĝ_d + h1 ("same 3-D point"). Three scales s0 (total / depth / ray) from the untrained loop.
- loss: Σ 0.8^(K−k) [GT(depth, ray-fitted cameras) + 0.02 · mean Huber on held-out matches] over the last b = 8 calls; K 8–64.
- gradient clipping PER GROUP (U local / U coupling / LoRA / gates+β, each 1.0): smoke test grad norms U coupling 15–94, LoRA 0.2–2,
  U local 0.02–0.2 -> with a global clip the coupling branch set the scale factor for everyone.
- slow injection: coupling outputs zero-init, local gain ≈ 3e-4 at init, lr warmup 1000, trust region β 0.1 (smoke: |Δz|/|z| ~1e-4).
Smoke (2060022, 30 steps + resume): runs, no skips / NaN; s0 = 67.5 / 2.63 / 67.4; untrained v4 loop ≈ DVLT on 2 val clips
(K16 AbsRel .0159 ATE .035 rot 1.11° vs DVLT .0138 / .033 / 1.08°). Submitted: 20 000 steps, 3-day limit, --resume; v3 keeps running.
Evaluation cameras (user, 2026-12-01): the differentiable DLT fit (shared mean intrinsics, mean ray origin, all pixels) is used ONLY for
training (energy, gradients, loss). Every reported metric (val / OOD / test, DVLT baseline included) uses DVLT's official inference
pose: rays_to_pose (RANSAC on patch-resolution rays, uniform confidence since use_depth_conf_for_pose = False, per-frame intrinsics)
-> model_v4.metrics_eval. DVLT K16 on 3 val clips: ATE and focal identical, rotation official 0.64 / 1.37 / 1.09° vs DLT
0.63 / 1.51 / 1.22°. v4 resubmitted as job 2060163. evaluate.py (s10 test) still uses its own rigid_cameras -> switch before testing v4.
train v3 (job 2059847, with --diag-log) stopped by the user at step ~1210 (2026-12-01): stable (U grad max 0.4–5 vs v2 30–1264, passed
step 1150), but the residual path stays unused (|Δz|/|z| 0.1–0.5 %, β never moved from 0.100 because the clamp never engaged, loss
≈ v2_nores); still camera-head geometry -> superseded by v4. ~10 % of the steps were skipped by the 3x-loss rule (possibly the hard
clips, e.g. no valid match at call 1) -> check the same in v4. Kept: out/reproj_train/v3_res/{diag.jsonl, last.pt (step 1000)}.

### v4 test on s10 with REAL RoMa matches (2026-12-03, job 2064873, reproj_train/eval_v4_s10.py)
v4 best.pt (step 2000, EMA) vs original DVLT at the same K (its own schedule); RoMa v2 matches (explicit-BA filter), 201k input /
49k held-out (unordered pairs, 20 %); the loop uses its DLT cameras internally, ALL metrics use DVLT's official rays_to_pose.
K     AbsRel DVLT/v4    ATE DVLT/v4      rot° DVLT/v4     held-out E DVLT/v4
4     .0514/.0692       .0796/.2263      2.99/6.04        20.4/42.6
8     .0333/.0449       .0140/.0255      0.79/1.50         4.1/7.7
16    .0309/.0353       .0082/.0118      0.60/0.78         3.2/3.3
32    .0390/.0364       .0120/.0113      1.12/0.80         5.7/3.3
64    .3582/.0450       .8567/.0138      92.2/1.37        68.7/4.0
128   .5783/.1013       .9209/.0499      127.6/5.10       65.6/15.7
=> no generalisation failure on ScanNet++ (v1 had ATE .09–.12 here); stable where DVLT collapses (K64, K128 still degrades);
but best v4 (K16–32) is still slightly WORSE than DVLT@16 and the held-out consistency is not better (3.3 vs 3.2) -> far from
explicit BA on the same scene/matches (ATE .0025, rot .065°).
train v4 (job 2060163) stopped by the user at step ~3480 (2026-12-03): best plateau around step 1500, worse afterwards (larger
updates without lower energy, see out/reproj_train/figures/v4_diag.png, v4_loss.png); on s10 with real RoMa no better than DVLT@16.
Kept: out/reproj_train/v4/{best.pt (step 2000, EMA), step3000.pt / last.pt (step 3000, raw), diag.jsonl, log.json}.

### v4 ablation: local branch off (2026-12-03, job 2064864, reproj_train/v4_ablate_local.py)
step3000.pt (raw), K48, GT matches (4000, 20 % held out), 20 val + 20 train clips; local branch off = softplus gain forced to 0.
Held-out energy (median) call 1/8/16/48: val full 62.3/13.9/7.9/6.0 vs off 66.3/50.5/51.9/53.8; train full 64.4/9.4/6.3/4.7 vs off
64.3/51.5/56.1/48.6. |Δz|/|z| full ≈ 2.9 % flat, off 2.4 % -> 1.4 %. Val AbsRel/ATE/rot K8/16/48: full .031/.125/2.87, .019/.058/1.85,
.019/.048/1.71; off .035/.161/3.63, .032/.135/3.62, .068/.276/6.99 (keeps getting worse).
=> all energy reduction comes from the per-token local branch; the attention (coupling) branches + LoRA DVLT block alone do not
lower E and drift away with more calls (caveat: trained with the local branch on, so "off" is out of distribution).

### Explicit BA from bad starts (2026-12-03, reproj_loop/explicit_ba.py --start-K, "cams + depth", RoMa, 1500 Adam iters)
start = DVLT after K steps of its own schedule, cameras DLT-fitted to its rays (not rays_to_pose).
K0 (z0, job 2064949): start camera fit error 13.5 px, fx/fy 561/221 (GT 133.5); AbsRel .216 -> .853, ATE .98 -> .97, rot 93.4° -> 91.0°,
residual train 185.5 -> 48.8 px, held-out 170 -> 72 px  => BA does NOT recover: lowers the residual by distorting depth (wrong minimum).
K64 (job 2064950): start fit error 30.5 px, fx/fy 711/212, cx 792; AbsRel .462 -> .733, ATE .86 -> .87, rot 93.4° -> 93.7°,
residual train 238 -> 76 px, held-out 190 -> 110 px  => no recovery, same failure mode.
K16 (job 2064951, reference): fit error 0.67 px, fx 135.7; AbsRel .0333 -> .0256, ATE .0083 -> .0025, rot .516° -> .065°, residual
train 1.56 -> 0.12, held-out 1.60 -> 0.19 px (true error 0.26 px)  => reproduces the earlier explicit-BA result.
=> plain BA (first-order, 1500 iters, millions of matches) only works inside the basin DVLT@16 provides; from z0 or the collapsed
z64 it reaches a low-residual but wrong solution (train residual << held-out, rotation still ~90°). The prior is what brings the
state into the basin; BA refines inside it.
Figure: out/reproj_loop/figures/ba_starts.png (reproj_loop/plot_ba_starts.py): summary bars start/end; per start: camera centres
(x-z plane of GT frame-0 camera coordinates, metres, Sim(3)-aligned), per-frame rotation error, depth error of frame 13, residual
histogram of held-out pair 19->18. z0: all 27 camera centres collapsed into one blob, BA does not spread them (mean rot 82° -> 75°);
z64: scrambled trajectory, held-out pair median residual 37 -> 66 px after BA (overfits the training pairs); z16: trajectory on top of
GT, rot 0.35° -> 0.05°, held-out pair 0.98 -> 0.26 px.

### v5 design — state of the discussion (2026-12-03, NOTHING implemented)
Evidence it builds on: v4 learned only the diagonal (local-off ablation), its M is ~frozen DVLT@t=0.5 (constant gates moved
<= 2 %, LoRA only on global attention) and keeps drifting, ĝ = g / RMS(g) never shrinks -> v4 stops where M's drift and the data
pull cancel (E_held ≈ DVLT); explicit BA only converges from the z16 basin; token BA (exact Jᵀ step) gives -19 % held-out only.
Principle: the loop should be a (learned) optimizer whose step -> 0 at the solution: z_{k+1} - z_k ≈ -∇E_prior - P∇E_data
(M(z) - z = prior descent; weaker Lyapunov form is enough).
User decisions: NO x0 injection (all information lives in the state); the residual is used INSIDE the FA / GA of the loop block
(not a parallel U); no hand-made gates (feel mechanical) -> weighting must come from the network itself.
Candidates (open):
1. Gradient tokens g_d / g_r by VJP through the frozen heads (kept, patches only). Scale by CURVATURE, not by |g| (Marquardt):
   g / (diag(H_z) + λ), diag(H_z) = diag(J_decᵀJᵀJJ_dec) by Hutchinson (1–2 extra VJPs with random-sign residuals) -> step -> 0 as
   r -> 0, hot tokens (near-plane points) damped automatically.
2. Level 1: residual tokens as extra K / V in FA (per frame) and GA (global), one joint softmax with the state tokens (prior vs data
   compete per query; V from the residual only, zero-init). Level 2: + an optimizer-state stream h (init 0, gets W_e g every call,
   joint attention over [z; h], not decoded) to learn momentum / damping λ / "did E drop" itself (cf. RAFT / DROID GRU state).
3. M must be trainable enough to be neutral on good states: LoRA on FA and GA (maybe MLPs) or full fine-tune; base DVLT or
   Solv3R (Solv3R already converges from any start) — open.
4. Losses: GT geometry over calls (target better than DVLT@16); stationarity on good states with g = 0 (|Δz| small, geometry
   unchanged); held-out E; matched h ≡ 0 control. Start states: z0 and DVLT z4–z16 (not collapsed ones).
5. Diagnostics: |Δz| with g = 0 on good states (-> 0) and |Δz| vs E_data (-> 0 together).
6. Reference upper bound (no learning): matrix-free GN / LM in token space (CG with JVP / VJP).
Alternative kept in mind: BA step in geometry space + write into tokens with a J⁺ writer (absolute targets are writable).
v5 decisions (user, 2026-12-03, later the same day): structure per call = [A_r: frame attention routed by the state, V = g_r, then
FA, MLP_F] -> [D(g_d) local PSD step (v4 local branch, input g_d only), then GA, MLP_G]; g_r / g_d scaled by CURVATURE
(Hutchinson diag(H_z) + λ), not by RMS; LoRA on all four sublayers of the loop block (FA attn qkv/proj, FA MLP fc1/fc2, GA attn,
GA MLP), constant gates stay learnable; encoder and decoder heads frozen (g is defined through the frozen decoder). Still open:
A_r has its OWN Q/K (copied from FA at init, trained separately; decided); message -> per-patch edit = an extra small zero-init MLP after A_r (input [LN z, message], linear in the message; decided); bases: try BOTH DVLT and Solv3R (decided); open: stationarity loss.
v5 target behaviour (agreed): bad state -> prior pulls, data not trusted; good but not optimal -> prior still, data keeps optimising;
optimum -> both stop. Taught by: GT loss every call with mixed starts (z0 / DVLT z4–8 / z12–16 / replay of the loop's own states
at least as good as DVLT@16), stationarity loss (extra g = 0 pass on good states, geometry over N calls + small latent term, weight
ramped from 0), monotonic hinge on held-out E; optimum by construction (data path linear in g, curvature-scaled). Fallback if it
is not learned (user): a mechanical switch — proposed: first K0 calls = base prior only (DVLT 16-step schedule / Solv3R), then
refine mode with the prior sublayers scaled by a small fixed γ and the data path on (= init + BA; BA works from the z16 basin).

### v5 structure — derived from the Schur-complement LM step (discussion 2026-12-03, later; NOTHING implemented; replaces the per-call structure above)
DVLT facts used (read from code): state per frame = 1 camera token (frame 0 / others) + 4 registers + 864 patch tokens, 768-d;
ONE shared LoopedAABlock = FA (per frame, 2D RoPE) -> GA (all S×869 tokens, no RoPE), each sublayer
x += s_attn·γ1·Attn(LN x); x += s_mlp·γ2·MLP(LN x); x = s_out·x (|γ| ≈ 0.06–0.11; gates from (t_now, t_next), centred at 1;
s_out scales the WHOLE stream). Trained K ≤ 16 (Beta-sampled, linspace t), default inference 12 -> K32 / K64 are outside training.
Ray (4.3M) / depth (11.4M) heads: 768->384, 2 per-frame blocks, pixel shuffle; no cross-frame part -> all cross-frame consistency
must live in z. Camera = distributed over the frame's patches (no explicit variable).
Sublayer roles (literature, not measured here): attention = moving information between tokens, MLP = per-token map (key-value
memory / prior); unrolled-optimizer reading (Macaron Net splitting; CRATE: attention = gradient step, MLP/ISTA = proximal step;
Energy Transformer). -> design rule: every operation that needs another token's information = attention, everything
per-token = MLP. The design only relies on this TYPE, so DVLT's MLP is not measured.
Schur LM step, by type: (1) C⁻¹g_d per token (= curvature scaling, analytic, before the block); (2) gather camera gradient of a
frame [frame comm]; (3) send E C⁻¹g_d to own + matched frame's camera [frame + cross-frame comm]; (4) reduced camera system S
[cross-frame]; (5) broadcast Δc_i and turn it into the per-patch change J_pΔc [frame comm + per-token]; (6) back-substitution
Δd = -C⁻¹(g_d + EᵀΔc), needs Δc_j [cross-frame + per-token]; (7) prior proximal [per-token + FA/GA]; (8) adaptive λ from the gain
ratio [scalar]. Exact one-shot Schur needs ~3 cross-frame + 2 frame comms; ONE round per call (iterate over calls, as BA does)
maps 1:1 onto DVLT's F-M-G-M:
  frame stage: A_r [comm; own Q/K copied from FA; V = [g̃_r, g̃_d]] -> m_r [per token, small zero-init MLP, in [LN z, A_r msg]] -> FA -> MLP_F
  cross stage: A_g [comm; Q/K copied from GA matching heads; V = [A_r msg, g̃_d]] -> m_d [per token, zero-init, in [LN z, A_g msg,
               g̃_d, ΔE]] -> GA -> MLP_G
Changes vs the earlier draft: g̃_d in A_r's V (camera step sees the depth-eliminated part), the separate D(g_d) becomes m_d after A_g
(back-substitution with the partner frames' camera step), ΔE as input (gain ratio). Subtraction (S = B - E C⁻¹Eᵀ) only via signed
V / Wo (softmax weights are ≥ 0). Data ops placed BEFORE the prior sublayers (data step, then prior proximal) — order still open.
Why v4's global coupling did nothing (hypotheses): the first-order g already contains cross-frame info, coupling only helps as a
preconditioner late; v4's form (Wv = I) averages, cannot subtract; no training signal (local branch takes all the descent).
Known approximation: in token space the point block is NOT diagonal (camera distributed; own token holds only 19–39 % of a pixel's
depth sensitivity) -> back-substitution needs intra-frame comm, supplied by the FA that follows.
State-conditioned gates (user idea: a ResNet-like data path, network decides how much; early prior, late data): reuse DVLT's own
depth-scaling module, input = progress features instead of t: E_k/E_0, ΔE_k/E_k, |Δz_prior|/|z|, cos(Δz_prior, -g) (previous
call, no extra pass; the cos = "prior and data agree / conflict"). α (data) ≈ 1/λ, β (prior) on the sublayer branches; s_out pinned
near 1 (1 + 0.1·tanh or fixed). The mechanical switch = α, β as functions of k only (same code). Gate granularity: per frame per
sublayer scalar or per channel, NOT per token. To learn it: rollouts beyond the drift point (K ≥ 32) + any-time loss + stationarity
loss; real / noisy matches and z0 starts (else α stays large early).
From the BA text (user, LM / Schur): LM's λ = the camera–point coupling knob (large λ -> decoupled, ~GD; small -> coupled GN). v4 =
large-λ regime (only the diagonal worked) -> "early prior, late data" and "coupling only late" are the same thing: the gate IS a
learned LM damping, gain ratio = ΔE/E. L-BFGS -> add the previous call's per-token (Δz, Δg) as input (secant / curvature info,
free). Ill-conditioning + Sim(3) gauge: only the prior constrains these directions -> β must stay > 0 late (γ = 0 in the switch
excluded).
Still open: order of data ops vs prior sublayers; stationarity-loss details (N, hinge); λ_s / λ_m weights; per-step
cos(Δz_DVLT, -g) along DVLT's own 16-step trajectory was NOT measured (only endpoint E per K: E_held 20.4 / 4.13 / 3.21 / 5.66 /
68.7 at K 4 / 8 / 16 / 32 / 64, separate runs).
Clarification (user): LM / Schur is the reference for the roles (who needs which information, damping ≈ coupling, step -> 0 at
the optimum), NOT a form the block must match exactly (no explicit λ, no exact Schur sequencing, no accept / reject required).
Fusion criterion proposed afterwards: block(z, g̃) = prior(z) + P(z)·g̃ — exactly DVLT at g̃ = 0, linear in g̃ outside LN, P(z) made
of the existing layers' own computations: attention o_i = Σ_j a_ij(z)[W_v LN z_j + W_g g̃_j] (same Q/K, per-head W_g zero-init),
MLP out = MLP(LN z) + W_oᵍ(softplus(lin(h)) ⊙ W_iᵍ g̃) (h = the MLP's own hidden). Open: tuning of the original weights (Q/K frozen
or small LoRA; V/O + MLP opened with L2-SP — proposed, check via SVD of W_solv3r - W_dvlt first, not run).

### Critical synthesis, end of 2026-12-03 (no new runs; numbers re-read from eval_v4_s10/summary.txt and this README)
Evidence: (1) v4 on s10 with RoMa never beats DVLT@16 (K16 AbsRel .0353/ATE .0118/rot .78° vs DVLT .0309/.0082/.60°; best v4
K32 .0364/.0113/.80°); its "win" from K32 on is only that DVLT collapses. The real gap is DVLT@16 -> explicit BA (ATE .0082 -> .0025,
rot .60 -> .065°) and v4 closes none of it. (2) all of v4's descent = diagonal local branch. (3) explicit BA only from the z16 basin.
(4) (2026-11-26/27) in token space the reprojection gradient does not point to GT (per-patch pinholes, no rig -> many non-GT zero-
residual minima; token BA fails even with GT matches; hard rig v6 fixes rotation, not centres), while ABSOLUTE targets always work.
(5) v4 was trained with perfect GT matches, tested with RoMa.
Not supported: the Schur-role mapping / fused P(z)·g̃ / gates address how g is integrated, but (4) says the signal g itself is the
problem. "Fixed point = drift and data pull cancel, therefore wrong" was overstated: with a STATIONARY prior that balance is the MAP
point (wanted, esp. in gauge / ill-conditioned directions); v4's issue was DVLT@t=0.5 not being stationary. Gates, cos features,
secant inputs, "coupling only late": untested reasoning, possibly unnecessary with a stationary prior + Huber + curvature scaling.
Proposed (assistant, not decided): keep the fused integration, change the signal: per call decode -> a few GEOMETRY-space BA steps
(rigid cams + depth, Schur GN/LM) -> X_BA -> g = J_decᵀ(dec(z) - X_BA) (absolute target) -> stationary prior (Solv3R base) + P(z)·g.
Network learns what BA cannot: propagation to unmatched pixels, staying decodable, joint MAP with the prior. Train with RoMa /
realistic noisy matches; loss = GT every call. Conflicts with the user's preference "network learns BA" — open.

### v5 spec — architecture / loss / training (organised 2026-12-03, NOTHING implemented)
Architecture: encoder + depth/ray heads frozen. Base prior = Solv3R stationary block, FROZEN in the first version (only the data path
trains). Per call: decode -> g = J_decᵀ ∂L_sig/∂geom (no graph) -> g̃ = g / (Hutchinson diag + ε) -> fused block: each sublayer =
base term + data term linear in g̃ outside LN: attention W_o(A·W_g g̃)⊙λ (A = base's own attention, Q/K untouched, W_g per head
zero-init); MLP W_oᵍ(softplus(W_s h) ⊙ W_iᵍ g̃)⊙λ (h = base MLP hidden, W_oᵍ zero-init); λ per-channel data LayerScale. g̃ = 0 ->
exactly Solv3R. ~4M new params. Removed: gates α/β, cos / secant inputs, v4 coupling branch, RMS normalisation.
Loss: mean over the gradient window of L_GT(k) (v4 gt_loss_cams), equal weights, nothing else.
Training: v4 clips; matches RoMa (else GT + ~1 px noise + 10–20 % outliers, RoMa-like coverage); starts 50 % z0 / 50 % cached
Solv3R@16; K ~ U{8..48}; 8-call gradient window at a RANDOM position, checkpointed; AdamW 1e-4, warmup + cosine, EMA, clip.
Eval: s10 RoMa vs DVLT16, Solv3R, DVLT16 + explicit BA, Solv3R + explicit BA; success = AbsRel better than prior + BA, ATE / rot
at least equal.
Open (user): (1) L_sig = A reprojection energy ("network learns BA") vs B absolute target ½‖dec(z) − X_BA‖² with a few geometry-
space GN/LM-Schur BA steps per call (proposed: implement both, A as control of B); (2) base Solv3R (has an internal inj(z0)
forcing — confirm acceptable) vs DVLT (not stationary, base must train).
v5 decision (user, 2026-12-03 late): every training sample = original DVLT, 16 steps of its own schedule, no grad (cacheable
per clip) -> z16; then switch ENTIRELY to our model for the refinement calls: same block weights, time-conditioned gates removed
(s_attn = s_mlp = s_out = 1, i.e. gate_mode "none"), plus the fused data path. Only the refinement phase is trained.

### Gateless-block check from z16 (2026-12-03, local A2000, reproj_train/gateless_check.py -> out/reproj_train/gateless_check/)
s10, start = DVLT@16 (own schedule), then 16 calls of the SAME block, g = 0. Gate vectors at (1, 1) are far from 1 per channel:
attn mean 0.67–0.70 [-0.84, 3.56], mlp 0.78–0.87 [-1.76, 3.55], s_out 0.87–0.93 [0.05, 1.33].
z16: AbsRel .0309 / ATE .0082 / rot .59° / E_held 3.27.  After call 1 / 16 (AbsRel, ATE, rot, |Δz|/|z| per call, total drift):
  ones (all gates 1):              .0327/.0084/.96°  -> .0975/.0793/4.67°, |Δz| 10.1 % -> 5.1 %, drift 139 %
  last (repeat DVLT's last step):  .0312/.0085/.63°  -> .0615/.0419/2.28°, |Δz| 6.4 % -> 7.6 %, drift 136 %
  last_no (last, s_out = 1):       .0331/.0075/.74°  -> .1587/.0630/4.12°, |Δz| 14.3 % -> 7.2 %, drift 169 %
  last_pin (last_no + RMS pinned): .0352/.0078/.78°  -> .2942/.2150/11.9°, |Δz| 11 % -> 17 %, drift 109 %
=> z16 is NOT near a fixed point of any gate variant: the first call already moves the patch tokens 6–14 %, after 16 calls the
state has moved > 100 % of its norm and every metric degrades. Last-step gates are better than ones; s_out is NOT harmless to
remove — it acts as a per-channel contraction (damping), removing it is worse; pinning the RMS is worse still (the drift is in
direction, not norm). => the base needs a substantial change to become stationary, not a slight LoRA adjustment.
v5 decision (user, after the gateless check; corrected): per sample, original DVLT runs 16 steps (own schedule, no grad) -> z16 =
INPUT of our own model. Our model = a MODIFIED copy of DVLT's block (FA, MLP, GA, MLP initialised from DVLT, time gates removed,
gradient tokens added), trained; it is called repeatedly on z16 (decode -> energy -> g -> block). Only this refinement model is
built / trained now (problem split). From the gateless check: init the folded gates from DVLT's last step (1, 1) incl. s_out as a
learnable per-channel constant (best untrained variant); untrained it still drifts, so training (GT loss every call) must make it
stationary as well as teach it to use g.
Training range (user): refinement calls K ~ 8–32 AFTER the 16 DVLT steps (i.e. DVLT 16 + refine K). Loss = GT every call; control
run with g ≡ 0 (same model / training) to measure what g_r, g_d actually contribute; at test also g = 0 ablation; eval up to K 64
to see stationarity beyond the trained range.
Refiner decisions (user, 2026-12-03): full fine-tune of the block weights (from DVLT); g scaled by CURVATURE (Hutchinson diag + ε),
not RMS; per-token data term in MLP_G = W_oᵍ(softplus(W_s h) ⊙ W_iᵍ g̃) (h = MLP_G hidden, W_oᵍ zero-init). Gates folded to
learnable constants from DVLT's last step (1, 1). Open: Q/K included in the full fine-tune or frozen; attention value = original
W_v LN z + W_g g̃ vs gradient-only / difference form W_v[LN(z+m) − LN z] (and MLP difference form, s_out = 1) for U(z, 0) = 0.
Refiner decision (user): Q/K frozen. The prior's self-action is DROPPED (user: no reason to carry the original prior): the state
only decides WHERE to route (Q/K from LN z), never WHAT is written; every change comes from g̃. => attention value = data only
(difference form W_v[LN(z+m) − LN z] or W_g g̃), MLP in difference form MLP(LN(x+m)) − MLP(LN x), s_out = 1, γ folded into
W_o / fc2 (lower lr for them), no extra RMS. U(z, 0) = 0 by construction; the g ≡ 0 control is the identity.

### Refiner architecture — consolidated (2026-12-03, NOTHING implemented)
Setting: per sample DVLT runs 16 steps (own schedule, no grad, cacheable) -> z16 -> refiner called K ~ 8–32 times; GT loss every
call; eval to K 64; frozen encoder / heads. One call (B̃ = DVLT block with gates folded, s_out = 1):
  1 decode d, rays = Dec(z); 2 g_d, g_r by VJP through the depth / ray head (special tokens 0, no graph);
  3 curvature scaling g̃ = g / (Hutchinson diag + ε); 4 proposed token change m = −(η_d ⊙ g̃_d + η_r ⊙ g̃_r) (η per channel, init 0.1);
  5 z ← z + [B̃(z + m) − B̃(z)] + W_oᵍ(softplus(W_s h) ⊙ W_iᵍ g̃) with ALL attention weights a = softmax(QKᵀ) computed from the
    unperturbed stream (routing from the state); h = MLP_G hidden of the unperturbed stream.
  Through the residual connections B̃(z+m) − B̃(z) = m (diagonal step) + per sublayer: attention W_o a W_v[LN(x+δ) − LN x],
  MLP MLP(LN(x+δ)) − MLP(LN x) = DVLT's response to the proposed change (propagation to unmatched tokens with DVLT's weights).
  g̃ = 0 -> z unchanged exactly. Cost: decode + 2 VJP + 1–2 Hutchinson VJP + block × 2.
Frozen: Q/K (+ q/k norm, RoPE) and norm1 (feeds Q/K). Full fine-tune: W_v, W_o, fc1, fc2, norm2 of FA / MLP_F / GA / MLP_G (γ·s
folded into W_o / fc2 at init, lower lr for them). New: η_d, η_r, W_s, W_iᵍ, W_oᵍ (W_oᵍ zero-init). Removed: time gates, s_out,
prior self-action, RMS normalisation, separate W_g V-term (data enters through m), v4 coupling branch.
Open (small): one mixed message m vs separate streams for g̃_r / g̃_d; η init.

### Refiner architecture — FINAL simplified version (user, 2026-12-03; supersedes the "consolidated" two-stream version above)
Per call (z = z16 at the first call): decode; g_d, g_r by VJP (special tokens 0, no graph); curvature scaling g̃ = g/(diag + ε); then
  FA:    x ← x + W_oᶠ · softmax(QKᵀ/8) · W_vᶠ g̃_r     (Q, K from LN(x), frozen; per frame, RoPE)
  MLP_F: x ← x + MLP_F(LN x)
  GA:    x ← x + W_oᴳ · softmax(QKᵀ/8) · W_vᴳ g̃_d     (Q, K from LN(x), frozen; all frames)
  MLP_G: x ← x + MLP_G(LN x) + W_oᵍ(softplus(W_s h) ⊙ W_iᵍ g̃)
i.e. each token adds an attention-weighted sum of gradients (weights from the state, content = gradient). Full fine-tune of
W_v, W_o, MLPs (γ·s folded into W_o / fc2 at init); Q/K/LN₁ frozen; new W_s, W_iᵍ, W_oᵍ (zero-init). No time gates, no s_out, no
RMS. Open: MLPs still act on the state (g = 0 still moves z) — rely on training vs message-only form.
MLP decision (user): option B — the MLPs only react to the gradient-driven change ("message" m = everything the gradient path has
added in this call), never push the state themselves. Final per call, z fixed during the call, m = 0:
  FA:    m ← m + W_oᶠ softmax(QKᵀ/8) W_vᶠ g̃_r            (Q, K from LN(z+m), frozen; per frame)
  MLP_F: m ← m + MLP_F(LN(z+m)) − MLP_F(LN z)
  GA:    m ← m + W_oᴳ softmax(QKᵀ/8) W_vᴳ g̃_d            (Q, K from LN(z+m), frozen; all frames)
  MLP_G: m ← m + MLP_G(LN(z+m)) − MLP_G(LN z) + W_oᵍ(softplus(W_s h) ⊙ W_iᵍ g̃)   (h = MLP_G hidden at LN(z+m))
  z ← z + m.   g̃ = 0 -> m = 0 -> z unchanged (stationary by construction; g ≡ 0 control = identity).
Training matches (user): GT matches first (gt_matches); output scale α (z ← z + α·m, learnable scalar, init small) proposed, pending.
Decided (user): output scale α (z ← z + α·m, one learnable scalar, init 0.01) added; training matches = CLEAN GT matches first.

### v5 code + self-checks (2026-12-03; reproj_train/{model_v5.py, train_v5.py, eval_v5_s10.py}; check on s10 untrained, local A2000)
Trainable 13.2M (base W_v / LN₂ / fc1 5.91M, folded W_o / fc2 5.90M, new 1.38M, α); frozen routing 2.37M (bug fixed: the deep-copied
MLP weights had inherited requires_grad = False). Memory for one s10 call (27 frames, no grad) 5.9 GB.
CHECK 1 g̃ = 0 -> max |Δz| = 0.0 exactly.  E_in at z16 3.40 (201k matches); |g_d| RMS 24.0, |g_r| 41.7 (patch tokens, z RMS 0.92).
CHECK 2 Hutchinson, 1 probe: per-token |g̃_d| varies 72–78 % (rel. std over 8 independent probes) -> very noisy.
CHECK 3 PROBLEM — scale: per-token diagonal curvature scaling gives |g̃_d| RMS 283, |g̃_r| 1011 (≈ 300–1000 × the state RMS); the
untrained refiner with α = 0.01 moves z by 239 % in one call (AbsRel .031 -> .299, ATE .008 -> .625).  Cause: a DIAGONAL (Jacobi)
Newton step in token space treats every coordinate as if it alone had to remove the residual; thousands of coordinates share each
residual -> the step is ~N_eff times too large.  Training not started; fix to be decided (user).
Step length changed (user): per path g̃ = η g, η = |g|² / Σ_n w_n |J_n g|² (exact Gauss-Newton step length along g, Huber IRLS
weights, J g by forward finite difference in fp32 through THAT head only, h·|g| = fd_rel·|z|); Hutchinson removed.
Re-check on s10 (untrained): g̃ = 0 -> Δz = 0 exactly.  η (TF32 off) vs fd_rel 1e-5 / 1e-4 / 1e-3 / 1e-2: depth 4.34e-6 / 4.37e-6 /
2.34e-5 / 9.1e-5, rays 1.36e-5 / 1.36e-5 / 1.31e-5 / 3.6e-5 -> ray path linear up to 1e-3; depth path strongly nonlinear already
between 1e-4 and 1e-3 (the infinitesimal GN curvature along g_d is ~5x higher than at the scale of the step itself).
Line search along -g̃ (fd_rel 1e-3; E_in mean 3.419 at z16): depth path f = 0.5 / 1 / 2 -> ΔE -0.18 / -0.27 / -0.24; ray path
-0.91 / -1.43 / -0.86 => with fd_rel 1e-3 the step is near the line-search optimum on both paths (the infinitesimal GN η would be
~5x too short on the depth path); fd_rel 1e-3 ≈ the size of the resulting step (|g̃| ≈ 6e-4 vs fd_rel·|z| 9e-4) -> a secant at the
step's own scale.  Kept fd_rel = 1e-3 (TF32 on/off identical there).  |g̃_d| 6e-4, |g̃_r| 5e-4 per component (z RMS 0.92).
Untrained refiner, α = 0.01: |Δz|/|z| 5.7e-6, metrics unchanged (AbsRel .0309, ATE .0082, rot .590 -> .609°); |m|/|z| = 5.6e-4 at
α = 1, i.e. the same order as g̃ -> α = 1 is the natural scale, 0.01 starts 100x below it.  Timing (A2000, 27 frames): bf16 decode
0.60 s, token_grad_v5 4.6 s, refiner block 0.15 s.  (Not measured: whether the E drop along -g̃ also improves the GT metrics.)
Training horizon (user, 2026-12-03): the goal is that the model learns REFINEMENT as a skill (any state -> a good step), not a
trajectory of a fixed length (later 64 / 128 / 256 calls must work).  Full BPTT over K rejected (cost grows with the horizon).
Proposed: state replay (persistent rollouts) — pool of (clip, matches, state, #calls so far); each step starts from a fresh z16
(p ≈ 0.5) or a pool state, runs b = 8 calls with gradient and the GT loss after every call, puts the final state back (FIFO);
constant cost per step, the pool covers late stages by itself; eval to K 64 / 128 / 256.  DEQ / implicit gradient not usable:
g = 0 is a manifold of states, the end point depends on the path.  DEFERRED (decided after smoke 2065616): not needed yet — the current random-position window (n0 ~ U{0..K−8}, K ≤ 32) already trains on the model's own states up to call 32, and the per-call GT loss in the window already supervises every step, so neither replay nor a longer window is needed for the first run.  Add replay only if eval shows K32 better than z16 but K64 degrading (a state-coverage problem); if K32 does not improve on z16, the problem is the model or the signal, not the horizon.
v5 training records (2026-12-03): diag.jsonl (per step + per call incl. per-call L_GT, window-start GT error, per-layer |m|, cos(m, −g̃)), params.jsonl (drift from init every 50 steps), evals/stepN.json (per clip + per-call curves), snapshots/stepN.pt (every eval). See train_v5.py docstring.

### v5 on s10 (snapshots step 6000 / 8000, RoMa, official rays_to_pose) — FAILS
DVLT@16 then refiner calls K = 0..128 (eval_v5_s10.py, out/reproj_train/eval_v5_s10/step00{6,8}000/).  K0 = AbsRel .0309 ATE .0082 rot .586° E_held 3.26.
Both checkpoints blow up in the first calls: E_in per call 3.4 → 9.7/12.6 (call 2) → 31.7/40.0 (call 4), then slowly recover.
step 6000: K16 .0453/.0383/2.02° E_held 9.41 … K128 .0409/.0146/1.81° 3.24.  step 8000: K16 .0495/.0464/2.73° 11.85 … K128 .0433/.0157/2.82° 3.99.
Never back to z16 on any metric; rot never recovers; the later checkpoint (better on val) is worse here.  |αm|/|z| at K16 2–4e-2,
vs ~8e-3 in training.  On ScanNet val/OOD (≤16 frames, clean GT matches, E_in ~9 at z16) the same weights improve monotonically.
Differences s10 vs training: 27 frames (> smax 16), real RoMa matches, start already good (E 3.3 vs ~9).  Cause not yet isolated.
Figure: out/reproj_train/figures/v5_s10.png (reproj_train/plot_eval_v5_s10.py).  Correction to the "trigger-only" suspicion: on s10
cos(m, −g̃) is 0.17–0.27, i.e. 4–5× MORE aligned with −g̃ than in training (median 0.047), yet E_in goes 3.4 → ~40 within 4 calls
while |αm|/|z| peaks at ~0.1 (training median 6e-3).  So on s10 the failure is the step LENGTH (overshoot), not the direction.
s10's z16 E_in 3.39 is below 96% of training starts (median 8.9).

### s10 control tests (eval_v5_s10.py --frames 16 / --matches gt; out/reproj_train/eval_v5_s10/{f16_roma,f27_gt}/)
Both still overshoot exactly like 27 frames + RoMa — frame count and match noise are NOT the cause.
- first 16 frames, RoMa: E_in 3.5 → 10.6 / 13.7 (call 2) → 29 / 38 (call 4) (step 6000 / 8000); first-call step / GN step 14.7 / 22.7.
- 27 frames, clean GT matches (≤500 per directed pair): E_in 4.2 → 9.5 / 12.5 → 29.6 / 35.3; ratio 9.4 / 14.8; |g̃| 1.1e-3 (normal).
  K128: AbsRel .0342 / .0335 (better than K0 .0309? no — still worse), ATE .0154 / .0122 vs .0082, rot 2.15° / 3.09° vs 0.59°,
  E_held 4.19 / 4.04 vs 4.00 at K0 → problem 2 (energy back to the start level, geometry not) holds with CLEAN matches too.
- Note z16's energy on GT matches (4.0) is higher than on RoMa (3.3).
Remaining suspect: the state itself (scene / an already-good start) sets the refiner's gain; see trace_v5_s10.py.

### Special-token gradient (special_token_grad.py; s10 RoMa, z16, E_in 3.389) — token_grad_v5 zeroes it, but it is LARGE
The decoder heads run their own attention blocks over ALL tokens before dropping cam / registers (heads.py:226-234), so
dE/dz on them is not 0.  Per token |g| (depth / ray / both): cam 18 / 6601 / 6601, reg 21 / 7131 / 7131, patch 256 / 876 / 975;
|g|/|z| per token: cam 165, reg 181, patch 38.  Share of |g|²: cam 3.4 %, reg 16.3 %, patch 80.3 % (5 of 869 tokens per frame
carry 20 %).  Almost entirely through the RAY head.  Measured ΔE_in moving ONLY one group along −g by ε|z_group|:
ε = 1e-3 / 1e-2: cam −0.045 / −0.42, reg −0.18 / −1.07, patch −1.23 / +24.3 (patches overshoot at 1 %, specials still smooth).
→ registers + camera token are a high-leverage, smooth handle on the rays (cameras); v5 never feeds them a gradient and the
trace shows the cam token barely moves (|Δ|/|z| 1e-4–1e-3).  Effect on GT error of moving them: not measured yet.

### v6 = v5 + camera-token gradient (decided 2026-12-04; user chose camera token only, registers stay 0)
token_grad_v5(open_cam=True): the camera token's own dE/dz (both heads) is kept, scaled by ITS OWN exact GN step length
(η_cam, FD through that head on the camera token only), added to the patch g̃ (which keeps its own η).  Refiner(open_cam=True):
the camera token's g̃_d / g̃_r are multiplied by learnable gates cam_gate (zero-init) before FA / GA / loc → at step 0 v6 ≡ v5.
CHANGED (user): trained FROM SCRATCH with v5's settings (lr, warmup 1000, 20000 steps, eval every 2000) → compare with v5 at
the same step (the warm-start variant, --init, exists but was not run).  New logs: cam_gate_d / cam_gate_r, eta_cam_*, gt_cam_*, pred_dE_cam_*, m_cam (|m| on the
camera token).  Defaults unchanged for v5 (the running v5 chain resumes with the same behaviour).
Run: scriptandtool/reproj_train/train_v6.sbatch (5-step smoke first) -> out/reproj_train/v6/.
Not addressed by v6: the s10 overshoot (patch step length + harmful component orthogonal to −g̃).

### Special-token line search with GT metrics (special_token_grad.py --linesearch; s10 z16 RoMa) — energy drops, GT does NOT
Move only cam / reg / cam+reg along −g by ε|z_group|:
- cam: E_in 3.39 → 2.35 (ε 0.04), E_held 3.26 → 2.61; ATE .0082 → .0080 (ε ≤ .02) then .0092; rot .586 → .60–.64; AbsRel unchanged.
- reg: E_in min 2.32 at ε .01 (E_held 2.54) with ATE .0090, rot .622 (both WORSE); beyond: blows up.
- cam+reg: E_in min 2.42 at ε .01, ATE .0098, rot .604.
Held-out energy falls 20 % as well, so it is not overfitting the input matches: the reprojection energy and the GT error disagree
along these directions (problem 2, reproduced with a single direction).  Suspect: the energy (and the TRAINING GT loss,
gt_loss_cams) uses the DLT-fitted rigid cameras (rigid_cameras), the metrics use DVLT's official rays_to_pose — moving the special
tokens may make the rays fit a rigid camera better without moving the official camera.  Not yet checked (needs the GT error with
the DLT cameras along the same line).  Consequence for v6 (camera-token gradient): it may learn to lower energy / DLT-camera loss
without improving the official metrics.

### 128-call behaviour trace on s10 (trace_v5_s10.py, step 8000, RoMa; out/reproj_train/trace_v5_s10/step008000/)
1. The LOCAL branch IS the update and the whole harm.  Median per-branch |αm|/|z| (patches): loc 1.6e-2, FA 4.8e-4, MLP_F 4.8e-4,
   MLP_G 4.2e-4, GA 1.0e-4 → loc ≈ 97 % of the step.  Each branch alone: FA / MLP_F lower E_in at every call (−0.1…−0.4), GA / MLP_G ≈ 0,
   loc alone raises E_in by +9.1 (call 1), +19.8 (call 2).  The attention structure is almost unused; the model learned a per-token
   gated linear map of [g̃_d; g̃_r] (W_oᵍ softplus(W_s h) ⊙ W_iᵍ).  (At init m_ga dominated because loc is zero-init.)
2. Along −g̃ it overshoots for all 128 calls, not only at the start: s_gn median 3.3 / 2.9 / 2.7 (calls 1–16 / 16–64 / 64–128, > 2 =
   energy goes up along that part alone in 97 % of calls); line-search optimum t = 0.5 from call 4 on (call 1–2: ≤ 0.1).  The part
   orthogonal to −g̃ raises E_in alone in 99 % of calls.  The pure GN step −g̃ lowers E_in at every call (call 1: 3.39 → 1.95).
3. Problem 2 is a ROTATION READ-OUT mismatch.  Official ATE vs DLT-camera translation error: corr 1.00; E_held vs ATE: corr 0.98
   (energy and translation agree).  Rotation: official rays_to_pose 0.586° → 3.01° at call 128, but the DLT-fitted cameras' rotation
   loss is 0.0117 → 0.0121 (≈ unchanged, ≈ 0.5°); corr 0.25.  The refiner leaves a ray field whose least-squares rigid fit has the
   right rotation but which rays_to_pose (RANSAC) reads 5× worse; the training loss (gt_loss_cams, DLT cameras) never sees this.
4. Camera token barely moves (median |Δ|/|z| 4e-4 vs patches 1.6e-2).
v6 CHANGED again (user, after the trace): the local branch is REMOVED (--no-loc; Refiner(use_loc=False): no W_iᵍ / W_s / W_oᵍ).
The refiner is now only FA (values W_v g̃_r) → MLP_F difference → GA (values W_v g̃_d) → MLP_G difference, + the camera-token
gradient (own η, zero-init gates).  From scratch, v5 settings.  Jobs: train_v6.sbatch (smoke first), resume chained.

### INCIDENT 2026-12-05 … 12-07: v5 / v6 requeued 11× and restarted FROM SCRATCH (first job had no --resume)
Node failures → Slurm requeue → the same command re-ran without --resume → every restart began at step 0 and overwrote shared files.
- v5 original run reached step 11872; v6 original run reached step 9999.  Both now cancelled (user).
- Lost: both last.pt (optimizer state of the original runs); v5 snapshots/step002000.pt, evals/step002000.json, best.pt (overwritten
  by a restart that reached step 3457); snapshots/evals step000000 rewritten (same init, harmless).
- Intact (original runs): v5 snapshots + evals 4000/6000/8000/10000; v6 snapshots + evals 2000/4000/6000/8000, v6 best.pt (= 8000).
- diag.jsonl holds all restarts appended; the original run alone is extracted to diag_original_run.jsonl (v5: steps 1–11872,
  v6: 1–9999).  Use that file for analysis.
- Fix: train_v5.sbatch / train_v6.sbatch now ALWAYS pass --resume (fresh start when no last.pt exists).
v6 (no loc) vs v5 at K64, original runs: v6 val ATE .0556/.0558/.0427/.0356 at 2k/4k/6k/8k (v5 .0406@4k, .0354@6k, .0320@8k,
.0307@10k); v6 val AbsRel .0158 @8k ≈ K0 .0160 (v5 .0136); v6 OOD AbsRel .0218 @8k > K0 .0213; OOD ATE .0744 (v5 .0711).
Continuation (user, 2026-12-07): v5 from snapshots/step010000.pt, v6 from snapshots/step008000.pt (EMA weights), fresh AdamW
moments, step count and cosine lr continued from there (train_v5.py --init … --start-step N; no step-0 eval/snapshot).  Before:
last.pt → last_restart_bad.pt, diag.jsonl → diag_all_restarts.jsonl, params.jsonl → params_all_restarts.jsonl, best.pt →
best_before_incident_fix.pt; new diag.jsonl / params.jsonl = the original run up to step N, the continuation appends.
Param drift is still measured against the DVLT-derived init.

### Training curves v5 (to 10k) vs v6 (to 8k), original runs (plot_train_v5_v6.py -> out/reproj_train/figures/train_v5_v6.png)
- v6 is DEAD for ~3300 steps: α (init +0.01) drifts to ≈0 and crosses it (|α||m|/|z| dips to 1e-6 at ~2000); learning starts only
  once α turns NEGATIVE (−1.04 at 8k): DVLT's W_v/W_o map g̃ to a direction anti-aligned with −g̃, and the cheapest fix is flipping α.
  After that v6's window ratio falls at about v5's rate, shifted ~3000 steps (v6 8k ≈ v5 5k).
- v6 camera-token gates: ray path → −2.05 (with α<0: opened, ~2× weight), depth path ≈ −0.13 (unused).
- cos(αm, −g̃) of the actual update: v5 peaks 0.21 when loc switches on (~step 600) then decays to 0.035; v6 at most 0.03,
  ≈0.003 after 4k — even the attention-only refiner learns a direction almost orthogonal to −g̃.
- Depth barely improves in v6 (window depth loss 0.995 of start vs v5 0.983; val AbsRel .0158 ≈ K0 .0160); translation and rotation
  (DLT) improve in both.  Raw training loss is dominated by clip difficulty and not informative.

### s10: DVLT@16 vs v5@10k vs v6@8k, 128 calls (eval_v5_s10.py; out/reproj_train/eval_v5_s10/{v5_step010000,v6_step008000}/)
K0: AbsRel .0309 ATE .0082 rot .586° focal .014 E_held 3.26.
- v5@10k: overshoots worse than v5@8k (E_in 3.4 → 13.8 → 37.5 → 45.1, calls 1–4); K16 .0492/.0561/2.81°, K128 .0444/.0144/3.45°.
- v6@8k (no loc): NO overshoot — E_in 3.4/3.3/3.4/3.6 (calls 1–4), |αm|/|z| ≈ 1.1e-2 steady.  E_held falls monotonically to
  1.56 at K80 (−52 %).  ATE .0082 → .0075/.0074 at K48/64 (−10 %; first time below DVLT@16 on s10), then drifts back to .0090 at K128.
  AbsRel flat (.0308–.0312).  Rotation gets steadily WORSE .586 → .650 (K64) → .813° (K128); focal .014 → .020.
  → removing loc fixed the s10 overshoot; but held-out energy halves while ATE gains only 10 % and rotation degrades: the
  energy/error mismatch (DLT read-out vs official rays_to_pose) is now the limiting factor.

### DECIDED (user, 2026-12-07): ONE energy, camera read by the CAMERA HEAD — everywhere
Discussion: the residual gives a gradient w.r.t. the STATE (∂E/∂z, input signal to the refiner, detached); the GT loss gives the
gradient w.r.t. the refiner PARAMETERS (∂L_GT/∂θ, training only).  DVLT's own training back-propagates all four losses (pmap,
depth, ray, cam) without any detach; the camera head reads the cam token AFTER the ray decoder's attention blocks, so its gradient
reaches all tokens.  No need for several energies: the gradient flows wherever the computation graph goes; what matters is that
the camera READ-OUT is the same in energy, training loss and evaluation (all past "decoupling" failures came from mismatched
read-outs: head vs rays in v1–v3, DLT vs official rays_to_pose in v5/v6).
Decision: E = reprojection with depth-head depth + camera-head cameras (T, quaternion, fov → R, c, K), used for the energy / the
refiner's input signal and in TRAINING.  CORRECTED by the user: EVALUATION and TEST always use DVLT's official read-out
(rays_to_pose) — the head is only the training-time / energy camera.  Consequence: the head and the rays must be kept consistent
by the training loss (risk = v1–v3 shortcut: head read-out improves, rays do not).  Gradient ∂E/∂z through the
depth head and through camera head → ray-decoder attention blocks, NOT truncated, no special-token zeroing.
Known cost: at z16 the head camera is worse than the ray fit (ATE .0122 vs .0080, rot .71° vs .49°).
Energy (user, 2026-12-07): ONLY the reprojection energy (Huber over matches, depth head + camera-head cameras); no rigidity /
consistency / other energy terms.  Ray–head consistency is the job of the TRAINING LOSS (GT: depth + camera-head camera + rays),
as in DVLT's own training (RayLoss + CameraLoss on the shared ray-decoder blocks).  Evaluation / test: official rays_to_pose.
v7 training loss ray term (user, 2026-12-07): DVLT's own RayLoss (per-pixel L1 vs GT rays, origin scale-normalised), next to
depth + camera-head camera terms.

### v7 spec (confirmed by the user, 2026-12-07) — reproj_train/model_v7.py, train_v7.py
- Read-out: depth head + CAMERA HEAD (pose_enc) for energy and training loss; evaluation = official rays_to_pose (+ camera-head metrics logged as h_*).
- Energy: only reprojection, Huber, E = Σρ · S/n (sum normalised per frame -> per-token size independent of match density).
- Gradient: g_d = c·∂E/∂z via depth head, g_c = c·∂E/∂z via camera head -> ray-decoder blocks; all tokens (camera / registers / patches), nothing zeroed, no η.
  c = one global constant, set at smoke so that median |c(g_c+g_d)|/|z| on patches = 1.6e-3 (v6 median |g̃|/|z|).
- Routing: attention weights computed once from the state; values FA: W_v(λ_c^FA g_c + λ_d^FA g_d), GA: W_v(λ_c^GA g_c + λ_d^GA g_d), 4 scalar λ init 1 (= total gradient), learned (lr 1e-3).
- No local branch; MLP difference form; z ← z + α m; α0 = 0.01·sign(cos(m,−g)) of the untrained refiner, measured at smoke (avoids crossing α = 0, the v6 dead phase).
- Loss: depth + camera-head camera (rot, trans, 0.5 focal) + DVLT RayLoss (GT rays in first-camera frame, origins / scene scale), weight 1.
- From scratch, v5 schedule (20000 steps, warmup 1000, eval every 2000); sbatch reads c / α0 from v7_measure/measure.json, always --resume.

### v7 on s10 (step-6000 snapshot, RoMa, 27 frames, K to 128) — 2026-12-08, out/reproj_train/eval_v5_s10/v7_step006000, figures/s10_dvlt_v5_v6_v7.png
- No overshoot (unlike v5). Energy (camera-head cameras) E_held 5.22 -> 1.84 (K64), −65 %.
- Camera-head read-out improves: h_ATE .0124 -> .0104 (K64), h_rot .731° -> .453°.
- Official rays_to_pose gets WORSE: ATE .0082 -> .0129 (K64) / .0131 (K128), rot .586° -> .739° / .814°; AbsRel flat (.0309 -> .0307).
- On s10 the DVLT rays start better than the camera head (ATE .0082 vs .0124); the refiner optimises the head read-out (the energy), the rays
  are only tied to GT through the training RayLoss and drift on this OOD scene.  On ScanNet val / OOD (same snapshot) official ATE / rot improve.

### v7 finished 20000 steps (2026-12-10; 19 requeues, all resumed) — peaked at step 6000, then degraded
K64 val AbsRel/ATE/rot: 6000 .0160/.0392/1.22° -> 12000 .0177/.0390/1.39° -> 20000 .0178/.0402/1.39° (DVLT@16 .0160/.0560/1.60°);
OOD: 6000 .0210/.0684/1.42° -> 20000 .0225/.0794/1.63° (DVLT .0212/.0967/1.86°).  Depth becomes WORSE than DVLT after ~8000 (val .0160 -> .0178).
λ keep growing (λ_c FA 2.66 -> 3.04, λ_d GA 1.46 -> 2.52), |α| grows (patch −0.85 -> −1.24).  best.pt = step 16000 (selection = mean over K of
absrel+ate); the best snapshot by K64 is step 6000.
- CORRECTION (training curves, figures/train_v7.png): the "degradation after 6000" is only at K64, outside the training horizon (K 8–32).
  val at K16: 6000 .0158/.0424/1.29° vs 20000 .0156/.0411/1.25°; K32 about equal (.0158/.0391/1.24 vs .0161/.0386/1.23).  K64 degrades
  (AbsRel .0160 -> .0178, rot 1.22 -> 1.39).  Training logs keep improving (window end/start L_GT ~0.86, E_in last/first ~0.42); per-call update
  |Δz|/|z| plateaus at ~2e-2 (patch) / ~3e-2 (camera token) and does NOT shrink with the calls -> the refiner is not stationary beyond the
  trained horizon.  cos(αm, −g) peaks 0.028 at ~5000 then falls to 0.017.

### s10 with the three best.pt (v5 step 12000, v6 14000, v7 16000), RoMa, K to 128 — 2026-12-10, figures/s10_best_v5_v6_v7.png
None beats DVLT@16 on the official read-out (AbsRel .0309 / ATE .0082 / rot .586°):
- v5: overshoot as before (K16 ATE .0495, rot 3.2°), AbsRel .048 never recovers, rot keeps growing to 3.7°.
- v6: ATE back to DVLT level by K96 (.0082), rot .80°, AbsRel WORSE .0309 -> .0354 (v6 step 8000 had kept .0312).
  Its update SHRINKS with the calls: |αm|/|z| 1.3e-2 (K16) -> 1.1e-3 (K128), E_in 3.8 -> 2.0 then flat -> v6 does settle on s10.
- v7: camera-head read-out improves first (h_rot .731 -> .441 at K32, h_ATE .0124 -> .0103) then drifts back (K128 .572 / .0135); official rot
  .586 -> 1.153, ATE .0082 -> .0132; AbsRel flat (.0308 at K16–32, .0315 at K128).  E_held flat ~2 after K16.

### s10 per-call dynamics of the three best.pt (figures/s10_best_dynamics.png)
- v5: cos(αm,−g) 0.15–0.2 (descent direction) but steps too large: E_in rises to 12× the first call within 10 calls (overshoot), never recovers depth.
- v6: update shrinks 8e-2 -> 1.1e-3 (settles), E_in 0.6×, but settles at worse depth (.0309 -> .035 within 16 calls).
- v7: update constant ~1e-2, cos ~0.01, E_in flat at 0.35× from call 2 to 128 -> drifts in energy-invisible directions; head rot .73 -> .44 while official rot .59 -> 1.15.

### Next design (discussed 2026-12-10, NOT implemented) — two half-steps per call (BA order: cameras, then depth back-substitution)
Lessons: (1) gradient magnitude ≠ step (camera token g_c ~100× patch because of the residual-stream path vs attention-diluted path;
correct step ∝ g / curvature) -> per-token-type step control; (2) mixing g_c and g_d in one value drowns depth (v7 leak 0.74);
(3) depth needs a LOCAL path (only v5's loc fixed depth; GA dilutes); (4) updates must follow −g and shrink with it (v7 drifts ⊥ g);
(5) BA-like step-size safety (v5 overshoot); (6) camera-head vs ray read-out must stay tied (v7 s10 split).
Structure:
  ① camera half: decode -> camera-head energy -> VJP through camera head + ray decoder -> g_c on ALL tokens (camera-token row with its own
     step control) -> FA (+GA for camera-camera exchange) -> update z
  ② depth half: decode at the new state (depth decoder; ray decoder forward only, for the new cameras) -> energy -> VJP through depth head ->
     g_d on PATCH tokens only -> per-token local branch (no GA) -> update z
  Cost estimate: +20–40 % per call vs v7 (each half needs one decoder for its VJP; extra = one ray-decoder forward).
Open: camera-token step (own η vs constant); depth input g_d vs per-pixel GN depth step Δd* = −g/V (analytic, gives step size + natural
stop); local branch form (v5 loc with gain from z′, or per-token linear); α vs zero-init output layer (avoid sign-crossing dead phase);
RayLoss weight / read-out consistency; W_q/W_k: keep frozen first (optional LoRA later).

### Step size: learned, with energy as the scale reference (user agreed 2026-12-10)
BA-T (bat.pdf) has no explicit step control: ΔT = F_θ(T), learned latent residual (normalised), every iteration supervised with weights
0.8^(K−k), K = 5 train / 4 test, never tested at long K.  Our case differs (true gradient input, 100× scale spread, long-K reuse goal).
Decision: let the network learn the step, but give it the energy as scale reference — Polyak-type information: for a quadratic,
step = 2E/|g|² · g (curvature cancels), Δ → 0 as E → E*.  Inputs per half-step:
  camera half: per-FRAME energy (all matches of the frame) + gradient;  depth half: per-PATCH energy (matches whose source pixel lies in the
  patch) + gradient;  plus the previous call's energy change (ρ-like, learned LM damping).
Caveats: E* (noise floor) ≠ 0 and unknown -> network must estimate it (e.g. from match count / energy history / held-out energy);
Polyak is exact only in 1-D -> network learns the correction.  Also: train over longer K with per-call (later-heavier) supervision so that
"stop when converged" is ever seen in training.

### v8 proposal (written 2026-12-10 for review, NOT implemented)
Per call (z = state, frozen DVLT decoders; Q/K/LN₁ frozen as before):
① camera half: decode z (both decoders, camera head) -> camera-head reprojection energy (Σρ·S/n) -> g_c = VJP through camera head + ray decoder,
   ALL tokens.  Normalise per frame and token type (camera / registers / patches): ĝ_c = g_c / rms_{f,type}(g_c).  Scalar features per frame
   φ_f = [log E_f, log(E_f/E_f^prev), log rms_cam, log rms_patch] (E_f = mean ρ over matches with frame f as source or target).
   FA (values W_v ĝ_c) -> MLP_F (diff) -> GA (values W_v ĝ_c, Q/K from z+m) -> MLP_G (diff) -> m_c.
   Δz_c = s_{f,type} · W_out m_c,  W_out zero-init (C×C);  s = softplus(MLP_s(φ_f, type)) per frame × token type (learned step from energy).
   z' = z + Δz_c.
② depth half: decode z' (depth decoder with grad; ray decoder forward only -> camera head) -> energy -> g_d = VJP through depth head, PATCHES only
   (special tokens 0).  ĝ_d = g_d / rms_f(g_d).  Per-patch features φ_p = [log(E_p+ε), log(E_p/E_p^prev), log(1+n_p), log(|g_p|/rms_f)]
   (E_p = mean ρ over matches whose SOURCE pixel lies in patch p; n_p their count; no match -> g = 0 -> update 0).
   Local branch (v5 loc adapted): Δz_d = W_o^d( softplus(W_s [LN(z'_p); φ_p]) ⊙ W_i ĝ_d,p ),  W_i C→256, W_o^d zero-init.  No attention.
   z ← z' + Δz_d.
Both updates are linear in the (normalised) gradient -> g = 0 => Δz = 0; zero-init output layers replace α (no sign-crossing dead phase).
Training: loss after every window call = depth + camera-head camera + w_ray·RayLoss (w_ray 2); window weights 0.8^(b−j) (later heavier);
K ~ U{8..64}, window 8 at a random position; lr base 1e-5 / folded 1e-6 / new 1e-4 (wd .01); warmup 1000, cosine, 20000 steps, EMA;
eval every 2000 at K 0/8/16/32/64/128 (official rays_to_pose + camera-head), best = mean over K 16–128.  Smoke first (zero update at init,
timing).  Logs: per half |Δz|/|z| by token type, cos(Δz, −g), s values, E_f / E_p, ρ = E_now/E_prev, leak share.
v8 depth half REVISED (user, 2026-12-10): local branch AND frame attention in parallel —
  Δz_d = W_o^d( softplus(W_s [LN(z'_p); φ_p]) ⊙ W_i ĝ_d,p )  +  s_p · W_out^FA · FA(Q/K from z', RoPE, values W_v ĝ_d)
  (patches only carry ĝ_d, special tokens 0 -> no camera leak; both output layers zero-init; s_p = softplus(MLP(φ_p, LN(z'_p)));
  no global attention in the depth half: cross-frame information is already in g_d).  Reasons: FA spreads corrections to unmatched
  patches / same surface and handles frame-common depth errors; the local branch keeps each patch's own gradient undiluted.
  Log the two paths' shares and cos(Δz_d, −g_d).
v8: w_ray stays 1 (user, 2026-12-10; DVLT's original weighting), not 2.

### v8 launched (2026-12-10, job 2077638) — as specified above; runs untouched as the reference
### v9 idea (discussed 2026-12-10, NOT implemented; user will order it later)
Criterion for "the loop optimises": fixed point = balance of data and prior (not merely "stops"; LoopVGGT and v6 on s10 both settle at a
worse state).  v5–v8 have only the data term -> g never reaches 0 under noise -> no defined fixed point.  v9 adds a prior field:
  z_{k+1} = z_k + γ·(prior field) + Δz_data(z_k, g),   fixed point: γ·prior = −Δz_data
Prior field candidates: raw DVLT block B(z)−z is EXCLUDED (DVLT loop collapses beyond its budget -> drags toward collapse);
Solv3R-type stable attractor F(z; z0)−z (converges to DVLT@16) or anchor −λ(z−z16) (a true gradient, E_prior = λ/2|z−z16|²).
Non-conservative fields (B, Solv3R) are not gradients -> no monotone-energy guarantee.  GT loss should train only γ (and P) at the
fixed point, not per call k.
### v9 implemented (2026-12-10): model_v9.py / train_v9.py / scriptandtool/reproj_train/train_v9.sbatch
z_{k+1} = z_k + Δz_v8(z_k) + γ_type (z16 − z_k), γ = sigmoid(θ) per camera / registers / patches, init 0.1, lr 1e-3 (no wd).
Training near the fixed point (truncated DEQ): K ~ U{32..96}, first K−4 calls no grad, backprop through the last 4, GT loss only on the
last call; 12000 steps; eval K 0/16/32/64/128/256, best = mean over K >= 64.  Logs: γ, data vs anchor step, |z − z16|, last-call step.
Note: with the anchor written separately from the data step, the fixed point is z* = z16 + Δz_data(z*)/γ -> the data step also acts as the
prior covariance (where to trust data over z16).

### Self-consistency of DVLT's outputs on s10 (2026-12-10, reproj_loop/ray_cam_consistency.py, out/reproj_loop/ray_cam_consistency/)
Official point map X = o_px + d_px·r_px re-projected into its OWN frame; offset from the source pixel (336x504, f ≈ 135 px, wide FoV).
  DVLT@16: official camera median 2.08 / mean 2.86 / p90 5.4 / p99 16 px (≈ 0.9° median); camera head median 2.45 px.
    direction part (r_px vs fitted pinhole ray) median 0.94 px (0.40°); origin part |o−T|/depth median ≤ 0.6 px; per frame 0.9–5.9 px.
  K32: 3.3 px median (direction 1.6 px); K64 (collapse): 90 px, fitted f 1192; K128: meaningless (45 % behind the camera).
=> depth map, per-pixel point map and fitted camera are NOT mutually consistent; the gap (~2 px) is the same order as the cross-view
   reprojection residual we optimise.  Not visible in the standard metrics (AbsRel / ATE / rot are computed separately).
Figure out/reproj_train/figures/ray_cam_consistency.png (reproj_loop/plot_ray_cam_consistency.py): offset is blocky on the 14-px patch grid
(per-patch ray errors); grows toward the image border (K16 official 1.9 px centre -> 5.1 px corner; head 1.5 -> 7.2 px: head is better
in the centre, worse at the border); bad frames show a coherent frame-wide flow (frame 8: leftward everywhere = low-dimensional
camera-level mismatch, not pixel noise); K32 raises the floor everywhere (centre 1.9 -> 3.6 px).
Ray origins vs camera centre (reproj_loop/viz_ray_origins.py, figures/ray_origins_K16.png/.html; DVLT@16 s10; offsets in the official
camera frame / median depth): origins form a cloud around the official centre (= their mean), median spread 0.008 (≈1 px at f 135;
per frame 0.003–0.016); the spread is patch-blocky and largest at the image corners (corner patches' origins drift off, e.g. frame 18
a tail to 0.1 toward +x/+z, which also pulls the mean); camera-head centre and GT centre (Sim3) each lie ~0.01 from the official centre,
i.e. at the size of the origin cloud itself — the centre is only defined to within the cloud.
Also: figures/dvlt_decode_3d_K16.html/.png (reproj_loop/viz_dvlt_decode.py): point map + ray segments + 3 camera sets, colour = depth conf.

### Training-free PnP on s10 (2026-12-10, reproj_loop/pnp_free.py, out/reproj_loop/pnp_free/)
z <- D(z − λ_type ∇_z E_RoMa), D = fixed-gate DVLT block + RMS + restart α=.05 toward x0; data from step 16, λ fixed per token type
(calibrated |λg|/|z| = ρ at step 16).  AbsRel / ATE / rot / E_held at 128 (DVLT@16: .0309 / .0082 / 0.59° / 5.2):
  prior only .0496 / .0260 / 2.10° / 17.1 (already .040 / .020 / 1.77° / 12.4 at 16, then drifts slowly)
  ρ 1e-3 .0473 / .0245 / 1.94° / 12.0;  ρ 3e-3 (best) .0458 / .0234 / 1.78° / 9.8 (rot 1.54° at step 20);
  ρ 1e-2 .0470 / .0335 / 2.26° / 15.9 (overshoot);  ρ 3e-2 .0631 / .0618 / 3.78° / 26.9.
=> data step direction correct (energy and rot drop at once) but no fixed point (force and per-step move stay constant, E stays ~8–10
   ≫ DVLT's 5.2); the restart-to-x0 prior is far below DVLT@16 and drifts itself -> the test cannot show whether prior + data beats
   DVLT.  Not continued (user, 2026-12-10: think first).

## Explicit BA with OUR energy (explicit_ba_head.py, s10, 2026-12-10)
Same as explicit_ba.py but: start = depth head + camera head of DVLT K16; per-frame fx fy, principal point fixed at centre;
energy = model.reproj_residual + plain Huber(|r|,2) (no RoMa Sigma, tau 0.01 median depth, r_max 50). RoMa train/held-out split identical.
(The "cams + depth" run was interrupted at iteration 1000/1500 when the session ended; it had converged since ~500.)

| run | AbsRel (matched / unmatched) | ATE | rot | held-out resid / true err |
|---|---|---|---|---|
| start (DVLT@16 heads) | .0309 (.0198 / .0828) | .0127 | 0.70° | 2.36 / 2.44 px |
| cams only (1500) | .0309 | .0039 | 0.265° | 0.57 / 0.57 |
| depth only (1500) | .0393 (.0300 / .0826) | .0127 | 0.70° | 2.16 / 2.25 |
| cams + depth (1000) | .0254 (.0131 / .0831) | .0017 | 0.079° | 0.26 / 0.27 |
| classical BA energy, cams + depth (ref) | .0255 (.0120 / .0883) | .0025 | 0.065° | 0.19 / 0.26 |

=> our energy optimises as well as the classical BA energy; the worse start (camera head) converges to the same place.
Depth-only is harmful (depth bends to wrong cameras). Bottleneck is entirely the write into tokens.

## Training status (2026-12-11)
v8 (2077638, step ~5430): EMA eval at 4000, val: K0 (=DVLT@16) AbsRel .0160 ATE .0556 rot 1.60° -> K16 .0132 / .0409 / 1.34°,
K32 .0132 / .0395 / 1.41°, K64 .0148 / .0453 / 1.67°, K128 .0199 / .0709 / 2.84° (E_held 9.5 -> 3.2 @K16, rises after).
Improved from step 2000 (K128 was .0243/.0987/4.53°) but still no fixed point: degrades past K32. ood_bf similar (best K16-32).
Train loss/start ~0.98 depth, ~0.92 rot, ~0.94 trans (plateau since step ~2000); c_cos ~0.04, d_cos ~0.13.
v9 (2077995, step ~1930): train loss/start ~1.00 on all terms (no gain over z16 at the last call yet), gamma ~0.11,
E_last/E_first ~0.45; ~3% steps skipped (NaN grad), same rate as v8. First eval at 2000.

## v8 step-scale check (reproj_train/s_scale_check.py, 2026-12-11; v8 best.pt = step 4000 EMA, 20 val clips, GT input matches)
Both half-step updates multiplied by c at eval (z' = z + c·(half(z) − z)).  AbsRel / ATE / rot (head rot) / E_held:
| c | K8 | K16 | K32 |
|---|---|---|---|
| 0.5 | .0145/.0480/1.31 (1.18)/4.12 | .0137/.0438/1.30 (1.03)/3.10 | **.0127/.0373/1.29 (0.88)/2.62** |
| 1 | .0140/.0477/1.35 (1.11)/3.95 | .0134/.0412/1.34 (1.01)/3.27 | .0134/.0391/1.35 (0.96)/3.36 |
| 2 | .0141/.0491/1.40 (1.11)/4.80 | .0141/.0465/1.43 (1.07)/4.54 | .0156/.0475/1.66 (1.15)/4.89 |
| 5 | .0159/.0556/1.60 (1.35)/7.95 | .0175/.0596/1.76 (1.42)/9.21 | .0235/.0880/2.78 (1.85)/10.22 |
| 10 | .0212/.0847/2.37 (2.11)/12.65 | .0244/.1004/2.98 (2.37)/14.97 | .0327/.1340/4.99 (2.97)/15.38 |
K0 (DVLT@16) .0160/.0558/1.60 (1.61)/9.35.  c = 1 reproduces the training eval.
=> larger steps are monotonically worse already at K8 (overshoot, also on the head read-out): the learned direction only tolerates
small steps (conditioning).  c = 0.5 is the best at K32 on every metric and still improving: the learned step is too LARGE for long
rollouts; smaller steps + more calls accumulate the slow directions without overshoot (expected for an ill-conditioned descent).
c = 0.5 long rollout (Slurm 2079463, same snapshot / clips; login node OOMs at K > 32):
K32 .0128/.0379/1.23 (0.91)/2.50, K48 .0126/.0361/1.30 (0.87)/2.42, K64 .0128/.0375/1.36 (0.87)/2.42, K96 .0135/.0394/1.46 (0.91)/2.37,
K128 .0149/.0460/1.64 (0.98)/2.76.  c = 1 (training eval): K64 .0148/.0453/1.67, K128 .0199/.0709/2.84.
=> c = 0.5 also drifts, only later (best K48 vs K16-32).  c=0.5@K128 ≈ c=1@K64 (same c·K): the LATE drift scales with the path
length c·K (first order, a persistent push), not c²K; the curvature argument only fits the early advantage (0.5@32 > 1@16).
The drift is in the rays / official camera: head rot stays ~0.9° and E_held stays ~2.4 while official rot climbs 1.23 -> 1.64°
-> the energy (head cameras) cannot see it.

## Training-free "explicit Δy + J⁺ write-back" on s10 (reproj_loop/gn_lift.py, 2026-12-11) — WORKS
Δy = converged explicit BA "cams + depth" (classical energy, geometry.npz) applied to DVLT@16's own decode as a per-frame rigid
change (dir' = R1 K1⁻¹ K0 R0ᵀ dir, o' = c1 + R1R0ᵀ(o − c0), d' = d·z1/z0).  Write-back: PATCH tokens only (cam / reg untouched),
min ‖J Δξ − Δy‖² through the frozen ray + depth decoders by CGLS (20 iters, jvp + vjp, y = [dir, o/s0, log d] per pixel), repeated.
(First attempt: CG in output space diverged — J has more rows than columns, JJᵀ singular.)  Metrics as explicit_ba (DLT-fitted cams).
| | AbsRel (matched / unmatched) | ATE | rot | held-out |
|---|---|---|---|---|
| DVLT@16 | .0309 (.0198 / .0828) | .0083 | 0.516° | 1.54 px |
| lift 1 | .0300 (.0185 / .0840) | .0029 | 0.147° | 0.80 |
| lift 3 | .0286 (.0168 / .0836) | .0025 | 0.081° | 0.45 |
| lift 6 | .0283 (.0165 / .0837) | .0025 | 0.073° | 0.38 |
| target y* | .0287 (.0163 / .0866) | .0025 | 0.069° | 0.37 |
95 s per lift (27 frames, A2000); |z − z16|/|z16| on patches 1.4 %; residual |y − y*|: dir 1.27e-2 -> 1.21e-3, origin 1.39e-2 -> 5.2e-4,
log depth 4.23e-2 -> 1.91e-2 (per-pixel depth detail is the hardest part).
=> the tokens CAN represent the BA geometry: an explicit geometric step + least-squares write into the patches reaches the explicit-BA
target with no network.  The v4–v9 bottleneck was the missing Δy and the missing J⁺, not the representation.
Unmatched pixels stay at .0837 (no data there) -> the network's job in v10: propagation to unmatched regions (+ match weights, fast lift).

## v8 / v9 stopped by the user (2026-12-11)
v8 (2077638) cancelled at step ~6280, v9 (2077995) at step ~2010.  Kept: out/reproj_train/v8/{snapshots step 0/2000/4000/6000,
best.pt = step 6000 EMA, last.pt, diag.jsonl, evals/}, out/reproj_train/v9/{snapshots step 0/2000, last.pt, diag.jsonl, evals/}.
Reason: the training-free explicit Δy + J⁺ write-back reaches the explicit-BA target; learned direction / step (v4–v9) is superseded.

## v10 direction (agreed with the user, 2026-12-11)
Explicit solver + learned modules later (DROID-like).  FIRST make the explicit pipeline work end-to-end, no network:
decode → DLT-fitted ray cameras (shared K; camera head only as a diagnostic) → LM step with Schur complement (θ_c 160-dim, per-pixel
log depth, Huber IRLS) → rigid per-frame target on DVLT's own rays (M_f, Q_f, b_f) + depth scaling → CGLS write into PATCH tokens →
next call.  Network roles considered only afterwards (propagation to unmatched pixels first; match weights; amortised write-back).
Formulas / shapes: out/docs/reproj_formulation_walkthrough.html.

## v10 explicit pipeline on s10 (reproj_loop/v10_explicit.py, 2026-12-11) — no network
Per call: decode → DLT ray cameras → ONE LM step (Schur, λ adaptive) → rigid target on own rays → CGLS (20) into patch tokens.
RoMa matches (train 11.8M / held-out 2.5M).  "geo" = geometry right after LM; "dec" = decoded after write-back.
| call | LM E | geo AbsRel (m / u) | geo ATE / rot | dec AbsRel (m / u) | dec ATE / rot | dec held-out | CG rel res |
|---|---|---|---|---|---|---|---|
| 0 (DVLT@16) | — | — | — | .0309 (.0198 / .0828) | .0083 / .516° | 1.54 px | — |
| 1 | 2.68→.075 | .0250 (.0125 / .0836) | .0027 / .083° | .0270 (.0154 / .0812) | .0033 / .154° | 0.63 | .63 |
| 2 | .761→.058 | .0244 | .0025 / .061° | .0257 (.0139 / .0808) | .0025 / .088° | 0.31 | .78 |
| 3 | .295→.050 | .0243 | .0025 / .066° | .0252 | .0026 / .071° | 0.25 | .84 |
| 6 | .171→.044 | .0242 (.0121 / .0803) | .0025 / .069° | .0248 (.0129 / .0803) | .0025 / .071° | 0.23 | .94 |
~95 s per call (LM build 13 s + solve 4 s, rest CGLS).  One LM step ≈ converged 1500-iter Adam BA.  Decoded state approaches the LM
geometry; better than gn_lift (.0283 / 0.38 px) because the target is re-solved each call from the written state.  Remaining gap
dec vs geo is per-pixel depth on matched pixels (.0129 vs .0121); unmatched stays ≈ .080 → propagation network (v10 training).

## v10 training (reproj_train/train_v10.py + model_v10.py + v10_core.py; Slurm 2079643, 2026-12-11)
Network only propagates the LM log-depth correction to uncovered pixels (cell 2×2 without a matched pixel); everything else explicit.
Per step: ScanNet clip 4–16 → DVLT@16 → dense GT matches (stride 2, all pairs, occlusion, σ 0.5 px, ≤ 6M) → 1–2 LM steps (geometry,
no write-back) → PropNet (3.1M: routing = DVLT frame-attn LN₁/qk/qk-norm/RoPE copy at lr 1e-5, values from φ = [Δl̄, log(1+n),
coverage, log(1+|r|)], 2 rounds, per-patch plane, zero-init) → SI log-depth L1 on uncovered + 0.1 all.  8000 steps, lr 1e-4.
Smoke (login node, 16 frames): 5–9 s / step, 4.5 GB.  TF32 must stay OFF: with TF32 the LM rotation got worse (0.65 → 0.77°)
instead of 0.63 → 0.09°.
Untrained eval (1 clip each, LM 2 steps): val unc AbsRel dvlt .0295 / LM .0288 / harmonic .0314; ood_bf unc dvlt .0262 / LM .0344 /
harmonic .0328 — LM alone makes uncovered pixels WORSE on ood (covered depth moves, uncovered lag; global scale is a gauge of LM)
→ even a global-scale propagation is a gain the net must deliver; naive harmonic fill is not reliably better.
Final eval with write-back: reproj_train/eval_v10.py (sbatch scriptandtool/reproj_train/eval_v10.sbatch, after training).
Methods per call (decode fp32 → DLT cams → 1 LM → uncovered-depth rule → rigid target → CGLS 20): explicit / harmonic / net; 3 calls.
Splits: val + ood_bf (dense GT matches σ 0.5, held-out = independent draw), s10 (RoMa train / held pairs).  Metrics: official
rays_to_pose AbsRel/ATE/rot/focal, AbsRel covered / uncovered (coverage of the first LM), DLT ATE/rot, held-out median px, + geometry
before write-back.  v8 / v9: val / ood_bf from their eval JSON (sparse clean GT, all 20 / 32 clips), s10 rolled out (150k RoMa subset).
Smoke on the login node OK (val 1 clip, s10 1 call CG 2, v8/v9 K2).

### v10 training status (checked 2026-12-14) — job 2079643 CRASHED at step 2306
Crash: torch.linalg.solve "input matrix is singular" in the Schur solve (v10_core.lm_build.solve) — not requeued (error exit).
~1.6 s / step (cluster).  Geometry-only eval (20 val / 32 ood_bf clips, LM 2 steps, EMA):
| | val AbsRel all / unc | ood_bf all / unc (finite clips) |
|---|---|---|
| DVLT@16 | .0160 / .0281 | .0212 / .0338 |
| LM only | .0140 / .0348 | .0232 / .0474 |
| LM + harmonic | — / .0288 | — / .0386 |
| LM + net step 1000 | .0133 / .0308 | — / .0393 |
| LM + net step 2000 | .0129 / .0282 | .0210 / .0354 |
Net at 2000 ≈ harmonic ≈ DVLT on uncovered pixels: it mainly undoes the damage LM does there, it does not beat DVLT@16 (val net < dvlt
on unc in 13/20 clips, ood 16/32).
Bigger problem — the explicit LM itself is unreliable on ScanNet clips with dense noisy GT matches: covered-pixel AbsRel gets WORSE
than DVLT in 6/20 val and 10/32 ood clips (e.g. office1_1 .018 → .069, apt2_0 .023 → .126), LM rotation worse than DVLT on some
clips (scene0311 2.38°, apt2_0 2.54°), office3_0 gives inf AbsRel — although E after LM is ≈ 0.2 everywhere.  Hypothesis (unverified):
per-pixel log depth has no prior; with short baselines + 0.5 px noise h_i is tiny and Δl explodes (s10 has wide baselines).

### v10b (Slurm 2083660, 2026-12-14) — fixes after the v10 crash
1. Robust Schur solve: parameters with zero Hessian diagonal (frame without matches) pinned, relative jitter 1e-9, solve failure /
   non-finite -> zero step (LM rejects, raises λ); |Δl| ≤ 0.3 per LM step.
2. LM depth prior ½ λ_p Σ_matched (l − anchor)², anchor = decoded log depth (training) / DVLT@16 depth for all calls (eval_v10).
   Check on the bad clips (LM 2 steps, dense GT σ 0.5; covered AbsRel DVLT -> LM for λ_p 0 / 5 / 25 / 100):
   apt2_0 .023 -> .114 / .039 / .027 / .0215;  office1_1 .018 -> .061 / .031 / .020 / .0138;  scene0684 .017 -> .016 / .015 / .012 / .0095;
   office3_0 (was inf) .021 -> .006 for all;  good clip scene0013 unchanged (.0056).  Cameras nearly unchanged by λ_p.
   => hypothesis confirmed: per-pixel depth without prior is ill-conditioned on short ScanNet baselines.  λ_p = 100 chosen
   (Δl = 0.1 costs as much as a ~1 px residual).  Still open: apt2_0 / scene0311 LM rotation stays ≈ 2.4–2.8° at E ≈ 0.3–0.5.
3. Stationary PropNet read-out: Δl_net = Σ_heads gain(h) · Σ_covered-patches softmax(z-routing + key bias(h), + null slot) · Δl̄_LM
   — linear in Δl̄_LM, no bias -> Δl_LM = 0 ⇒ Δl_net = 0 (safe for many calls); gains zero-init.
Smoke (30 steps, 16 frames): 7 s / step login node, 4.6 GB; untrained ood_bf 1 clip: unc AbsRel LM .0240 (was .0346 without prior).
Old run kept in out/reproj_train/v10 (crashed at 2306).
v10b status 2026-12-14 (step 3200 / 8000, 1.67 s/step, A40): geometry-only eval (EMA), AbsRel all / unc:
| | val | ood_bf |
|---|---|---|
| DVLT@16 | .0160 / .0281 | .0213 / .0336 |
| LM (λ_p 100) | .0111 / .0289 | .0154 / .0340 |
| LM + harmonic | .0105 / .0253 | .0149 / .0308 |
| net step 1000 / 2000 / 3000 | .0106 / .0263 · .0105 / .0256 · .0106 / .0260 | .0148 / .0314 · .0147 / .0305 · .0148 / .0311 |
Depth prior fixed the explicit part (LM all-pixel AbsRel now below DVLT on both splits; v10 LM ood .0232 > DVLT .0212; no inf).
Net ≈ harmonic fill, plateaued after step 2000 — the learned propagation does not beat the non-learned one yet.

## v11 design (agreed in discussion 2026-12-15; implemented 2026-12-15: reproj_train/model_v11.py, train_v11.py)
Goal: an OPTIMIZER loop (fixed point defined by the data), not a solver (fixed point defined by the prior, cf. Solv3R).
- Model A = original DVLT (frozen, gated) runs its own K-step schedule, K ∈ {8, 16, 24, 32} -> start state z_K.
- Model B = copy of A's loop block (frame + global attn), FULL fine-tune (lr 1e-5), gates removed: folded at depth_scale(1,1) as
  trainable constants (s_attn, s_mlp per sub-block); + residual embedding (linear patch embed 14×14×3 -> 768, no bias, zero-init,
  lr 1e-4), added only to the matching PATCH token.  Decoders / encoder frozen.
- Per call: decode -> DLT cameras -> correction map C (no grad) -> e = PatchEmbed(C) -> z ← z + [Block_B(z + e) − Block_B(z)]
  (difference form: e = 0 ⇒ Δz = 0 exactly, needed because the gateless block is not stationary by itself).
- Correction map per source pixel i (closed form, all matches): X = o + d·dir (own ray), target = rigid DLT camera b;
  J_X (2×3 projection Jacobian) · A_i, A_i = [d·dir, ρ t₁, ρ t₂] (ρ = d‖dir‖; t₁ image-horizontal ⟂ ray, t₂ = d̂ × t₁) ->
  H_i = Σ w JᵀJ (3×3), g_i = Σ w Jᵀr -> [Δl, Δα₁, Δα₂] = −(H_i + μI)⁻¹ g_i; unmatched = 0.  C = correction ⊙ g(log(1+diag H))
  (confidence only MODULATES, never added: otherwise e ≠ 0 at the optimum).  C = 0 at the energy's stationary point even with noise.
- Rigidity of the camera part (per-pixel Δα is non-rigid and cannot separate rotation from translation) is deliberately LEFT TO
  MODEL B's attention (user: first see whether the model learns it; explicit per-frame rigid fit of the ΔX field = fallback).
  Watch: held-out vs train residual, DLT ray-camera fit error, ATE.
- Training rollout (agreed): start z_K (A, no grad) -> n0 ~ U{0..24} calls of B WITHOUT grad -> window b ~ U{1..8} calls WITH grad
  (BPTT, per-call checkpointing), GT loss after every call of the window.  Correction map C never carries grad.
  Note: difference form ⇒ every improvement must pass through e (B cannot learn a residual-free prior push as v8 did), but B could
  still use e as a mere "trigger" -> check with held-out residuals / swapped matches.
- Loss (agreed): depth / ray / pointmap in DVLT's ORIGINAL form (src/dvlt/model_components/loss: scale-normalised by mean world-point
  norm, frame 0 = world, depth L1 + edge gradient loss, ray L1, point L2, conf disabled, weights 1.0) so B's output distribution
  stays as in DVLT training; camera term from the differentiable DLT ray cameras (NOT the camera head; head = diagnostic only).
  Camera term compared DVLT-style too: frame 0 = world, translation / scene scale, per-frame absolute rotation + translation L1
  (+ focal), applied to the DLT cameras.
- Matches (agreed): dense GT as v10 (stride 2, all ordered pairs, occlusion test, σ 0.5 px, ≤ 6M); RoMa only at test (s10).
- Window loss weights (agreed): later calls heavier, w_j = 0.8^(b−j) normalised to sum 1 (as v8; window size b does not change the loss scale).

### v11 implementation notes + login-node checks (2026-12-15, RTX A2000, val clip scene0013_00_0, 8 frames)
- Loss = DVLT's own `MultiTaskLoss` called directly (dvlt-large config).  NB: `ConfLoss` has `grad_loss_synthetic_only=True` by default,
  so the depth EDGE term is OFF for real data (ScanNet is_synthetic = False) — exactly as in DVLT's own training on real scenes.
  Camera term = CameraLoss pose_enc form (T L1 / scale, quaternion L1, 0.5·fov L1) on the DLT ray cameras packed with
  `extri_intri_to_pose_enc`.
- Unspecified details fixed in code: μ_i = 1e-3·mean diag H_i; per-call clamp |Δl| ≤ 0.3, |Δα| ≤ 0.05 rad; C channel scales (1, 4, 4)
  (raw C rms on matched pixels: Δl 0.17, Δα 0.05 / 0.04); drop-path off in B; weight decay 0 on B, 0.01 on the embedding.
- Checks: e = 0 ⇒ max|Δz| 2e-6 (bf16 kernel noise); B(z) vs A's step at (1,1): 0.4 % rel. diff; per-pixel correction applied to the
  points (cameras held): mean |r| 2.32 -> 1.33 px (depth part alone 2.19 px; GT-match noise σ 0.5 px); loss gradient reaches z.
- Smoke worst case (8 frames, K 32, n0 24, window 8): 7.7 GB, ~35 s/step on the A2000 (18.8 s of it the 24 no-grad calls).  16 frames
  OOM on the 12 GB card (needs ~15 GB) -> fine on A40.

### v10b write-back evaluation vs v8 / v9 (job 2086803, 2026-12-15; out/reproj_train/v10_eval/summary.txt)
3 calls (explicit LM + CG-20 write into patch tokens, anchor = DVLT@16 depth).  AbsRel all (unc) | ATE | rot (metrics_eval: median-scaled AbsRel, cameras = DVLT's official RANSAC ray->pose, same code as v8/v9 evals):
| split | DVLT@16 | net c3 | harm c3 | explicit c3 | v8 K32 | v9 K16 |
|---|---|---|---|---|---|---|
| val (20) | .0160 (.0282) / .0558 / 1.60° | .0094 (.0242) / .0147 / 0.90° | .0096 (.0250) | .0099 (.0268) | .0130 / .0383 / 1.35° | .0145 / .0465 / 1.31° |
| ood_bf (32) | .0212 (.0336) / .0969 / 1.85° | .0134 (.0289) / .0262 / 0.88° | .0139 (.0308) | .0140 (.0317) | .0186 / .0572 / 1.36° | .0202 / .0774 / 1.67° |
| s10 (1, RoMa) | .0309 / .0082 / 0.58° | .0249 / .0026 / 0.48° | .0256 | .0251 | .0307 / .0238 / 2.24° | .0306 / .0190 / 1.32° |
- Write-back works and keeps improving over 3 calls; held-out residual 4.5 -> 0.97 px (val).  Net vs harmonic: small gain on
  uncovered pixels (val .0242 vs .0250).  DLT-fit rot (0.54° val) < official RANSAC-fit rot (0.90°) on the same written-back rays
  (both fitted from rays; no camera head involved).
- Comparability: same clips + same metric code (check: v8 JSON K=0 = .0160 / .0556 / 1.60° vs DVLT@16 here .0160 / .0558 / 1.60°).
  NOT the same input: v8 / v9 evals got sparse CLEAN GT matches (gt_matches 4000 per pair, 20 % held out), v10 dense NOISY GT
  (stride 2, σ 0.5 px, ~1.5 M for 8 frames); s10: v8 / v9 a 150 k RoMa subset, v10 the full RoMa train set.  -> v10's advantage is
  partly more matches; a fair comparison needs one shared match set.  s10 is a single clip.

### v11 training diverges -> stopped at step 374 (job 2087242, 2026-12-15); diagnosis (reproj_train/diag_v11.py, ckpt step 350)
Training log: loss(window start)/loss(z_K) 1.00 -> 1.54 and matched residual 6 -> 14 px as lr warmed up (block lr 1e-6 -> 7e-6);
a single call from z_K still helped (0.96–0.99), repeated calls did not.
Diagnosis: 4 val clips (8 frames), DVLT@16 start, 30 calls, out/reproj_train/v11_diag/diag.json.
- Step 1 (rollout): loss .0709 -> .0695 (call 2, best) -> .0854 (call 10) -> .267 (call 30); residual 4.26 -> 4.05 -> 8.7 -> 22.1 px,
  valid matches 100 % -> 73 %, clamp hits 0.2 % -> 23 %.  Held-out residual = input residual throughout (no overfit to the inputs;
  the whole state drifts).
- Step 3 (requested ΔX_req = A·Δ vs realised ΔX, matched pixels): gain ≈ 0 (−0.03…+0.02), cosine −0.05…−0.3 (slightly OPPOSITE),
  |ΔX| / |ΔX_req| ≈ 0.1, depth channel cos −0.06…−0.37; |ΔX| on unmatched ≈ |ΔX| on matched (no localisation); DLT cameras rotate
  0.1–0.3° per call.  dz/z 1.3e-2 already at call 0.
- Reading: after 350 steps B does NOT execute the correction at all — e acts as a trigger for a generic, non-local state change that
  is unrelated (slightly anti-correlated) to C; this change accumulates every call -> residual grows -> C grows -> larger drift.
  Caveat: ΔX is in world coordinates; a global similarity drift would lower gain / cos without being an error (not yet aligned out).

### v11nd = v11 without the difference form (submitted 2026-12-15, job 2087439)
Call z ← B(z + e) (one block pass, half the compute); everything else as v11 (`--no-diff`).  User's aim: the embedding should learn
to produce a correction that fixes z; the e = 0 behaviour is not the target.  Login smoke (untrained, 8 frames, K 32, n0 24, window 8):
B alone = DVLT continuing at t = (1,1) -> loss(z_K) .10 / .05 / .05 -> window start .40 / .19 / .24 -> end .80 / .50 / .57,
residual 3–5 -> 30–36 px, dz/z 0.145 per call -> training starts from strongly drifted states.
Watch: per-step `A(z_K) -> window start -> end` in the log (end < start = the calls improve).

### v11 stage 1 (agreed 2026-12-15): train ONLY the embedding, direct supervision "realised change = requested correction"
reproj_train/train_v11s1.py.  B + gates frozen, difference form (e = 0 ⇒ no change).  Per step: A (K ∈ {8..32}) -> n0 ~ U{0..8} calls
with the current embedding (no grad) -> one call with grad.  Realised change in the A-basis δ = A⁻¹ΔX (A = ρ[d̂, t₁, t₂]) vs requested Δ,
L = Σ(δ−Δ)ᵀH(δ−Δ) / ΣΔᵀHΔ on matched pixels (residual-space metric; L = 1 at e = 0); unmatched pixels unconstrained (propagation
wanted, cf. v10); fp32 decodes (bf16 depth resolution ~0.4 % vs |Δl| ~1.5 %).  Caveat: the target assumes fixed cameras ->
explicitly teaches non-rigid per-pixel fixes; watch ATE / DLT fit in stage 2.
Login smoke (8 frames, 40 steps, lr ≤ 1e-4, warmup 5): runs, 7.4 GB, 3–6 s/step.  Direction learned fast: cosine 0 -> 0.6–0.8
(Δl channel up to 0.86) within ~15 steps, gain 0 -> 0.1–0.2; but L still ~0.75–1.3 (often > 1) and the call still raises the input
residual and the GT loss in most steps -> the component orthogonal to the request (cos 0.6 ⇒ ~80 % of |ΔX|) and the unmatched-pixel
change (≈ matched) currently hurt more than the aligned part helps.  Too early to judge.
- Stage 2 plan (user, 2026-12-15): FREEZE the stage-1 embedding, then fine-tune B's attention.  Open points: B's change also changes
  how e is executed (stage-1 alignment can be lost) -> keep the stage-1 loss as a term or at least monitor gain / cos; keep the
  difference form; stage-2 loss / rollout not decided yet.

### Status 2026-12-16: v11 stage 1 finished (job 2087455, 6000 steps) + v11nd at ~5800 / 8000 (job 2087439)
Stage 1 (train-time, steps > 4000): L 1 -> 0.53, gain 0.39, cosine 0.78 (Δl channel similar), |ΔX| unmatched / matched 0.9.
BUT the actual effect of one call is negative: input residual (DLT cameras REFITTED) after/before 1.095 (improves in 23 % of steps),
GT loss after/before 1.116 (improves in 7 %).  n0 = 0: residual 0.97, GT 1.06;  states after n0 stage-1 calls start worse
(residual 6.1 px at n0 0 -> 9.7 at 4 -> 12.4 at 8) -> repeated calls still drift.  L < 1 is measured with FIXED cameras on matched
pixels only; the gap to the real residual must come from the camera refit / orthogonal part / unmatched pixels (not yet decomposed).
v11nd (no-diff), training clips, steps > 4500, GT loss / loss(z_K) vs number of B calls (median):
1: 0.85, 2: 0.75, 4: 0.67, 7–10: 0.65 (best), 15: 0.73, 20: 0.83, 24: 0.97, 26: 1.09, 30: 1.47 -> a real ~35 % improvement around
8–10 calls, then drift; beyond the trained horizon (n0 ≤ 24 + window ≤ 8) it diverges -> NOT stationary.  Unknown whether the gain
uses the residual (e) or is a residual-free prior push as in v8 -> test with e = 0 / swapped matches.

### Stage-1 residual increase decomposed (reproj_train/diag_v11s1.py, last.pt step 6000; 6 val clips ≤ 8 frames, K 16)
Mean min(|r|,50) px on the same matches (valid before the call):
| | before | after (actual) | points only (cams kept) | cams only | aligned part | orthogonal part | requested | cams from matched-px rays | cams from unmatched-px rays |
|---|---|---|---|---|---|---|---|---|---|
| n0 = 0 | 4.08 | 3.76 | 2.59 | 4.69 | 2.56 | 4.14 | 1.76 | 2.53 | 3.20 |
| n0 = 4 | 7.23 | 8.75 | 6.37 | 9.89 | 6.27 | 7.40 | 5.65 | 6.87 | 8.13 |
DLT camera change per call 0.59° / 0.46° rot.  GT loss .0772 -> .0788 (n0 0), .1139 -> .1337 (n0 4).
- The POINT change is good: with cameras kept the residual drops ~37 % (n0 0), almost all of it from the aligned part; the orthogonal
  part is ≈ neutral (4.14 vs 4.08) -> not the culprit.
- The CAMERA REFIT undoes it: the rays change -> DLT cameras rotate ~0.5° per call -> residual back up (n0 0: 2.59 -> 3.76; n0 4:
  6.37 -> 8.75, i.e. worse than before).  Updating only the matched-pixel rays in the fit is harmless (2.53); updating only the
  UNMATCHED-pixel rays costs most (3.20 / 8.13) -> the unconstrained ray change on the ~80 % unmatched pixels drives the camera drift,
  which then accumulates over calls (before: 4.08 at n0 0 -> 7.23 at n0 4).
- So "leave unmatched pixels unconstrained" was wrong for the RAY part: it is fine for depth propagation, but their ray directions
  feed the rigid camera fit.

### Are the unmatched-pixel changes benign? (reproj_train/diag_v11s1_unm.py, stage-1 last.pt; 6 val clips ≤ 8 frames, K 16)
Classes (GT-valid px): M matched 21 %, U1 unmatched in a patch WITH a match 67 %, U2 unmatched in a patch without match 12 %.
| n0 | class | AbsRel before -> after | Δl rms | cos(realised Δl, GT-needed Δl) | ray change rms | R² own rotation | R² frame rotation |
|---|---|---|---|---|---|---|---|
| 0 | M  | .0134 -> .0149 | .0151 | +0.22 | 0.27° | 0.63 | 0.61 |
| 0 | U1 | .0153 -> .0168 | .0151 | +0.16 | 0.26° | 0.62 | 0.61 |
| 0 | U2 | .0269 -> .0261 | .0042 | +0.14 | 0.10° | 0.90 | −3.0 |
| 4 | M  | .0303 -> .0388 | .0170 | −0.54 | 0.27° | 0.64 | 0.62 |
| 4 | U1 | .0318 -> .0400 | .0169 | −0.48 | 0.27° | 0.63 | 0.62 |
| 4 | U2 | .0373 -> .0423 | .0063 | −0.33 | 0.12° | 0.90 | −1.7 |
DLT cameras vs GT: n0 0 rot 1.39 -> 1.36°, ATE .0452 -> .0450 (≈ unchanged); n0 4 rot 2.31 -> 2.75°, ATE .0446 -> .0456.
- Unmatched pixels do NOT move randomly: U1 (2/3 of all pixels) moves exactly like the matched pixels of the same token (same Δl
  rms, same cosine, same ray statistics); U2 moves ~3× less, coherently (own-rotation R² 0.9) but not with the frame rotation.
- The problem is the change ITSELF, already on the matched pixels: vs GT the depth gets worse (AbsRel .0134 -> .0149 at n0 0) with
  only a weak positive alignment (cos +0.22); after 4 calls it is anti-aligned (−0.54) and the cameras get worse.  ~40 % of the ray
  change is non-rigid (frame-rotation R² ~0.6).
- Correction of the previous note: "unmatched rays change randomly" was wrong — they follow their token.
- Open: is the REQUESTED per-pixel Δ (fixed, wrong cameras) itself GT-directed?  Per-pixel GN with fixed cameras can absorb camera
  error into depth / ray changes (v10's joint LM did not have this problem).
- ANSWERED (reproj_train/diag_v11s1_req.py, same 6 clips): the REQUESTED per-pixel Δl itself is poorly GT-directed.
  Matched px, n0 0: cos(requested Δl, GT-needed Δl) +0.29 (per clip +0.08 … +0.50), rms requested 3.0 % vs needed 2.5 %; applying the
  requested Δl alone: AbsRel .0134 -> .0194 (WORSE than what the embedding actually did, .0149).  n0 4: cos −0.36, .0303 -> .0474.
  -> the main culprit is the target (per-pixel GN with the current, wrong cameras held fixed: camera error + noise on weakly
  constrained depths is absorbed into large Δl), not the embedding; the embedding executes a damped (~40 %) version of a bad step.
  Caveat: Δl was applied without its Δα part (the request is joint).

### Literature: why DVLT decodes depth + per-pixel rays (camera derived) instead of a camera head (checked 2026-12-16)
- DVLT (dejaview.pdf, Sec. 3.1 / 3.3): "We adopt a depth-ray representation" ... cameras "recovered from the predicted ray maps
  following Lin et al. [2025]" (= Depth Anything 3); camera MLP head on the camera tokens at the ray-decoder output = "faster
  alternative to the rays-derived recovery ... which remains our default at inference".  No own ablation of the choice.
- Depth Anything 3 (arXiv 2511.10647, ICLR'26): rays = (origin t, UNnormalised direction d = R K⁻¹ p), P = t + D·d.  Reason: "Predicting
  a valid rotation matrix R_i is challenging due to the orthogonality constraint".  Recovery: centre = mean of the origins, H = KR by
  DLT (least squares) + RQ -> K, R (= our model_v4.rigid_cameras).  Camera head D_C on camera tokens = "optional output ... practical
  convenience".  Ablation Sec. 7.2.1 / Table 6 (numbers via a summary, not verified verbatim): depth+ray ≫ depth+cam (≈ 2× AUC@3),
  depth+pcd+cam worse; adding a cam head "yields no further benefit".  "point maps are insufficient to ensure consistency, redundant
  targets ... often introduce entanglement".  NOTHING enforces that a view's rays come from one rigid camera (only supervision).
- Origin of the idea: Cameras as Rays (Zhang et al., ICLR'24, Plücker rays per patch, cameras by least squares); they state they
  "do not enforce any geometric consistency".
- VGGT: explicit camera head (camera token -> extrinsics + intrinsics) + DPT depth / point maps; depth + camera unprojection beats
  the point-map head.  BA-T (bat.pdf): two-view, an explicit camera TOKEN c_{a→b} (relative pose) updated by structured attention
  ("camera update" / "geometry update"), regression heads -> relative pose + local point maps; loss incl. a geometric-consistency term
  between point maps under the predicted relative pose.  Solv3R: built on DVLT, decodes depth + ray maps.
- Relevance: the per-pixel-ray redundancy that v11's correction exploits is inherent to the DA3-style representation (chosen for
  learnability, rigidity only by supervision); VGGT / BA-T keep the camera as an explicit variable, which our explicit optimizer lacks.

### v12: residual module (reproj_train/model_v12.py, train_v12.py) — design + login smoke (2026-12-16)
- Design: attention ONLY on residual-signal tokens.  Value map g̃ = g/√diag H (local basis [d·dir, ρt₁, ρt₂], g = ΣJᵀr) -> 588→384
  patch embed (no bias); routing ctx = z_t + zero-init embed of [log1p diag H /10, 3 H-correlations, matched]; L = 2 × [frame attn
  (RoPE) -> gate -> global attn -> gate]; q/k (norm1, q/k rows of qkv, q/k norm) copied from DVLT's loop block, lr 1e-5; values /
  gates linear in v (gate σ(W_g LN(ctx))); zero-init 384→768 out; z_{t+1} = z_t + Δz -> decode.  DVLT frozen, loss = DVLT
  MultiTaskLoss over window b ~ U{1..4} after n0 ~ U{0..8} no-grad calls from A(z_K).  12.21M params (4.73M routing, 7.48M new).
- Unit checks (8-frame clip): untrained Δz ≡ 0; g = 0 -> Δz ≡ 0 (random out); Δz(2g) = 2Δz(g) exactly; copied q/k match DVLT's
  attention to 1e-5.  Matched px 16 %, |g̃| mean 7.6 (max 14, no clamping).
- Cost (A2000, 8 frames): 6.6 GB, mean 13.4 s/step (4 – 30 s by K / n0 / b).
- 40-step smoke (8 frames, warmup 10, cosine to 0 at 40, no EMA): NO learning signal yet — window end > start in every step
  (end/start 1.10, 1.28, 1.30, 1.18 per 10 steps), residual grows within the window (1.2 – 1.5×) and over the n0 calls (e.g. 4 -> 30 px
  in 8 calls), dz/z rises to ~1e-2 and stays.  Reading: Adam moves the zero-init out at ~lr per element regardless of signal, so Δz
  grows before it has a direction; because Δz is linear in g, a wrong-direction map is a positive feedback (bigger r -> bigger g ->
  bigger Δz) -> residual explodes over repeated calls.  40 steps cannot show whether it learns; it does show this failure mode.
- Fix (same day): damping g̃ = g/√(diag H + μ), μ = 1e-2·median_matched(diag H); every call line-searched on E (mean Huber
  reprojection energy over ALL matches, DLT cams refit, dropped matches cost the cap): first α ∈ (1, .5, .25) with E decrease, else
  reject and END that loop (later calls from the same state would be identical); loss on the PROPOSAL (rejected calls still train),
  state = accepted (α constant); window weights renormalised over the calls made.
- 40-step smoke after the fix (8 frames, same settings): no explosion — end/A 0.997, 0.995, 1.013, 1.004 per 10 steps; E end/first
  0.99 → 0.93–0.96; accept rate 0.21–0.48, 2.4–3.3 calls/step; 8.7 s/step, 6.7 GB.  Still no learning signal (proposal/start
  1.00 → 1.04–1.06).  E descent ≠ GT: of 23 steps with accepted moves only 10 improved the GT loss.
- v12 training finished (job 2090075, 8000 steps; training-clip numbers from diag.jsonl, not a held-out eval): accept rate
  0.47 -> 0.76; first proposal / window start (GT loss) 1.02 -> 0.95; accepted end / A(z_K) 1.00 -> 0.77; E end / first 0.92 -> 0.62.
  Monotone and steady over the whole run.  v11nd (job 2087439, also finished): last 300 steps window-start/A 0.73, but end/start
  1.10 (further calls hurt), end/A 0.81.  Not yet compared to v10 (explicit LM) on the val clips.
- v12 EVAL (job 2092855, reproj_train/eval_v12.py, EMA weights, same clips / matches / metrics / coverage split as eval_v10; up to
  32 line-searched calls, first rejection = stop):
  | split | method | AbsRel (cov / unc) | ATE | rot | held px | accepted calls |
  | val (20) | DVLT@16 | .0160 (.0137/.0282) | .0558 | 1.60° | 4.46 | |
  | | v12 c3 | .0141 (.0115/.0276) | .0356 | 1.12° | 3.66 | |
  | | v12 final (c10 = c32) | .0138 (.0112/.0275) | .0340 | 1.10° | 3.42 | median 4 (2–10) |
  | | v10 explicit c3 / net c3 | .0099 / .0094 (.0066/.0242) | .0146 | 0.90° | 0.96 | |
  | ood_bf (32) | DVLT@16 | .0212 | .0969 | 1.85° | 4.96 | |
  | | v12 final | .0192 (.0158/.0328) | .0736 | 1.43° | 4.35 | median 3.5 (1–7) |
  | | v10 net c3 | .0134 (.0093/.0289) | .0262 | 0.88° | 0.96 | |
  | s10 (RoMa) | DVLT@16 | .0309 | .0082 | 0.58° | 1.40 | |
  | | v12 final | .0291 | .0106 (worse) | 0.59° | 1.76 (worse) | 3 |
  | | v10 net c3 | .0249 | .0026 | 0.48° | 0.26 | |
  Reading: v12 is stable and better than DVLT (val AbsRel −14 %, ATE −39 %) but far behind explicit v10 on every metric (held-out
  reprojection 3.4 vs 1.0 px).  It STOPS after ~4 accepted calls: "stationarity" comes from the line search rejecting a direction that
  is no longer a descent direction, not from reaching the energy minimum.  Uncovered-pixel AbsRel barely moves (.0282 -> .0275, v10
  net .0242).  On s10 (RoMa matches, unseen noise) E on the used matches drops but held-out reprojection and ATE get worse.
