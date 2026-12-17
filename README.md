# avatar-bench

Evaluation metrics for the comparison experiments of "photoreal → anime 3D avatar
style transfer": **3D consistency** (does the look stay the same across views) and
**texture** (style strength, content / color / identity preservation, image quality).

This module only *reads* method outputs laid out as in §3 and computes and aggregates
metrics. Running the methods and rendering is done elsewhere.

## Quick start (Docker)

```bash
git submodule update --init third_party/CSD third_party/CLIP
docker compose build metrics
# Evaluate (methods / subjects / metrics: comma-separated or `all`)
docker compose run --rm metrics eval --config configs/experiments/main_3d.yaml \
    --metrics geo_warp,flow_warp,clip_dc,bake_residual,fid_kid,csd,artfid,dino_struct,cfsd,delta_e_lowpass,arcface,sharpness,nvs_quality \
    --methods P,P-2D,X-DDIB,B-SG --subjects all
docker compose run --rm metrics eval --config configs/experiments/main_3d.yaml --methods reference  # identity (lower bound)
docker compose run --rm metrics stats --exp main_3d --baseline P [--holm]
docker compose run --rm metrics manifest          # hash checkpoints/ into checkpoints/MANIFEST.md
docker compose run --rm --entrypoint pytest metrics -q   # tests
```

- The service is also available under the name `eval` (`docker compose run --rm eval ...`).
- The repo is bind-mounted at `/workspace`, so code changes need no rebuild.
- `outputs/`, `data/` and `results/` can point elsewhere via `.env` (see `.env.example`).
- An anime reference set can be mounted read-only straight from its dataset folder:
  set `ANIME_REF_DIR` (a flat directory of images) and `ANIME_REF_NAME` in `.env`, and
  list that name in the config's `anime_ref_sets`. It appears as
  `data/anime_ref/$ANIME_REF_NAME`.
- Pretrained weights are downloaded on first use into `checkpoints/`, which git ignores.
  Their sources and sha256 are in `checkpoints/MANIFEST.md`.
- Containers run as the host user (`UID`/`GID` in `.env`, default 1000), so results
  are not root-owned.
- **GPU**: the image is PyTorch 2.7.1 / CUDA 12.8, with kernels for sm_75 (Turing, Quadro
  RTX 8000) through sm_120 (Blackwell, RTX 5070 Ti).
- **CPU**: set `device: cpu`, or run tests with `-e BENCH_TEST_DEVICE=cpu -e CUDA_VISIBLE_DEVICES=`.
  It works on small inputs but is slow.
- **MEt3R (C3) is not implemented yet.** It needs a separate environment; see
  "Open items" at the bottom.

## Configuration

`configs/experiments/example.yaml` lists every parameter with its default, and
`bench/config.py` holds the same values as `DEFAULTS`. An experiment config only
needs the keys it changes.

Results are cached per (metric, method, subject) under `results/{exp}/cache/`, keyed
by a hash of that metric's settings. A re-run only computes what is missing or
whose settings changed; `--force` recomputes everything.

Determinism:
- Seeds are fixed and `torch.use_deterministic_algorithms(True)` is on.
- Softmax splatting accumulates with `index_put_(accumulate=True)`, which has a
  deterministic CUDA kernel.
- Repeated runs give bit-identical `geo_warp` / `flow_warp` values (tested).

## §3 Input convention

```
outputs/{exp}/{subject}/
├── cameras/{split}.json          # split ∈ {train, test, orbit}; {"cams":[{id,K,R,t,width,height}], "order":[...]}
├── reference/{renders,depth,alpha}/{split}/{cam}.{png,npy}, reference/gt/test/{cam}.png
└── {method}/renders/{split}/{cam}.png [, depth/, alpha/, targets/{split}/{cam}.png]
data/anime_ref/{danbooru,vroid}/*.png, data/style_refs/*.png
```

- Coordinates follow OpenCV (x right, y down, z forward). `R, t` map world → camera.
  Pixel centers are at integer coordinates.
- Depth is camera z (not ray length). PNGs are 8-bit sRGB; alpha channels in PNGs are
  ignored (masks come from `alpha/*.npy`).
- **Evaluation size**: each camera is rescaled so its *shorter side* equals `eval_res`,
  keeping the aspect ratio (`resize_mode`; `long_side` and `square` are also
  available).
  - The spec does not say how to treat non-square renders. Keeping the aspect avoids
    distorting geometry, and the shorter side keeps faces at roughly the spec's
    "256 px" scale.
  - Images are resized bilinearly with antialiasing; depth and alpha with nearest.
  - K is rescaled consistently with the image (`u' = s(u + 0.5) - 0.5`).
- **2D-only methods** (no `depth/`, `alpha/`) use the reference geometry and alpha.
- **Background** (`bg: white`): every texture metric first composites both the
  reference and the method image onto white, using the *reference* alpha.

## Metrics

Values are computed on the splits in `splits.consistency` / `splits.texture`
(default `[test, orbit]`).

### 3D consistency

**C1 `geo_warp`** (main metric) → `per_pair/geo_warp.csv`, values `rmse`, `lpips`, `delta_e`.

For a view pair (i, j):
1. Candidate pixels p are those with α_i ≥ 0.5, eroded by 2 px (scaled by eval_res/256).
2. Back-project p with D_i, project into view j to get q and z.
3. p is valid if z > 0, q lies in the image, α_j(q) ≥ 0.5, and |z − D_j(q)| ≤ τ_d·z
   (τ_d = 0.01).
4. I_j is sampled bilinearly at q.
5. RMSE, LPIPS-VGG and CIEDE2000 are computed against I_i on the valid mask M.

Both directions are averaged. A pair is excluded (logged, and kept in the table with
`excluded=True`) when either direction's valid ratio |M| / |eroded α_i mask| is
below 0.05.

- **Deviation, `occlusion_support: bilinear` (default)**: the α and depth tests must
  hold at all 4 bilinear neighbours of q, not only the nearest pixel.
  - With the literal nearest-pixel test (`nearest`), the bilinear sample mixes in the
    neighbouring pixel across view j's occlusion boundaries and silhouettes.
  - On the synthetic scene this gave RMSE up to 0.023 on perfectly consistent images,
    which fails the spec's own test 2 (< 0.01). With the 4-neighbour test the worst
    pair is 0.009.
- `depth_source: reference` (default) uses the photoreal 3DGS depth for every method
  (also 2D-only ones). `method` uses the method's own depth.
- Pairs on discrete splits are chosen by the angle θ between optical axes:
  - short: each view's nearest neighbour, if θ ≤ 15°
  - long: every pair with 30° ≤ θ ≤ 60°
- Pairs on orbit are frame offsets 1 (short) and 7 (long). The θ distribution is logged.
- The identity condition (`reference` evaluated as a method) is added automatically
  (`always_include_reference`). It is the lower bound: it contains only
  view-dependent effects and reconstruction error.

**C2 `flow_warp`** → `per_pair/flow_warp.csv`, values `rmse`, `lpips`. Orbit only,
pairs (t, t−1) and (t, t−7): frame t−k is warped into frame t.
- Flow: torchvision `raft_large` (`C_T_SKHT_V2`), 12 iterations, inputs
  replicate-padded to a multiple of 8.
- Default `softmax_splat` (pure PyTorch): every source pixel is splatted bilinearly to
  its 4 neighbours with weight exp(β·Z), where Z = −mean_c |I_s − backwarp(I_t, F_{s→t})|
  and β = 20. Valid where the summed weight > 1e-4 and α_t ≥ 0.5.
- `backward`: backward warp with F_{t→s}, plus a forward-backward consistency mask
  |F_ts + F_st(p + F_ts)|² < 0.01(|F_ts|² + |F_st|²) + 0.5.
- **Caution**: stylization that flattens colors can *improve* this score, because
  uniform regions warp perfectly regardless of the flow.

**C3 `met3r`**: not implemented yet (see Open items).

**C4 `clip_dc`** → `per_pair/clip_dc.csv`. open_clip `ViT-L-14` / `openai` (the model
name is stored in the config and in `run_meta.json`).
- On orbit frames: d_t = C(e_t) − C(o_t), using L2-normalized embeddings, where
  e = method output and o = reference.
- The score per (t, t+1) is cos(d_t, d_{t+1}).
- `variant: in2n_paper` uses cos(C(e_t) − C(o_t), C(e_{t+1}) − C(e_t)), the expression
  printed in the Instruct-NeRF2NeRF paper, also evaluated as a cosine.

**C5 `bake_residual`** → `per_image/bake_residual.csv`. Only for methods with
`targets/`.
- `train`: render vs. its supervision targets. `test`: render vs. independently
  translated held-out views.
- Alpha-masked PSNR, SSIM (Gaussian 11×11, σ = 1.5; map averaged over the mask) and
  LPIPS-VGG.

### Texture

**T1 `fid_kid`** → `pooled.csv`. clean-fid `clean` Inception features of each method's
test + orbit renders, pooled over all subjects, against each `anime_ref` set (features
cached in `results/_shared/`).
- FID: clean-fid's `frechet_distance`.
- KID: unbiased MMD² with kernel (x·y/d + 1)³ over 100 subsets of size
  min(1000, N//2), N = min(#method images, #reference images). Reported as
  mean ± std × 10³ (in `summary.csv`, the std column holds the std over subsets).
- **Choice of reference set**: use anime data the evaluated models were *not* trained
  on. FID/KID against the anime DDPM's own training data would favor the method built
  on that DDPM over 2D translators trained elsewhere. `configs/experiments/sample02.yaml`
  uses anime-with-caption-cc0 (15,000 AI-generated CC0 illustrations). These are
  whole illustrations rather than face crops, so part of the distance also reflects
  framing and content, not only style; it is meaningful only for comparing methods.
- **Caution**: FID is strongly biased upward for small N (a few hundred images per
  method here). Compare methods only at equal N, and prefer KID.

**T2 `csd`** → `per_image/csd.csv`. learn2phoenix/CSD ViT-L (`third_party/CSD` with
OpenAI CLIP from `third_party/CLIP`), official HF weights `tomg-group-umd/CSD-ViT-L`
at a pinned revision, and the official evaluation preprocessing (`transforms_branch0`).
- Prototype p per reference set: mean of normalized style embeddings, normalized again.
- Per-image score: cos(f(x), p).
- `csd_ref`: for `style_ref_methods`, the mean cos to each of their `style_refs`.
- Raw values have no absolute scale; use them **only to compare methods**.
- CSD's README itself states that the uploaded weights show "some discrepancy with the
  reported numbers in the paper".

**T3 `artfid`** → `pooled.csv`. The `art-fid` package (`mode: art_fid`,
`content_metric: lpips`), only for `style_ref_methods`, with `data/style_refs` as the
style set.
- Content (reference) and stylized images are copied to temporary directories under
  identical names (`{subject}__{split}__{cam}.png`) so they pair up.
- ArtFID = (1 + content LPIPS) · (1 + FID). Both components are stored as well.

**T4 `dino_struct`** → `per_image/dino_struct.csv`. `torch.hub`
`facebookresearch/dino` `dino_vitb8` at 224×224 (squashed, bicubic, ImageNet norm).
- Keys from the last block's `qkv` (all heads concatenated, CLS dropped), cosine
  self-similarity matrix S.
- Value: **mean((S_x − S_y)²)** (`reduction: mean`). Splice uses the Frobenius norm
  ‖S_x − S_y‖_F, available as `reduction: frobenius`.

**T5 `cfsd`** → `per_image/cfsd.csv`. torchvision VGG19 (IMAGENET1K_V1) features F
(hw × c) at layer `relu3_1` 【要確認】, ImageNet norm.
- S = row-softmax(F Fᵀ).
- CFSD = mean_i KL(S^c_i ‖ S^cs_i), where c = reference and cs = method.

**T6 `delta_e_lowpass`** → `per_image/delta_e_lowpass.csv`. Both images are blurred
with a Gaussian, σ = 8 px · eval_res/512 (reflect padding), converted sRGB → Lab (D65,
scikit-image constants), and compared with CIEDE2000, averaged in the eroded (2 px)
reference foreground.
- `delta_e_raw` (no blur) is stored for reference.

**T7 `arcface`** → `per_image/arcface.csv`. insightface `buffalo_l`.
1. Detect the face (5 landmarks) on the reference image.
2. `norm_crop` both the reference and the method image with **the reference
   landmarks**.
3. Take the cosine of the embeddings (`arcface_cos`).

Views with no face in the reference are skipped (NaN, logged with a count).
`method_face_detected` (its mean = detection rate on method outputs) is a secondary
value.
- **Caution**: aligning with the reference landmarks assumes the face stays in
  place, which does not hold for methods that change the shape.

**T8 `sharpness`** → `per_image/sharpness.csv`. Variance of
`cv2.Laplacian(gray, CV_64F, ksize=3)` (gray in [0, 255] float) in the eroded reference
foreground (`lap_var`), and its ratio to the reference render (`ratio_to_reference`).
- No anime-dataset QC code was found on this machine. The only similar code,
  `cycle-diffusion-for-anime-face/pipeline/common.py:laplacian_variance`, is a
  translation diagnostic with a different (4-neighbour) kernel on [0, 1] values, so
  the spec definition is used.

**T9 `nvs_quality`** → `per_image/nvs_quality.csv`. Alpha-masked PSNR / SSIM / LPIPS of
`reference/renders/test` vs `reference/gt/test`, i.e. the novel-view quality of the
photoreal 3DGS (computed once per subject, method = `reference`).

### LPIPS masking 【要確認】 (`lpips_mask`)

In both modes, both images are zeroed outside the mask first, so content outside the
mask cannot differ between them.
- `spatial_mean` (default): mean of the spatial LPIPS map over the mask.
- `mask_zero`: mean of the map over the whole image, i.e. non-spatial LPIPS of the
  zero-masked pair, as in StyleRF-style evaluations.

## §5 Outputs

```
results/{exp}/
├── per_pair/{metric}.csv      # subject, method, split, view_i, view_j, range, angle_deg, valid_ratio, values..., excluded
├── per_image/{metric}.csv     # subject, method, split, view, values...
├── pooled.csv                 # method, metric, ref_set, n_images, value, subjects   (FID/KID/ArtFID)
├── per_subject.csv            # subject, method, metric, split, range, mean
├── summary.csv                # method, metric, split, range, mean, std (between subjects), n_subjects
├── stats_vs_{baseline}.csv    # from `bench stats`
├── run_meta.json              # config, git commits (repo + submodules), packages, GPU, per-metric time / peak VRAM, weight sha256
├── cache/, logs/
```

- `metric` is `{metric}.{value}`, e.g. `geo_warp.rmse`.
- `split` is the split name or `all` (all splits pooled). `range` is short/long for
  pair metrics and `all` otherwise.
- FID / KID / ArtFID are distribution-level, so they exist only per method
  (`split = pooled`, `range` = reference set).
- `bench stats --baseline P`: for each (metric, split, range) and method, over
  subjects present in both:
  - paired two-sided Wilcoxon signed-rank test (scipy, `zero_method=wilcox`)
  - Cliff's delta (method vs. baseline)
  - median difference
  - `--holm` adds Holm-adjusted p-values across the methods of each (metric, split, range)
- Peak VRAM in `run_meta.json` covers PyTorch allocations only. ONNX Runtime
  (insightface) memory is not included.

## Open items

1. **MEt3R (C3)**: the official implementation differs from the spec's assumptions,
   so it was reported before implementation; see the final report.
2. **Depth normalization 【要確認】** (`depth_is_alpha_normalized: true`): the default
   assumes `depth/` already holds per-pixel z.
   - Set `false` if the exporter writes the raw alpha-blended sum Σ wᵢzᵢ; depth is then
     divided by the same method's alpha.
   - The original graphdeco rasterizer outputs un-normalized *inverse* depth, so an
     exporter must convert it to z either way.
3. **`flow_source` 【要確認】** (`stylized` default, as in the spec): the flow is
   estimated on the method's own frames. `content` uses the reference renders, which
   gives a method-independent correspondence.
4. **CFSD layer 【要確認】**: `relu3_1` as in the spec; selectable `relu1_1` … `relu5_1`.
