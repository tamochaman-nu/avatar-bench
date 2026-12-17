"""Tests 3-4 (geo_warp part) and identity checks for the weight-free metrics."""
import math

import numpy as np
import torch

from bench.io.dataset import Subject
from bench.metrics.color import ciede2000, delta_e_map, srgb_to_lab
from bench.metrics.geo_warp import GeoWarp
from bench.metrics.simple import BakeResidual, DeltaELowpass, NVSQuality, Sharpness


def _mean(rows, key):
    vals = [r[key] for r in rows if not r.get("excluded") and not math.isnan(r[key])]
    return float(np.mean(vals))


def test_color_jitter_monotonic_geo_warp(synth_root, ctx):
    s = Subject(synth_root, "synth", "s0", ctx.cfg)
    gw = GeoWarp(ctx)
    methods = ["same", "jitter0.05", "jitter0.1", "jitter0.2"]
    rows = {m: gw.compute(s, m) for m in methods}
    for key in ("rmse", "lpips", "delta_e"):
        vals = [_mean(rows[m], key) for m in methods]
        assert all(a < b for a, b in zip(vals, vals[1:])), (key, vals)


def test_blur_bias_geo_warp_vs_sharpness(synth_root, ctx):
    s = Subject(synth_root, "synth", "s0", ctx.cfg)
    gw, sh = GeoWarp(ctx), Sharpness(ctx)
    g = {m: _mean(gw.compute(s, m), "rmse") for m in ("same", "blur", "noisy", "noisy_blur")}
    lap = {m: _mean(sh.compute(s, m), "lap_var") for m in ("same", "blur", "noisy", "noisy_blur")}
    # Blurring removes view-inconsistent detail, so geo_warp improves ... (On an
    # already perfectly consistent image it gets slightly worse instead, since the
    # blur bleeds across silhouettes, which differ per view; not asserted.)
    assert g["noisy_blur"] < g["noisy"], g
    # ... while sharpness drops.
    assert lap["noisy_blur"] < lap["noisy"], lap
    assert lap["blur"] < lap["same"], lap


def test_ciede2000_against_skimage():
    from skimage.color import deltaE_ciede2000, rgb2lab
    rng = np.random.default_rng(0)
    a = rng.uniform(0, 1, size=(3, 16, 16))
    b = rng.uniform(0, 1, size=(3, 16, 16))
    lab_a = srgb_to_lab(torch.from_numpy(a))
    np.testing.assert_allclose(lab_a.permute(1, 2, 0).numpy(), rgb2lab(a.transpose(1, 2, 0)), atol=1e-3)
    ours = ciede2000(lab_a, srgb_to_lab(torch.from_numpy(b))).numpy()
    ref = deltaE_ciede2000(rgb2lab(a.transpose(1, 2, 0)), rgb2lab(b.transpose(1, 2, 0)))
    np.testing.assert_allclose(ours, ref, atol=1e-3)


def test_delta_e_identity():
    x = torch.rand(3, 32, 32)
    assert float(delta_e_map(x, x).abs().max()) == 0.0


def test_simple_metrics_run(synth_root, ctx):
    s = Subject(synth_root, "synth", "s0", ctx.cfg)
    de = DeltaELowpass(ctx).compute(s, "same")
    assert de and max(r["delta_e_lowpass"] for r in de) < 1e-6
    br = BakeResidual(ctx).compute(s, "same")
    assert {r["split"] for r in br} == {"train", "test"} and all(r["psnr"] == float("inf") for r in br)
    nv = NVSQuality(ctx).compute(s, "reference")
    assert nv and all(abs(r["ssim"] - 1) < 1e-6 for r in nv)
    sh = Sharpness(ctx).compute(s, "same")
    assert all(abs(r["ratio_to_reference"] - 1) < 1e-9 for r in sh)
