"""Test 3 (flow_warp part), test 5 (known translation) and test 6 identities for
the weight-dependent per-view metrics. Pretrained weights are downloaded on
first use (into checkpoints/ when run through docker compose)."""
import math
import os

import numpy as np
import pytest
import torch

from bench.io.dataset import Subject
from bench.metrics.features import (ArcFace, DinoKeys, arcface_similarity, cfsd_value, dino_struct_distance,
                                    get_vgg19)
from bench.metrics.flow_warp import FlowWarp, flow_warp_pair

pytestmark = pytest.mark.weights


def _mean(rows, key):
    return float(np.mean([r[key] for r in rows if not math.isnan(r[key])]))


def test_color_jitter_monotonic_flow_warp(synth_root, ctx):
    s = Subject(synth_root, "synth", "s0", ctx.cfg)
    fw = FlowWarp(ctx)
    methods = ["same", "jitter0.05", "jitter0.1", "jitter0.2"]
    rows = {m: fw.compute(s, m) for m in methods}
    for key in ("rmse", "lpips"):
        vals = [_mean(rows[m], key) for m in methods]
        assert all(a < b for a, b in zip(vals, vals[1:])), (key, vals)


def test_flow_warp_deterministic(synth_root, ctx):
    s = Subject(synth_root, "synth", "s0", ctx.cfg)
    assert FlowWarp(ctx).compute(s, "jitter0.1") == FlowWarp(ctx).compute(s, "jitter0.1")


@pytest.mark.parametrize("mode", ["softmax_splat", "backward"])
def test_flow_warp_known_translation(ctx, mode):
    from tests.synthetic import textured_plane_image
    img = textured_plane_image(341, 256).to(ctx.device)
    dx, dy = 5, 3
    I_s = img
    I_t = torch.roll(img, shifts=(dy, dx), dims=(1, 2))
    c = {**ctx.mcfg("flow_warp"), "warp_mode": mode}
    warped, M = flow_warp_pair(ctx, I_s, I_t, I_s, I_t, None, c)
    m = 24
    inner = torch.zeros_like(M)
    inner[m:-m, m:-m] = True
    sel = M & inner
    assert sel.float().mean() > 0.5 * inner.float().mean()
    err = float(((warped - I_t) ** 2)[:, sel].mean().sqrt())
    assert err < 0.01, err


def test_dino_struct_identity(ctx):
    net = DinoKeys(ctx.device)
    x = torch.rand(3, 256, 320, generator=torch.Generator().manual_seed(0)).to(ctx.device)
    c = ctx.mcfg("dino_struct")
    assert dino_struct_distance(net, x, x, c) == 0.0
    assert dino_struct_distance(net, x, x.flip(-1), c) > 0.0


def test_cfsd_identity(ctx):
    net = get_vgg19(ctx, "relu3_1")
    x = torch.rand(3, 128, 160, generator=torch.Generator().manual_seed(0)).to(ctx.device)
    assert abs(cfsd_value(net, x, x)) < 1e-9
    assert cfsd_value(net, x, x.flip(-1)) > 1e-6


def test_arcface_identity(ctx):
    from insightface.data import get_image
    bgr = get_image("t1")
    x = torch.from_numpy(bgr[:, :, ::-1].copy()).permute(2, 0, 1).float() / 255.0
    net = ArcFace(ctx.device, "buffalo_l", 640, os.path.join(ctx.cfg["checkpoints_root"], "insightface"))
    cos, found = arcface_similarity(net, x, x)
    assert found and cos is not None and abs(cos - 1.0) < 1e-5


def test_clip_c_and_style_id_identity(synth_root, ctx):
    """A method identical to the reference scores CLIP-C = 1 and, where a face is
    found, id_sim = 1 (synthetic scenes have no faces, so id values may be NaN)."""
    from bench.metrics.content_id import ClipC, StyleID
    s = Subject(synth_root, "synth", "s0", ctx.cfg)
    rows = ClipC(ctx).compute(s, "same")
    assert rows and all(abs(r["clip_c"] - 1.0) < 1e-4 for r in rows)
    jit = ClipC(ctx).compute(s, "jitter0.2")
    assert _mean(jit, "clip_c") < _mean(rows, "clip_c")
    for r in StyleID(ctx).compute(s, "same"):
        assert math.isnan(r["id_sim"]) or abs(r["id_sim"] - 1.0) < 1e-4
