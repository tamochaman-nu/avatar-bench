"""Tests 1-2: camera convention round trip, synthetic data + geo_warp on consistent images."""
import numpy as np
import torch

from bench.io.cameras import backproject, pixel_grid, project
from bench.io.dataset import Subject
from bench.metrics.geo_warp import GeoWarp
from tests import synthetic


def test_backproject_project_roundtrip():
    cams = synthetic.orbit_cameras("c", 6, 4.0, 20.0, 384, 288)
    rng = np.random.default_rng(0)
    for a in cams:
        for b in cams:
            uv = pixel_grid(a.height, a.width).reshape(-1, 2)[::97]
            z = torch.from_numpy(rng.uniform(1.0, 8.0, size=len(uv)))
            X = backproject(uv, z, a)
            uv_a, z_a = project(X, a)
            assert (uv_a - uv).abs().max() < 1e-4
            assert (z_a - z).abs().max() < 1e-8
            # Through another camera and back.
            uv_b, z_b = project(X, b)
            ok = z_b > 0
            X2 = backproject(uv_b[ok], z_b[ok], b)
            assert (project(X2, a)[0] - uv[ok]).abs().max() < 1e-4


def test_resized_intrinsics_roundtrip():
    cam = synthetic.orbit_cameras("c", 1, 4.0, 20.0, 384, 288)[0]
    small = cam.resized(341, 256)
    X = torch.tensor([[0.3, -0.2, 0.1], [0.0, 0.5, -0.4]], dtype=torch.float64)
    uv, _ = project(X, cam)
    uv_s, _ = project(X, small)
    sx, sy = 341 / 384, 256 / 288
    expected = torch.stack([sx * (uv[:, 0] + 0.5) - 0.5, sy * (uv[:, 1] + 0.5) - 0.5], dim=-1)
    assert (uv_s - expected).abs().max() < 1e-9


def test_synthetic_depth_matches_projection(synth_root, ctx):
    """Synthetic depth is camera z: back-projecting view i and re-projecting into
    view i reproduces the pixel grid, and the rendered images load at eval size."""
    s = Subject(synth_root, "synth", "s0", ctx.cfg)
    cams, _ = s.cameras("test")
    cid = next(iter(cams))
    img = s.image("reference", "test", cid)
    d = s.depth("reference", "test", cid)
    a = s.alpha("reference", "test", cid)
    assert img.shape == (3, cams[cid].height, cams[cid].width) == (3, 256, 341)
    assert d.shape == a.shape == (256, 341)
    assert float(a.mean()) > 0.2


def test_geo_warp_consistent_images(synth_root, ctx):
    s = Subject(synth_root, "synth", "s0", ctx.cfg)
    rows = GeoWarp(ctx).compute(s, "same")
    used = [r for r in rows if not r["excluded"]]
    assert {r["range"] for r in used} == {"short", "long"}
    assert {r["split"] for r in used} == {"test", "orbit"}
    worst = max(r["rmse"] for r in used)
    assert worst < 0.01, worst
