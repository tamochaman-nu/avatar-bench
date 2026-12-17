"""Test 6 (CSD identity) and test 7: `bench eval` -> `bench stats` end to end on
synthetic data, producing every file listed in README §5."""
import os

import pytest
import torch
import yaml

from bench.cli import main
from bench.io.images import save_image
from tests import synthetic

pytestmark = pytest.mark.weights


def _image_set(d, n, seed):
    os.makedirs(d, exist_ok=True)
    g = torch.Generator().manual_seed(seed)
    for k in range(n):
        base = synthetic.textured_plane_image(128, 128)
        img = (base.roll(int(torch.randint(0, 128, (1,), generator=g)), dims=2)
               * (0.6 + 0.4 * torch.rand(3, 1, 1, generator=g))).clamp(0, 1)
        save_image(img, os.path.join(d, f"{k:03d}.png"))


def test_csd_self_prototype(ctx):
    from bench.metrics.distribution import CSDModel, prototype
    net = CSDModel(ctx.device)
    x = synthetic.textured_plane_image(256, 256).to(ctx.device)
    f = net.embed_tensor(x)
    assert abs(float(f @ prototype(f.unsqueeze(0))) - 1.0) < 1e-5


def test_eval_and_stats_end_to_end(tmp_path):
    outputs, data, results = tmp_path / "outputs", tmp_path / "data", tmp_path / "results"
    methods = {"P": synthetic.color_jitter(0.02), "P-2D": synthetic.color_jitter(0.08, seed=1),
               "X-jit": synthetic.color_jitter(0.15, seed=2)}
    for s in ("s0", "s1"):
        synthetic.make_subject(str(outputs), "e2e", s, methods, n_test=8, n_orbit=16,
                               write_targets=("P",), method_geometry=("P",))
    for name, seed in (("danbooru", 0), ("vroid", 1)):
        _image_set(str(data / "anime_ref" / name), 24, seed)
    _image_set(str(data / "style_refs"), 6, 2)
    cfg = {"exp": "e2e", "outputs_root": str(outputs), "data_root": str(data), "results_root": str(results),
           "checkpoints_root": os.path.abspath("checkpoints"), "style_ref_methods": ["X-jit"]}
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))

    main(["eval", "--config", str(cfg_path), "--metrics", "all", "--methods", "all", "--subjects", "all"])
    main(["stats", "--exp", "e2e", "--baseline", "P", "--results_root", str(results), "--holm"])

    out = results / "e2e"
    for f in ("per_subject.csv", "summary.csv", "run_meta.json", "pooled.csv", "stats_vs_P.csv"):
        assert (out / f).exists(), f
    for m in ("geo_warp", "flow_warp", "clip_dc"):
        assert (out / "per_pair" / f"{m}.csv").exists(), m
    for m in ("bake_residual", "delta_e_lowpass", "sharpness", "nvs_quality", "dino_struct", "cfsd",
              "arcface", "csd"):
        assert (out / "per_image" / f"{m}.csv").exists(), m

    import pandas as pd
    summary = pd.read_csv(out / "summary.csv")
    assert {"P", "P-2D", "X-jit", "reference"} <= set(summary["method"])
    pooled = pd.read_csv(out / "pooled.csv")
    assert {"fid_kid.fid", "artfid.artfid"} <= set(pooled["metric"])
    gw = summary[(summary.metric == "geo_warp.rmse") & (summary.split == "all")]
    by = gw.groupby("method")["mean"].mean()
    assert by["reference"] < by["P"] < by["P-2D"] < by["X-jit"], by

    # Second run hits the cache: nothing recomputed.
    main(["eval", "--config", str(cfg_path), "--metrics", "geo_warp,sharpness", "--methods", "all"])
    import json
    meta = json.loads((out / "run_meta.json").read_text())
    assert meta["timings"]["geo_warp"]["computed_units"] == 0
