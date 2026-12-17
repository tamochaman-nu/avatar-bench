"""example.yaml lists exactly the defaults; repeated computation is bit-identical."""
import yaml

from bench.config import DEFAULTS, load_config
from bench.io.dataset import Subject
from bench.metrics.geo_warp import GeoWarp


def test_example_yaml_matches_defaults():
    with open("configs/experiments/example.yaml") as f:
        example = yaml.safe_load(f)
    assert example == DEFAULTS
    assert load_config("configs/experiments/example.yaml") == DEFAULTS


def test_geo_warp_deterministic(synth_root, ctx):
    s = Subject(synth_root, "synth", "s0", ctx.cfg)
    a = GeoWarp(ctx).compute(s, "jitter0.1")
    b = GeoWarp(ctx).compute(s, "jitter0.1")
    assert a == b
