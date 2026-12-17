import os

import pytest
import torch

from bench.config import load_config
from bench.metrics.base import Context
from bench.utils import get_device, seed_everything
from tests import synthetic


@pytest.fixture(scope="session")
def device():
    return get_device(os.environ.get("BENCH_TEST_DEVICE", "auto"))


@pytest.fixture(scope="session")
def synth_root(tmp_path_factory):
    """One synthetic subject with a consistent method and jittered/blurred variants."""
    root = str(tmp_path_factory.mktemp("outputs"))
    methods = {"same": synthetic.identity}
    for d in (0.05, 0.1, 0.2):
        methods[f"jitter{d}"] = synthetic.color_jitter(d)
    methods["blur"] = synthetic.gaussian_blur(2.0)
    methods["noisy"] = synthetic.pixel_noise(0.08)
    methods["noisy_blur"] = synthetic.compose(synthetic.pixel_noise(0.08), synthetic.gaussian_blur(2.0))
    synthetic.make_subject(root, "synth", "s0", methods, write_targets=("same",), method_geometry=("same",))
    return root


def make_ctx(device, **overrides):
    seed_everything(0)
    cfg = load_config(None)
    cfg.update(overrides)
    return Context(cfg=cfg, device=device)


@pytest.fixture
def ctx(device):
    return make_ctx(device)


def pytest_configure(config):
    torch.set_num_threads(min(8, os.cpu_count() or 1))
