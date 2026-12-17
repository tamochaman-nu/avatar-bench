"""Experiment config: every parameter with its default. A YAML file overrides
any subset (deep-merged). configs/experiments/example.yaml lists all of them."""
from __future__ import annotations

import copy
import hashlib
import json

import yaml

DEFAULTS: dict = {
    "exp": "example",
    "outputs_root": "outputs",
    "data_root": "data",
    "results_root": "results",
    "checkpoints_root": "checkpoints",
    "seed": 0,
    "device": "auto",            # auto | cuda | cpu
    "eval_res": 256,             # 256 | 512
    "resize_mode": "short_side",  # short_side | long_side | square
    "depth_is_alpha_normalized": True,  # 【要確認】
    "bg": "white",               # white | none (texture metrics)
    "splits": {"consistency": ["test", "orbit"], "texture": ["test", "orbit"]},
    "anime_ref_sets": ["danbooru", "vroid"],
    # Methods given data/style_refs/ as style input (csd_ref, artfid).
    "style_ref_methods": [],
    "always_include_reference": True,
    "lpips_mask": "spatial_mean",  # spatial_mean | mask_zero 【要確認】
    "metrics": {
        "geo_warp": {
            "alpha_threshold": 0.5,
            "erode_px": 2,            # at eval_res=256, scaled with eval_res
            "tau_d": 0.01,
            "occlusion_support": "bilinear",  # bilinear | nearest (spec literal); see README
            "depth_source": "reference",  # reference | method
            "min_valid_ratio": 0.05,
            "short_max_deg": 15.0,
            "long_min_deg": 30.0,
            "long_max_deg": 60.0,
            "orbit_short_step": 1,
            "orbit_long_step": 7,
        },
        "flow_warp": {
            "flow_source": "stylized",  # stylized | content 【要確認】
            "warp_mode": "softmax_splat",  # softmax_splat | backward
            "beta": 20.0,
            "weight_eps": 1.0e-4,
            "alpha_threshold": 0.5,
            "short_step": 1,
            "long_step": 7,
            "raft_iters": 12,
        },
        "met3r": {"steps": [1], "long_step": 7, "compute_long": False, "img_size": 256},
        "clip_dc": {"model": "ViT-L-14", "pretrained": "openai", "variant": "standard"},  # standard | in2n_paper
        "bake_residual": {"alpha_threshold": 0.5},
        "fid_kid": {"mode": "clean", "kid_max_subset": 1000, "kid_num_subsets": 100},
        "csd": {},
        "artfid": {"mode": "art_fid", "content_metric": "lpips", "batch_size": 1},
        "dino_struct": {"model": "dino_vitb8", "input_size": 224, "reduction": "mean"},  # mean | frobenius
        "cfsd": {"layer": "relu3_1"},  # 【要確認】
        "delta_e_lowpass": {"sigma_px_at_512": 8.0, "erode_px": 2, "alpha_threshold": 0.5},
        "arcface": {"model": "buffalo_l", "det_size": 640},
        "sharpness": {"erode_px": 2, "alpha_threshold": 0.5},
        "nvs_quality": {"alpha_threshold": 0.5},
        "clip_c": {"model": "ViT-L-14-quickgelu", "pretrained": "openai"},  # OpenAI weights need QuickGELU
        "style_id": {"model": "buffalo_l", "det_size": 640},  # same detector/recognizer as arcface
    },
}


def _deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(path: str | None) -> dict:
    override = {}
    if path:
        with open(path) as f:
            override = yaml.safe_load(f) or {}
    unknown = set(override) - set(DEFAULTS)
    if unknown:
        raise KeyError(f"unknown config keys: {sorted(unknown)}")
    return _deep_merge(DEFAULTS, override)


def metric_cfg(cfg: dict, metric: str) -> dict:
    """The metric's own section plus the global keys every metric may depend on
    (so the cache key changes when any of them changes)."""
    shared = {k: cfg[k] for k in ("eval_res", "resize_mode", "depth_is_alpha_normalized", "bg",
                                  "lpips_mask", "seed", "splits")}
    return {**shared, **cfg["metrics"].get(metric, {})}


def cfg_hash(d: dict) -> str:
    return hashlib.sha256(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()[:16]
