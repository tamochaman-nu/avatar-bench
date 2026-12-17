"""`bench eval`: runs metrics with per-(metric, method, subject) caching and
writes results/{exp}/ (README §5)."""
from __future__ import annotations

import json
import logging
import math
import os
import time

import torch

import bench.metrics  # noqa: F401  (registers all metrics)
from bench.aggregate.tables import write_all_tables
from bench.config import cfg_hash
from bench.io.dataset import REFERENCE, Subject, list_methods, list_subjects
from bench.meta import collect_meta
from bench.metrics.base import REGISTRY, Context
from bench.utils import get_device, seed_everything

log = logging.getLogger(__name__)


def _cache_path(out: str, metric: str, method: str, subject: str | None) -> str:
    name = "__pooled__" if subject is None else subject
    return os.path.join(out, "cache", metric, method, f"{name}.json")


def _load_cache(path: str, h: str):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        data = json.load(f)
    return data if data.get("cfg_hash") == h else None


def _save_cache(path: str, data: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f)
    os.replace(tmp, path)


def _resolve_list(arg: str | None, available: list[str]) -> list[str]:
    if arg in (None, "", "all"):
        return available
    return [x.strip() for x in arg.split(",") if x.strip()]


def run_eval(cfg: dict, metrics: str | None, methods: str | None, subjects: str | None, force: bool = False) -> str:
    seed_everything(cfg["seed"])
    device = get_device(cfg["device"])
    ctx = Context(cfg=cfg, device=device)
    exp = cfg["exp"]
    out = os.path.join(cfg["results_root"], exp)
    os.makedirs(out, exist_ok=True)

    subj_names = _resolve_list(subjects, list_subjects(cfg["outputs_root"], exp))
    subj = [Subject(cfg["outputs_root"], exp, s, cfg) for s in subj_names]
    all_methods = sorted({m for s in subj_names for m in list_methods(cfg["outputs_root"], exp, s)})
    meth = _resolve_list(methods, [m for m in all_methods if m != REFERENCE])
    metric_names = _resolve_list(metrics, list(REGISTRY))
    unknown = [m for m in metric_names if m not in REGISTRY]
    if unknown:
        raise SystemExit(f"unknown metrics {unknown}; available: {sorted(REGISTRY)}")
    log.info("exp=%s subjects=%s methods=%s metrics=%s device=%s", exp, subj_names, meth, metric_names, device)

    timings = {}
    for name in metric_names:
        metric = REGISTRY[name](ctx)
        h = cfg_hash(metric.c)
        if getattr(metric, "reference_only", False):
            mlist = [REFERENCE]
        elif getattr(metric, "identity_baseline", False) and cfg["always_include_reference"] and REFERENCE not in meth:
            mlist = meth + [REFERENCE]
        else:
            mlist = list(meth)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        t_metric = time.time()
        units = []
        for method in mlist:
            if metric.pooled:
                todo = [s for s in subj if os.path.isdir(s.method_dir(method)) and metric.applicable(s, method)]
                if not todo:
                    continue
                path = _cache_path(out, name, method, None)
                cached = None if force else _load_cache(path, h)
                if cached and cached.get("subjects") == [s.name for s in todo]:
                    continue
                t0 = time.time()
                rows = metric.compute_pooled(todo, method)
                units.append(time.time() - t0)
                _save_cache(path, {"cfg_hash": h, "metric": name, "method": method,
                                   "subjects": [s.name for s in todo], "seconds": units[-1], "rows": rows})
                log.info("%s / %s (pooled over %d subjects): %d rows, %.1fs", name, method, len(todo), len(rows), units[-1])
                continue
            for s in subj:
                if not os.path.isdir(s.method_dir(method)) or not metric.applicable(s, method):
                    continue
                path = _cache_path(out, name, method, s.name)
                if not force and _load_cache(path, h):
                    continue
                t0 = time.time()
                rows = metric.compute(s, method)
                units.append(time.time() - t0)
                _save_cache(path, {"cfg_hash": h, "metric": name, "method": method, "subject": s.name,
                                   "seconds": units[-1], "rows": rows})
                log.info("%s / %s / %s: %d rows, %.1fs", name, method, s.name, len(rows), units[-1])
        peak = torch.cuda.max_memory_allocated(device) / 2 ** 20 if device.type == "cuda" else 0.0
        timings[name] = {
            "seconds_total": time.time() - t_metric,
            "computed_units": len(units),
            "seconds_per_unit_mean": sum(units) / len(units) if units else math.nan,
            "peak_vram_mib": peak,
        }

    write_all_tables(cfg, out, metric_names)
    meta_path = os.path.join(out, "run_meta.json")
    meta = collect_meta(cfg, timings, device)
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=1, default=str)
    log.info("results written to %s", out)
    return out
