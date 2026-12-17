"""Metric registry and shared evaluation context.

A metric is either
  - per-subject (`pooled = False`): compute(ctx, subject, method) -> rows of a
    per_pair or per_image table (`table`), one call per (subject, method);
  - pooled (`pooled = True`): compute_pooled(ctx, subjects, method) -> rows of
    the method-level table, one call per method over all subjects pooled.
Rows are flat dicts; the runner adds subject/method and caches them."""
from __future__ import annotations

from dataclasses import dataclass, field

import torch

from bench.config import metric_cfg
from bench.io.dataset import Subject

REGISTRY: dict[str, type["Metric"]] = {}


def register(cls):
    REGISTRY[cls.name] = cls
    return cls


@dataclass
class Context:
    cfg: dict
    device: torch.device
    models: dict = field(default_factory=dict)

    def mcfg(self, name: str) -> dict:
        return metric_cfg(self.cfg, name)

    def model(self, key: str, factory):
        """Loads a model once per run."""
        if key not in self.models:
            self.models[key] = factory()
        return self.models[key]


class Metric:
    name: str = ""
    table: str = "per_image"  # per_pair | per_image | pooled
    pooled: bool = False
    # Value columns (prefixed with the metric name in per_subject/summary).
    values: tuple[str, ...] = ()

    def __init__(self, ctx: Context):
        self.ctx = ctx
        self.c = ctx.mcfg(self.name)

    def applicable(self, subject: Subject, method: str) -> bool:
        return True

    def compute(self, subject: Subject, method: str) -> list[dict]:
        raise NotImplementedError

    def compute_pooled(self, subjects: list[Subject], method: str) -> list[dict]:
        raise NotImplementedError
