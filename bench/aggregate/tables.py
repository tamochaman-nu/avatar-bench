"""Builds results/{exp}/{per_pair,per_image}/{metric}.csv, pooled.csv,
per_subject.csv and summary.csv from the metric caches."""
from __future__ import annotations

import json
import logging
import os

import numpy as np
import pandas as pd

from bench.config import cfg_hash
from bench.metrics.base import REGISTRY, Context

log = logging.getLogger(__name__)

KEY_PAIR = ["subject", "method", "split", "view_i", "view_j", "range", "angle_deg", "valid_ratio"]
KEY_IMAGE = ["subject", "method", "split", "view"]


def _cached_rows(out: str, metric: str, h: str) -> list[dict]:
    root = os.path.join(out, "cache", metric)
    rows = []
    if not os.path.isdir(root):
        return rows
    for method in sorted(os.listdir(root)):
        for f in sorted(os.listdir(os.path.join(root, method))):
            if not f.endswith(".json"):
                continue
            with open(os.path.join(root, method, f)) as fh:
                data = json.load(fh)
            if data.get("cfg_hash") != h:
                continue
            for r in data["rows"]:
                base = {"method": method}
                if "subject" in data:
                    base["subject"] = data["subject"]
                else:
                    base["subjects"] = ";".join(data.get("subjects", []))
                rows.append({**base, **r})
    return rows


def write_all_tables(cfg: dict, out: str, run_metrics=None) -> None:
    import torch
    ctx = Context(cfg=cfg, device=torch.device("cpu"))
    per_subject, pooled = [], []
    for name, cls in REGISTRY.items():
        metric = cls(ctx)
        rows = _cached_rows(out, name, cfg_hash(metric.c))
        if not rows:
            continue
        df = pd.DataFrame(rows)
        values = [v for v in metric.values if v in df.columns]
        if cls.pooled:
            for r in rows:
                for v in values:
                    pooled.append({"method": r["method"], "metric": f"{name}.{v}", "ref_set": r.get("ref_set", ""),
                                   "n_images": r.get("n_images"), "value": r[v], "subjects": r.get("subjects", "")})
            continue
        key = KEY_PAIR if cls.table == "per_pair" else KEY_IMAGE
        cols = [c for c in key if c in df.columns] + [c for c in df.columns if c not in key]
        d = os.path.join(out, cls.table)
        os.makedirs(d, exist_ok=True)
        df[cols].to_csv(os.path.join(d, f"{name}.csv"), index=False)

        if "excluded" in df.columns:
            df = df[~df["excluded"].astype(bool)]
        if "range" not in df.columns:
            df = df.assign(range="all")
        for split_label, sub in [("all", df)] + [(s, g) for s, g in df.groupby("split")]:
            g = sub.groupby(["subject", "method", "range"])[values].mean(numeric_only=True).reset_index()
            for _, r in g.iterrows():
                for v in values:
                    per_subject.append({"subject": r["subject"], "method": r["method"], "metric": f"{name}.{v}",
                                        "split": split_label, "range": r["range"], "mean": r[v]})

    ps = pd.DataFrame(per_subject, columns=["subject", "method", "metric", "split", "range", "mean"])
    ps.to_csv(os.path.join(out, "per_subject.csv"), index=False)
    summary = []
    for (method, metric, split, rng), g in ps.groupby(["method", "metric", "split", "range"]):
        vals = g["mean"].dropna().to_numpy(dtype=float)
        summary.append({"method": method, "metric": metric, "split": split, "range": rng,
                        "mean": float(vals.mean()) if len(vals) else np.nan,
                        "std": float(vals.std(ddof=1)) if len(vals) > 1 else np.nan,
                        "n_subjects": int(len(vals))})
    # Distribution metrics: one value per method (pooled over subjects); for KID
    # the std column holds the std over KID subsets.
    pdf = pd.DataFrame(pooled)
    if len(pdf):
        pdf.to_csv(os.path.join(out, "pooled.csv"), index=False)
        for (method, ref_set), g in pdf.groupby(["method", "ref_set"]):
            vals = dict(zip(g["metric"], g["value"]))
            n_sub = len(str(g["subjects"].iloc[0]).split(";")) if g["subjects"].iloc[0] else 0
            for metric, val in vals.items():
                if metric.endswith("kid_x1e3_std"):
                    continue
                std = vals.get(metric.replace("_mean", "_std")) if metric.endswith("kid_x1e3_mean") else np.nan
                summary.append({"method": method, "metric": metric.replace("_mean", ""), "split": "pooled",
                                "range": ref_set, "mean": val, "std": std, "n_subjects": n_sub})
    pd.DataFrame(summary, columns=["method", "metric", "split", "range", "mean", "std", "n_subjects"]) \
        .to_csv(os.path.join(out, "summary.csv"), index=False)
