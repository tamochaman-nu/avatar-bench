"""`bench stats`: paired comparison of every method against a baseline over
subjects (per_subject.csv), per (metric, split, range)."""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


def cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    """P(X > Y) - P(X < Y) over all (x_i, y_j) pairs."""
    if len(x) == 0 or len(y) == 0:
        return float("nan")
    d = np.sign(x[:, None] - y[None, :])
    return float(d.mean())


def holm(p: np.ndarray) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values (NaNs kept)."""
    out = np.full_like(p, np.nan, dtype=float)
    ok = ~np.isnan(p)
    idx = np.argsort(p[ok])
    m = ok.sum()
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(idx):
        running = max(running, (m - rank) * p[ok][i])
        adj[i] = min(1.0, running)
    out[ok] = adj
    return out


def run_stats(results_root: str, exp: str, baseline: str, use_holm: bool = False) -> str:
    out = os.path.join(results_root, exp)
    ps = pd.read_csv(os.path.join(out, "per_subject.csv"))
    rows = []
    for (metric, split, rng), g in ps.groupby(["metric", "split", "range"]):
        piv = g.pivot_table(index="subject", columns="method", values="mean")
        if baseline not in piv.columns:
            continue
        for method in piv.columns:
            if method == baseline:
                continue
            pair = piv[[baseline, method]].dropna()
            x, y = pair[method].to_numpy(float), pair[baseline].to_numpy(float)
            row = {"metric": metric, "split": split, "range": rng, "method": method, "baseline": baseline,
                   "n_subjects": len(pair), "method_mean": float(np.mean(x)) if len(x) else np.nan,
                   "baseline_mean": float(np.mean(y)) if len(y) else np.nan,
                   "median_diff": float(np.median(x - y)) if len(x) else np.nan,
                   "wilcoxon_stat": np.nan, "p_value": np.nan, "cliffs_delta": cliffs_delta(x, y)}
            if len(x) >= 1 and np.any(x != y):
                res = wilcoxon(x, y, zero_method="wilcox", alternative="two-sided")
                row["wilcoxon_stat"], row["p_value"] = float(res.statistic), float(res.pvalue)
            rows.append(row)
    df = pd.DataFrame(rows)
    if use_holm and len(df):
        df["p_holm"] = np.nan
        for _, idx in df.groupby(["metric", "split", "range"]).groups.items():
            df.loc[idx, "p_holm"] = holm(df.loc[idx, "p_value"].to_numpy(float))
    path = os.path.join(out, f"stats_vs_{baseline}.csv")
    df.to_csv(path, index=False)
    return path
