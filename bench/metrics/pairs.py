"""View-pair selection for the consistency metrics."""
from __future__ import annotations

import logging

import numpy as np

from bench.io.cameras import Camera, angle_between_axes_deg

log = logging.getLogger(__name__)


def discrete_pairs(cams: dict[str, Camera], ids: list[str], short_max_deg: float,
                   long_min_deg: float, long_max_deg: float) -> list[tuple[str, str, str, float]]:
    """-> [(view_i, view_j, range, angle_deg)], unordered pairs.
    short: each view's nearest neighbor by optical-axis angle, if <= short_max_deg.
    long: every pair with long_min_deg <= angle <= long_max_deg."""
    pairs: dict[tuple[str, str], tuple[str, float]] = {}
    ang = {(a, b): angle_between_axes_deg(cams[a], cams[b]) for a in ids for b in ids if a < b}

    def angle(a, b):
        return ang[(a, b) if a < b else (b, a)]

    for a in ids:
        others = [b for b in ids if b != a]
        if not others:
            continue
        nn = min(others, key=lambda b: angle(a, b))
        if angle(a, nn) <= short_max_deg:
            key = tuple(sorted((a, nn)))
            pairs[key] = ("short", angle(a, nn))
    for (a, b), th in ang.items():
        if long_min_deg <= th <= long_max_deg and (a, b) not in pairs:
            pairs[(a, b)] = ("long", th)
    out = [(a, b, r, th) for (a, b), (r, th) in sorted(pairs.items())]
    log_angle_hist(out)
    return out


def orbit_pairs(cams: dict[str, Camera], order: list[str], steps: dict[str, int]
                ) -> list[tuple[str, str, str, float]]:
    """-> [(frame_t, frame_t_minus_k, range, angle_deg)] for k = steps[range]."""
    out = []
    for rng, k in steps.items():
        for idx in range(k, len(order)):
            a, b = order[idx], order[idx - k]
            out.append((a, b, rng, angle_between_axes_deg(cams[a], cams[b])))
    log_angle_hist(out)
    return out


def log_angle_hist(pairs) -> None:
    for rng in sorted({p[2] for p in pairs}):
        th = np.array([p[3] for p in pairs if p[2] == rng])
        hist, edges = np.histogram(th, bins=[0, 5, 10, 15, 30, 45, 60, 90, 180])
        log.info("pairs[%s] n=%d angle min/median/max = %.1f/%.1f/%.1f deg, hist %s",
                 rng, len(th), th.min(), np.median(th), th.max(),
                 {f"{int(edges[i])}-{int(edges[i + 1])}": int(h) for i, h in enumerate(hist) if h})
