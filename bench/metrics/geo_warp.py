"""C1. Geometric warp consistency (geo_warp).

For a view pair (i, j): pixels p of view i inside the eroded alpha mask are
back-projected with depth D_i, projected into view j, and kept if they land
inside the image, on view j's foreground, and pass the occlusion test
|z - D_j(q)| <= tau_d * z (D_j sampled nearest). I_j is sampled bilinearly at
q to form the warp in view i's frame; RMSE, LPIPS-VGG and CIEDE2000 between
I_i and the warp are computed on the valid mask M. Both directions are
averaged; a pair is excluded when either direction's valid ratio
|M| / |eroded alpha_i mask| is below min_valid_ratio."""
from __future__ import annotations

import logging
import math

import torch
import torch.nn.functional as F

from bench.io.cameras import backproject, pixel_grid, project
from bench.io.dataset import REFERENCE, Subject
from bench.io.images import erode, scaled_px
from bench.metrics.base import Metric, register
from bench.metrics.color import delta_e_map
from bench.metrics.pairs import discrete_pairs, orbit_pairs
from bench.metrics.quality import lpips_masked, masked_mean, rmse

log = logging.getLogger(__name__)


def warp_by_depth(img_j: torch.Tensor, depth_i: torch.Tensor, depth_j: torch.Tensor,
                  mask_i: torch.Tensor, alpha_j: torch.Tensor, cam_i, cam_j,
                  alpha_threshold: float, tau_d: float, support: str = "bilinear"
                  ) -> tuple[torch.Tensor, torch.Tensor]:
    """Warps view j's image into view i. Returns (warped (3, H_i, W_i), valid
    mask M (H_i, W_i)); `mask_i` selects the candidate pixels of view i.

    support="nearest": the alpha / occlusion tests use D_j, alpha_j at the
    nearest pixel of q (the spec's literal test). support="bilinear": they must
    also hold at all 4 bilinear neighbors of q, so the bilinear sample of I_j
    never mixes in a pixel across an occlusion boundary or silhouette of view j."""
    dev = img_j.device
    H, W = depth_i.shape
    Hj, Wj = depth_j.shape
    uv = pixel_grid(H, W, device=dev, dtype=torch.float64)[mask_i]
    X = backproject(uv, depth_i[mask_i].to(torch.float64), cam_i)
    q, z = project(X, cam_j)
    inside = (z > 0) & (q[:, 0] >= 0) & (q[:, 0] <= Wj - 1) & (q[:, 1] >= 0) & (q[:, 1] <= Hj - 1)
    qn = q.round().long()
    qn[:, 0].clamp_(0, Wj - 1)
    qn[:, 1].clamp_(0, Hj - 1)

    def passes(px):
        a = alpha_j[px[:, 1], px[:, 0]]
        d = depth_j[px[:, 1], px[:, 0]].to(torch.float64)
        return (a >= alpha_threshold) & ((z - d).abs() <= tau_d * z)

    valid = inside & passes(qn)
    if support == "bilinear":
        q0 = torch.floor(q).long()
        for dx in (0, 1):
            for dy in (0, 1):
                nb = q0 + torch.tensor([dx, dy], device=dev)
                nb[:, 0].clamp_(0, Wj - 1)
                nb[:, 1].clamp_(0, Hj - 1)
                valid &= passes(nb)
    elif support != "nearest":
        raise ValueError(f"unknown occlusion_support {support!r}")

    grid = torch.stack([(2 * q[:, 0] + 1) / Wj - 1, (2 * q[:, 1] + 1) / Hj - 1], dim=-1)
    sampled = F.grid_sample(img_j.unsqueeze(0), grid.view(1, 1, -1, 2).to(img_j.dtype),
                            mode="bilinear", padding_mode="border", align_corners=False)[0, :, 0]
    warped = torch.zeros(3, H, W, dtype=img_j.dtype, device=dev)
    warped[:, mask_i] = sampled
    M = torch.zeros(H, W, dtype=torch.bool, device=dev)
    M[mask_i] = valid
    return warped, M


@register
class GeoWarp(Metric):
    name = "geo_warp"
    table = "per_pair"
    values = ("rmse", "lpips", "delta_e")
    identity_baseline = True

    def _geo(self, method: str) -> str:
        return method if self.c["depth_source"] == "method" else REFERENCE

    def applicable(self, subject: Subject, method: str) -> bool:
        geo = self._geo(method)
        return any(subject.has_kind(geo, "depth", s) and subject.has_kind(method, "renders", s)
                   for s in self.c["splits"]["consistency"])

    def _direction(self, subject: Subject, method: str, split: str, i: str, j: str):
        dev = self.ctx.device
        geo = self._geo(method)
        cams, _ = subject.cameras(split)
        thr = self.c["alpha_threshold"]
        a_i = subject.alpha(geo, split, i).to(dev)
        a_j = subject.alpha(geo, split, j).to(dev)
        cand = erode(a_i >= thr, scaled_px(self.c["erode_px"], subject.eval_res))
        n_cand = int(cand.sum())
        if n_cand == 0:
            return None
        img_i = subject.image(method, split, i).to(dev)
        img_j = subject.image(method, split, j).to(dev)
        warped, M = warp_by_depth(
            img_j, subject.depth(geo, split, i).to(dev), subject.depth(geo, split, j).to(dev),
            cand, a_j, cams[i], cams[j], thr, self.c["tau_d"], self.c["occlusion_support"],
        )
        ratio = int(M.sum()) / n_cand
        if int(M.sum()) == 0:
            return {"valid_ratio": 0.0}
        return {
            "valid_ratio": ratio,
            "rmse": rmse(img_i, warped, M),
            "lpips": lpips_masked(img_i, warped, M, self.c["lpips_mask"], dev),
            "delta_e": masked_mean(delta_e_map(img_i, warped), M),
        }

    def compute(self, subject: Subject, method: str) -> list[dict]:
        rows = []
        geo = self._geo(method)
        for split in self.c["splits"]["consistency"]:
            if not (subject.has_kind(geo, "depth", split) and subject.has_kind(method, "renders", split)):
                continue
            cams, order = subject.cameras(split)
            have = set(subject.list_cams(method, split)) & set(subject.list_cams(geo, split, "depth"))
            if split == "orbit":
                ids = [c for c in order if c in have]
                pairs = orbit_pairs(cams, ids, {"short": self.c["orbit_short_step"],
                                                "long": self.c["orbit_long_step"]})
            else:
                ids = [c for c in cams if c in have]
                pairs = discrete_pairs(cams, ids, self.c["short_max_deg"], self.c["long_min_deg"],
                                       self.c["long_max_deg"])
            for i, j, rng, th in pairs:
                fwd = self._direction(subject, method, split, i, j)
                bwd = self._direction(subject, method, split, j, i)
                row = {"split": split, "view_i": i, "view_j": j, "range": rng, "angle_deg": th}
                ratios = [d["valid_ratio"] if d else 0.0 for d in (fwd, bwd)]
                row["valid_ratio"] = sum(ratios) / 2
                if min(ratios) < self.c["min_valid_ratio"]:
                    log.info("geo_warp: excluded %s %s %s (%s, %.1f deg): valid ratios %.3f / %.3f",
                             subject.name, method, (i, j), rng, th, *ratios)
                    row.update({k: math.nan for k in self.values}, excluded=True)
                else:
                    row.update({k: (fwd[k] + bwd[k]) / 2 for k in self.values}, excluded=False)
                rows.append(row)
        return rows
