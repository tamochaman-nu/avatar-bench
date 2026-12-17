"""Metrics without pretrained weights beyond LPIPS-VGG:
C5 bake_residual, T6 delta_e_lowpass, T8 sharpness, T9 nvs_quality."""
from __future__ import annotations

import cv2
import numpy as np
import torch

from bench.io.dataset import REFERENCE, Subject
from bench.io.images import composite, erode, scaled_px
from bench.metrics.base import Metric, register
from bench.metrics.color import delta_e_map
from bench.metrics.filters import gaussian_blur
from bench.metrics.quality import lpips_masked, masked_mean, psnr, ssim_map


def _texture_views(subject: Subject, method: str, splits) -> list[tuple[str, str]]:
    """(split, cam) pairs where both the method and the reference rendered the view."""
    out = []
    for split in splits:
        ref = set(subject.list_cams(REFERENCE, split))
        out += [(split, c) for c in subject.list_cams(method, split) if c in ref]
    return out


def _fg_mask(subject: Subject, split: str, cam: str, thr: float, erode_px: int, device) -> torch.Tensor:
    a = subject.alpha(REFERENCE, split, cam).to(device)
    return erode(a >= thr, scaled_px(erode_px, subject.eval_res))


def _pair_quality(a, b, mask, lpips_mode, device) -> dict:
    return {
        "psnr": psnr(a, b, mask),
        "ssim": masked_mean(ssim_map(a, b), mask),
        "lpips": lpips_masked(a, b, mask, lpips_mode, device),
    }


@register
class BakeResidual(Metric):
    """C5. Render vs. its own 2D-translation targets (train: the supervision;
    test: independently translated held-out views), alpha-masked."""
    name = "bake_residual"
    table = "per_image"
    values = ("psnr", "ssim", "lpips")

    def applicable(self, subject, method):
        return method != REFERENCE and any(subject.has_kind(method, "targets", s) for s in ("train", "test"))

    def compute(self, subject, method):
        dev = self.ctx.device
        rows = []
        for split in ("train", "test"):
            for cam in subject.list_cams(method, split, "targets"):
                if not subject.has(method, "renders", split, cam):
                    continue
                render = subject.image(method, split, cam).to(dev)
                target = subject.image(method, split, cam, kind="targets").to(dev)
                mask = subject.alpha_for(method, split, cam).to(dev) >= self.c["alpha_threshold"]
                if not mask.any():
                    continue
                rows.append({"split": split, "view": cam,
                             **_pair_quality(render, target, mask, self.c["lpips_mask"], dev)})
        return rows


@register
class DeltaELowpass(Metric):
    """T6. CIEDE2000 between Gaussian-smoothed (sigma = 8 px at 512) reference and
    method images inside the eroded reference foreground; unsmoothed ΔE as a
    reference value."""
    name = "delta_e_lowpass"
    table = "per_image"
    values = ("delta_e_lowpass", "delta_e_raw")

    def applicable(self, subject, method):
        return method != REFERENCE

    def compute(self, subject, method):
        dev = self.ctx.device
        sigma = self.c["sigma_px_at_512"] * subject.eval_res / 512.0
        rows = []
        for split, cam in _texture_views(subject, method, self.c["splits"]["texture"]):
            a = subject.alpha(REFERENCE, split, cam).to(dev)
            x = composite(subject.image(REFERENCE, split, cam).to(dev), a, self.c["bg"])
            y = composite(subject.image(method, split, cam).to(dev), a, self.c["bg"])
            mask = _fg_mask(subject, split, cam, self.c["alpha_threshold"], self.c["erode_px"], dev)
            if not mask.any():
                continue
            rows.append({
                "split": split, "view": cam,
                "delta_e_lowpass": masked_mean(delta_e_map(gaussian_blur(x, sigma), gaussian_blur(y, sigma)), mask),
                "delta_e_raw": masked_mean(delta_e_map(x, y), mask),
            })
        return rows


def laplacian_variance(img: torch.Tensor, mask: torch.Tensor) -> float:
    """Variance of cv2.Laplacian(ksize=3, CV_64F) of the [0, 255] float
    grayscale image over mask pixels."""
    rgb = (img.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255.0).astype(np.float64)
    gray = cv2.cvtColor(rgb.astype(np.float32), cv2.COLOR_RGB2GRAY).astype(np.float64)
    lap = cv2.Laplacian(gray, cv2.CV_64F, ksize=3)
    return float(lap[mask.cpu().numpy()].var())


@register
class Sharpness(Metric):
    """T8. Laplacian variance in the eroded reference foreground, and its ratio
    to the reference render of the same view."""
    name = "sharpness"
    table = "per_image"
    values = ("lap_var", "ratio_to_reference")

    def compute(self, subject, method):
        dev = self.ctx.device
        rows = []
        for split, cam in _texture_views(subject, method, self.c["splits"]["texture"]):
            a = subject.alpha(REFERENCE, split, cam).to(dev)
            mask = _fg_mask(subject, split, cam, self.c["alpha_threshold"], self.c["erode_px"], dev)
            if not mask.any():
                continue
            v = laplacian_variance(composite(subject.image(method, split, cam).to(dev), a, self.c["bg"]), mask)
            r = laplacian_variance(composite(subject.image(REFERENCE, split, cam).to(dev), a, self.c["bg"]), mask)
            rows.append({"split": split, "view": cam, "lap_var": v,
                         "ratio_to_reference": v / r if r > 0 else float("nan")})
        return rows


@register
class NVSQuality(Metric):
    """T9. Novel-view quality of the photoreal 3DGS: reference/renders/test vs
    reference/gt/test, alpha-masked. Computed once per subject (method=reference)."""
    name = "nvs_quality"
    table = "per_image"
    values = ("psnr", "ssim", "lpips")
    reference_only = True

    def applicable(self, subject, method):
        return method == REFERENCE and subject.has_kind(REFERENCE, "gt", "test")

    def compute(self, subject, method):
        dev = self.ctx.device
        rows = []
        for cam in subject.list_cams(REFERENCE, "test", "gt"):
            if not subject.has(REFERENCE, "renders", "test", cam):
                continue
            render = subject.image(REFERENCE, "test", cam).to(dev)
            gt = subject.image(REFERENCE, "test", cam, kind="gt").to(dev)
            mask = subject.alpha(REFERENCE, "test", cam).to(dev) >= self.c["alpha_threshold"]
            if not mask.any():
                continue
            rows.append({"split": "test", "view": cam, **_pair_quality(render, gt, mask, self.c["lpips_mask"], dev)})
        return rows
