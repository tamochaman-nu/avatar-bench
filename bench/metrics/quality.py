"""Masked image-quality measures shared by several metrics. Images are
(3, H, W) in [0, 1]; masks are (H, W) bool."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

_LPIPS = {}


def masked_mean(x: torch.Tensor, mask: torch.Tensor) -> float:
    """Mean of x (H, W) or (C, H, W) over mask pixels (and all channels)."""
    m = mask.to(x.device)
    if x.dim() == 3:
        return float(x[:, m].mean())
    return float(x[m].mean())


def rmse(a: torch.Tensor, b: torch.Tensor, mask: torch.Tensor) -> float:
    return math.sqrt(masked_mean((a - b) ** 2, mask))


def psnr(a: torch.Tensor, b: torch.Tensor, mask: torch.Tensor) -> float:
    mse = masked_mean((a - b) ** 2, mask)
    return float("inf") if mse == 0 else 10.0 * math.log10(1.0 / mse)


def ssim_map(a: torch.Tensor, b: torch.Tensor, window: int = 11, sigma: float = 1.5) -> torch.Tensor:
    """Standard Gaussian-window SSIM (Wang et al. 2004), (H, W) map averaged over
    channels; reflect-padded so the map covers the whole image."""
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    r = window // 2
    g = torch.exp(-(torch.arange(window, dtype=a.dtype, device=a.device) - r) ** 2 / (2 * sigma ** 2))
    g = g / g.sum()
    k = (g[:, None] * g[None, :]).expand(3, 1, window, window)

    def filt(x):
        return F.conv2d(F.pad(x.unsqueeze(0), (r, r, r, r), mode="reflect"), k, groups=3).squeeze(0)

    mu_a, mu_b = filt(a), filt(b)
    saa = filt(a * a) - mu_a ** 2
    sbb = filt(b * b) - mu_b ** 2
    sab = filt(a * b) - mu_a * mu_b
    s = ((2 * mu_a * mu_b + c1) * (2 * sab + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (saa + sbb + c2))
    return s.mean(0)


def get_lpips(device: torch.device, net: str = "vgg"):
    key = (str(device), net)
    if key not in _LPIPS:
        import lpips
        _LPIPS[key] = lpips.LPIPS(net=net, spatial=True, verbose=False).to(device).eval()
    return _LPIPS[key]


@torch.no_grad()
def lpips_masked(a: torch.Tensor, b: torch.Tensor, mask: torch.Tensor, mode: str,
                 device: torch.device) -> float:
    """LPIPS-VGG restricted to `mask`. Both images are zeroed outside the mask
    first (so content outside the mask cannot differ between them).
    spatial_mean: mean of the spatial LPIPS map over the mask.
    mask_zero: mean of the map over the whole image (= non-spatial LPIPS of the
    zero-masked pair, as in StyleRF-style evaluations)."""
    m = mask.to(device)
    a = a.to(device) * m
    b = b.to(device) * m
    d = get_lpips(device)(a.unsqueeze(0) * 2 - 1, b.unsqueeze(0) * 2 - 1)[0, 0]
    if mode == "spatial_mean":
        return float(d[m].mean())
    if mode == "mask_zero":
        return float(d.mean())
    raise ValueError(f"unknown lpips_mask {mode!r}")
