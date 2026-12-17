"""Image / depth / alpha I/O, resizing to the evaluation resolution, and masks."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp", ".bmp")


def read_image(path: str) -> torch.Tensor:
    """sRGB 8-bit PNG -> (3, H, W) float32 in [0, 1]. Alpha channels are dropped
    (masks come from alpha/*.npy, not from the PNG)."""
    arr = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


def save_image(img: torch.Tensor, path: str) -> None:
    arr = (img.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)
    Image.fromarray(arr).save(path)


def read_map(path: str) -> torch.Tensor:
    """float32 H x W .npy (depth or alpha) -> (H, W) float32 tensor."""
    arr = np.load(path).astype(np.float32)
    if arr.ndim == 3:
        arr = arr.squeeze()
    return torch.from_numpy(arr)


def eval_size(width: int, height: int, eval_res: int, resize_mode: str = "short_side") -> tuple[int, int]:
    """Target (width, height) at the evaluation resolution.
    short_side: shorter side == eval_res (aspect kept); long_side: longer side ==
    eval_res; square: eval_res x eval_res (aspect not kept)."""
    if resize_mode == "square":
        return eval_res, eval_res
    if resize_mode == "short_side":
        s = eval_res / min(width, height)
    elif resize_mode == "long_side":
        s = eval_res / max(width, height)
    else:
        raise ValueError(f"unknown resize_mode {resize_mode!r}")
    return max(1, int(round(width * s))), max(1, int(round(height * s)))


def resize_image(img: torch.Tensor, size_wh: tuple[int, int]) -> torch.Tensor:
    """(C, H, W) -> (C, h, w), bilinear with antialiasing."""
    w, h = size_wh
    if img.shape[-2:] == (h, w):
        return img
    return F.interpolate(img.unsqueeze(0), size=(h, w), mode="bilinear",
                         align_corners=False, antialias=True).squeeze(0).clamp(0, 1)


def resize_nearest(x: torch.Tensor, size_wh: tuple[int, int]) -> torch.Tensor:
    """(H, W) -> (h, w), nearest neighbor (depth / alpha)."""
    w, h = size_wh
    if x.shape[-2:] == (h, w):
        return x
    return F.interpolate(x[None, None], size=(h, w), mode="nearest-exact").squeeze(0).squeeze(0)


def erode(mask: torch.Tensor, px: int) -> torch.Tensor:
    """Binary erosion of an (H, W) bool mask by a (2px+1)^2 square; pixels
    outside the image count as background."""
    if px <= 0:
        return mask
    inv = (~mask).float()[None, None]
    inv = F.pad(inv, (px, px, px, px), value=1.0)
    grown = F.max_pool2d(inv, kernel_size=2 * px + 1, stride=1)
    return grown.squeeze(0).squeeze(0) < 0.5


def scaled_px(px_at_256: float, eval_res: int) -> int:
    """A pixel distance specified at eval_res=256, scaled to `eval_res`."""
    return int(round(px_at_256 * eval_res / 256.0))


def composite(img: torch.Tensor, alpha: torch.Tensor, bg: str) -> torch.Tensor:
    """bg='white': img * alpha + (1 - alpha); bg='none': img unchanged."""
    if bg == "none" or alpha is None:
        return img
    if bg != "white":
        raise ValueError(f"unknown bg {bg!r}")
    a = alpha.to(img.dtype).clamp(0, 1).unsqueeze(0)
    return img * a + (1.0 - a)
