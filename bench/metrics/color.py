"""sRGB -> CIELAB (D65) and CIEDE2000, vectorized in torch."""
from __future__ import annotations

import math

import torch

# Same constants as scikit-image (skimage.color.xyz_from_rgb, D65 2-degree white).
_RGB2XYZ = torch.tensor([
    [0.412453, 0.357580, 0.180423],
    [0.212671, 0.715160, 0.072169],
    [0.019334, 0.119193, 0.950227],
], dtype=torch.float64)
_WHITE_D65 = torch.tensor([0.95047, 1.0, 1.08883], dtype=torch.float64)


def srgb_to_lab(img: torch.Tensor) -> torch.Tensor:
    """(3, H, W) sRGB in [0, 1] -> (3, H, W) L*a*b* (D65), float64."""
    x = img.to(torch.float64).clamp(0, 1)
    lin = torch.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
    xyz = torch.einsum("ij,jhw->ihw", _RGB2XYZ.to(x.device), lin)
    xyz = xyz / _WHITE_D65.to(x.device).view(3, 1, 1)
    eps = (6.0 / 29.0) ** 3
    f = torch.where(xyz > eps, xyz.clamp_min(eps) ** (1.0 / 3.0), xyz / (3 * (6.0 / 29.0) ** 2) + 4.0 / 29.0)
    L = 116.0 * f[1] - 16.0
    a = 500.0 * (f[0] - f[1])
    b = 200.0 * (f[1] - f[2])
    return torch.stack([L, a, b])


def ciede2000(lab1: torch.Tensor, lab2: torch.Tensor) -> torch.Tensor:
    """CIEDE2000 (kL = kC = kH = 1) between (3, ...) Lab tensors -> (...)."""
    L1, a1, b1 = lab1
    L2, a2, b2 = lab2
    C1 = torch.sqrt(a1 ** 2 + b1 ** 2)
    C2 = torch.sqrt(a2 ** 2 + b2 ** 2)
    Cbar = (C1 + C2) / 2
    G = 0.5 * (1 - torch.sqrt(Cbar ** 7 / (Cbar ** 7 + 25.0 ** 7)))
    a1p = (1 + G) * a1
    a2p = (1 + G) * a2
    C1p = torch.sqrt(a1p ** 2 + b1 ** 2)
    C2p = torch.sqrt(a2p ** 2 + b2 ** 2)
    h1p = torch.remainder(torch.atan2(b1, a1p), 2 * math.pi)
    h2p = torch.remainder(torch.atan2(b2, a2p), 2 * math.pi)
    zero = (C1p * C2p) == 0

    dLp = L2 - L1
    dCp = C2p - C1p
    dh = h2p - h1p
    dh = torch.where(dh > math.pi, dh - 2 * math.pi, dh)
    dh = torch.where(dh < -math.pi, dh + 2 * math.pi, dh)
    dh = torch.where(zero, torch.zeros_like(dh), dh)
    dHp = 2 * torch.sqrt(C1p * C2p) * torch.sin(dh / 2)

    Lbarp = (L1 + L2) / 2
    Cbarp = (C1p + C2p) / 2
    hsum = h1p + h2p
    habs = (h1p - h2p).abs()
    hbarp = torch.where(habs <= math.pi, hsum / 2,
                        torch.where(hsum < 2 * math.pi, (hsum + 2 * math.pi) / 2, (hsum - 2 * math.pi) / 2))
    hbarp = torch.where(zero, hsum, hbarp)

    T = (1 - 0.17 * torch.cos(hbarp - math.radians(30)) + 0.24 * torch.cos(2 * hbarp)
         + 0.32 * torch.cos(3 * hbarp + math.radians(6)) - 0.20 * torch.cos(4 * hbarp - math.radians(63)))
    dtheta = math.radians(30) * torch.exp(-(((torch.rad2deg(hbarp) - 275) / 25) ** 2))
    Rc = 2 * torch.sqrt(Cbarp ** 7 / (Cbarp ** 7 + 25.0 ** 7))
    Sl = 1 + 0.015 * (Lbarp - 50) ** 2 / torch.sqrt(20 + (Lbarp - 50) ** 2)
    Sc = 1 + 0.045 * Cbarp
    Sh = 1 + 0.015 * Cbarp * T
    Rt = -torch.sin(2 * dtheta) * Rc
    return torch.sqrt((dLp / Sl) ** 2 + (dCp / Sc) ** 2 + (dHp / Sh) ** 2
                      + Rt * (dCp / Sc) * (dHp / Sh))


def delta_e_map(img1: torch.Tensor, img2: torch.Tensor) -> torch.Tensor:
    """(3, H, W) sRGB pair -> (H, W) CIEDE2000."""
    return ciede2000(srgb_to_lab(img1), srgb_to_lab(img2))
