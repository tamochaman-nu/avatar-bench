"""Synthetic multi-view scenes in the outputs/{exp}/{subject}/ layout.

A textured sphere over a textured finite ground plane is ray-cast analytically
from every camera, so images, z-depth and alpha are exactly consistent across
views. The texture is a smooth function of the world position (no lighting), so
the appearance is view-independent: warping one view into another with the
true depth reproduces it up to resampling error.

Methods are written by applying a per-view image transform to the reference
renders (identity, per-view color jitter, blur, ...)."""
from __future__ import annotations

import os
import zlib
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F

from bench.io.cameras import Camera, save_cameras
from bench.io.images import save_image

SPHERE_C = np.array([0.0, 0.0, 0.0])
SPHERE_R = 1.0
PLANE_Y = -1.0      # world y is up; ground plane y = PLANE_Y
PLANE_HALF = 2.5


def look_at_camera(cam_id: str, eye, target, width: int, height: int, fov_deg: float = 45.0) -> Camera:
    """OpenCV camera (x right, y down, z forward) at `eye` looking at `target`,
    in a world whose +y is up."""
    eye = np.asarray(eye, dtype=np.float64)
    fwd = np.asarray(target, dtype=np.float64) - eye
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, np.array([0.0, 1.0, 0.0]))
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    R = np.stack([right, down, fwd])  # rows: camera axes in world coords
    t = -R @ eye
    f = 0.5 * height / np.tan(np.radians(fov_deg) / 2)
    K = np.array([[f, 0.0, (width - 1) / 2], [0.0, f, (height - 1) / 2], [0.0, 0.0, 1.0]])
    return Camera(cam_id, K, R, t, width, height)


def orbit_cameras(prefix: str, n: int, radius: float, elev_deg: float, width: int, height: int,
                  start_deg: float = 0.0, span_deg: float = 360.0) -> list[Camera]:
    cams = []
    for i in range(n):
        az = np.radians(start_deg + span_deg * i / n)
        el = np.radians(elev_deg)
        eye = radius * np.array([np.cos(el) * np.sin(az), np.sin(el), np.cos(el) * np.cos(az)])
        cams.append(look_at_camera(f"{prefix}{i:03d}", eye, [0.0, -0.2, 0.0], width, height))
    return cams


def _texture(X: torch.Tensor) -> torch.Tensor:
    """Smooth world-space albedo, (..., 3) -> (..., 3) in [0.1, 0.9]."""
    x, y, z = X[..., 0], X[..., 1], X[..., 2]
    r = 0.5 + 0.4 * torch.sin(2.1 * x + 1.3 * y + 0.3)
    g = 0.5 + 0.4 * torch.sin(1.7 * y - 2.3 * z + 1.1)
    b = 0.5 + 0.4 * torch.sin(1.9 * z + 1.5 * x + 2.0)
    return torch.stack([r, g, b], dim=-1)


def render(cam: Camera) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """-> image (3, H, W) in [0, 1], z-depth (H, W) (0 on background), alpha (H, W)."""
    H, W = cam.height, cam.width
    v, u = torch.meshgrid(torch.arange(H, dtype=torch.float64), torch.arange(W, dtype=torch.float64), indexing="ij")
    pix = torch.stack([u, v, torch.ones_like(u)], dim=-1)
    K_inv = torch.from_numpy(np.linalg.inv(cam.K))
    R = torch.from_numpy(cam.R)
    o = torch.from_numpy(cam.center_world)
    d_cam = pix @ K_inv.T                     # z == 1 in camera space
    d = d_cam @ R                             # world direction (not unit); t_param == z_cam
    inf = torch.full((H, W), float("inf"), dtype=torch.float64)

    # Sphere: |o + s d - c|^2 = r^2
    oc = o - torch.from_numpy(SPHERE_C)
    a = (d * d).sum(-1)
    b = 2 * (d * oc).sum(-1)
    c = (oc * oc).sum() - SPHERE_R ** 2
    disc = b * b - 4 * a * c
    s_sph = (-b - torch.sqrt(disc.clamp_min(0))) / (2 * a)
    s_sph = torch.where((disc >= 0) & (s_sph > 0), s_sph, inf)

    # Plane y = PLANE_Y, finite square
    s_pl = (PLANE_Y - o[1]) / d[..., 1]
    hit = o + s_pl.unsqueeze(-1) * d
    in_sq = (hit[..., 0].abs() <= PLANE_HALF) & (hit[..., 2].abs() <= PLANE_HALF)
    s_pl = torch.where((s_pl > 0) & in_sq, s_pl, inf)

    s = torch.minimum(s_sph, s_pl)
    alpha = torch.isfinite(s)
    s = torch.where(alpha, s, torch.zeros_like(s))
    X = o + s.unsqueeze(-1) * d
    img = torch.where(alpha.unsqueeze(-1), _texture(X), torch.ones_like(X))  # white background
    # The ray parameter equals camera z because d_cam has z == 1.
    return img.permute(2, 0, 1).float(), s.float(), alpha.float()


def textured_plane_image(width: int, height: int) -> torch.Tensor:
    """A full-frame image of the world-space texture (no flat background), for
    optical-flow tests where every pixel has well-defined motion."""
    v, u = torch.meshgrid(torch.arange(height, dtype=torch.float64), torch.arange(width, dtype=torch.float64),
                          indexing="ij")
    X = torch.stack([u / width * 6.0, v / height * 6.0, (u + v) / (width + height) * 3.0], dim=-1)
    return _texture(X).permute(2, 0, 1).float()


Transform = Callable[[torch.Tensor, str], torch.Tensor]


def identity(img: torch.Tensor, cam_id: str) -> torch.Tensor:
    return img


def color_jitter(delta: float, seed: int = 0) -> Transform:
    """Per-view constant RGB offset, uniform in [-delta, delta] per channel."""
    def f(img, cam_id):
        rng = np.random.default_rng(zlib.crc32(f"{seed}:{cam_id}".encode()))
        off = torch.from_numpy(rng.uniform(-delta, delta, size=3).astype(np.float32)).view(3, 1, 1)
        return (img + off).clamp(0, 1)
    return f


def pixel_noise(sigma: float, seed: int = 0) -> Transform:
    """Independent per-view, per-pixel Gaussian noise (view-inconsistent detail)."""
    def f(img, cam_id):
        g = torch.Generator().manual_seed(zlib.crc32(f"noise{seed}:{cam_id}".encode()))
        return (img + sigma * torch.randn(img.shape, generator=g)).clamp(0, 1)
    return f


def compose(*fs: Transform) -> Transform:
    def f(img, cam_id):
        for g in fs:
            img = g(img, cam_id)
        return img
    return f


def gaussian_blur(sigma: float) -> Transform:
    def f(img, cam_id):
        r = int(np.ceil(3 * sigma))
        x = torch.arange(-r, r + 1, dtype=torch.float32)
        k = torch.exp(-x ** 2 / (2 * sigma ** 2))
        k = k / k.sum()
        t = F.pad(img.unsqueeze(0), (r, r, r, r), mode="reflect")
        t = F.conv2d(t, k.view(1, 1, 1, -1).repeat(3, 1, 1, 1), groups=3)
        t = F.conv2d(t, k.view(1, 1, -1, 1).repeat(3, 1, 1, 1), groups=3)
        return t.squeeze(0)
    return f


def make_subject(root: str, exp: str, subject: str, methods: dict[str, Transform] | None = None,
                 width: int = 384, height: int = 288, n_train: int = 12, n_test: int = 8,
                 n_orbit: int = 48, write_targets: tuple[str, ...] = (),
                 method_geometry: tuple[str, ...] = ()) -> str:
    """Writes one subject. `methods`: {name: per-view image transform}.
    Methods in `write_targets` also get targets/ (= their renders), and methods
    in `method_geometry` get their own depth/ and alpha/ (= the reference ones)."""
    methods = methods or {}
    sdir = os.path.join(root, exp, subject)
    splits = {
        "train": orbit_cameras("tr", n_train, 4.0, 20.0, width, height),
        # Test cams: 4 pairs 10 deg apart, pairs 45 deg apart -> short & long pairs.
        "test": [c for k in range(n_test // 2) for c in
                 orbit_cameras(f"te{k}_", 2, 4.0, 25.0, width, height, start_deg=k * 45.0, span_deg=20.0)],
        "orbit": orbit_cameras("or", n_orbit, 4.0, 15.0, width, height),
    }
    os.makedirs(os.path.join(sdir, "cameras"), exist_ok=True)
    for split, cams in splits.items():
        save_cameras(os.path.join(sdir, "cameras", f"{split}.json"), cams)
        for cam in cams:
            img, depth, alpha = render(cam)
            _write(sdir, "reference", split, cam.id, img, depth, alpha)
            if split == "test":
                gdir = os.path.join(sdir, "reference", "gt", "test")
                os.makedirs(gdir, exist_ok=True)
                save_image(img, os.path.join(gdir, f"{cam.id}.png"))
            for name, tf in methods.items():
                out = tf(img, cam.id)
                geo = name in method_geometry
                _write(sdir, name, split, cam.id, out, depth if geo else None, alpha if geo else None)
                if name in write_targets:
                    tdir = os.path.join(sdir, name, "targets", split)
                    os.makedirs(tdir, exist_ok=True)
                    save_image(out, os.path.join(tdir, f"{cam.id}.png"))
    return sdir


def _write(sdir, method, split, cam_id, img, depth=None, alpha=None):
    def path(kind, ext):
        d = os.path.join(sdir, method, kind, split)
        os.makedirs(d, exist_ok=True)
        return os.path.join(d, f"{cam_id}{ext}")
    save_image(img, path("renders", ".png"))
    if depth is not None:
        np.save(path("depth", ".npy"), depth.numpy().astype(np.float32))
    if alpha is not None:
        np.save(path("alpha", ".npy"), alpha.numpy().astype(np.float32))
