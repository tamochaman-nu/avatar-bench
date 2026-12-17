"""Camera loading and projection (OpenCV convention: x right, y down, z forward;
R, t map world -> camera: X_cam = R @ X_world + t).

Pixel coordinates: pixel (u, v) = column u, row v, with integer coordinates at
pixel centers (OpenCV convention).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, replace

import numpy as np
import torch


@dataclass(frozen=True)
class Camera:
    id: str
    K: np.ndarray  # (3, 3) float64
    R: np.ndarray  # (3, 3) float64, world -> camera
    t: np.ndarray  # (3,) float64
    width: int
    height: int

    def resized(self, width: int, height: int) -> "Camera":
        """Intrinsics for the image resized to (width, height) with pixel-area
        alignment (torch interpolate align_corners=False / cv2.resize): a
        continuous coordinate x maps to sx * (x + 0.5) - 0.5."""
        sx = width / self.width
        sy = height / self.height
        K = self.K.copy()
        K[0, 0] *= sx
        K[0, 1] *= sx
        K[1, 1] *= sy
        K[0, 2] = sx * (self.K[0, 2] + 0.5) - 0.5
        K[1, 2] = sy * (self.K[1, 2] + 0.5) - 0.5
        return replace(self, K=K, width=width, height=height)

    @property
    def optical_axis_world(self) -> np.ndarray:
        """Unit viewing direction (camera +z) in world coordinates."""
        return self.R.T @ np.array([0.0, 0.0, 1.0])

    @property
    def center_world(self) -> np.ndarray:
        return -self.R.T @ self.t


def load_cameras(path: str) -> tuple[dict[str, Camera], list[str]]:
    """Reads cameras/{split}.json -> ({id: Camera}, order). `order` falls back
    to the listed camera order when absent."""
    with open(path) as f:
        data = json.load(f)
    cams = {}
    for c in data["cams"]:
        cam = Camera(
            id=str(c["id"]),
            K=np.asarray(c["K"], dtype=np.float64).reshape(3, 3),
            R=np.asarray(c["R"], dtype=np.float64).reshape(3, 3),
            t=np.asarray(c["t"], dtype=np.float64).reshape(3),
            width=int(c["width"]),
            height=int(c["height"]),
        )
        cams[cam.id] = cam
    order = [str(i) for i in data.get("order", list(cams.keys()))]
    return cams, order


def save_cameras(path: str, cams: list[Camera], order: list[str] | None = None) -> None:
    data = {
        "cams": [
            {"id": c.id, "K": c.K.tolist(), "R": c.R.tolist(), "t": c.t.tolist(),
             "width": c.width, "height": c.height}
            for c in cams
        ],
        "order": order if order is not None else [c.id for c in cams],
    }
    with open(path, "w") as f:
        json.dump(data, f, indent=1)


def angle_between_axes_deg(a: Camera, b: Camera) -> float:
    cos = float(np.clip(np.dot(a.optical_axis_world, b.optical_axis_world), -1.0, 1.0))
    return float(np.degrees(np.arccos(cos)))


def _cam_tensors(cam: Camera, device, dtype):
    K = torch.as_tensor(cam.K, device=device, dtype=dtype)
    R = torch.as_tensor(cam.R, device=device, dtype=dtype)
    t = torch.as_tensor(cam.t, device=device, dtype=dtype)
    return K, R, t


def pixel_grid(height: int, width: int, device=None, dtype=torch.float64) -> torch.Tensor:
    """(H, W, 2) tensor of (u, v) pixel-center coordinates."""
    v, u = torch.meshgrid(
        torch.arange(height, device=device, dtype=dtype),
        torch.arange(width, device=device, dtype=dtype),
        indexing="ij",
    )
    return torch.stack([u, v], dim=-1)


def backproject(uv: torch.Tensor, z: torch.Tensor, cam: Camera) -> torch.Tensor:
    """uv: (..., 2) pixel coords, z: (...) camera-space z depth -> (..., 3) world points."""
    K, R, t = _cam_tensors(cam, uv.device, uv.dtype)
    ones = torch.ones_like(uv[..., :1])
    pix = torch.cat([uv, ones], dim=-1)
    rays = pix @ torch.linalg.inv(K).T  # (..., 3) with z == 1
    X_cam = rays * z.unsqueeze(-1)
    return (X_cam - t) @ R  # R^T (X_cam - t), row-vector form


def project(X_world: torch.Tensor, cam: Camera) -> tuple[torch.Tensor, torch.Tensor]:
    """X_world: (..., 3) -> (uv (..., 2), z (...)) in `cam`."""
    K, R, t = _cam_tensors(cam, X_world.device, X_world.dtype)
    X_cam = X_world @ R.T + t
    z = X_cam[..., 2]
    pix = X_cam @ K.T
    uv = pix[..., :2] / pix[..., 2:3]
    return uv, z
