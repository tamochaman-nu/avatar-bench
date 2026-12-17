"""Access to outputs/{exp}/{subject}/ (data convention in README §3), with
everything resized to the evaluation resolution."""
from __future__ import annotations

import os
from functools import lru_cache

import torch

from bench.io.cameras import Camera, load_cameras
from bench.io.images import eval_size, read_image, read_map, resize_image, resize_nearest

REFERENCE = "reference"


class Subject:
    def __init__(self, outputs_root: str, exp: str, subject: str, cfg: dict):
        self.name = subject
        self.dir = os.path.join(outputs_root, exp, subject)
        if not os.path.isdir(self.dir):
            raise FileNotFoundError(self.dir)
        self.eval_res = int(cfg["eval_res"])
        self.resize_mode = cfg["resize_mode"]
        self.depth_is_alpha_normalized = bool(cfg["depth_is_alpha_normalized"])
        self._cams: dict[str, tuple[dict[str, Camera], list[str]]] = {}

    # --- cameras ---------------------------------------------------------
    def has_split(self, split: str) -> bool:
        return os.path.exists(os.path.join(self.dir, "cameras", f"{split}.json"))

    def cameras(self, split: str) -> tuple[dict[str, Camera], list[str]]:
        """Cameras of `split` with intrinsics rescaled to the evaluation size."""
        if split not in self._cams:
            cams, order = load_cameras(os.path.join(self.dir, "cameras", f"{split}.json"))
            cams = {k: c.resized(*self.size(c)) for k, c in cams.items()}
            self._cams[split] = (cams, order)
        return self._cams[split]

    def size(self, cam: Camera) -> tuple[int, int]:
        return eval_size(cam.width, cam.height, self.eval_res, self.resize_mode)

    # --- files -------------------------------------------------------------
    def method_dir(self, method: str) -> str:
        return os.path.join(self.dir, method)

    def path(self, method: str, kind: str, split: str, cam_id: str) -> str:
        ext = ".npy" if kind in ("depth", "alpha") else ".png"
        return os.path.join(self.method_dir(method), kind, split, f"{cam_id}{ext}")

    def has(self, method: str, kind: str, split: str, cam_id: str) -> bool:
        return os.path.exists(self.path(method, kind, split, cam_id))

    def has_kind(self, method: str, kind: str, split: str) -> bool:
        d = os.path.join(self.method_dir(method), kind, split)
        return os.path.isdir(d) and any(os.scandir(d))

    def list_cams(self, method: str, split: str, kind: str = "renders") -> list[str]:
        """Camera ids of `split` (in camera-file order) that have a `kind` file."""
        if not self.has_split(split):
            return []
        cams, order = self.cameras(split)
        ids = order if split == "orbit" else list(cams.keys())
        return [c for c in ids if self.has(method, kind, split, c)]

    # --- data at evaluation resolution ---------------------------------------
    def _target_size(self, split: str, cam_id: str) -> tuple[int, int]:
        cams, _ = self.cameras(split)
        c = cams[cam_id]
        return c.width, c.height

    def image(self, method: str, split: str, cam_id: str, kind: str = "renders") -> torch.Tensor:
        return _load_image(self.path(method, kind, split, cam_id), self._target_size(split, cam_id))

    def alpha(self, method: str, split: str, cam_id: str) -> torch.Tensor:
        return _load_map(self.path(method, "alpha", split, cam_id), self._target_size(split, cam_id)).clamp(0, 1)

    def depth(self, method: str, split: str, cam_id: str) -> torch.Tensor:
        """Camera-space z depth. When the stored depth is an un-normalized
        alpha-blended sum (depth_is_alpha_normalized=False), it is divided by the
        same method's alpha."""
        d = _load_map(self.path(method, "depth", split, cam_id), self._target_size(split, cam_id))
        if not self.depth_is_alpha_normalized:
            a = self.alpha(method, split, cam_id)
            d = torch.where(a > 1e-6, d / a.clamp_min(1e-6), torch.zeros_like(d))
        return d

    def alpha_for(self, method: str, split: str, cam_id: str) -> torch.Tensor:
        """The method's own alpha when it provides one, else the reference alpha
        (2D-only methods keep the reference geometry)."""
        m = method if self.has(method, "alpha", split, cam_id) else REFERENCE
        return self.alpha(m, split, cam_id)


@lru_cache(maxsize=256)
def _load_image(path: str, size_wh: tuple[int, int]) -> torch.Tensor:
    return resize_image(read_image(path), size_wh)


@lru_cache(maxsize=256)
def _load_map(path: str, size_wh: tuple[int, int]) -> torch.Tensor:
    return resize_nearest(read_map(path), size_wh)


def list_subjects(outputs_root: str, exp: str) -> list[str]:
    d = os.path.join(outputs_root, exp)
    return sorted(e.name for e in os.scandir(d) if e.is_dir() and os.path.isdir(os.path.join(e.path, "cameras")))


def list_methods(outputs_root: str, exp: str, subject: str) -> list[str]:
    d = os.path.join(outputs_root, exp, subject)
    return sorted(e.name for e in os.scandir(d)
                  if e.is_dir() and e.name != "cameras" and os.path.isdir(os.path.join(e.path, "renders")))
