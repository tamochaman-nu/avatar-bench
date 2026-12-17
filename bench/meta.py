"""run_meta.json contents and checkpoint hashing."""
from __future__ import annotations

import datetime
import hashlib
import importlib.metadata as md
import json
import os
import platform
import subprocess

import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PACKAGES = ["torch", "torchvision", "numpy", "scipy", "pandas", "lpips", "open_clip_torch", "timm", "clean-fid",
            "art-fid", "insightface", "onnxruntime-gpu", "opencv-python-headless", "scikit-image", "huggingface-hub"]
WEIGHT_EXTS = (".pt", ".pth", ".bin", ".onnx", ".safetensors", ".ckpt", ".pkl")


def _git(*args, cwd=REPO) -> str:
    try:
        return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=True).stdout.strip()
    except Exception:  # noqa: BLE001 - git may be unavailable or the tree not a repo
        return ""


def git_info() -> dict:
    subs = {}
    for line in _git("submodule", "status").splitlines():
        parts = line.strip().split()
        if len(parts) >= 2:
            subs[parts[1]] = parts[0].lstrip("+-U")
    return {"commit": _git("rev-parse", "HEAD"), "dirty": bool(_git("status", "--porcelain", "--untracked-files=no")),
            "submodules": subs}


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def checkpoint_hashes(root: str) -> dict[str, str]:
    """sha256 of every weight file under `root`, cached by (size, mtime)."""
    cache_path = os.path.join(root, ".sha256_cache.json")
    try:
        with open(cache_path) as f:
            cache = json.load(f)
    except (OSError, ValueError):
        cache = {}
    out = {}
    for d, _, files in os.walk(root):
        for f in files:
            if not f.endswith(WEIGHT_EXTS):
                continue
            p = os.path.join(d, f)
            st = os.stat(p)
            key = os.path.relpath(p, root)
            sig = f"{st.st_size}:{int(st.st_mtime)}"
            if cache.get(key, {}).get("sig") != sig:
                cache[key] = {"sig": sig, "sha256": sha256_file(p)}
            out[key] = cache[key]["sha256"]
    try:
        with open(cache_path, "w") as f:
            json.dump(cache, f, indent=1)
    except OSError:
        pass
    return out


def collect_meta(cfg: dict, timings: dict, device: torch.device) -> dict:
    pk = {}
    for p in PACKAGES:
        try:
            pk[p] = md.version(p)
        except md.PackageNotFoundError:
            pk[p] = None
    gpu = None
    if device.type == "cuda":
        prop = torch.cuda.get_device_properties(device)
        gpu = {"name": prop.name, "total_mib": prop.total_memory // 2 ** 20,
               "capability": f"{prop.major}.{prop.minor}", "cuda": torch.version.cuda,
               "cudnn": torch.backends.cudnn.version()}
    return {
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
        "config": cfg,
        "git": git_info(),
        "python": platform.python_version(),
        "packages": pk,
        "device": str(device),
        "gpu": gpu,
        "timings": timings,
        "weights_sha256": checkpoint_hashes(cfg["checkpoints_root"]),
    }
