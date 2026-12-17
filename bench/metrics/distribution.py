"""Style-strength metrics against anime reference sets:
T1 fid_kid (pooled per method), T2 csd (per image, shared prototypes),
T3 artfid (pooled per method, reference-image methods only)."""
from __future__ import annotations

import hashlib
import logging
import os
import shutil
import sys
import tempfile

import numpy as np
import torch

from bench.io.dataset import REFERENCE, Subject
from bench.io.images import IMAGE_EXTS, save_image
from bench.metrics.base import Metric, register
from bench.metrics.features import texture_pair
from bench.metrics.simple import _texture_views

log = logging.getLogger(__name__)

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def list_images(d: str) -> list[str]:
    if not os.path.isdir(d):
        return []
    return sorted(os.path.join(d, f) for f in os.listdir(d) if f.lower().endswith(IMAGE_EXTS))


def files_digest(files: list[str]) -> str:
    h = hashlib.sha256()
    for f in files:
        st = os.stat(f)
        h.update(f"{os.path.basename(f)}:{st.st_size}:{int(st.st_mtime)}".encode())
    return h.hexdigest()[:16]


def write_texture_images(subjects: list[Subject], method: str, splits, bg: str, device, out_dir: str
                         ) -> list[str]:
    """Writes every evaluated view of `method` (composited onto bg with the
    reference alpha) as {subject}__{split}__{cam}.png. With method=reference
    the reference renders are written (content images for ArtFID)."""
    os.makedirs(out_dir, exist_ok=True)
    paths = []
    for s in subjects:
        for split, cam in _texture_views(s, method, splits):
            x, y = texture_pair(s, method, split, cam, bg, device)
            p = os.path.join(out_dir, f"{s.name}__{split}__{cam}.png")
            save_image(y, p)
            paths.append(p)
    return paths


# --- T1 -----------------------------------------------------------------------

def clean_inception(ctx, mode: str):
    """clean-fid's torchscript Inception (what fid.build_feature_extractor builds),
    but with its weights kept under checkpoints/ instead of /tmp."""
    if mode not in ("clean", "legacy_tensorflow"):
        raise ValueError(f"unsupported clean-fid mode {mode!r}")

    def factory():
        from cleanfid.inception_torchscript import InceptionV3W
        path = os.path.join(ctx.cfg["checkpoints_root"], "clean_fid")
        os.makedirs(path, exist_ok=True)
        m = InceptionV3W(path, download=True, resize_inside=(mode == "legacy_tensorflow")).to(ctx.device).eval()
        return lambda x: m(x)
    return ctx.model(("clean_inception", mode), factory)


def clean_features(ctx, files: list[str], mode: str, cache_path: str | None = None) -> np.ndarray:
    """clean-fid Inception features of `files` (cached as .npy keyed by file digest)."""
    if cache_path and os.path.exists(cache_path):
        return np.load(cache_path)
    from cleanfid import fid
    feats = fid.get_files_features(files, model=clean_inception(ctx, mode), num_workers=0, batch_size=32,
                                   device=ctx.device, mode=mode, description="clean-fid", verbose=False)
    if cache_path:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        np.save(cache_path, feats)
    return feats


def fid_from_features(a: np.ndarray, b: np.ndarray) -> float:
    from cleanfid import fid
    return float(fid.frechet_distance(a.mean(0), np.cov(a, rowvar=False), b.mean(0), np.cov(b, rowvar=False)))


def kid_from_features(a: np.ndarray, b: np.ndarray, subset_size: int, num_subsets: int, seed: int
                      ) -> tuple[float, float]:
    """Unbiased MMD^2 with the cubic polynomial kernel k(x, y) = (x.y / d + 1)^3
    (Binkowski et al. 2018), over `num_subsets` random subsets of size
    `subset_size` from each set. Returns (mean, std) over subsets."""
    rng = np.random.default_rng(seed)
    d = a.shape[1]
    m = subset_size
    vals = []
    for _ in range(num_subsets):
        x = a[rng.choice(len(a), m, replace=False)].astype(np.float64)
        y = b[rng.choice(len(b), m, replace=False)].astype(np.float64)
        kxx = (x @ x.T / d + 1) ** 3
        kyy = (y @ y.T / d + 1) ** 3
        kxy = (x @ y.T / d + 1) ** 3
        mmd = ((kxx.sum() - np.trace(kxx)) / (m * (m - 1)) + (kyy.sum() - np.trace(kyy)) / (m * (m - 1))
               - 2 * kxy.mean())
        vals.append(mmd)
    return float(np.mean(vals)), float(np.std(vals))


@register
class FidKid(Metric):
    name = "fid_kid"
    table = "pooled"
    pooled = True
    values = ("fid", "kid_x1e3_mean", "kid_x1e3_std")

    def _ref_features(self, ref_set: str) -> np.ndarray | None:
        files = list_images(os.path.join(self.ctx.cfg["data_root"], "anime_ref", ref_set))
        if not files:
            log.warning("fid_kid: no images in anime_ref/%s, skipped", ref_set)
            return None
        cache = os.path.join(self.ctx.cfg["results_root"], "_shared", "clean_fid",
                             f"{ref_set}_{self.c['mode']}_{files_digest(files)}.npy")
        return clean_features(self.ctx, files, self.c["mode"], cache)

    def compute_pooled(self, subjects, method):
        with tempfile.TemporaryDirectory() as tmp:
            files = write_texture_images(subjects, method, self.c["splits"]["texture"], self.c["bg"],
                                         self.ctx.device, tmp)
            if len(files) < 2:
                return []
            feats = clean_features(self.ctx, files, self.c["mode"])
        rows = []
        for ref_set in self.ctx.cfg["anime_ref_sets"]:
            ref = self._ref_features(ref_set)
            if ref is None:
                continue
            n = min(len(feats), len(ref))
            subset = min(self.c["kid_max_subset"], n // 2)
            kid_m, kid_s = kid_from_features(feats, ref, subset, self.c["kid_num_subsets"], self.c["seed"])
            rows.append({"ref_set": ref_set, "n_images": len(feats), "n_ref": len(ref), "kid_subset_size": subset,
                         "fid": fid_from_features(feats, ref), "kid_x1e3_mean": kid_m * 1e3,
                         "kid_x1e3_std": kid_s * 1e3})
        return rows


# --- T2 -----------------------------------------------------------------------

class CSDModel:
    """learn2phoenix/CSD ViT-L (third_party/CSD, CLIP from third_party/CLIP) with
    the official weights (Hugging Face tomg-group-umd/CSD-ViT-L) and the
    official evaluation preprocessing (CSD/loss_utils.py transforms_branch0)."""

    HF_REPO = "tomg-group-umd/CSD-ViT-L"
    HF_REVISION = "5bc26a6fb0487f3f00a2a7313135103a005b1b67"

    def __init__(self, device):
        from huggingface_hub import hf_hub_download
        csd_root = os.path.join(_REPO, "third_party", "CSD")
        clip_root = os.path.join(_REPO, "third_party", "CLIP")
        saved = list(sys.path)
        sys.path[:0] = [csd_root, clip_root]
        try:
            from CSD.loss_utils import transforms_branch0
            from CSD.model import CSD_CLIP
            from CSD.utils import convert_state_dict
        finally:
            sys.path[:] = saved
        self.preprocess = transforms_branch0
        model = CSD_CLIP("vit_large", "default")
        path = hf_hub_download(self.HF_REPO, "pytorch_model.bin", revision=self.HF_REVISION)
        # The checkpoint also pickles its training args (argparse.Namespace holding
        # numpy scalars); allow exactly those globals instead of disabling
        # weights_only. Under numpy 2 `scalar` lives in numpy._core, so it is
        # registered under the name it was pickled with.
        import argparse

        from numpy._core.multiarray import scalar
        allowed = [(scalar, "numpy.core.multiarray.scalar"), np.dtype, argparse.Namespace] + \
            [type(np.dtype(t)) for t in ("float64", "float32", "int64", "int32")]
        with torch.serialization.safe_globals(allowed):
            sd = torch.load(path, map_location="cpu", weights_only=True)
        sd = convert_state_dict(sd.get("model_state_dict", sd))
        missing, unexpected = model.load_state_dict(sd, strict=False)
        if missing:
            raise RuntimeError(f"CSD weights missing keys: {missing[:5]}... ({len(missing)})")
        if unexpected:
            log.warning("CSD: unexpected keys ignored: %s", unexpected[:5])
        self.model = model.to(device).eval()
        self.device = device

    @torch.no_grad()
    def embed_pil(self, images) -> torch.Tensor:
        x = torch.stack([self.preprocess(im.convert("RGB")) for im in images]).to(self.device)
        _, _, style = self.model(x)
        return style.float()  # already L2-normalized by CSD_CLIP.forward

    def embed_tensor(self, img: torch.Tensor) -> torch.Tensor:
        from PIL import Image
        arr = (img.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
        return self.embed_pil([Image.fromarray(arr)])[0]

    def embed_files(self, files: list[str], batch: int = 32) -> torch.Tensor:
        from PIL import Image
        out = []
        for i in range(0, len(files), batch):
            out.append(self.embed_pil([Image.open(f) for f in files[i:i + batch]]))
        return torch.cat(out)


def prototype(emb: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.normalize(torch.nn.functional.normalize(emb, dim=-1).mean(0), dim=0)


@register
class CSD(Metric):
    """Per image: cos(f(x), p_set) for each anime reference set's prototype, and
    for reference-image methods (style_ref_methods) the mean cos to their own
    style_refs (csd_ref). Raw values are for relative comparison only."""
    name = "csd"
    table = "per_image"

    def __init__(self, ctx):
        super().__init__(ctx)
        self.values = tuple(f"csd_{s}" for s in ctx.cfg["anime_ref_sets"]) + ("csd_ref",)

    def applicable(self, subject, method):
        return method != REFERENCE

    def _net(self):
        return self.ctx.model("csd", lambda: CSDModel(self.ctx.device))

    def _proto(self, name: str, files: list[str]) -> torch.Tensor:
        def make():
            cache = os.path.join(self.ctx.cfg["results_root"], "_shared", "csd", f"{name}_{files_digest(files)}.pt")
            if os.path.exists(cache):
                return torch.load(cache).to(self.ctx.device)
            emb = self._net().embed_files(files)
            os.makedirs(os.path.dirname(cache), exist_ok=True)
            torch.save(emb.cpu(), cache)
            return emb
        return self.ctx.model(("csd_emb", name), make)

    def compute(self, subject, method):
        dev = self.ctx.device
        net = self._net()
        protos = {}
        for s in self.ctx.cfg["anime_ref_sets"]:
            files = list_images(os.path.join(self.ctx.cfg["data_root"], "anime_ref", s))
            if files:
                protos[s] = prototype(self._proto(f"anime_ref_{s}", files))
        style_emb = None
        if method in self.ctx.cfg["style_ref_methods"]:
            files = list_images(os.path.join(self.ctx.cfg["data_root"], "style_refs"))
            if files:
                style_emb = torch.nn.functional.normalize(self._proto("style_refs", files), dim=-1)
        rows = []
        for split, cam in _texture_views(subject, method, self.c["splits"]["texture"]):
            _, y = texture_pair(subject, method, split, cam, self.c["bg"], dev)
            f = net.embed_tensor(y)
            row = {"split": split, "view": cam}
            for s in self.ctx.cfg["anime_ref_sets"]:
                row[f"csd_{s}"] = float(f @ protos[s]) if s in protos else float("nan")
            row["csd_ref"] = float((style_emb @ f).mean()) if style_emb is not None else float("nan")
            rows.append(row)
        return rows


# --- T3 -----------------------------------------------------------------------

def _patch_art_fid_downloads(ckpt_root: str):
    """art-fid downloads its art-Inception / LPIPS weights to the system temp dir
    by default; keep them under checkpoints/art_fid instead."""
    import functools

    import art_fid.utils as afu
    if not getattr(afu.download, "_bench_patched", False):
        orig = afu.download
        patched = functools.partial(orig, ckpt_dir=ckpt_root)
        patched._bench_patched = True
        afu.download = patched


@register
class ArtFID(Metric):
    """ArtFID (Wright & Ommer 2022) via the `art-fid` package: (1 + LPIPS content
    distance) * (1 + FID to the style images). Only for style_ref_methods, with
    data/style_refs as the style set. Content and stylized images are copied to
    temporary directories under identical file names so they pair up."""
    name = "artfid"
    table = "pooled"
    pooled = True
    values = ("artfid", "fid_style", "content_dist")

    def applicable(self, subject, method):
        return method in self.ctx.cfg["style_ref_methods"]

    def compute_pooled(self, subjects, method):
        style_dir = os.path.join(self.ctx.cfg["data_root"], "style_refs")
        if not list_images(style_dir):
            log.warning("artfid: no images in %s, skipped", style_dir)
            return []
        _patch_art_fid_downloads(self.ctx.cfg["checkpoints_root"])
        from art_fid import art_fid as af
        dev = "cuda" if self.ctx.device.type == "cuda" else "cpu"
        bs = self.c["batch_size"]
        with tempfile.TemporaryDirectory() as tmp:
            sty = os.path.join(tmp, "stylized")
            con = os.path.join(tmp, "content")
            files = write_texture_images(subjects, method, self.c["splits"]["texture"], self.c["bg"],
                                         self.ctx.device, sty)
            write_texture_images(subjects, REFERENCE, self.c["splits"]["texture"], self.c["bg"],
                                 self.ctx.device, con)
            # Keep only views both sides have (reference composited with its own alpha).
            for f in os.listdir(con):
                if not os.path.exists(os.path.join(sty, f)):
                    os.remove(os.path.join(con, f))
            if self.c["mode"] == "art_fid_inf":
                fid_value = af.compute_fid_infinity(sty, style_dir, bs, dev, num_workers=0)
            elif self.c["mode"] == "art_fid":
                fid_value = af.compute_fid(sty, style_dir, bs, dev, num_workers=0)
            else:
                raise ValueError(f"unknown artfid mode {self.c['mode']!r}")
            content = af.compute_content_distance(sty, con, bs, self.c["content_metric"], dev, num_workers=0)
        fid_value, content = float(fid_value), float(content)
        return [{"ref_set": "style_refs", "n_images": len(files), "fid_style": fid_value,
                 "content_dist": content, "artfid": (content + 1) * (fid_value + 1)}]
