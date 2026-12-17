"""Feature-based per-view metrics: T4 dino_struct, T5 cfsd, T7 arcface, C4 clip_dc.

Texture metrics compare the method output y with the reference render x of the
same view, both composited onto the background given by `bg` using the
reference alpha."""
from __future__ import annotations

import logging
import math
import os

import numpy as np
import torch
import torch.nn.functional as F

from bench.io.cameras import angle_between_axes_deg
from bench.io.dataset import REFERENCE, Subject
from bench.io.images import composite
from bench.metrics.base import Metric, register
from bench.metrics.simple import _texture_views

log = logging.getLogger(__name__)

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def texture_pair(subject: Subject, method: str, split: str, cam: str, bg: str, device):
    a = subject.alpha(REFERENCE, split, cam).to(device)
    x = composite(subject.image(REFERENCE, split, cam).to(device), a, bg)
    y = composite(subject.image(method, split, cam).to(device), a, bg)
    return x, y


def imagenet_norm(img: torch.Tensor) -> torch.Tensor:
    return (img - IMAGENET_MEAN.to(img.device)) / IMAGENET_STD.to(img.device)


# --- T4 ---------------------------------------------------------------------

class DinoKeys:
    """Last-block self-attention keys of DINO ViT (Splice, Tumanyan et al. 2022):
    qkv output hooked, keys of all heads concatenated, CLS token dropped."""

    def __init__(self, device, model_name="dino_vitb8"):
        self.model = torch.hub.load("facebookresearch/dino:main", model_name, trust_repo=True, verbose=False).to(device).eval()
        self.device = device
        self._qkv = None
        self.model.blocks[-1].attn.qkv.register_forward_hook(lambda m, i, o: setattr(self, "_qkv", o))
        self.num_heads = self.model.blocks[-1].attn.num_heads

    @torch.no_grad()
    def keys(self, img: torch.Tensor, size: int) -> torch.Tensor:
        x = F.interpolate(img.unsqueeze(0), size=(size, size), mode="bicubic", align_corners=False,
                          antialias=True).clamp(0, 1)
        self.model(imagenet_norm(x[0]).unsqueeze(0).to(self.device))
        B, N, C3 = self._qkv.shape
        k = self._qkv.reshape(B, N, 3, C3 // 3)[:, :, 1]  # (B, N, heads * head_dim)
        return k[0, 1:]


def self_similarity(keys: torch.Tensor) -> torch.Tensor:
    k = F.normalize(keys, dim=-1)
    return k @ k.T


@register
class DinoStruct(Metric):
    name = "dino_struct"
    table = "per_image"
    values = ("dino_struct",)

    def applicable(self, subject, method):
        return method != REFERENCE

    def compute(self, subject, method):
        dev = self.ctx.device
        net = self.ctx.model(("dino", self.c["model"]), lambda: DinoKeys(dev, self.c["model"]))
        rows = []
        for split, cam in _texture_views(subject, method, self.c["splits"]["texture"]):
            x, y = texture_pair(subject, method, split, cam, self.c["bg"], dev)
            rows.append({"split": split, "view": cam, "dino_struct": dino_struct_distance(net, x, y, self.c)})
        return rows


def dino_struct_distance(net: DinoKeys, x, y, c) -> float:
    d = self_similarity(net.keys(x, c["input_size"])) - self_similarity(net.keys(y, c["input_size"]))
    if c["reduction"] == "mean":
        return float((d ** 2).mean())
    if c["reduction"] == "frobenius":
        return float(torch.linalg.norm(d))
    raise ValueError(f"unknown dino_struct reduction {c['reduction']!r}")


# --- T5 ---------------------------------------------------------------------

_VGG19_RELU_END = {"relu1_1": 2, "relu2_1": 7, "relu3_1": 12, "relu4_1": 21, "relu5_1": 30}


def get_vgg19(ctx, layer):
    def factory():
        from torchvision.models import VGG19_Weights, vgg19
        feats = vgg19(weights=VGG19_Weights.IMAGENET1K_V1, progress=False).features
        return feats[:_VGG19_RELU_END[layer]].to(ctx.device).eval()
    return ctx.model(("vgg19", layer), factory)


@torch.no_grad()
def cfsd_value(net, content: torch.Tensor, stylized: torch.Tensor, chunk: int = 2048) -> float:
    """mean_i KL(S^c_i || S^cs_i), S = row-softmax(F F^T), F = (hw, c) features."""
    fc = net(imagenet_norm(content).unsqueeze(0))[0].flatten(1).T.double()
    fs = net(imagenet_norm(stylized).unsqueeze(0))[0].flatten(1).T.double()
    total = 0.0
    for i in range(0, fc.shape[0], chunk):
        lc = torch.log_softmax(fc[i:i + chunk] @ fc.T, dim=-1)
        ls = torch.log_softmax(fs[i:i + chunk] @ fs.T, dim=-1)
        total += float((lc.exp() * (lc - ls)).sum())
    return total / fc.shape[0]


@register
class CFSD(Metric):
    name = "cfsd"
    table = "per_image"
    values = ("cfsd",)

    def applicable(self, subject, method):
        return method != REFERENCE

    def compute(self, subject, method):
        dev = self.ctx.device
        net = get_vgg19(self.ctx, self.c["layer"])
        rows = []
        for split, cam in _texture_views(subject, method, self.c["splits"]["texture"]):
            x, y = texture_pair(subject, method, split, cam, self.c["bg"], dev)
            rows.append({"split": split, "view": cam, "cfsd": cfsd_value(net, x, y)})
        return rows


# --- T7 ---------------------------------------------------------------------

class ArcFace:
    def __init__(self, device, model, det_size, root):
        import os

        from insightface.app import FaceAnalysis
        use_cuda = device.type == "cuda"
        providers = (["CUDAExecutionProvider", "CPUExecutionProvider"] if use_cuda else ["CPUExecutionProvider"])
        self.app = FaceAnalysis(name=model, root=os.path.abspath(root), providers=providers,
                                allowed_modules=["detection", "recognition"])
        self.app.prepare(ctx_id=0 if use_cuda else -1, det_size=(det_size, det_size))
        self.rec = self.app.models["recognition"]

    @staticmethod
    def to_bgr(img: torch.Tensor) -> np.ndarray:
        return np.ascontiguousarray((img.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).round()
                                    .astype(np.uint8)[:, :, ::-1])

    def detect(self, bgr: np.ndarray):
        faces = self.app.get(bgr)
        if not faces:
            return None
        return max(faces, key=lambda f: float(f.det_score))

    def embed(self, bgr: np.ndarray, kps: np.ndarray) -> np.ndarray:
        from insightface.utils import face_align
        aligned = face_align.norm_crop(bgr, landmark=kps, image_size=112)
        e = self.rec.get_feat(aligned).reshape(-1)
        return e / np.linalg.norm(e)


def arcface_similarity(net: ArcFace, x: torch.Tensor, y: torch.Tensor):
    """-> (cos or None if no face in x, face detected in y)."""
    bx, by = net.to_bgr(x), net.to_bgr(y)
    fx = net.detect(bx)
    found_y = net.detect(by) is not None
    if fx is None:
        return None, found_y
    return float(np.dot(net.embed(bx, fx.kps), net.embed(by, fx.kps))), found_y


@register
class ArcFaceSim(Metric):
    """Both images are aligned with the reference's landmarks (same view, so the
    face is assumed to stay in place; this breaks for shape-changing methods)."""
    name = "arcface"
    table = "per_image"
    values = ("arcface_cos", "method_face_detected")

    def applicable(self, subject, method):
        return method != REFERENCE

    def compute(self, subject, method):
        dev = self.ctx.device
        net = self.ctx.model("arcface", lambda: ArcFace(dev, self.c["model"], self.c["det_size"],
                                                        os.path.join(self.ctx.cfg["checkpoints_root"], "insightface")))
        rows, skipped = [], 0
        for split, cam in _texture_views(subject, method, self.c["splits"]["texture"]):
            x, y = texture_pair(subject, method, split, cam, self.c["bg"], dev)
            cos, found = arcface_similarity(net, x, y)
            if cos is None:
                skipped += 1
            rows.append({"split": split, "view": cam, "arcface_cos": math.nan if cos is None else cos,
                         "method_face_detected": float(found), "reference_face_detected": cos is not None})
        if skipped:
            log.info("arcface: %s/%s: no face in %d/%d reference views (skipped)",
                     subject.name, method, skipped, len(rows))
        return rows


# --- C4 ---------------------------------------------------------------------

class ClipEncoder:
    def __init__(self, device, model, pretrained):
        import open_clip
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(model, pretrained=pretrained,
                                                                               device=device)
        self.model.eval()
        self.device = device

    @torch.no_grad()
    def encode(self, img: torch.Tensor) -> torch.Tensor:
        from PIL import Image
        pil = Image.fromarray((img.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8))
        e = self.model.encode_image(self.preprocess(pil).unsqueeze(0).to(self.device))[0].float()
        return F.normalize(e, dim=-1)


@register
class ClipDC(Metric):
    """standard: d_t = C(e_t) - C(o_t) (normalized embeddings), score per frame
    pair = cos(d_t, d_{t+1}).
    in2n_paper: cos(C(e_t) - C(o_t), C(e_{t+1}) - C(e_t)), the expression printed
    in the Instruct-NeRF2NeRF paper (computed as a cosine, like the standard one)."""
    name = "clip_dc"
    table = "per_pair"
    values = ("clip_dc",)

    def applicable(self, subject, method):
        return method != REFERENCE and subject.has_kind(method, "renders", "orbit")

    def compute(self, subject, method):
        dev = self.ctx.device
        net = self.ctx.model(("clip", self.c["model"], self.c["pretrained"]),
                             lambda: ClipEncoder(dev, self.c["model"], self.c["pretrained"]))
        cams, order = subject.cameras("orbit")
        have = set(subject.list_cams(method, "orbit")) & set(subject.list_cams(REFERENCE, "orbit"))
        ids = [o for o in order if o in have]
        emb = {}
        for t in ids:
            x, y = texture_pair(subject, method, "orbit", t, self.c["bg"], dev)
            emb[t] = (net.encode(y), net.encode(x))  # (e_t, o_t)
        rows = []
        for a, b in zip(ids, ids[1:]):
            (ea, oa), (eb, ob) = emb[a], emb[b]
            if self.c["variant"] == "standard":
                v = F.cosine_similarity(ea - oa, eb - ob, dim=0)
            elif self.c["variant"] == "in2n_paper":
                v = F.cosine_similarity(ea - oa, eb - ea, dim=0)
            else:
                raise ValueError(f"unknown clip_dc variant {self.c['variant']!r}")
            rows.append({"split": "orbit", "view_i": a, "view_j": b, "range": "short",
                         "angle_deg": angle_between_axes_deg(cams[a], cams[b]), "clip_dc": float(v)})
        return rows
