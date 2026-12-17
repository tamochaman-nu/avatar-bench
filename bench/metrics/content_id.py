"""Content and identity preservation added for the thesis (chapter 5):

T10 `clip_c`  (CLIP-C, as in DiffStyle3D / CLIPGaussian): cosine similarity of the
    L2-normalized CLIP image embeddings of the method output and the reference
    render of the same view. Same encoder as C4 clip_dc (shared model instance).

T11 `style_id` (identity similarity of the stylized face). Unlike T7 arcface,
    which aligns both images with the *reference* landmarks, every image is
    aligned with its *own* detected landmarks, so a method that moves or reshapes
    the face is not penalized for misalignment. Per view:
      id_sim        cos(E(method, own landmarks), E(reference, own landmarks)).
                    If no face is found in the method output, the reference
                    landmarks are used instead (counted in method_face_detected = 0).
      id_proto      cos(E(method), p_ref), p_ref = normalized mean of the
                    reference embeddings over all views of the subject (the
                    person's identity, less sensitive to the pose of one view).
      id_cons       cos(E(method), p_method), p_method = normalized mean of the
                    method's own embeddings over the subject's views: how stable
                    the stylized identity is across views.
    Views without a face in the reference are skipped (NaN)."""
from __future__ import annotations

import logging
import math
import os

import numpy as np
import torch.nn.functional as F

from bench.io.dataset import REFERENCE
from bench.metrics.base import Metric, register
from bench.metrics.features import ArcFace, ClipEncoder, texture_pair
from bench.metrics.simple import _texture_views

log = logging.getLogger(__name__)


@register
class ClipC(Metric):
    name = "clip_c"
    table = "per_image"
    values = ("clip_c",)

    def applicable(self, subject, method):
        return method != REFERENCE

    def compute(self, subject, method):
        dev = self.ctx.device
        net = self.ctx.model(("clip", self.c["model"], self.c["pretrained"]),
                             lambda: ClipEncoder(dev, self.c["model"], self.c["pretrained"]))
        rows = []
        for split, cam in _texture_views(subject, method, self.c["splits"]["texture"]):
            x, y = texture_pair(subject, method, split, cam, self.c["bg"], dev)
            rows.append({"split": split, "view": cam,
                         "clip_c": float(F.cosine_similarity(net.encode(y), net.encode(x), dim=0))})
        return rows


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v)


@register
class StyleID(Metric):
    name = "style_id"
    table = "per_image"
    values = ("id_sim", "id_proto", "id_cons", "method_face_detected")

    def applicable(self, subject, method):
        return method != REFERENCE

    def compute(self, subject, method):
        dev = self.ctx.device
        # Same detector/recognizer as T7 (shared model instance when the settings match).
        key = "arcface" if (self.c["model"], self.c["det_size"]) == tuple(self.ctx.mcfg("arcface")[k] for k in
                                                                         ("model", "det_size")) else ("arcface", self.c["model"], self.c["det_size"])
        net = self.ctx.model(key, lambda: ArcFace(dev, self.c["model"], self.c["det_size"],
                                                        os.path.join(self.ctx.cfg["checkpoints_root"], "insightface")))
        views = []
        for split, cam in _texture_views(subject, method, self.c["splits"]["texture"]):
            x, y = texture_pair(subject, method, split, cam, self.c["bg"], dev)
            bx, by = net.to_bgr(x), net.to_bgr(y)
            fx, fy = net.detect(bx), net.detect(by)
            if fx is None:
                views.append((split, cam, None, None, fy is not None))
                continue
            ex = net.embed(bx, fx.kps)
            ey = net.embed(by, (fy if fy is not None else fx).kps)
            views.append((split, cam, ex, ey, fy is not None))
        ref = [v[2] for v in views if v[2] is not None]
        if not ref:
            log.info("style_id: %s/%s: no face in any reference view", subject.name, method)
            return [{"split": s, "view": c, "id_sim": math.nan, "id_proto": math.nan, "id_cons": math.nan,
                     "method_face_detected": float(d)} for s, c, _, _, d in views]
        p_ref = _unit(np.mean(ref, axis=0))
        p_m = _unit(np.mean([v[3] for v in views if v[3] is not None], axis=0))
        rows, skipped = [], 0
        for s, c, ex, ey, d in views:
            if ex is None:
                skipped += 1
                rows.append({"split": s, "view": c, "id_sim": math.nan, "id_proto": math.nan, "id_cons": math.nan,
                             "method_face_detected": float(d)})
                continue
            rows.append({"split": s, "view": c, "id_sim": float(np.dot(ex, ey)), "id_proto": float(np.dot(ey, p_ref)),
                         "id_cons": float(np.dot(ey, p_m)), "method_face_detected": float(d)})
        if skipped:
            log.info("style_id: %s/%s: no face in %d/%d reference views (skipped)",
                     subject.name, method, skipped, len(rows))
        return rows
