"""geo_warp の組を画像で見る (診断用)。組ごとに 1 行:
  手法ごとに [ビュー i] [ビュー j を参照の深度で i へ写したもの (有効な画素だけ)] [ΔE2000 の地図 (0-30)]
有効な画素 M は geo_warp と同じ (bench.metrics.geo_warp.warp_by_depth、設定は --config)。M の外接矩形で切り出す。

  docker compose run --rm --entrypoint python metrics diagnostics/geo_warp_pairs.py \
      --config configs/experiments/sample04.yaml --subject sample04 --methods PHOTO2D,SD2D,SD2D-seedvar \
      --pairs Cam4_frame_00002:Cam4_frame_00004,... --out results/sample04/analysis/pairs.jpg
"""
import argparse

import numpy as np
import torch
from PIL import Image, ImageDraw

from bench.config import load_config
from bench.io.dataset import REFERENCE, Subject
from bench.io.images import erode, scaled_px
from bench.metrics.color import delta_e_map
from bench.metrics.geo_warp import warp_by_depth


def to_u8(x):
    return (x.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--subject", required=True)
    p.add_argument("--methods", required=True)
    p.add_argument("--pairs", required=True, help="i:j をカンマで区切る")
    p.add_argument("--split", default="train")
    p.add_argument("--scale", type=int, default=2)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    cfg = load_config(a.config)
    c = cfg["metrics"]["geo_warp"]
    s = Subject(cfg["outputs_root"], cfg["exp"], a.subject, cfg)
    cams, _ = s.cameras(a.split)
    methods = a.methods.split(",")
    rows = []
    for pair in a.pairs.split(","):
        i, j = pair.split(":")
        a_i, a_j = s.alpha(REFERENCE, a.split, i), s.alpha(REFERENCE, a.split, j)
        cand = erode(a_i >= c["alpha_threshold"], scaled_px(c["erode_px"], s.eval_res))
        d_i, d_j = s.depth(REFERENCE, a.split, i), s.depth(REFERENCE, a.split, j)
        tiles = []
        box = None
        for m in methods:
            img_i, img_j = s.image(m, a.split, i), s.image(m, a.split, j)
            warped, M = warp_by_depth(img_j, d_i, d_j, cand, a_j, cams[i], cams[j], c["alpha_threshold"],
                                      c["tau_d"], c["occlusion_support"])
            if box is None:
                ys, xs = torch.nonzero(M, as_tuple=True)
                pad = 6
                box = (max(int(xs.min()) - pad, 0), max(int(ys.min()) - pad, 0),
                       min(int(xs.max()) + pad + 1, M.shape[1]), min(int(ys.max()) + pad + 1, M.shape[0]))
            de = delta_e_map(img_i, warped)
            de_img = (de / 30.0).clamp(0, 1)
            de_rgb = torch.stack([de_img, 1 - (de_img - 0.5).abs() * 2, 1 - de_img])
            white = torch.ones_like(img_i)
            w = torch.where(M, warped, white * 0.85)
            e = torch.where(M, de_rgb, white * 0.85)
            for t in (img_i, w, e):
                tiles.append(to_u8(t)[box[1]:box[3], box[0]:box[2]])
        rows.append((f"{i} <- {j}", tiles))
    h = max(t.shape[0] for _, ts in rows for t in ts)
    w = max(t.shape[1] for _, ts in rows for t in ts)
    sc, lab, head = a.scale, 18, 20
    ncol = 3 * len(methods)
    canvas = Image.new("RGB", (ncol * w * sc, head + len(rows) * (h * sc + lab)), "white")
    dr = ImageDraw.Draw(canvas)
    for k, m in enumerate(methods):
        for q, name in enumerate(("i", "j->i", "dE")):
            dr.text(((3 * k + q) * w * sc + 4, 4), f"{m} {name}", fill="black")
    for r, (title, tiles) in enumerate(rows):
        y = head + r * (h * sc + lab)
        dr.text((4, y + 2), title, fill="black")
        for k, t in enumerate(tiles):
            im = Image.fromarray(t).resize((t.shape[1] * sc, t.shape[0] * sc), Image.NEAREST)
            canvas.paste(im, (k * w * sc, y + lab))
    canvas.save(a.out, quality=92)
    print(a.out, canvas.size)


if __name__ == "__main__":
    main()
