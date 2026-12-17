"""checkpoints/MANIFEST.md: source URL and sha256 of every pretrained weight.

Weights are downloaded on first use into checkpoints/ (TORCH_HOME, HF_HOME,
HOME, insightface/, clean_fid/, art_fid/). `bench manifest` hashes whatever is
present and maps each file to its known source."""
from __future__ import annotations

import os

from bench.meta import checkpoint_hashes

# (path substring, source, license / terms)
SOURCES = [
    ("vgg16-397923af.pth", "https://download.pytorch.org/models/vgg16-397923af.pth (LPIPS backbone)", "BSD-3 (torchvision)"),
    ("vgg19-dcbb9e9d.pth", "https://download.pytorch.org/models/vgg19-dcbb9e9d.pth (CFSD)", "BSD-3 (torchvision)"),
    ("alexnet-owt-7be5be79.pth", "https://download.pytorch.org/models/alexnet-owt-7be5be79.pth (art-fid LPIPS content distance)", "BSD-3 (torchvision)"),
    ("raft_large_C_T_SKHT_V2", "https://download.pytorch.org/models/raft_large_C_T_SKHT_V2-ff5fadd5.pth", "BSD-3 (torchvision)"),
    ("dino_vitbase8_pretrain.pth", "https://dl.fbaipublicfiles.com/dino/dino_vitbase8_pretrain/dino_vitbase8_pretrain.pth", "Apache-2.0"),
    ("open_clip", "Hugging Face timm/vit_large_patch14_clip_224.openai (open_clip ViT-L-14 'openai')", "MIT (OpenAI CLIP)"),
    ("ViT-L-14.pt", "https://openaipublic.azureedge.net/clip/models/b8cca3fd41ae0c99ba7e8951adf17d267cdb84cd88be6f7c2e0eca1737a03836/ViT-L-14.pt (OpenAI CLIP, loaded by CSD)", "MIT"),
    ("CSD-ViT-L", "Hugging Face tomg-group-umd/CSD-ViT-L @5bc26a6fb0487f3f00a2a7313135103a005b1b67 pytorch_model.bin", "CC-BY-4.0 (model card)"),
    ("inception-2015-12-05.pt", "https://nvlabs-fi-cdn.nvidia.com/stylegan2-ada-pytorch/pretrained/metrics/inception-2015-12-05.pt (clean-fid)", "see clean-fid / StyleGAN2-ADA"),
    ("art_inception.pth", "https://huggingface.co/matthias-wright/art_inception/resolve/main/art_inception.pth (art-fid)", "Apache-2.0 (art-fid)"),
    ("buffalo_l", "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip", "NON-COMMERCIAL research only (insightface models)"),
]


def write_manifest(root: str) -> str:
    hashes = checkpoint_hashes(root)
    lines = [
        "# Pretrained weights",
        "",
        "Downloaded on first use into this directory (not tracked by git). Regenerate",
        "this file with `docker compose run --rm metrics manifest` after a run.",
        "",
        "| file | source | license / terms | sha256 |",
        "|---|---|---|---|",
    ]
    for path, sha in sorted(hashes.items()):
        src, lic = next(((s, l) for k, s, l in SOURCES if k in path), ("(unknown)", ""))
        lines.append(f"| `{path}` | {src} | {lic} | `{sha}` |")
    if not hashes:
        lines.append("| (none downloaded yet) | | | |")
    out = os.path.join(root, "MANIFEST.md")
    with open(out, "w") as f:
        f.write("\n".join(lines) + "\n")
    return out
