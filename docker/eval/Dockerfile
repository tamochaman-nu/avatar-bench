# Evaluation image for avatar-bench.
# PyTorch 2.7 / CUDA 12.8 wheels cover Turing (sm_75, Quadro RTX 8000) through
# Blackwell (sm_120, RTX 5070 Ti). The devel variant is needed to compile
# insightface's Cython extension.
FROM pytorch/pytorch:2.7.1-cuda12.8-cudnn9-devel

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        git libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY docker/eval/requirements.txt /tmp/requirements.txt
RUN python -m pip install -r /tmp/requirements.txt
# art-fid declares the deprecated `sklearn` PyPI package (which refuses to
# install) as a dependency; its real dependencies are already installed above
# (scikit-learn, scipy, torch, torchvision, tqdm, pillow).
RUN python -m pip install --no-deps art-fid

WORKDIR /workspace
ENV PYTHONPATH=/workspace
ENTRYPOINT ["python", "-m", "bench.cli"]
CMD ["--help"]
