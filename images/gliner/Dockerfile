# syntax=docker/dockerfile:1
# kgp/gliner: Python 3.12, PyTorch (CUDA 12.6 build), GLiNER, spaCy and coreferee,
# plus the contract library. Dependencies only: stacks/gliner is mounted at run time.
#
# Build from the repository root, because the contract is copied in:
#   docker build -t kgp/gliner:0.1.0 -f images/gliner/Dockerfile .
# images/gliner/Dockerfile.dockerignore keeps that context to two directories.
#
# Base: the Docker official python:3.12-slim, Debian 13, Python 3.12.16, pinned
# to its index digest.
FROM python:3.12-slim@sha256:df5f432ededef71dda688441d1e57f631b2427541ac6cce5cf65da41745d3f76

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DEFAULT_TIMEOUT=60 \
    HF_HOME=/hf_cache \
    HF_HUB_DISABLE_TELEMETRY=1 \
    HF_HUB_DISABLE_XET=1 \
    TOKENIZERS_PARALLELISM=false

# HF_HUB_DISABLE_XET: Hugging Face's chunked downloader stalled on a slow link
# (1.2 GB fetched, 67 MB written, in four minutes); the plain CDN path ran at
# 3.8 MB/s. warmup.py sets it too, so this only covers ad-hoc downloads.

# PyTorch 2.14.1 from the CUDA 12.6 index: the newest wheel with kernels for Pascal
# (sm_61, the GTX 1070). From 2.15 on, only CUDA 13.2 and 13.4 wheels are published,
# and those start at Turing (sm_75). A CUDA build also runs on CPU, so one image
# serves `--gpus all` and no GPU at all.
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126

# Every other package, pinned (requirements.txt lists the whole closure).
COPY images/gliner/requirements.txt /opt/kgp/requirements.txt
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --no-deps -r /opt/kgp/requirements.txt

# coreferee's English model and the spaCy pipeline it runs with. coreferee installs
# its weights with `python -m coreferee install en`, which pip-installs a zip from
# the master branch of its repository: unpinned. The zip is a file in git, so it is
# pinned here to a commit and to its SHA-256. Neither package has a cache setting:
# both are Python packages in site-packages, so they are baked into the image.
# en_core_web_sm 3.8.0 is inside the 3.8.0-3.8.11 range coreferee 1.5.0 declares
# for its sm_3_8_0 model (coreferee/lang/en/config.cfg).
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install \
    "https://github.com/richardpaulhudson/coreferee/raw/588bdb47b02ce7d0edf9a7880e91e272d296ac85/models/coreferee_model_en.zip#sha256=2051bb27b40c6b047c7a985fa9cc0de44d058b2c271db8d5c02898fff447a2a5" \
    "https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl#sha256=1932429db727d4bff3deed6b34cfc05df17794f4a52eeb26cf8928f7c1a0fb85"

# The contract library: stdlib only, so it goes in without dependencies.
COPY contract/ /opt/kgp/contract/
RUN pip install --no-deps /opt/kgp/contract \
    && python -m compileall -q /opt/kgp/contract/kgp_contract

# The model cache: the named volume kgp_hf_cache is mounted here. A job runs as
# the caller's user id (`--user`), so the directory is writable by everyone, and
# a new volume takes that mode from this directory. HOME is /tmp for the same
# reason: an arbitrary user id has no home directory of its own. It is set here,
# last: during the build HOME must stay /root, where the pip cache mount lives.
ENV HOME=/tmp
RUN mkdir -p /hf_cache && chmod 1777 /hf_cache

WORKDIR /
CMD ["python", "--version"]
