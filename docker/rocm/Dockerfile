# syntax=docker/dockerfile:1

ARG ROCM_VERSION=6.4.4

###############################################################################
# Builder: everything heavy and throwaway happens here. Only /app/.venv and
# /opt/python are copied into the final image, so build tools, the Arch rocblas
# package, the MIOpen .deb downloads and the replaced rocblas library never
# end up in a shipped layer.
###############################################################################
FROM rocm/dev-ubuntu-24.04:${ROCM_VERSION} AS builder
ARG ROCM_VERSION
ARG ROCBLAS_VERSION=6.4.4-1
# Japanese support requires the UniDic dictionary (~526MB on disk) for fugashi/MeCab.
# Keep true. Setting false silently breaks ja generation.
ARG INCLUDE_JAPANESE=true
# Set to 1 to pre-compile .pyc files: faster first start, larger image.
ARG UV_COMPILE_BYTECODE=1

ENV DEBIAN_FRONTEND=noninteractive \
    ROCM_VERSION=${ROCM_VERSION} \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=${UV_COMPILE_BYTECODE} \
    UV_PYTHON_INSTALL_DIR=/opt/python \
    UV_PYTHON_PREFERENCE=only-managed

# Build-time-only tools
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        git \
        g++ \
        wget \
        zstd \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.14.0@sha256:63f073253f2826c7776cfd6072c08003422c4ada0ed87c7edc734ad2358f2c7f /uv /uvx /usr/local/bin/

WORKDIR /app
COPY pyproject.toml uv.lock ./

# Running as root, so the cache mount path matches uv's real cache dir and the
# cache never lands in a layer.
# `uv sync` installs the project itself in editable mode, and setuptools requires
# api/src to exist (the real source is copied in the runtime stage), hence the mkdir.
RUN --mount=type=cache,target=/root/.cache/uv \
    uv venv --python 3.12 && \
    uv sync --frozen --no-dev --extra rocm --no-install-project

RUN --mount=type=bind,source=docker/scripts/install_unidic.sh,target=/tmp/install_unidic.sh \
    if [ "$INCLUDE_JAPANESE" = "true" ]; then \
        sh /tmp/install_unidic.sh; \
    fi

# MIOpen kernel DBs (shape files). The script is bind-mounted, not copied, so
# it leaves nothing behind. GFX_ARCH is intentionally unset: the script then
# installs its full default arch list.
RUN --mount=type=bind,source=docker/rocm/kdb_install.sh,target=/tmp/kdb_install.sh \
    bash /tmp/kdb_install.sh

# Support older GFX arch: swap torch's rocblas library for the Arch build.
# Extract into a temp dir and delete it in the same layer.
RUN set -eux; \
    tmp="$(mktemp -d)"; \
    wget -q "https://archive.archlinux.org/packages/r/rocblas/rocblas-${ROCBLAS_VERSION}-x86_64.pkg.tar.zst" \
        -O "$tmp/rocblas.pkg.tar.zst"; \
    tar --zstd -xf "$tmp/rocblas.pkg.tar.zst" -C "$tmp"; \
    rocblas_dir=/app/.venv/lib/python3.12/site-packages/torch/lib/rocblas; \
    rm -rf "$rocblas_dir/library"; \
    mv "$tmp/opt/rocm/lib/rocblas/library" "$rocblas_dir/"; \
    rm -rf "$tmp"

###############################################################################
# Runtime
###############################################################################
FROM rocm/dev-ubuntu-24.04:${ROCM_VERSION} AS runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PHONEMIZER_ESPEAK_PATH=/usr/bin \
    PHONEMIZER_ESPEAK_DATA=/usr/share/espeak-ng-data \
    ESPEAK_DATA_PATH=/usr/share/espeak-ng-data \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app:/app/api \
    PATH="/app/.venv/bin:$PATH"

# Runtime packages only. curl is kept for container healthchecks
# Also: non-root user, app dirs, and pre-created MIOpen cache dirs so named-volume
# mounts inherit appuser ownership (otherwise Docker creates them as root:root and
# MIOpen running as uid 1001 can't write to them on first run).
RUN apt-get update && apt-get install -y --no-install-recommends \
        espeak-ng \
        espeak-ng-data \
        rocrand \
        libsndfile1 \
        curl \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /usr/share/espeak-ng-data \
    && ln -s /usr/lib/*/espeak-ng-data/* /usr/share/espeak-ng-data/ \
    && useradd -m -u 1001 appuser \
    && mkdir -p /app/api/src/models/v1_0 \
                /home/appuser/.config/miopen \
                /home/appuser/.cache/miopen \
    && chown -R appuser:appuser /app /home/appuser

# The managed Python the venv points to + the finished venv
COPY --from=builder /opt/python /opt/python
COPY --from=builder --chown=appuser:appuser /app/.venv /app/.venv

USER appuser
WORKDIR /app

# download_model.py re-downloads via entrypoint
COPY --chown=appuser:appuser docker/scripts/download_model.py ./download_model.py
# local model bakes here so the download no-ops
COPY --chown=appuser:appuser api/src/models ./api/src/models
ARG DOWNLOAD_MODEL=true
RUN if [ "$DOWNLOAD_MODEL" = "true" ]; then \
        .venv/bin/python download_model.py --output api/src/models/v1_0; \
    fi

# model already baked above
COPY --exclude=src/models --chown=appuser:appuser api ./api
COPY --chown=appuser:appuser web ./web
COPY --chown=appuser:appuser VERSION ./VERSION
COPY --chown=appuser:appuser --chmod=755 docker/scripts/ ./
COPY --chown=appuser:appuser docker/rocm/warmup_miopen.py /app/docker/rocm/warmup_miopen.py

# MIOPEN_FIND_MODE=2 (FAST): reuse the on-disk find DB when present, fall back
# to immediate-mode heuristics otherwise. Cheap default that avoids the 5-60s
# per-shape kernel search on first hit. See docker/rocm/warmup_miopen.py to
# pre-populate the cache for best-case latency. Override at runtime to redo
# the search (e.g. MIOPEN_FIND_MODE=3 + MIOPEN_FIND_ENFORCE=3).
ENV USE_GPU=true \
    DOWNLOAD_MODEL=true \
    DEVICE="gpu" \
    MIOPEN_FIND_MODE=2

# Run FastAPI server through entrypoint.sh
CMD ["./entrypoint.sh"]