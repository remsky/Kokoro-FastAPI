# TTS API test client image.
#
# A portable validator that drives a running OpenAI-compatible TTS server
# over its HTTP API and asserts the responses meet a documented contract:
# format-correct audio bytes, sensible streaming, valid phonemes, coherent
# word timestamps, and (for transcription tests) intelligible speech.
#
# Test code is NOT baked in. Mount the suite at /tests/integration and the
# entrypoint discovers it. This lets the image stay stable while suites
# iterate. Currently driven from api/tests/integration in this repo.
#
# Whisper weights ARE baked in (~470MB) so CI never depends on Hugging Face
# at test time.

FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/test-client/.venv \
    WHISPER_MODEL=/opt/whisper/small

# libsndfile1 is required by `soundfile` for decoding flac/ogg/wav formats.
# faster-whisper's own pyav dependency handles mp3/opus/aac. curl fetches
# the prebaked Whisper weights.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libsndfile1 curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.14.0@sha256:63f073253f2826c7776cfd6072c08003422c4ada0ed87c7edc734ad2358f2c7f /uv /uvx /usr/local/bin/

# Pre-fetch Whisper weights before lockfile COPY so dep changes don't re-download 470MB
RUN mkdir -p /opt/whisper/small \
    && curl -fSL https://github.com/remsky/Kokoro-FastAPI/releases/download/v0.1.4/faster-whisper-small-ct2.tar.gz \
       | tar -xz -C /opt/whisper/small

WORKDIR /opt/test-client
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-install-project

# Put the venv bin first so `pytest` resolves to the locked one.
ENV PATH="/opt/test-client/.venv/bin:$PATH"

WORKDIR /tests
COPY pytest.ini /tests/pytest.ini
ENTRYPOINT ["pytest", "-m", "integration", "-v", "--tb=short", "-s"]
CMD ["integration/"]
