---
name: api-contrib
description: "Contributing to the Kokoro-FastAPI Python API: module layout, endpoint gating pattern, test expectations. Use when adding or changing endpoints, services, or inference code."
---

Read [AGENTS.md](../../../AGENTS.md) and [CONTRIBUTING.md](../../../CONTRIBUTING.md) first. They contain the house rules.

# API contributions

## Where things live

Endpoints, in `api/src/routers/`:

| File | Endpoints | Setting |
|---|---|---|
| `openai_compatible.py` | The main API: `/v1/audio/speech`, `/v1/audio/voices`, `/v1/models` | Always on |
| `development.py` | `/dev/captioned_speech` and other `/dev` endpoints | On, except the two rows below |
| `development.py` | `/dev/model`, `/dev/unload`, `/dev/reload` | `allow_dev_unload`, off by default |
| `development.py` | `/dev/dialogue` | `enable_voice_tags`, on by default |
| `ssml.py` | `/dev/ssml` | `enable_ssml`, on by default |
| `tune.py` | `/dev/tune` | `enable_inno_tuner`, off by default |
| `debug.py` | `/debug/*`, details about the host and process | `enable_debug_endpoints`, off by default |
| `elevenlabs_compatible.py`, `cartesia_compatible.py`, `openai_realtime.py` | Websocket TTS for clients of those services | `enable_websocket_tts`, on by default |
| `web_player.py` | `/web` | `enable_web_player`, on by default |

The rest, in `api/src/`:

- `services/tts_service.py`: connects text processing, the model and audio encoding.
- `services/streaming_audio_writer.py`: encodes the audio for each format, and writes the end of the file.
- `inference/`: `kokoro_v1.py` runs the model, `model_manager.py` and `voice_manager.py` manage models and voices.
- `core/config.py`: all settings. An environment variable can override each one.

## Rules for existing code

- Every OpenAI client depends on `openai_compatible.py`. Keep its request and response shapes backward compatible.
- `streaming_audio_writer.py` often broke where two chunks meet and at the end of the file (a click at the end of WAV, a lost last page in OGG). Test a full stream to the end, not only single chunks.
- Load voice files with `weights_only=True` (`core/paths.py`), so that a voice file cannot run code.
- Keep the size limit on the voice cache in `kokoro_v1.py`. It drops the voice that was unused for the longest time.

## Adding an endpoint

1. Add the route to the router that fits. If you create a new router, register it in `api/src/main.py`.
2. Decide if the endpoint needs a setting. There are two cases:
   - It shows or controls the host, the process or the model (unload, introspection, etc.). Add a setting that is `False` by default, to avoid unintentional exposure on shared deployments. Copy `enable_debug_endpoints` or `allow_dev_unload`.
   - It reads tags or markup in the user's text. Add a setting that is `True` by default, so that an operator who accepts untrusted text can turn it off. Copy `enable_voice_tags` or `enable_ssml`.
3. If you add a setting, return a 403 when it is off, and add it to `docs/configuration.md`.
4. Add `api/tests/test_<feature>.py`. Test the endpoint when it is on, when it is off, and when it fails.

## Testing

- `uv run pytest` runs `api/tests/` with coverage. It leaves out the integration tests, which need a running server. Add `-m integration` to run those.
- You do not need a GPU. The tests use a mock model, except `test_real_model.py`. That one runs the real model on the CPU, and is skipped if the model file is not there. If only CUDA or ROCm hardware that you do not have can test a change, say so in the PR.
- Async tests do not need `@pytest.mark.asyncio`, because `pytest.ini` sets `asyncio_mode = auto`.
- Hypothesis (tests with random input) tries 300 examples on your machine. In CI it tries 500, and they are the same on every run. The profiles are in `api/tests/conftest.py`, and the `CI` environment variable picks one.
- Before you stage, run the formatter and the linter:

```bash
uv run --only-group lint ruff format .
uv run --only-group lint ruff check . --fix
```
