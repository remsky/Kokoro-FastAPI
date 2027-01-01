# Configuration

*Last updated: 2026-08-11*

## Docker Compose

Compose files are in `docker/cpu`, `docker/gpu`, `docker/rocm`. Run `docker compose up` from inside one.

### image vs build

`build:` is active, `image:` is commented out:

```yaml
services:
  kokoro-tts:
    # image: ghcr.io/remsky/kokoro-fastapi-gpu:${VERSION:-latest}
    build:
      context: ../..
      dockerfile: docker/gpu/Dockerfile.optimized
```

`build:` compiles from your checkout. Use it if you're changing anything under `api/`.

For the published image, uncomment `image:` and comment out `build:`. `VERSION` defaults to `latest`, or set the full tag (`v` included, same as `docker-bake.hcl`):

```bash
VERSION=v0.8.0 docker compose up
```

That `VERSION` comes from `docker/gpu/.env`, not the repo root (compose reads it next to the compose file). Separate from the app `.env` below.

No checkout needed? Skip compose, use `docker run` (see README).

### Volume mounts shadow the image

```yaml
volumes:
  - ../../api:/app/api
  - ../../web:/app/web
```

Gets you edits without a rebuild. Also means `/app/api/src/models` is your host dir, not the baked one, hence `DOWNLOAD_MODEL=true` in the compose env. `docker run` needs neither, nothing shadows the baked model.

Drop the mounts for the image as published. Keeping them with `image:` runs published deps against local source.

GPU file sets `user: "1001:1001"` to match `appuser`. On Linux, write failures to the mounts are usually host ownership.

## Setting variables

Compose `environment:` block:

```yaml
environment:
  - API_LOG_LEVEL=WARNING
  - DEFAULT_VOICE=bf_emma
```

Or the command line:

```bash
docker run --env API_LOG_LEVEL=WARNING -p 8880:8880 ghcr.io/remsky/kokoro-fastapi-cpu:latest
```

A `.env` at the repo root works, picked up by:

```yaml
env_file:
  - path: ../../.env
    required: false
```

`required: false` so a fresh clone still starts without one.

`environment:` beats `env_file`. `PYTHONPATH`, `DOWNLOAD_MODEL`, `API_LOG_LEVEL`, and `USE_GPU` (GPU/ROCm) are pinned there, so setting those in `.env` does nothing. Edit the compose file instead.

Names are the field names from `api/src/core/config.py`, uppercased. Unrecognized keys in `.env` are ignored. Three rows below are process-only: read outside the settings object, so they work as env vars but not from `.env`.

## Reference

**API**

| Variable | Default | |
|---|---|---|
| `HOST` | `0.0.0.0` | Bind address, `::` for IPv6-only or dual-stack |
| `PORT` | `8880` | Bind port |
| `API_TITLE` | `Kokoro TTS API` | OpenAPI title |
| `API_DESCRIPTION` | `API for text-to-speech generation using Kokoro` | OpenAPI description |
| `API_VERSION` | from `VERSION` | OpenAPI version string |
| `API_LOG_LEVEL` | `DEBUG` | loguru level, see Logging below (process-only) |
| `WEB_CONCURRENCY` | `1` | uvicorn worker processes. Inference is synchronous, so one process serves requests one at a time; each extra worker loads its own model copy (process-only) |

**Model & device**

| Variable | Default | |
|---|---|---|
| `USE_GPU` | `true` | Use GPU if one is available |
| `DEVICE_TYPE` | auto | Force `cuda`, `mps`, or `cpu` |
| `MODEL_DIR` | `/app/api/src/models` | Where model weights live, container path |
| `VOICES_DIR` | `/app/api/src/voices/v1_0` | Where voice packs live, container path |
| `MODEL_REPO_ID` | `hexgrad/Kokoro-82M` | Repo passed to Kokoro, picks the G2P version. Weights only load from `MODEL_DIR` |
| `DOWNLOAD_MODEL` | `true` | Fetch weights at image build and container start (process-only) |
| `HF_HUB_OFFLINE` / `HF_HUB_DISABLE_TELEMETRY` | unset | Either one skips the startup GET of each model's `config.json` on HF Hub, logs if it changed upstream |

**Voices**

| Variable | Default | |
|---|---|---|
| `DEFAULT_VOICE` | `af_heart` | Voice used when a request omits one, preselected in the web player, warms the model at startup |
| `DEFAULT_VOICE_CODE` | unset | Override the language code normally taken from the voice name's first letter. Applies to every speaker, so a `[voice:]` dialogue mixing languages is forced onto this one |
| `VOICE_WEIGHT_NORMALIZATION` | `true` | Rescale combined voice weights to sum to 1 |
| `ALLOW_LOCAL_VOICE_SAVING` | `false` | Let combined voices be downloaded (`/v1/audio/voices/combine`) and tuned voices be saved into `VOICES_DIR` (`/dev/tune` `save_voice`) |
| `ENABLE_VOICE_TAGS` | `true` | Kill switch for `[voice:]` parsing and `/dev/dialogue` |
| `ENABLE_WEBSOCKET_TTS` | `true` | Kill switch for the ElevenLabs, Cartesia and OpenAI Realtime compatible websocket routes |

**Text processing**

| Variable | Default | |
|---|---|---|
| `TARGET_MIN_TOKENS` | `175` | Chunker aims for at least this many tokens |
| `TARGET_MAX_TOKENS` | `250` | Chunker aims for at most this many |
| `ABSOLUTE_MAX_TOKENS` | `450` | Hard ceiling per chunk, model limit is 510 |
| `ENABLE_SSML` | `true` | Kill switch for SSML translation, the `/dev/ssml` routes and `ssml: true` on the speech endpoints will 403 when off |
| `SSML_MAX_DEPTH` | `10` | Deepest SSML nesting translated, past it is a 400 |
| `MAX_PAUSE_DURATION_S` | `60.0` | Ceiling for a single `[pause:Ns]` tag or SSML `<break>`, longer values are clamped |
| `MAX_TOTAL_PAUSE_S` | `300.0` | Ceiling for total pause silence per request, over it is a 400 |
| `UNSPOKEN_INPUT_PAUSE_S` | `0.3` | Seconds of silence returned for input with nothing to speak (`...`, `*`, whitespace, emoji with `remove_emoji`, bare voice tags), like OpenAI. `0` returns an empty stream / 400 instead. Empty input is always a 400. Websockets send it once, only when a whole context has nothing to speak (whitespace-only contexts stay empty) |
| `MAX_INPUT_LENGTH` | `1000000` | Ceiling for characters of text per request, over it is a 400 |
| `MAX_REQUEST_BODY_MB` | `32` | Ceiling for a request body in MB, checked while it arrives so an oversized upload is refused with a 413 before it is parsed or spooled. Room for `MAX_INPUT_LENGTH` text in escaped JSON and a `/dev/tune` reference clip |
| `ADVANCED_TEXT_NORMALIZATION` | `true` | Master switch for number/URL/email expansion before phonemizing; English and Brazilian Portuguese, per-request fields in [Text normalization](#text-normalization) |

**Audio**

| Variable | Default | |
|---|---|---|
| `DEFAULT_VOLUME_MULTIPLIER` | `1.0` | Global gain applied to generated audio |
| `SPEED_MODE` | `model` | How `speed` is applied. `model` has Kokoro pace the speech itself; `stretch` generates at 1.0x and uses a persistent ffmpeg `atempo` filter to change tempo while preserving pitch. `stretch` also scales `[pause:]` and SSML `<break>` lengths by the speed. Audio quality can vary by voice and speed; compare modes by listening before choosing one for a deployment |
| `NORMALIZE_AUDIO` | `false` | Opt in to streaming loudness adjustment across voices. Uses dynamic gain with a noise gate and peak limiter; adds about 240 ms of filter lookahead at 24 kHz. Applies with either speed mode, including 1.0x |
| `GAP_TRIM_MS` | `1` | Base trim from each streaming chunk end |
| `DYNAMIC_GAP_TRIM_PADDING_MS` | `410` | Padding added back for dynamic gap trim |
| `DYNAMIC_GAP_TRIM_PADDING_CHAR_MULTIPLIER` | `{".": 1, "!": 0.9, "?": 1, ",": 0.8}` | Per-punctuation scaling of that padding, dict-valued so set it in `.env` rather than a shell |
| `ENABLE_WATERMARK` | `false` | Add an AudioSeal watermark to all generated speech, see [Watermark](#watermark). The server won't start if the weights are missing or altered |
| `WATERMARK_MESSAGE` | `4B46` | 16-bit ID in the watermark, as 4 hex digits. Empty picks a random one at each start and logs it |
| `WATERMARK_STRENGTH` | `1.0` | Watermark loudness, `0.75` to `1.5`. Lower is quieter but harder to detect |
| `WATERMARK_BATCHING` | `true` | CUDA only. `false` saves ~300 MiB of VRAM on long text, but watermarking is slower |

**Web player & CORS**

| Variable | Default | |
|---|---|---|
| `ENABLE_WEB_PLAYER` | `true` | Serve the browser UI |
| `WEB_PLAYER_PATH` | `web` | Static file root for it |
| `CORS_ENABLED` | `true` | Send CORS headers |
| `CORS_ORIGINS` | `["*"]` | Allowed origins, narrow this if the port is reachable beyond localhost. Also applies to browser connections on the websocket routes |

**Access**

| Variable | Default | |
|---|---|---|
| `API_KEYS` | `[]` | JSON list of accepted keys, e.g. `["key-one","key-two"]`. When set, the API and websocket routes answer 401 without one. `/health`, `/v1/test` and the docs stay open. The web player still loads but sends no key, so its requests 401. See API Keys in the README |

**Temp files**

| Variable | Default | |
|---|---|---|
| `TEMP_FILE_DIR` | `api/temp_files` | Where `return_download_link` files are written |
| `MAX_TEMP_DIR_SIZE_MB` | `2048` | Prune temp files past this total |
| `MAX_TEMP_DIR_AGE_HOURS` | `1` | Prune temp files older than this |
| `MAX_TEMP_DIR_COUNT` | `3` | Keep at most this many temp files |

**Hardware**

| Variable | Default | |
|---|---|---|
| `ENABLE_MIOPEN` | `false` | Keep MIOpen enabled on ROCm. Off by default because MIOpen compiles a kernel per tensor shape, which negatively impacts performance as Kokoro hits it every request |

**Operational routes**

| Variable | Default | |
|---|---|---|
| `ENABLE_DEBUG_ENDPOINTS` | `false` | Expose `/debug/*` host and process introspection |
| `ALLOW_DEV_UNLOAD` | `false` | Expose `/dev/model`, `POST /dev/unload`, and `POST /dev/reload` |
| `ENABLE_INNO_TUNER` | `false` | Expose `POST /dev/tune`, see [inno-tune.md](inno-tune.md) |
| `MODEL_AUTO_UNLOAD_TIMEOUT_SECONDS` | `0.0` | Idle seconds before auto-unload; `0` disables auto-unload |

## Watermark

`ENABLE_WATERMARK=true` adds an [AudioSeal](https://github.com/facebookresearch/audioseal) watermark to each chunk of speech. Silent pauses are left alone, and very short clips (under half a second) are harder to detect.

To check a WAV file, with `pip install audioseal scipy`:

```python
import torch
from audioseal import AudioSeal
from scipy.io import wavfile
from scipy.signal import resample_poly

rate, audio = wavfile.read("speech.wav")
audio = torch.tensor(resample_poly(audio / 32768, 16000, rate), dtype=torch.float32)
detector = AudioSeal.load_detector("audioseal_detector_16bits")
checks = [detector.detect_watermark(audio[None, None, start:]) for start in range(0, 320, 40)]
score, bits = max(checks, key=lambda check: check[0].item())
print(f"{score.item():.2f}", f"{int(''.join(map(str, bits[0].tolist())), 2):04X}")  # 1.00 4B46
```

The score is the share of the clip flagged, near 0 for unmarked audio. The ID means nothing when the score is low. It checks from 8 starting points because the detector can miss the watermark in a clip that was trimmed or re-encoded.

<p align="center">
  <img src="assets/watermark_strength.png" width="80%" alt="Detector score against watermark strength for each output format">
</p>

- The ID is less reliable than the score. It almost always reads back exactly from wav and opus, but after mp3, aac or trimming it can be wrong even when the score is high, so go by the score alone
- For your own `WATERMARK_MESSAGE`, pick IDs that differ in several digits. It is not a secret, there are only 65,536 of them
- Re-encoding, stretching or voice cloning can weaken or remove the watermark, so a missing one proves nothing

## Text normalization

`normalization_options` on the speech endpoints, per request. The normalizer runs for English and Brazilian Portuguese (numbers, ordinals, currency, dates, times, units). Other languages go to the phonemizer as written, `remove_emoji` aside.

| Field | Default | |
|---|---|---|
| `normalize` | `true` | Master switch, off sends the text as written |
| `url_normalization` | `true` | `https://test.org/path` reads as https test dot org slash path |
| `email_normalization` | `true` | `user@example.com` reads as user at example dot com |
| `phone_normalization` | `true` | `555-123-4567` reads as spoken digits |
| `caps_normalization` | `true` | `ARNE SAKNUSSEMM` reads as two words instead of spelled out, `FBI` and `US GDP` still spelled |
| `unit_normalization` | `false` | `10KB` reads as 10 kilobytes |
| `optional_pluralization_normalization` | `true` | `friend(s)` reads as friends |
| `replace_remaining_symbols` | `true` | Leftover symbols read as words, `&` as and, `@` as at |
| `remove_emoji` | `false` | Emoji dropped instead of read by name, every language |

```json
{"input": "10KB at user@example.com", "voice": "af_heart", "normalization_options": {"unit_normalization": true, "remove_emoji": true}}
```

## Logging

Global API [loguru logging level](https://loguru.readthedocs.io/en/stable/api/logger.html#levels) can be set using the `API_LOG_LEVEL` environment variable. Defaults to `DEBUG`.

**Docker**

Modify the appropriate compose `yml` or append to command line.
```bash
docker run --env 'API_LOG_LEVEL=WARNING' ...
```

**Direct via UV**

Linux and macOS
```bash
export API_LOG_LEVEL=WARNING
./start-cpu.sh OR
./start-gpu.sh
```

Windows
```powershell
$env:API_LOG_LEVEL = 'WARNING'
.\start-cpu.ps1 OR
.\start-gpu.ps1
```
