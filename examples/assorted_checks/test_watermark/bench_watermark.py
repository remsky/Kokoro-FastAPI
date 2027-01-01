"""Watermark benchmark: detector score against strength, per output format.

Marks clips from a running server (ENABLE_WATERMARK off) with the API's own code.

Run: uv run --no-sync python examples/assorted_checks/test_watermark/bench_watermark.py
"""

import hashlib
import io
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlretrieve

import av
import numpy as np
import requests
import torch
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MODEL_DIR", str(ROOT / "api/src/models"))
from api.src.inference import watermark  # noqa: E402
from api.src.services.streaming_audio_writer import StreamingAudioWriter  # noqa: E402

BASE_URL = os.getenv("KOKORO_BASE_URL", "http://localhost:8880").rstrip("/")
OUTPUT_DIR = Path(__file__).parent / "output"
DETECTOR_PATH = OUTPUT_DIR / "detector_base.pth"
DETECTOR_URL = "https://huggingface.co/facebook/audioseal/resolve/3c19eba53390776cf2cc9ed5f6c9ac67ce72ecba/detector_base.pth"
DETECTOR_SHA256 = "8a78e8a83584113523e161fc599fcab10fd0e94c04d2eb9d2fa1e9ec91ab69d9"

STRENGTHS = [0, 0.25, 0.5, 0.75, 1.0, 1.5]
FORMATS = ["wav", "mp3", "opus", "aac"]
VOICES = ["af_heart", "af_bella", "am_adam", "am_michael", "bf_emma", "bm_george"]
TEXT = (
    "The morning shift handed over a quiet board, with only two open alerts. "
    "One of them had been flapping since midnight."
)


def load_detector():
    if not DETECTOR_PATH.exists():
        urlretrieve(DETECTOR_URL, DETECTOR_PATH)
    if hashlib.sha256(DETECTOR_PATH.read_bytes()).hexdigest() != DETECTOR_SHA256:
        raise RuntimeError(f"checksum mismatch for {DETECTOR_PATH}")
    from audioseal import AudioSeal

    return AudioSeal.load_detector(str(DETECTOR_PATH), nbits=16).eval()


def synthesize(voice: str) -> np.ndarray:
    response = requests.post(
        f"{BASE_URL}/v1/audio/speech",
        json={"input": TEXT, "voice": voice, "response_format": "pcm"},
        timeout=300,
    )
    response.raise_for_status()
    return np.frombuffer(response.content, np.int16)


def round_trip(audio: np.ndarray, audio_format: str) -> np.ndarray:
    writer = StreamingAudioWriter(audio_format, 24000)
    data = writer.write_chunk(audio) + writer.write_chunk(finalize=True)
    writer.close()
    resampler = av.AudioResampler("flt", "mono", 24000)
    with av.open(io.BytesIO(data)) as container:
        return np.concatenate(
            [
                part.to_ndarray()[0]
                for frame in container.decode(audio=0)
                for part in resampler.resample(frame)
            ]
        )


def detect(detector, samples: np.ndarray) -> tuple[float, int, np.ndarray]:
    """Share of the clip flagged, ID bits read correctly, score per 16 kHz sample."""
    clip = torch.from_numpy(resample_poly(samples, 2, 3).astype(np.float32))[None, None]
    with torch.inference_mode():
        result, message = detector(clip)
    scores = result[0, 1].numpy()
    bits = (message[0] > 0.5).int().tolist()
    matched = sum(a == b for a, b in zip(bits, watermark.message_bits()))
    return float((scores > 0.5).mean()), matched, scores


def level_below_speech(audio: np.ndarray, marked: np.ndarray) -> float:
    speech = audio.astype(np.float64)
    return float(10 * np.log10((speech**2).mean() / ((marked - speech) ** 2).mean()))


def main() -> int:
    OUTPUT_DIR.mkdir(exist_ok=True)
    watermark.load()
    detector = load_detector()
    torch.set_num_threads(max(1, torch.get_num_threads() // 2))
    pool = ThreadPoolExecutor(len(FORMATS))
    runs = []
    for voice in VOICES:
        audio = synthesize(voice)
        for strength in STRENGTHS:
            marked = watermark.apply(audio, strength)
            below = level_below_speech(audio, marked) if strength else None
            results = pool.map(
                lambda f: detect(detector, round_trip(marked, f)), FORMATS
            )
            for audio_format, (score, bits, _) in zip(FORMATS, results):
                runs.append(
                    {
                        "voice": voice,
                        "strength": strength,
                        "format": audio_format,
                        "score": score,
                        "bits": bits,
                        "db_below_speech": below,
                    }
                )
                if strength == 0 and score > 0.5:
                    print("server audio is already marked, turn ENABLE_WATERMARK off")
                    return 1
        print(f"{voice}: {len(audio) / 24000:.1f}s")
        if voice == VOICES[0]:
            marked = watermark.apply(audio)
            np.savez(
                OUTPUT_DIR / "example.npz",
                plain=audio,
                marked=marked,
                plain_score=detect(detector, audio / 32768)[2],
                marked_score=detect(detector, marked / 32768)[2],
            )

    (OUTPUT_DIR / "bench_report.json").write_text(json.dumps(runs, indent=2))
    for strength in STRENGTHS:
        row = [
            f"{f} {np.mean([r['score'] for r in runs if (r['strength'], r['format']) == (strength, f)]):.2f}"
            for f in FORMATS
        ]
        print(f"{strength:4}: {'  '.join(row)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
