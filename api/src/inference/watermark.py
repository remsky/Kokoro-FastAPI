"""AudioSeal watermark for generated speech, on when ENABLE_WATERMARK is set.

docker/scripts/download_model.py bakes the pinned weights next to the Kokoro model.
The mark is computed at 16 kHz, the rate AudioSeal detectors expect, and added to the
24 kHz audio. Chunks are lined up with AudioSeal's 20 ms frames across a stream, detectors
lose the mark after a join that is out of step.
"""

import asyncio
import hashlib
import os
import secrets
from pathlib import Path

import numpy as np
import torch
from loguru import logger
from scipy.signal import resample_poly

from ..core import paths
from ..core.config import settings

WEIGHTS_SHA256 = "7a845b5fbe9364a63a3909d8ab3fe064d13a76ae4c2e983573e08c69b7b51748"

FRAME = 480

_generator = None


def weights_path() -> str:
    return os.path.join(paths.models_dir(), "v1_0", "audioseal", "generator_base.pth")


def load() -> None:
    """Load the pinned generator, raises if the weights are missing or altered.

    AudioSeal unpickles them, and reads NO_TORCH_COMPILE on import."""
    global _generator
    path = weights_path()
    if not os.path.isfile(path):
        raise FileNotFoundError(f"AudioSeal weights not found at {path}")
    if hashlib.sha256(Path(path).read_bytes()).hexdigest() != WEIGHTS_SHA256:
        raise RuntimeError(f"checksum mismatch for AudioSeal weights at {path}")
    os.environ.setdefault("NO_TORCH_COMPILE", "1")
    from audioseal import AudioSeal

    device = settings.get_device()
    generator = AudioSeal.load_generator(path, nbits=16)
    _generator = generator.to(device).eval()
    settings.watermark_message = settings.watermark_message or secrets.token_hex(2)
    logger.info(
        f"Watermarking generated audio with ID {settings.watermark_message.upper()}, "
        f"AudioSeal loaded on {device}"
    )


def message_bits() -> list[int]:
    """WATERMARK_MESSAGE as bits, load() fills in a random one if it is empty."""
    return [int(bit) for bit in f"{int(settings.watermark_message, 16):016b}"]


async def mark(audio: np.ndarray, offset: int = 0) -> np.ndarray:
    """Watermark a chunk when enabled, raises if the generator is not loaded.

    offset is how many samples of the stream came before it."""
    if not settings.enable_watermark:
        return audio
    if _generator is None:
        raise RuntimeError("ENABLE_WATERMARK is set but AudioSeal is not loaded")
    return await asyncio.to_thread(apply, audio, settings.watermark_strength, offset)


def apply(audio: np.ndarray, strength: float = 1.0, offset: int = 0) -> np.ndarray:
    """Mark one 24 kHz int16 chunk, same length out. Silence is returned as is."""
    if not audio.any():
        return audio
    lead = offset % FRAME
    samples = np.pad(audio.astype(np.float32) / 32768, (lead, 0))
    device = next(_generator.parameters()).device
    with torch.inference_mode():
        mark = _generator.get_watermark(
            torch.from_numpy(resample_poly(samples, 2, 3))[None, None].to(device),
            message=torch.tensor([message_bits()], device=device),
        )
    mark = resample_poly(mark[0, 0].cpu().numpy(), 3, 2)[: len(samples)]
    marked = (samples + strength * mark)[lead:]
    return np.clip(np.rint(marked * 32768), -32768, 32767).astype(np.int16)
