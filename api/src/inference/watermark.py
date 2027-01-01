"""AudioSeal watermark for generated speech, on when ENABLE_WATERMARK is set.

docker/scripts/download_model.py bakes the pinned weights next to the Kokoro model.
The mark is computed at 16 kHz, the rate AudioSeal detectors expect, and added to the
24 kHz audio. Chunks are lined up with AudioSeal's 20 ms frames across a stream, detectors
lose the mark after a join that is out of step.
"""

import asyncio
import hashlib
import math
import os
import secrets
import threading
from pathlib import Path

import numpy as np
import torch
from loguru import logger
from scipy.signal import resample_poly

from ..core import paths
from ..core.config import settings

WEIGHTS_SHA256 = "7a845b5fbe9364a63a3909d8ab3fe064d13a76ae4c2e983573e08c69b7b51748"

FRAME = 480
WINDOW = 5 * 16000
CONTEXT = 16000

_generator = None
_load_lock = threading.Lock()


def weights_path() -> str:
    return os.path.join(paths.models_dir(), "v1_0", "audioseal", "generator_base.pth")


def load() -> torch.nn.Module:
    """Load and return the pinned generator, raises if the weights are missing or altered.

    AudioSeal unpickles them, and reads NO_TORCH_COMPILE on import."""
    global _generator
    path = weights_path()
    if not os.path.isfile(path):
        raise FileNotFoundError(f"AudioSeal weights not found at {path}")
    if hashlib.sha256(Path(path).read_bytes()).hexdigest() != WEIGHTS_SHA256:
        raise RuntimeError(f"checksum mismatch for AudioSeal weights at {path}")
    if os.path.exists(f"{path}.yaml"):
        raise RuntimeError(f"{path}.yaml would redirect AudioSeal to other weights")
    os.environ.setdefault("NO_TORCH_COMPILE", "1")
    from audioseal import AudioSeal

    device = settings.get_device()
    generator = AudioSeal.load_generator(path, nbits=16).to(device).eval()
    _generator = generator
    settings.watermark_message = settings.watermark_message or secrets.token_hex(2)
    logger.info(
        f"Watermarking generated audio with ID {settings.watermark_message.upper()}, "
        f"AudioSeal loaded on {device}"
    )
    return generator


def unload() -> None:
    """Drop the generator, the next chunk to mark loads it again."""
    global _generator
    _generator = None


def message_bits() -> list[int]:
    """WATERMARK_MESSAGE as bits, load() fills in a random one if it is empty."""
    return [int(bit) for bit in f"{int(settings.watermark_message, 16):016b}"]


async def mark(audio: np.ndarray, offset: int = 0) -> np.ndarray:
    """Watermark a chunk when enabled, raises if the generator cannot be loaded.

    offset is how many samples of the stream came before it."""
    if not settings.enable_watermark:
        return audio
    return await asyncio.to_thread(apply, audio, settings.watermark_strength, offset)


def apply(audio: np.ndarray, strength: float = 1.0, offset: int = 0) -> np.ndarray:
    """Mark one 24 kHz int16 chunk, same length out. Silence is returned as is."""
    if not audio.any():
        return audio
    lead = offset % FRAME
    samples = np.pad(audio.astype(np.float32) / 32768, (lead, 0))
    with _load_lock:
        generator = _generator or load()
    device = next(generator.parameters()).device
    clip = torch.from_numpy(resample_poly(samples, 2, 3)).to(device)
    message = torch.tensor([message_bits()], device=device)
    with torch.inference_mode():
        if _should_batch(device, len(clip)):
            mark = _batched(generator, clip, message)
        else:
            mark = generator.get_watermark(clip[None, None], message=message)[0, 0]
    mark = resample_poly(mark.cpu().numpy(), 3, 2)[: len(samples)]
    marked = (samples + strength * mark)[lead:]
    return np.clip(np.rint(marked * 32768), -32768, 32767).astype(np.int16)


def _should_batch(device: torch.device, samples: int) -> bool:
    """Only on CUDA, batching is slower on CPU and untested on ROCm."""
    return bool(
        settings.watermark_batching
        and device.type == "cuda"
        and torch.version.cuda
        and samples > WINDOW
    )


def _batched(
    generator: torch.nn.Module, clip: torch.Tensor, message: torch.Tensor
) -> torch.Tensor:
    """Mark a long clip as overlapping windows in one batch.

    AudioSeal's LSTMs step frame by frame, which leaves a GPU mostly idle."""
    count = math.ceil(len(clip) / WINDOW)
    tail = count * WINDOW - len(clip)
    windows = torch.nn.functional.pad(clip, (CONTEXT, tail + CONTEXT)).unfold(
        0, WINDOW + 2 * CONTEXT, WINDOW
    )
    marks = generator.get_watermark(windows[:, None], message=message.expand(count, -1))
    return marks[:, 0, CONTEXT:-CONTEXT].reshape(-1)[: len(clip)]
