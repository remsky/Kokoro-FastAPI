"""Watermark wiring, with a stand-in for the AudioSeal generator."""

import asyncio
import hashlib
import io
import sys
import time
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import av
import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from scipy.signal import resample_poly

from api.src.core.config import Settings, settings
from api.src.inference import watermark
from api.src.inference.base import AudioChunk
from api.src.inference.model_manager import ModelManager
from api.src.services.audio import AudioService
from api.src.services.streaming_audio_writer import StreamingAudioWriter
from api.src.services.tts_service import TTSService


class FakeGenerator(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1))
        self.calls = []

    def get_watermark(self, x, message):
        self.calls.append((x.shape[-1], message[0].tolist()))
        return torch.full_like(x, 0.01)


@pytest.fixture
def generator(monkeypatch):
    fake = FakeGenerator()
    monkeypatch.setattr(watermark, "_generator", fake)
    monkeypatch.setattr(settings, "enable_watermark", True)
    return fake


def speech(samples=24000):
    return (np.sin(np.arange(samples) / 20) * 8000).astype(np.int16)


async def encode(audio):
    writer = StreamingAudioWriter("pcm", 24000)
    chunk = await AudioService.convert_audio(
        AudioChunk(audio), "pcm", writer, trim_audio=False
    )
    return np.frombuffer(chunk.output, np.int16)


async def test_encoded_audio_is_marked_only_when_enabled(monkeypatch, generator):
    audio = speech()
    marked = await encode(audio)
    assert len(marked) == len(audio)
    assert generator.calls == [
        (16000, [0, 1, 0, 0, 1, 0, 1, 1, 0, 1, 0, 0, 0, 1, 1, 0])
    ]
    assert np.abs((marked - audio)[1000:-1000] - 0.01 * 32768).max() < 5

    monkeypatch.setattr(settings, "enable_watermark", False)
    assert np.array_equal(await encode(audio), audio)


async def test_enabled_without_weights_fails_instead_of_skipping(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "enable_watermark", True)
    monkeypatch.setattr(settings, "model_dir", str(tmp_path))
    monkeypatch.setattr(watermark, "_generator", None)
    with pytest.raises(ValueError, match="AudioSeal weights not found"):
        await encode(speech())


async def test_chunks_after_a_model_unload_share_one_reload(monkeypatch, generator):
    loads = []

    def load():
        loads.append(1)
        time.sleep(0.05)
        watermark._generator = generator
        return generator

    monkeypatch.setattr(watermark, "load", load)
    audio = speech()
    marked = await encode(audio)
    await ModelManager().unload()
    assert watermark._generator is None
    outputs = await asyncio.gather(*[encode(audio) for _ in range(3)])
    outputs.append(await encode(audio))
    assert all(np.array_equal(output, marked) for output in outputs)
    assert len(loads) == 1


def test_unload_while_marking_leaves_that_chunk_marked(monkeypatch, generator):
    def unload_midway(x, message):
        watermark.unload()
        return torch.full_like(x, 0.01)

    monkeypatch.setattr(generator, "get_watermark", unload_midway)
    audio = speech()
    assert not np.array_equal(watermark.apply(audio), audio)
    assert watermark._generator is None


async def encode_in_chunks(audio, cuts, output_format="pcm"):
    writer = StreamingAudioWriter(output_format, 24000)
    output = b""
    for part in np.split(audio, cuts):
        chunk = await AudioService.convert_audio(
            AudioChunk(part), output_format, writer, trim_audio=False
        )
        output += chunk.output
    output += writer.write_chunk(finalize=True)
    writer.close()
    return output


@pytest.mark.parametrize("output_format", ["pcm", "wav"])
async def test_chunks_carry_one_continuous_mark(monkeypatch, generator, output_format):
    def framed_mark(x, message):
        return (
            0.01 * torch.sin(2 * torch.pi * torch.arange(x.shape[-1]) / 320)[None, None]
        )

    monkeypatch.setattr(generator, "get_watermark", framed_mark)
    cuts = [7001, 15500, 30123]
    whole, chunked = [
        np.frombuffer(
            (await encode_in_chunks(speech(48000), at, output_format))[-96000:],
            np.int16,
        )
        for at in ([], cuts)
    ]
    away_from_joins = np.ones(48000, bool)
    for cut in [0, *cuts, 48000]:
        away_from_joins[max(cut - 40, 0) : cut + 40] = False
    assert np.abs(whole.astype(int) - chunked)[away_from_joins].max() <= 1


@pytest.mark.integration
@pytest.mark.parametrize("output_format", ["wav", "mp3", "opus"])
async def test_real_detector_reads_chunked_speech(monkeypatch, output_format):
    monkeypatch.setattr(settings, "enable_watermark", True)
    monkeypatch.setattr(settings, "watermark_message", "0F5C")
    monkeypatch.setattr(watermark, "_generator", None)
    watermark.load()
    from audioseal import AudioSeal

    detector = AudioSeal.load_detector("audioseal_detector_16bits", nbits=16).eval()
    clip = np.load(Path(__file__).parent / "test_data/test_audio.npy")
    audio = (np.tile(clip, 6) * 32767).astype(np.int16)
    data = await encode_in_chunks(audio, [20001, 55500, 90123], output_format)
    resampler = av.AudioResampler("flt", "mono", 16000)
    with av.open(io.BytesIO(data)) as container:
        samples = np.concatenate(
            [
                part.to_ndarray()[0]
                for frame in container.decode(audio=0)
                for part in resampler.resample(frame)
            ]
        )
    with torch.inference_mode():
        score, bits = detector.detect_watermark(torch.from_numpy(samples)[None, None])
    assert score > 0.95
    if output_format != "mp3":
        assert bits[0].tolist() == watermark.message_bits()


@pytest.mark.integration
def test_real_detector_reads_batched_windows(monkeypatch):
    monkeypatch.setattr(settings, "watermark_message", "0F5C")
    monkeypatch.setattr(watermark, "_generator", None)
    monkeypatch.setattr(watermark, "_should_batch", lambda *_: True)
    watermark.load()
    from audioseal import AudioSeal

    detector = AudioSeal.load_detector("audioseal_detector_16bits", nbits=16).eval()
    sample = Path(__file__).parents[2] / "examples/voice_samples/speech_af.mp3"
    resampler = av.AudioResampler("s16", "mono", 24000)
    with av.open(str(sample)) as container:
        audio = np.concatenate(
            [
                part.to_ndarray()[0]
                for frame in container.decode(audio=0)
                for part in resampler.resample(frame)
            ]
        )
    marked = resample_poly(watermark.apply(audio) / 32768, 2, 3).astype(np.float32)
    with torch.inference_mode():
        score, bits = detector.detect_watermark(torch.from_numpy(marked)[None, None])
    assert score > 0.95
    assert bits[0].tolist() == watermark.message_bits()


async def test_strength_scales_the_mark(monkeypatch, generator):
    audio = speech()
    monkeypatch.setattr(settings, "watermark_strength", 1.5)
    marked = await encode(audio)
    assert np.abs((marked - audio)[1000:-1000] - 0.015 * 32768).max() < 5


async def test_message_is_configurable(monkeypatch, generator):
    monkeypatch.setattr(settings, "watermark_message", "a3F2")
    await encode(speech())
    assert generator.calls[0][1] == [1, 0, 1, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 1, 0]


async def test_empty_message_gets_one_random_id_at_load(monkeypatch, tmp_path):
    weights = tmp_path / "generator_base.pth"
    weights.write_bytes(b"weights")
    fake = FakeGenerator()
    audioseal = MagicMock()
    audioseal.AudioSeal.load_generator.return_value = fake
    monkeypatch.setitem(sys.modules, "audioseal", audioseal)
    monkeypatch.setattr(watermark, "weights_path", lambda: str(weights))
    monkeypatch.setattr(
        watermark, "WEIGHTS_SHA256", hashlib.sha256(b"weights").hexdigest()
    )
    monkeypatch.setattr(watermark, "_generator", None)
    monkeypatch.setattr(watermark.secrets, "token_hex", lambda _: "0f5c")
    monkeypatch.setattr(settings, "enable_watermark", True)
    monkeypatch.setattr(settings, "watermark_message", "")
    watermark.load()
    await encode(speech())
    await encode(speech())
    expected = [0, 0, 0, 0, 1, 1, 1, 1, 0, 1, 0, 1, 1, 1, 0, 0]
    assert [bits for _, bits in fake.calls] == [expected, expected]


@pytest.mark.parametrize("message", ["KF", "4B4", "4B460", "0x4B", "4B4G"])
def test_message_that_is_not_four_hex_digits_is_refused(monkeypatch, message):
    monkeypatch.setenv("WATERMARK_MESSAGE", message)
    with pytest.raises(ValueError, match="watermark_message"):
        Settings(_env_file=None)


@pytest.mark.parametrize("strength", ["0", "0.5", "2", "nan"])
def test_strength_outside_the_detectable_range_is_refused(monkeypatch, strength):
    monkeypatch.setenv("WATERMARK_STRENGTH", strength)
    with pytest.raises(ValueError, match="watermark_strength"):
        Settings(_env_file=None)


@pytest.mark.parametrize("speed_mode", ["model", "stretch"])
async def test_stream_marks_all_speech_and_leaves_pauses(
    monkeypatch, generator, speed_mode
):
    monkeypatch.setattr(settings, "speed_mode", speed_mode)
    service = TTSService()
    service.model_manager = AsyncMock()
    service.model_manager.get_backend = MagicMock()
    service.model_manager.generate.side_effect = lambda *_, **__: AudioChunk(
        speech().astype(np.float32) / 32768
    )
    service._voice_manager = AsyncMock()
    service.get_voices_path = AsyncMock(return_value=("af_heart", "af_heart.pt"))

    async def stream():
        generator.calls.clear()
        writer = StreamingAudioWriter("pcm", 24000)
        chunks = [
            np.frombuffer(chunk.output, np.int16)
            async for chunk in service.generate_audio_stream(
                "One. [pause:0.5s] Two.", "af_heart", writer, output_format="pcm"
            )
            if chunk.output
        ]
        return np.concatenate(chunks)

    marked = await stream()
    marked_samples = sum(samples for samples, _ in generator.calls) * 1.5
    monkeypatch.setattr(settings, "enable_watermark", False)
    plain = await stream()

    assert len(marked) == len(plain)
    assert marked_samples == pytest.approx(np.count_nonzero(marked != plain), rel=0.03)
    assert np.count_nonzero(marked == 0) >= 11000


@pytest.mark.parametrize("samples", [1, 24001])
def test_length_and_dtype_are_kept(generator, samples):
    marked = watermark.apply(np.full(samples, 5000, np.int16))
    assert (len(marked), marked.dtype) == (samples, np.int16)


@pytest.mark.parametrize("samples", [80001, 160000, 403217])
def test_batched_windows_rejoin_in_order(monkeypatch, generator, samples):
    shapes = []

    def echo(x, message):
        shapes.append((x.shape, message.shape))
        return x

    monkeypatch.setattr(generator, "get_watermark", echo)
    clip = torch.arange(samples, dtype=torch.float32)
    assert torch.equal(watermark._batched(generator, clip, torch.zeros(1, 16)), clip)
    count = -(-samples // 80000)
    assert shapes == [((count, 1, 112000), (count, 16))]


@pytest.mark.parametrize(
    "enabled, device, cuda, samples, expected",
    [
        (True, "cuda", "12.6", 80001, True),
        (True, "cuda", "12.6", 80000, False),
        (False, "cuda", "12.6", 80001, False),
        (True, "cuda", None, 80001, False),
        (True, "cpu", "12.6", 80001, False),
    ],
)
def test_batching_is_cuda_only_and_optional(
    monkeypatch, enabled, device, cuda, samples, expected
):
    monkeypatch.setattr(settings, "watermark_batching", enabled)
    monkeypatch.setattr(torch.version, "cuda", cuda)
    assert watermark._should_batch(torch.device(device), samples) is expected


def test_full_scale_audio_clips_instead_of_wrapping(generator):
    assert watermark.apply(np.full(4800, 32767, np.int16)).min() > 32000


def test_silence_is_left_alone(generator):
    silence = np.zeros(2400, np.int16)
    assert watermark.apply(silence) is silence
    assert generator.calls == []


def test_phoneme_route_is_marked(monkeypatch, generator):
    from api.src.main import app
    from api.src.routers import development

    async def voices(voice, _):
        return voice

    class Service:
        async def generate_from_phonemes(self, **_):
            return speech().astype(np.float32) / 32768, 0.0

    monkeypatch.setattr(development, "process_and_validate_voices", voices)
    app.dependency_overrides[development.get_tts_service] = Service
    try:
        response = TestClient(app).post(
            "/dev/generate_from_phonemes", json={"phonemes": "h", "voice": "af_heart"}
        )
    finally:
        app.dependency_overrides.pop(development.get_tts_service)
    assert response.status_code == 200
    assert len(generator.calls) == 1


def test_load_refuses_missing_or_altered_weights(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "model_dir", str(tmp_path))
    with pytest.raises(FileNotFoundError, match="AudioSeal weights not found"):
        watermark.load()

    path = tmp_path / "v1_0" / "audioseal" / "generator_base.pth"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"swapped")
    with pytest.raises(RuntimeError, match="checksum mismatch"):
        watermark.load()

    monkeypatch.setattr(
        watermark, "WEIGHTS_SHA256", hashlib.sha256(b"swapped").hexdigest()
    )
    (path.parent / "generator_base.pth.yaml").write_text("checkpoint: other.pth")
    with pytest.raises(RuntimeError, match="other weights"):
        watermark.load()
