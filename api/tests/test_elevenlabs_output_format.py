"""The bit rate in an ElevenLabs output_format must reach the encoder."""

import io

import av
import numpy as np
import pytest

from api.src.routers.elevenlabs_compatible import parse_output_format
from api.src.services.streaming_audio_writer import StreamingAudioWriter


def test_mp3_format_keeps_its_bit_rate():
    assert parse_output_format("mp3_44100_64") == ("mp3", 44100, 64000)


def test_pcm_format_has_no_bit_rate():
    assert parse_output_format("pcm_16000") == ("pcm", 16000, None)


def test_mp3_format_without_a_bit_rate_stays_on_the_default():
    assert parse_output_format("mp3_44100") == ("mp3", 44100, None)


def test_rejects_a_bit_rate_the_encoder_cannot_produce():
    with pytest.raises(ValueError):
        parse_output_format("mp3_44100_48x")


def test_writer_encodes_at_the_requested_bit_rate():
    writer = StreamingAudioWriter("mp3", 24000, bit_rate=64000)
    samples = (np.sin(np.linspace(0, 2 * np.pi * 440, 24000)) * 8000).astype(np.int16)
    data = b"".join(
        writer.write_chunk(samples[i : i + 4800]) for i in range(0, len(samples), 4800)
    )
    data += writer.write_chunk(finalize=True)
    container = av.open(io.BytesIO(data))
    try:
        assert container.streams.audio[0].codec_context.bit_rate == 64000
    finally:
        container.close()
