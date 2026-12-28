import io
import struct
import wave
from contextlib import asynccontextmanager
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import av
import numpy as np
import pytest
import torch

from api.src.inference.base import AudioChunk
from api.src.inference.kokoro_v1 import KokoroV1
from api.src.services.streaming_audio_writer import StreamingAudioWriter, set_wav_sizes
from api.src.services.tts_service import TTSService
from api.src.structures.schemas import WordTimestamp


@pytest.fixture
def mock_managers():
    """Mock model and voice managers."""

    async def _mock_managers():
        model_manager = AsyncMock()
        model_manager.get_backend.return_value = MagicMock()

        voice_manager = AsyncMock()
        voice_manager.get_voice_path.return_value = "/path/to/voice.pt"
        voice_manager.list_voices.return_value = ["voice1", "voice2"]

        with (
            patch("api.src.services.tts_service.get_model_manager") as mock_get_model,
            patch("api.src.services.tts_service.get_voice_manager") as mock_get_voice,
        ):
            mock_get_model.return_value = model_manager
            mock_get_voice.return_value = voice_manager
            return model_manager, voice_manager

    return _mock_managers()


@pytest.fixture
def tts_service(mock_managers):
    """Create TTSService instance with mocked dependencies."""

    async def _create_service():
        return await TTSService.create()

    return _create_service()


@pytest.mark.asyncio
async def test_service_creation():
    """Test service creation and initialization."""
    model_manager = AsyncMock()
    voice_manager = AsyncMock()

    with (
        patch("api.src.services.tts_service.get_model_manager") as mock_get_model,
        patch("api.src.services.tts_service.get_voice_manager") as mock_get_voice,
    ):
        mock_get_model.return_value = model_manager
        mock_get_voice.return_value = voice_manager

        service = await TTSService.create()
        assert service.model_manager is model_manager
        assert service._voice_manager is voice_manager


@pytest.mark.asyncio
async def test_get_voice_path_single():
    """Test getting path for single voice."""
    model_manager = AsyncMock()
    voice_manager = AsyncMock()
    voice_manager.get_voice_path.return_value = "/path/to/voice1.pt"

    with (
        patch("api.src.services.tts_service.get_model_manager") as mock_get_model,
        patch("api.src.services.tts_service.get_voice_manager") as mock_get_voice,
    ):
        mock_get_model.return_value = model_manager
        mock_get_voice.return_value = voice_manager

        service = await TTSService.create()
        name, path = await service.get_voices_path("voice1")
        assert name == "voice1"
        assert path == "/path/to/voice1.pt"
        voice_manager.get_voice_path.assert_called_once_with("voice1")


@pytest.mark.asyncio
async def test_get_voice_path_single_with_weight_normalized():
    """A weighted single voice loads by bare name when normalization is on."""
    model_manager = AsyncMock()
    voice_manager = AsyncMock()
    voice_manager.get_voice_path.return_value = "/path/to/voice1.pt"

    with (
        patch("api.src.services.tts_service.get_model_manager") as mock_get_model,
        patch("api.src.services.tts_service.get_voice_manager") as mock_get_voice,
        patch("api.src.services.tts_service.settings") as mock_settings,
    ):
        mock_get_model.return_value = model_manager
        mock_get_voice.return_value = voice_manager
        mock_settings.voice_weight_normalization = True

        service = await TTSService.create()
        name, path = await service.get_voices_path("voice1(2)")
        assert name == "voice1"
        assert path == "/path/to/voice1.pt"
        voice_manager.get_voice_path.assert_called_once_with("voice1")


@pytest.mark.asyncio
async def test_get_voice_path_combined():
    """Test getting path for combined voices."""
    model_manager = AsyncMock()
    voice_manager = AsyncMock()
    voice_manager.get_voice_path.return_value = "/path/to/voice.pt"

    with (
        patch("api.src.services.tts_service.get_model_manager") as mock_get_model,
        patch("api.src.services.tts_service.get_voice_manager") as mock_get_voice,
        patch("torch.load") as mock_load,
        patch("torch.save") as mock_save,
        patch("tempfile.gettempdir") as mock_temp,
    ):
        mock_get_model.return_value = model_manager
        mock_get_voice.return_value = voice_manager
        mock_temp.return_value = "/tmp"
        mock_load.return_value = torch.ones(10)

        service = await TTSService.create()
        name, path = await service.get_voices_path("voice1+voice2")
        assert name == "voice1+voice2"
        # Named by digest under a dedicated dir, never by the expression itself
        assert Path(path).parent == Path("/tmp/kokoro_voice_mixes")
        assert "voice1" not in Path(path).name
        assert path.endswith(".pt")
        mock_save.assert_called_once()


@pytest.mark.asyncio
async def test_voice_mixes_stay_in_mix_dir_and_are_pruned(tmp_path, monkeypatch):
    """A path-like expression can't pick the write location, and distinct mixes don't pile up."""
    monkeypatch.setattr("api.src.services.tts_service.VOICE_CACHE_SIZE", 3)
    voice_manager = AsyncMock()
    voice_manager.get_voice_path.return_value = "/path/to/voice.pt"

    with (
        patch(
            "api.src.services.tts_service.get_model_manager", return_value=AsyncMock()
        ),
        patch(
            "api.src.services.tts_service.get_voice_manager", return_value=voice_manager
        ),
        patch("torch.load", return_value=torch.ones(10)),
        patch("tempfile.gettempdir", return_value=str(tmp_path)),
    ):
        service = await TTSService.create()
        _, path = await service.get_voices_path(f"{tmp_path}/escape/af_a+af_b")
        assert Path(path).parent == tmp_path / "kokoro_voice_mixes"
        for weight in range(1, 6):
            await service.get_voices_path(f"af_a({weight})+af_b")

    assert not (tmp_path / "escape").exists()
    assert len(list((tmp_path / "kokoro_voice_mixes").iterdir())) == 3


@pytest.mark.asyncio
async def test_voice_mix_survives_prune_race(tmp_path):
    voice_manager = AsyncMock()
    voice_manager.get_voice_path.return_value = "/path/to/voice.pt"

    with (
        patch(
            "api.src.services.tts_service.get_model_manager", return_value=AsyncMock()
        ),
        patch(
            "api.src.services.tts_service.get_voice_manager", return_value=voice_manager
        ),
        patch("torch.load", return_value=torch.ones(10)),
        patch("tempfile.gettempdir", return_value=str(tmp_path)),
        patch("os.scandir", side_effect=FileNotFoundError),
    ):
        service = await TTSService.create()
        _, path = await service.get_voices_path("af_a+af_b")

    assert Path(path).exists()


@pytest.mark.asyncio
async def test_list_voices():
    """Test listing available voices."""
    model_manager = AsyncMock()
    voice_manager = AsyncMock()
    voice_manager.list_voices.return_value = ["voice1", "voice2"]

    with (
        patch("api.src.services.tts_service.get_model_manager") as mock_get_model,
        patch("api.src.services.tts_service.get_voice_manager") as mock_get_voice,
    ):
        mock_get_model.return_value = model_manager
        mock_get_voice.return_value = voice_manager

        service = await TTSService.create()
        voices = await service.list_voices()
        assert voices == ["voice1", "voice2"]
        voice_manager.list_voices.assert_called_once()


@pytest.mark.asyncio
async def test_split_multi_voice_resolves_each_speaker_once():
    """Repeated speakers reuse their resolved path instead of reloading tensors."""
    model_manager = AsyncMock()
    voice_manager = AsyncMock()

    with (
        patch("api.src.services.tts_service.get_model_manager") as mock_get_model,
        patch("api.src.services.tts_service.get_voice_manager") as mock_get_voice,
    ):
        mock_get_model.return_value = model_manager
        mock_get_voice.return_value = voice_manager

        service = await TTSService.create()
        service.get_voices_path = AsyncMock(
            side_effect=lambda voice: (voice, f"/path/to/{voice}.pt")
        )

        text = "[voice:af_bella] One. [voice:bm_george] Two. [voice:af_bella] Three."
        speakers = []
        async for (
            voice_name,
            _path,
            _lang,
            _rate,
            _text,
            _tokens,
            _pause,
        ) in service._split_multi_voice(
            text, "af_heart", None, None, allow_voice_tags=True
        ):
            speakers.append(voice_name)

        assert speakers == ["af_bella", "bm_george", "af_bella"]
        assert service.get_voices_path.await_count == 2


@pytest.mark.asyncio
async def test_split_multi_voice_lang_code_per_speaker():
    """Each speaker gets the pipeline implied by its own voice prefix."""
    model_manager = AsyncMock()
    voice_manager = AsyncMock()

    with (
        patch("api.src.services.tts_service.get_model_manager") as mock_get_model,
        patch("api.src.services.tts_service.get_voice_manager") as mock_get_voice,
    ):
        mock_get_model.return_value = model_manager
        mock_get_voice.return_value = voice_manager

        service = await TTSService.create()
        service.get_voices_path = AsyncMock(
            side_effect=lambda voice: (voice, f"/path/to/{voice}.pt")
        )

        text = "[voice:af_bella] Hello. [voice:bm_george] Hello."
        langs = [
            lang
            async for _name, _path, lang, _rate, _text, _tokens, _pause in (
                service._split_multi_voice(
                    text, "af_heart", None, None, allow_voice_tags=True
                )
            )
        ]

        assert langs == ["a", "b"]


@pytest.mark.asyncio
async def test_split_multi_voice_default_voice_code_used_when_no_lang_code():
    """settings.default_voice_code is used when no explicit lang_code is given.

    Regression test for issue #514: voices whose filename does not begin with a
    recognised language code were silently matched against the wrong pipeline
    (or produced empty audio) because default_voice_code was never consulted.
    """
    model_manager = AsyncMock()
    voice_manager = AsyncMock()

    with (
        patch("api.src.services.tts_service.get_model_manager") as mock_get_model,
        patch("api.src.services.tts_service.get_voice_manager") as mock_get_voice,
        patch("api.src.services.tts_service.settings") as mock_settings,
    ):
        mock_get_model.return_value = model_manager
        mock_get_voice.return_value = voice_manager
        mock_settings.default_voice_code = "a"
        mock_settings.voice_weight_normalization = True

        service = await TTSService.create()
        # "ursa" does not start with a valid lang prefix; without the fix it
        # resolves to "u", which is not a Kokoro pipeline and yields empty audio.
        service.get_voices_path = AsyncMock(
            side_effect=lambda voice: (voice, f"/path/to/{voice}.pt")
        )

        langs = [
            lang
            async for _name, _path, lang, _rate, _text, _tokens, _pause in (
                service._split_multi_voice("Hello.", "ursa", None, None)
            )
        ]

        assert langs == ["a"], (
            "default_voice_code should be used when lang_code is absent and the "
            "voice name has no recognised language prefix"
        )


@pytest.mark.asyncio
async def test_split_multi_voice_explicit_lang_code_beats_default():
    """An explicit request lang_code takes priority over settings.default_voice_code."""
    model_manager = AsyncMock()
    voice_manager = AsyncMock()

    with (
        patch("api.src.services.tts_service.get_model_manager") as mock_get_model,
        patch("api.src.services.tts_service.get_voice_manager") as mock_get_voice,
        patch("api.src.services.tts_service.settings") as mock_settings,
    ):
        mock_get_model.return_value = model_manager
        mock_get_voice.return_value = voice_manager
        mock_settings.default_voice_code = "a"
        mock_settings.voice_weight_normalization = True

        service = await TTSService.create()
        service.get_voices_path = AsyncMock(
            side_effect=lambda voice: (voice, f"/path/to/{voice}.pt")
        )

        langs = [
            lang
            async for _name, _path, lang, _rate, _text, _tokens, _pause in (
                service._split_multi_voice("Hello.", "ursa", "b", None)
            )
        ]

        assert langs == ["b"], "explicit lang_code must win over default_voice_code"


@pytest.mark.asyncio
async def test_split_multi_voice_explicit_lang_code_wins():
    """An explicit request lang_code overrides every speaker's prefix."""
    model_manager = AsyncMock()
    voice_manager = AsyncMock()

    with (
        patch("api.src.services.tts_service.get_model_manager") as mock_get_model,
        patch("api.src.services.tts_service.get_voice_manager") as mock_get_voice,
    ):
        mock_get_model.return_value = model_manager
        mock_get_voice.return_value = voice_manager

        service = await TTSService.create()
        service.get_voices_path = AsyncMock(
            side_effect=lambda voice: (voice, f"/path/to/{voice}.pt")
        )

        text = "[voice:af_bella] Hello. [voice:bm_george] Hello."
        langs = [
            lang
            async for _name, _path, lang, _rate, _text, _tokens, _pause in (
                service._split_multi_voice(
                    text, "af_heart", "e", None, allow_voice_tags=True
                )
            )
        ]

        assert langs == ["e", "e"]


@pytest.mark.asyncio
async def test_generate_from_phonemes_uses_default_voice_code():
    """The phoneme endpoint honours default_voice_code, like the speech path."""

    @asynccontextmanager
    async def noop_hold():
        yield

    model_manager = AsyncMock()
    model_manager.hold = MagicMock(return_value=noop_hold())
    backend = MagicMock(spec=KokoroV1)
    backend._get_pipeline.return_value.generate_from_tokens.return_value = [
        MagicMock(audio=torch.zeros(4))
    ]
    model_manager.get_backend = MagicMock(return_value=backend)

    with (
        patch("api.src.services.tts_service.get_model_manager") as mock_get_model,
        patch("api.src.services.tts_service.get_voice_manager") as mock_get_voice,
        patch("api.src.services.tts_service.settings") as mock_settings,
    ):
        mock_get_model.return_value = model_manager
        mock_get_voice.return_value = AsyncMock()
        mock_settings.default_voice_code = "a"

        service = await TTSService.create()
        service.get_voices_path = AsyncMock(return_value=("ursa", "/path/to/ursa.pt"))

        await service.generate_from_phonemes("h@lˈO", "ursa")

        backend._get_pipeline.assert_called_once_with("a")


async def _stubbed_service():
    """A service whose inference yields one 0.1s chunk timestamped with the chunk's first word."""
    model_manager = AsyncMock()
    model_manager.get_backend = MagicMock()

    with (
        patch("api.src.services.tts_service.get_model_manager") as mock_get_model,
        patch("api.src.services.tts_service.get_voice_manager") as mock_get_voice,
    ):
        mock_get_model.return_value = model_manager
        mock_get_voice.return_value = AsyncMock()
        service = await TTSService.create()

    service.get_voices_path = AsyncMock(
        side_effect=lambda voice: (voice, f"/path/to/{voice}.pt")
    )

    def fake_process_chunk(text, *args, **kwargs):
        async def _gen():
            if not text:
                return
            yield AudioChunk(
                audio=np.zeros(2400, dtype=np.int16),
                word_timestamps=[
                    WordTimestamp(word=text.split()[0], start_time=0.0, end_time=0.05)
                ],
            )

        return _gen()

    service._process_chunk = fake_process_chunk
    return service


async def _stamped_words(service, allow_voice_tags):
    text = "[voice:af_bella] One. [voice:bm_george] Two."
    return [
        (t.word, t.voice, t.start_time)
        async for chunk in service.generate_audio_stream(
            text,
            "af_heart",
            MagicMock(),
            return_timestamps=True,
            allow_voice_tags=allow_voice_tags,
        )
        for t in chunk.word_timestamps
    ]


@pytest.mark.asyncio
async def test_timestamps_carry_speaker_when_tags_allowed():
    """Each word names the voice that said it, and offsets still run across the switch."""
    service = await _stubbed_service()

    stamped = await _stamped_words(service, allow_voice_tags=True)

    assert [(word, voice) for word, voice, _ in stamped] == [
        ("One.", "af_bella"),
        ("Two.", "bm_george"),
    ]
    assert [start for _, _, start in stamped] == [0.0, 0.1]


@pytest.mark.asyncio
async def test_timestamps_omit_speaker_by_default():
    """Without the opt in the field stays unset, so existing callers see the same shape."""
    service = await _stubbed_service()

    stamped = await _stamped_words(service, allow_voice_tags=False)

    assert stamped and all(voice is None for _, voice, _ in stamped)


@pytest.mark.asyncio
async def test_timings_collect_chunks_and_pauses():
    """Spoken chunks land as {text, start, end} from sample counts, pauses as empty-text gaps."""
    service = await _stubbed_service()

    timings = []
    async for _ in service.generate_audio_stream(
        "One. [pause:0.5s] Two.",
        "af_heart",
        MagicMock(),
        output_format=None,
        timings=timings,
    ):
        pass

    assert [(t["text"].strip(), t["start"], t["end"]) for t in timings] == [
        ("One.", 0.0, 0.1),
        ("", 0.1, 0.6),
        ("Two.", 0.6, 0.7),
    ]


@pytest.mark.asyncio
async def test_leading_pause_tag_streams_a_gap():
    """A pause tag before any text is a gap, not a crash (issue #355)."""
    service = await _stubbed_service()

    timings = []
    async for _ in service.generate_audio_stream(
        "[pause:1s] Hello.",
        "af_heart",
        MagicMock(),
        output_format=None,
        timings=timings,
    ):
        pass

    assert [(t["text"].strip(), t["start"], t["end"]) for t in timings] == [
        ("", 0.0, 1.0),
        ("Hello.", 1.0, 1.1),
    ]


@pytest.mark.asyncio
async def test_timings_carry_speaker_when_tags_allowed():
    """Chunk entries name their voice with the opt in, and never without it."""
    service = await _stubbed_service()

    tagged = []
    async for _ in service.generate_audio_stream(
        "[voice:af_bella] One. [voice:bm_george] Two.",
        "af_heart",
        MagicMock(),
        output_format=None,
        allow_voice_tags=True,
        timings=tagged,
    ):
        pass
    assert [t.get("voice") for t in tagged] == ["af_bella", "bm_george"]

    plain = []
    async for _ in service.generate_audio_stream(
        "One. Two.",
        "af_heart",
        MagicMock(),
        output_format=None,
        timings=plain,
    ):
        pass
    assert plain and all("voice" not in t for t in plain)


@pytest.mark.asyncio
async def test_rate_tags_multiply_request_speed():
    """Segment rates scale the request speed per chunk, clamped to the speed bounds."""
    service = await _stubbed_service()

    speeds = []
    original = service._process_chunk

    def capture(text, tokens, voice_name, voice_path, speed, *args, **kwargs):
        if text:  # skip the empty stream-finalizer chunk
            speeds.append(speed)
        return original(text, tokens, voice_name, voice_path, speed, *args, **kwargs)

    service._process_chunk = capture

    async for _ in service.generate_audio_stream(
        "One. [rate:1.5] Two. [rate:4.0] Three.",
        "af_heart",
        MagicMock(),
        speed=2.0,
        output_format=None,
        allow_voice_tags=True,
    ):
        pass

    assert speeds == [2.0, 3.0, 4.0]


@pytest.mark.asyncio
async def test_generate_audio_joins_encoded_chunks():
    """Non-streaming accumulates encoded bytes as they arrive, never raw PCM."""
    service = await _stubbed_service()

    async def fake_stream(*args, **kwargs):
        assert kwargs["output_format"] == "mp3"
        for part in (b"id3", b"frame1", b"", b"frame2"):
            yield AudioChunk(
                np.array([], dtype=np.int16),
                word_timestamps=[
                    WordTimestamp(word=part.decode(), start_time=0.0, end_time=0.05)
                ]
                if part
                else [],
                output=part,
            )

    service.generate_audio_stream = fake_stream

    result = await service.generate_audio(
        "hi", "af_heart", MagicMock(), output_format="mp3"
    )

    assert result.output == b"id3frame1frame2"
    assert [t.word for t in result.word_timestamps] == ["id3", "frame1", "frame2"]


@pytest.mark.asyncio
async def test_generate_audio_wav_header_carries_real_sizes():
    """Non-streamed WAV is complete, so its sizes must not keep the streaming placeholder (#586)."""
    service = await _stubbed_service()
    audio = (np.sin(np.linspace(0, 200, 4800)) * 20000).astype(np.int16)
    writer = StreamingAudioWriter("wav", sample_rate=24000)

    async def fake_stream(*args, **kwargs):
        empty = np.array([], dtype=np.int16)
        yield AudioChunk(empty, output=writer.write_chunk(audio))
        yield AudioChunk(empty, output=writer.write_chunk(audio))
        yield AudioChunk(empty, output=writer.write_chunk(finalize=True))

    service.generate_audio_stream = fake_stream

    result = await service.generate_audio("hi", "af_heart", writer, output_format="wav")

    assert struct.unpack("<I", result.output[4:8])[0] == len(result.output) - 8
    with wave.open(io.BytesIO(result.output)) as wav:
        assert wav.getnframes() == 2 * len(audio)


def test_set_wav_sizes_keeps_placeholder_past_4_gib():
    """Sizes past 4 GiB do not fit the header, so the WAV is returned unchanged."""

    class Huge(bytes):
        def __len__(self):
            return 0x1_0000_0000

    data = Huge(b"RIFF\xff\xff\xff\xffWAVE")
    assert set_wav_sizes(data) is data


@pytest.mark.asyncio
async def test_pause_budget_survives_voice_tag_segmentation():
    """Per-segment splitting must not reset the request's pause budget."""
    service = await _stubbed_service()

    with pytest.raises(ValueError, match="exceeds"):
        async for _ in service.generate_audio_stream(
            "[voice:af_bella] [pause:60s] [voice:bm_george] [pause:60s] " * 3,
            "af_heart",
            MagicMock(),
            output_format=None,
            allow_voice_tags=True,
        ):
            pass


@pytest.mark.asyncio
async def test_generate_audio_with_nothing_speakable_raises():
    """Tags-only input is a ValueError the routers map to a 400, not an IndexError"""
    service = await _stubbed_service()

    with (
        patch("api.src.services.tts_service.settings.unspoken_input_pause_s", 0),
        pytest.raises(ValueError, match="no speakable text"),
    ):
        await service.generate_audio(
            "[voice:af_bella] [voice:bm_george]",
            "af_heart",
            MagicMock(),
            allow_voice_tags=True,
        )


@pytest.mark.asyncio
async def test_unspoken_input_streams_silence_and_finalizes():
    """Nothing to say yields a short silence and still finalizes (#579)"""
    service = await _stubbed_service()
    finalized = []
    original = service._process_chunk

    def capture(*args, **kwargs):
        finalized.append(kwargs.get("is_last"))
        return original(*args, **kwargs)

    service._process_chunk = capture

    with patch("api.src.services.tts_service.settings.unspoken_input_pause_s", 0.3):
        chunks = [
            chunk
            async for chunk in service.generate_audio_stream(
                "[voice:af_bella] [voice:bm_george]",
                "af_heart",
                MagicMock(),
                output_format=None,
                allow_voice_tags=True,
            )
        ]

    assert sum(len(chunk.audio) for chunk in chunks) == 7200
    assert finalized == [True]


@pytest.mark.asyncio
@pytest.mark.parametrize("speed_mode", ["model", "stretch"])
@pytest.mark.parametrize("output_format", ["mp3", "wav"])
async def test_unspoken_input_encodes_silence(monkeypatch, output_format, speed_mode):
    monkeypatch.setattr("api.src.services.tts_service.settings.speed_mode", speed_mode)
    service = await _stubbed_service()
    del service._process_chunk
    writer = StreamingAudioWriter(output_format, 24000)

    with patch("api.src.services.tts_service.settings.unspoken_input_pause_s", 0.3):
        chunks = [
            chunk
            async for chunk in service.generate_audio_stream(
                "[voice:af_bella] [voice:bm_george]",
                "af_heart",
                writer,
                output_format=output_format,
                allow_voice_tags=True,
            )
        ]
    writer.close()

    encoded = b"".join(chunk.output for chunk in chunks if chunk.output)
    with av.open(io.BytesIO(encoded)) as container:
        samples = sum(frame.samples for frame in container.decode(audio=0))
    assert samples / 24000 == pytest.approx(0.3, abs=0.1)


@pytest.mark.asyncio
@pytest.mark.parametrize("speed_mode", ["model", "stretch"])
async def test_text_that_yields_no_audio_gets_silence(monkeypatch, speed_mode):
    monkeypatch.setattr("api.src.services.tts_service.settings.speed_mode", speed_mode)
    service = await _stubbed_service()

    async def no_audio(*args, **kwargs):
        return
        yield

    service._process_chunk = no_audio

    with patch("api.src.services.tts_service.settings.unspoken_input_pause_s", 0.3):
        chunks = [
            chunk
            async for chunk in service.generate_audio_stream(
                "Hello there.", "af_heart", MagicMock(), output_format=None
            )
        ]

    assert sum(len(chunk.audio) for chunk in chunks) == 7200


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "text,pause_s,expected_lengths",
    [
        ("Hello there.", 0.3, [2400]),
        ("[voice:af_bella] [voice:bm_george]", 0, []),
    ],
)
async def test_no_silence_after_speech_or_when_disabled(
    text, pause_s, expected_lengths
):
    service = await _stubbed_service()

    with patch("api.src.services.tts_service.settings.unspoken_input_pause_s", pause_s):
        chunks = [
            chunk
            async for chunk in service.generate_audio_stream(
                text,
                "af_heart",
                MagicMock(),
                output_format=None,
                allow_voice_tags=True,
            )
        ]

    assert [len(chunk.audio) for chunk in chunks] == expected_lengths


@pytest.mark.asyncio
async def test_unspoken_input_stays_empty_without_silence():
    """Websocket contexts opt out, so markup lines don't pause a reply mid-stream"""
    service = await _stubbed_service()

    with patch("api.src.services.tts_service.settings.unspoken_input_pause_s", 0.3):
        chunks = [
            chunk
            async for chunk in service.generate_audio_stream(
                "[voice:af_bella] [voice:bm_george]",
                "af_heart",
                MagicMock(),
                output_format=None,
                allow_voice_tags=True,
                silence_unspoken=False,
            )
        ]

    assert chunks == []


@pytest.mark.asyncio
async def test_failed_chunk_raises_instead_of_dropping_speech():
    """A chunk that fails to generate must fail the request, not vanish from a 200."""
    model_manager = AsyncMock()
    model_manager.get_backend = MagicMock()
    model_manager.generate.side_effect = RuntimeError("model failed")
    with (
        patch("api.src.services.tts_service.get_model_manager") as mock_get_model,
        patch("api.src.services.tts_service.get_voice_manager") as mock_get_voice,
    ):
        mock_get_model.return_value = model_manager
        mock_get_voice.return_value = AsyncMock()
        service = await TTSService.create()
    service.get_voices_path = AsyncMock(return_value=("af_heart", "/p/af_heart.pt"))

    with pytest.raises(RuntimeError, match="model failed"):
        async for _ in service.generate_audio_stream(
            "Hello there.", "af_heart", MagicMock(), output_format=None
        ):
            pass


async def _tone_service():
    """A service on a KokoroV1 backend whose model yields 1s of 220Hz tone and records the speed it was asked for."""
    model_manager = AsyncMock()
    model_manager.get_backend = MagicMock(return_value=MagicMock(spec=KokoroV1))
    model_speeds = []

    async def generate(text, voice, speed, **kwargs):
        model_speeds.append(speed)
        t = np.arange(24000) / 24000
        yield AudioChunk(
            (0.5 * np.sin(2 * np.pi * 220 * t)).astype(np.float32),
            word_timestamps=[WordTimestamp(word="tone", start_time=0.2, end_time=0.8)],
        )

    model_manager.generate = generate
    with (
        patch("api.src.services.tts_service.get_model_manager") as mock_get_model,
        patch("api.src.services.tts_service.get_voice_manager") as mock_get_voice,
    ):
        mock_get_model.return_value = model_manager
        mock_get_voice.return_value = AsyncMock()
        service = await TTSService.create()
    service.get_voices_path = AsyncMock(return_value=("af_heart", "/p/af_heart.pt"))
    return service, model_speeds


async def _tone_chunks(service, speed):
    return [
        chunk
        async for chunk in service.generate_audio_stream(
            "Tone.",
            "af_heart",
            MagicMock(),
            speed=speed,
            output_format=None,
            return_timestamps=True,
        )
        if len(chunk.audio)
    ]


@pytest.mark.asyncio
async def test_stretch_mode_generates_at_1x_then_stretches(monkeypatch):
    """The model paces at 1.0x and atempo applies the request speed, timestamps included (issue #551)"""
    monkeypatch.setattr("api.src.services.tts_service.settings.speed_mode", "stretch")
    service, model_speeds = await _tone_service()

    chunks = await _tone_chunks(service, 2.0)
    chunk = AudioChunk(
        np.concatenate([c.audio for c in chunks]),
        [w for c in chunks for w in c.word_timestamps or []],
    )

    assert model_speeds == [1.0]
    assert len(chunk.audio) == pytest.approx(12000, abs=100)
    (stamp,) = chunk.word_timestamps
    assert (stamp.start_time, stamp.end_time) == pytest.approx((0.1, 0.4), abs=0.01)


@pytest.mark.asyncio
async def test_model_mode_passes_speed_to_the_model(monkeypatch):
    monkeypatch.setattr("api.src.services.tts_service.settings.speed_mode", "model")
    service, model_speeds = await _tone_service()

    chunks = await _tone_chunks(service, 2.0)
    chunk = AudioChunk(
        np.concatenate([c.audio for c in chunks]),
        [w for c in chunks for w in c.word_timestamps or []],
    )

    assert model_speeds == [2.0]
    assert len(chunk.audio) == pytest.approx(24000, abs=100)


@pytest.mark.parametrize(
    ("speed_mode", "pause_end"), [("model", 1.1), ("stretch", 0.55)]
)
@pytest.mark.asyncio
async def test_pauses_follow_speed_only_in_stretch_mode(
    monkeypatch, speed_mode, pause_end
):
    monkeypatch.setattr("api.src.services.tts_service.settings.speed_mode", speed_mode)
    service = await _stubbed_service()

    timings = []
    async for _ in service.generate_audio_stream(
        "One. [pause:1s] Two.",
        "af_heart",
        MagicMock(),
        speed=2.0,
        output_format=None,
        timings=timings,
    ):
        pass

    assert [(t["text"].strip(), t["start"], t["end"]) for t in timings][1] == (
        "",
        0.05 if speed_mode == "stretch" else 0.1,
        pause_end,
    )


@pytest.mark.asyncio
async def test_stretched_mp3_stream_finalizes_at_the_new_length(monkeypatch):
    """Stretching per chunk must survive encode and finalize, not just raw output"""
    monkeypatch.setattr("api.src.services.tts_service.settings.speed_mode", "stretch")

    async def decoded_samples(speed):
        service, _ = await _tone_service()
        writer = StreamingAudioWriter("mp3", sample_rate=24000)
        blob = b"".join(
            [
                chunk.output
                async for chunk in service.generate_audio_stream(
                    "Tone.", "af_heart", writer, speed=speed, output_format="mp3"
                )
            ]
        )
        with av.open(io.BytesIO(blob)) as container:
            return sum(f.samples for f in container.decode(audio=0))

    assert await decoded_samples(1.0) - await decoded_samples(2.0) == pytest.approx(
        12000, abs=600
    )


async def test_stretch_stream_reuses_graph_and_keeps_delayed_words(monkeypatch):
    from api.src.services.audio import AudioFilterStream

    monkeypatch.setattr("api.src.services.tts_service.settings.speed_mode", "stretch")
    service, _ = await _tone_service()
    graphs = []
    original = AudioFilterStream.push

    def observe(self, audio):
        result = original(self, audio)
        graphs.append(self.graph)
        return result

    monkeypatch.setattr(AudioFilterStream, "push", observe)
    chunks = [
        chunk
        async for chunk in service.generate_audio_stream(
            "One. [pause:0.2s] Two.",
            "af_heart",
            MagicMock(),
            speed=1.5,
            output_format=None,
            return_timestamps=True,
        )
    ]
    assert len(graphs) >= 3
    assert graphs[0] is not None
    assert all(graph is graphs[0] for graph in graphs)
    words = [word for chunk in chunks for word in chunk.word_timestamps or []]
    assert len(words) == 2
    assert words[1].start_time > words[0].end_time
    assert sum(len(c.audio) for c in chunks) == pytest.approx(35200, abs=100)


async def test_filtered_stream_closes_graph_on_generator_close(monkeypatch):
    from api.src.services.audio import AudioFilterStream

    monkeypatch.setattr("api.src.services.tts_service.settings.speed_mode", "stretch")
    service, _ = await _tone_service()
    processors = []
    original = AudioFilterStream.push

    def observe(self, audio):
        processors.append(self)
        return original(self, audio)

    monkeypatch.setattr(AudioFilterStream, "push", observe)
    stream = service.generate_audio_stream(
        "Hello.",
        "af_heart",
        MagicMock(),
        speed=1.5,
        output_format=None,
    )
    assert len((await anext(stream)).audio) > 0
    await stream.aclose()
    assert processors and all(p.graph is None for p in processors)


async def test_stretch_rate_changes_preserve_words_and_timing(monkeypatch):
    monkeypatch.setattr("api.src.services.tts_service.settings.speed_mode", "stretch")
    service, model_speeds = await _tone_service()
    timings = []
    chunks = [
        chunk
        async for chunk in service.generate_audio_stream(
            "One. [rate:2] Two. [pause:0.4s] [rate:0.5] Three.",
            "af_heart",
            MagicMock(),
            speed=1.0,
            output_format=None,
            allow_voice_tags=True,
            return_timestamps=True,
            timings=timings,
        )
    ]
    assert model_speeds == [1.0, 1.0, 1.0]
    words = [w for c in chunks for w in c.word_timestamps or []]
    assert len(words) == 3
    assert [w.start_time for w in words] == pytest.approx(
        [0.199, 1.0975, 2.096], abs=0.01
    )
    assert sum(len(c.audio) for c in chunks) / 24000 == pytest.approx(3.693, abs=0.01)
    assert timings[-1]["end"] == pytest.approx(3.693, abs=0.01)


@pytest.mark.parametrize("mode", ["model", "stretch"])
@pytest.mark.parametrize("normalize", [False, True])
@pytest.mark.parametrize("format", ["pcm", "wav", "mp3", "flac", "aac", "opus"])
async def test_speed_and_normalization_encode_complete_stream(
    monkeypatch, mode, normalize, format
):
    monkeypatch.setattr("api.src.services.tts_service.settings.speed_mode", mode)
    monkeypatch.setattr(
        "api.src.services.tts_service.settings.normalize_audio", normalize
    )
    service, _ = await _tone_service()
    writer = StreamingAudioWriter(format, 24000)
    chunks = [
        chunk
        async for chunk in service.generate_audio_stream(
            "Tone.",
            "af_heart",
            writer,
            speed=1.5,
            output_format=format,
            return_timestamps=True,
        )
    ]
    blob = b"".join(chunk.output for chunk in chunks)
    if format == "pcm":
        audio = np.frombuffer(blob, dtype=np.int16).astype(np.float32) / 32768
        seconds = len(audio) / 24000
    else:
        with av.open(io.BytesIO(blob)) as container:
            frames = list(container.decode(audio=0))
        seconds = sum(f.samples / f.sample_rate for f in frames)
        audio = np.concatenate([f.to_ndarray().reshape(-1) for f in frames])
    expected = 2 / 3 if mode == "stretch" else 1.0
    assert seconds == pytest.approx(expected, abs=0.15)
    assert np.all(np.isfinite(audio))
    words = [w for c in chunks for w in c.word_timestamps or []]
    assert len(words) == 1
    assert words[0].end_time <= seconds + 0.02
    if format == "pcm" and normalize:
        assert abs(audio).max() < 0.96


@pytest.mark.asyncio
async def test_model_mode_pause_keeps_encoded_stream_complete(monkeypatch):
    """The unified stream encodes speech around a pause and keeps its timeline."""
    monkeypatch.setattr("api.src.services.tts_service.settings.speed_mode", "model")
    monkeypatch.setattr("api.src.services.tts_service.settings.normalize_audio", False)
    service, _ = await _tone_service()
    writer = StreamingAudioWriter("mp3", 24000)
    timings = []
    chunks = [
        chunk
        async for chunk in service.generate_audio_stream(
            "Tone. [pause:0.5s] Tone.",
            "af_heart",
            writer,
            output_format="mp3",
            return_timestamps=True,
            timings=timings,
        )
    ]
    writer.close()
    blob = b"".join(chunk.output for chunk in chunks if chunk.output)
    with av.open(io.BytesIO(blob)) as container:
        seconds = sum(f.samples / f.sample_rate for f in container.decode(audio=0))
    assert seconds == pytest.approx(2.5, abs=0.2)
    assert [t["text"].strip() for t in timings] == ["Tone.", "", "Tone."]
    assert [t["start"] for t in timings] == pytest.approx([0.0, 0.998, 1.498], abs=0.01)
    assert [t["end"] for t in timings] == pytest.approx([0.998, 1.498, 2.496], abs=0.01)
    words = [w for chunk in chunks for w in chunk.word_timestamps or []]
    assert [w.start_time for w in words] == pytest.approx([0.2, 1.698], abs=0.02)


async def test_default_mode_does_not_create_filter(monkeypatch):
    monkeypatch.setattr("api.src.services.tts_service.settings.speed_mode", "model")
    monkeypatch.setattr("api.src.services.tts_service.settings.normalize_audio", False)

    def forbidden(*args, **kwargs):
        pytest.fail("default mode must not allocate a filter graph")

    monkeypatch.setattr("api.src.services.tts_service.AudioFilterStream", forbidden)
    service, _ = await _tone_service()
    chunks = [
        c
        async for c in service.generate_audio_stream(
            "Hello.",
            "af_heart",
            MagicMock(),
            output_format=None,
        )
    ]
    assert sum(len(c.audio) for c in chunks) > 0


async def test_cancel_waits_for_filter_worker_before_cleanup(monkeypatch):
    import asyncio
    import threading

    from api.src.services.audio import AudioFilterStream

    monkeypatch.setattr("api.src.services.tts_service.settings.speed_mode", "stretch")
    entered, release = threading.Event(), threading.Event()
    processors = []
    original = AudioFilterStream.push

    def slow_push(self, audio):
        processors.append(self)
        entered.set()
        assert release.wait(5)
        assert self.graph is not None
        return original(self, audio)

    monkeypatch.setattr(AudioFilterStream, "push", slow_push)
    service, _ = await _tone_service()
    stream = service.generate_audio_stream(
        "Hello.",
        "af_heart",
        MagicMock(),
        speed=1.5,
        output_format=None,
    )
    task = asyncio.create_task(anext(stream))
    assert await asyncio.to_thread(entered.wait, 5)
    task.cancel()
    await asyncio.sleep(0)
    assert not task.done()
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert processors[0].graph is None
