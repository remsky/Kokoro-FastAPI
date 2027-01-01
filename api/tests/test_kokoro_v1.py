from types import SimpleNamespace
from unittest.mock import ANY, MagicMock, patch

import pytest
import torch

from api.src.core.config import settings
from api.src.inference.kokoro_v1 import KokoroV1, _configure_rocm_backend


@pytest.fixture
def kokoro_backend():
    """Create a KokoroV1 instance for testing."""
    return KokoroV1()


def test_initial_state(kokoro_backend):
    """Test initial state of KokoroV1."""
    assert not kokoro_backend.is_loaded
    assert kokoro_backend._model is None
    assert kokoro_backend._pipelines == {}  # Now using dict of pipelines
    # Device should be set based on settings
    assert kokoro_backend.device in ["cuda", "cpu", "mps"]


@patch("torch.cuda.is_available", return_value=True)
@patch("torch.cuda.memory_allocated", return_value=5e9)
def test_memory_management(mock_memory, mock_cuda, kokoro_backend):
    """Test GPU memory management functions."""
    # Patch backend so it thinks we have cuda
    with patch.object(kokoro_backend, "_device", "cuda"):
        # Test memory check
        with patch("api.src.inference.kokoro_v1.model_config") as mock_config:
            mock_config.pytorch_gpu.memory_threshold = 4
            assert kokoro_backend._check_memory() == True

            mock_config.pytorch_gpu.memory_threshold = 6
            assert kokoro_backend._check_memory() == False


@patch("torch.mps.driver_allocated_memory", return_value=5e9)
def test_mps_memory_management(mock_memory, kokoro_backend):
    with patch.object(kokoro_backend, "_device", "mps"):
        with patch("api.src.inference.kokoro_v1.model_config") as mock_config:
            mock_config.pytorch_gpu.memory_threshold = 4
            assert kokoro_backend._check_memory()

            mock_config.pytorch_gpu.memory_threshold = 6
            assert not kokoro_backend._check_memory()


@pytest.mark.parametrize("method", ["generate", "generate_from_tokens"])
async def test_generate_clears_mps_memory_over_threshold(method, kokoro_backend):
    kokoro_backend._model = MagicMock()
    mock_pipeline = MagicMock(return_value=iter([]))
    mock_pipeline.generate_from_tokens.return_value = iter([])
    with (
        patch.object(kokoro_backend, "_device", "mps"),
        patch.object(kokoro_backend, "_check_memory", return_value=True),
        patch.object(kokoro_backend, "_clear_memory") as mock_clear,
        patch("api.src.core.paths.load_voice_tensor", return_value=torch.ones(1)),
        patch("api.src.core.paths.save_voice_tensor"),
        patch("api.src.inference.kokoro_v1.KPipeline", return_value=mock_pipeline),
    ):
        async for _ in getattr(kokoro_backend, method)("test", "af_voice"):
            pass
    mock_clear.assert_called_once()


async def test_voice_cache_evicts_least_recently_used(kokoro_backend, monkeypatch):
    monkeypatch.setattr("api.src.inference.kokoro_v1.VOICE_CACHE_SIZE", 2)
    with patch("api.src.core.paths.load_voice_tensor", return_value=torch.ones(1)):
        await kokoro_backend._get_voice_tensor("a.pt")
        await kokoro_backend._get_voice_tensor("b.pt")
        await kokoro_backend._get_voice_tensor("a.pt")
        await kokoro_backend._get_voice_tensor("c.pt")
    assert [k.split(":")[0] for k in kokoro_backend._voice_cache] == ["a.pt", "c.pt"]


async def test_generation_does_not_block_event_loop(kokoro_backend):
    """Model calls run in a worker thread, so other requests and /health keep being served."""
    import asyncio
    import time

    kokoro_backend._model = MagicMock()

    def slow_pipeline(*args, **kwargs):
        for _ in range(3):
            time.sleep(0.1)
            yield SimpleNamespace(audio=torch.zeros(4), tokens=None, phonemes=None)

    ticks = 0

    async def ticker():
        nonlocal ticks
        while True:
            await asyncio.sleep(0.01)
            ticks += 1

    with (
        patch("api.src.core.paths.load_voice_tensor", return_value=torch.ones(1)),
        patch("api.src.core.paths.save_voice_tensor"),
        patch(
            "api.src.inference.kokoro_v1.KPipeline",
            return_value=MagicMock(side_effect=slow_pipeline),
        ),
    ):
        task = asyncio.create_task(ticker())
        chunks = [c async for c in kokoro_backend.generate("test", "af_voice")]
        task.cancel()
    assert len(chunks) == 3
    assert ticks > 10


async def test_concurrent_generations_take_turns_on_the_model(kokoro_backend):
    import asyncio
    import threading
    import time

    kokoro_backend._model = MagicMock()
    active = 0
    peak = 0
    guard = threading.Lock()

    def pipeline(*args, **kwargs):
        nonlocal active, peak
        for _ in range(3):
            with guard:
                active += 1
                peak = max(peak, active)
            time.sleep(0.02)
            with guard:
                active -= 1
            yield SimpleNamespace(audio=torch.zeros(4), tokens=None, phonemes=None)

    async def run():
        return [c async for c in kokoro_backend.generate("test", "af_voice")]

    with (
        patch("api.src.core.paths.load_voice_tensor", return_value=torch.ones(1)),
        patch("api.src.core.paths.save_voice_tensor"),
        patch(
            "api.src.inference.kokoro_v1.KPipeline",
            return_value=MagicMock(side_effect=pipeline),
        ),
    ):
        results = await asyncio.gather(run(), run(), run())
    assert [len(r) for r in results] == [3, 3, 3]
    assert peak == 1


def _oom_backend(kokoro_backend, outcomes):
    """Pipeline whose calls play out outcomes in order: an exception is raised, a list is iterated."""
    kokoro_backend._model = MagicMock()

    def run(*args, **kwargs):
        outcome = outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return iter(outcome)

    mock_pipeline = MagicMock(side_effect=run)
    mock_pipeline.generate_from_tokens.side_effect = run
    return mock_pipeline


def _audio_result():
    return SimpleNamespace(audio=torch.zeros(4), tokens=None, phonemes=None)


@pytest.mark.parametrize("method", ["generate", "generate_from_tokens"])
async def test_oom_retries_once_then_raises(method, kokoro_backend):
    outcomes = [RuntimeError("CUDA out of memory")] * 3
    mock_pipeline = _oom_backend(kokoro_backend, outcomes)
    with (
        patch.object(kokoro_backend, "_device", "cuda"),
        patch.object(kokoro_backend, "_check_memory", return_value=False),
        patch.object(kokoro_backend, "_clear_memory") as mock_clear,
        patch("api.src.core.paths.load_voice_tensor", return_value=torch.ones(1)),
        patch("api.src.core.paths.save_voice_tensor"),
        patch("api.src.inference.kokoro_v1.KPipeline", return_value=mock_pipeline),
    ):
        with pytest.raises(RuntimeError, match="out of memory"):
            async for _ in getattr(kokoro_backend, method)("test", "af_voice"):
                pass
    assert len(outcomes) == 1
    mock_clear.assert_called_once()


@pytest.mark.parametrize("method", ["generate", "generate_from_tokens"])
async def test_oom_retry_success_does_not_raise(method, kokoro_backend):
    outcomes = [RuntimeError("CUDA out of memory"), [_audio_result()]]
    mock_pipeline = _oom_backend(kokoro_backend, outcomes)
    with (
        patch.object(kokoro_backend, "_device", "cuda"),
        patch.object(kokoro_backend, "_check_memory", return_value=False),
        patch.object(kokoro_backend, "_clear_memory"),
        patch("api.src.core.paths.load_voice_tensor", return_value=torch.ones(1)),
        patch("api.src.core.paths.save_voice_tensor"),
        patch("api.src.inference.kokoro_v1.KPipeline", return_value=mock_pipeline),
    ):
        chunks = [c async for c in getattr(kokoro_backend, method)("test", "af_voice")]
    assert len(chunks) == 1


async def test_oom_after_audio_is_not_retried(kokoro_backend):
    def run(*args, **kwargs):
        yield _audio_result()
        raise RuntimeError("CUDA out of memory")

    kokoro_backend._model = MagicMock()
    mock_pipeline = MagicMock(side_effect=run)
    with (
        patch.object(kokoro_backend, "_device", "cuda"),
        patch.object(kokoro_backend, "_check_memory", return_value=False),
        patch.object(kokoro_backend, "_clear_memory") as mock_clear,
        patch("api.src.core.paths.load_voice_tensor", return_value=torch.ones(1)),
        patch("api.src.core.paths.save_voice_tensor"),
        patch("api.src.inference.kokoro_v1.KPipeline", return_value=mock_pipeline),
    ):
        chunks = []
        with pytest.raises(RuntimeError, match="out of memory"):
            async for chunk in kokoro_backend.generate("test", "af_voice"):
                chunks.append(chunk)
    assert len(chunks) == 1
    assert mock_pipeline.call_count == 1
    mock_clear.assert_not_called()


@patch("torch.cuda.empty_cache")
@patch("torch.cuda.synchronize")
def test_clear_memory(mock_sync, mock_clear, kokoro_backend):
    """Test memory clearing."""
    with patch.object(kokoro_backend, "_device", "cuda"):
        kokoro_backend._clear_memory()
        mock_clear.assert_called_once()
        mock_sync.assert_called_once()


def test_unload_with_pipelines(kokoro_backend):
    """Test model unloading with multiple pipelines."""
    # Mock loaded state with multiple pipelines
    kokoro_backend._model = MagicMock()
    pipeline_a = MagicMock()
    pipeline_e = MagicMock()
    kokoro_backend._pipelines = {"a": pipeline_a, "e": pipeline_e}
    kokoro_backend._voice_cache = {"af_heart.pt:cpu": MagicMock()}
    assert kokoro_backend.is_loaded

    # Test unload
    with patch.object(kokoro_backend, "_device", "cpu"):
        kokoro_backend.unload()
    assert not kokoro_backend.is_loaded
    assert kokoro_backend._model is None
    assert kokoro_backend._pipelines == {}  # All pipelines should be cleared
    assert kokoro_backend._voice_cache == {}  # Voice tensors should be released


def test_mps_unload_clears_cache_after_releasing_model(kokoro_backend, monkeypatch):
    kokoro_backend._model = MagicMock()
    kokoro_backend._pipelines = {"a": MagicMock()}
    kokoro_backend._voice_cache = {"af_heart.pt:mps": MagicMock()}

    def check_released():
        assert not kokoro_backend.is_loaded
        assert not kokoro_backend._pipelines
        assert not kokoro_backend._voice_cache

    monkeypatch.setattr(kokoro_backend, "_device", "mps")
    with patch("torch.mps.empty_cache", side_effect=check_released) as empty_cache:
        kokoro_backend.unload()

    empty_cache.assert_called_once_with()


@pytest.mark.asyncio
async def test_generate_validation(kokoro_backend):
    """Test generation validation."""
    with pytest.raises(RuntimeError, match="Model not loaded"):
        async for _ in kokoro_backend.generate("test", "voice"):
            pass


@pytest.mark.asyncio
async def test_generate_from_tokens_validation(kokoro_backend):
    """Test token generation validation."""
    with pytest.raises(RuntimeError, match="Model not loaded"):
        async for _ in kokoro_backend.generate_from_tokens("test tokens", "voice"):
            pass


def test_get_pipeline_creates_new(kokoro_backend):
    """Test that _get_pipeline creates new pipeline for new language code."""
    # Mock loaded state
    kokoro_backend._model = MagicMock()

    # Mock KPipeline
    mock_pipeline = MagicMock()
    with patch(
        "api.src.inference.kokoro_v1.KPipeline", return_value=mock_pipeline
    ) as mock_kpipeline:
        # Get pipeline for Spanish
        pipeline_e = kokoro_backend._get_pipeline("e")

        # Should create new pipeline with correct params
        mock_kpipeline.assert_called_once_with(
            lang_code="e",
            repo_id=settings.model_repo_id,
            model=kokoro_backend._model,
            device=kokoro_backend._device,
        )
        assert pipeline_e == mock_pipeline
        assert kokoro_backend._pipelines["e"] == mock_pipeline


def test_get_pipeline_reuses_existing(kokoro_backend):
    """Test that _get_pipeline reuses existing pipeline for same language code."""
    # Mock loaded state
    kokoro_backend._model = MagicMock()

    # Mock KPipeline
    mock_pipeline = MagicMock()
    with patch(
        "api.src.inference.kokoro_v1.KPipeline", return_value=mock_pipeline
    ) as mock_kpipeline:
        # Get pipeline twice for same language
        pipeline1 = kokoro_backend._get_pipeline("e")
        pipeline2 = kokoro_backend._get_pipeline("e")

        # Should only create pipeline once
        mock_kpipeline.assert_called_once()
        assert pipeline1 == pipeline2
        assert kokoro_backend._pipelines["e"] == mock_pipeline


@pytest.mark.asyncio
async def test_generate_uses_correct_pipeline(kokoro_backend):
    """Test that generate uses correct pipeline for language code."""
    # Mock loaded state
    kokoro_backend._model = MagicMock()

    # Mock voice path handling
    with (
        patch("api.src.core.paths.load_voice_tensor") as mock_load_voice,
        patch("api.src.core.paths.save_voice_tensor"),
    ):
        mock_load_voice.return_value = torch.ones(1)

        # Mock KPipeline
        mock_pipeline = MagicMock()
        mock_pipeline.return_value = iter([])  # Empty generator for testing
        with patch("api.src.inference.kokoro_v1.KPipeline", return_value=mock_pipeline):
            # Generate with Spanish voice and explicit lang_code
            async for _ in kokoro_backend.generate("test", "ef_voice", lang_code="e"):
                pass

            # Should create pipeline with Spanish lang_code and call it.
            assert "e" in kokoro_backend._pipelines
            mock_pipeline.assert_called_with(
                "test",
                voice=ANY,
                speed=1.0,
                model=kokoro_backend._model,
            )
            # The cached tensor goes to the pipeline directly, so nothing is
            # staged in the temp dir or kept in pipeline.voices
            assert torch.equal(mock_pipeline.call_args[1]["voice"], torch.ones(1))


@pytest.mark.asyncio
async def test_generate_skips_untimed_tokens(kokoro_backend):
    """A token misaki gave no phonemes has no start_ts; later words keep their timestamps (issue #249)."""
    kokoro_backend._model = MagicMock()
    tokens = [
        SimpleNamespace(text="What", start_ts=0.0, end_ts=0.2),
        SimpleNamespace(text="--", start_ts=None, end_ts=None),
        SimpleNamespace(text=" ", start_ts=0.2, end_ts=0.3),
        SimpleNamespace(text="key", start_ts=0.3, end_ts=0.5),
        SimpleNamespace(text="tail"),
    ]
    result = SimpleNamespace(
        audio=torch.zeros(24000), tokens=tokens, pred_dur=torch.ones(8), phonemes=""
    )

    with (
        patch("api.src.core.paths.load_voice_tensor", return_value=torch.ones(1)),
        patch("api.src.core.paths.save_voice_tensor"),
    ):
        mock_pipeline = MagicMock(return_value=iter([result]))
        with patch("api.src.inference.kokoro_v1.KPipeline", return_value=mock_pipeline):
            chunks = [
                c
                async for c in kokoro_backend.generate(
                    "What--key", "af_voice", lang_code="a", return_timestamps=True
                )
            ]

    assert [t.word for t in chunks[0].word_timestamps] == ["What", "key"]


def test_espeak_word_timestamps_basic():
    """Word times derived from pred_dur for an espeak (non-English) result."""
    from api.src.inference.kokoro_v1 import _espeak_word_timestamps

    # phonemes "ab cd": BOS=8, a=4, b=4, space=8, c=4, d=4, EOS=0
    # scale is 2/80 s per unit -> BOS 0.2s, each char 0.1s, space 0.2s
    pred_dur = torch.tensor([8, 4, 4, 8, 4, 4, 0])
    ts = _espeak_word_timestamps("hola mundo", "ab cd", pred_dur)

    assert [t.word for t in ts] == ["hola", "mundo"]
    assert ts[0].start_time == pytest.approx(0.2)
    assert ts[0].end_time == pytest.approx(0.4)
    assert ts[1].start_time == pytest.approx(0.6)
    assert ts[1].end_time == pytest.approx(0.8)


def test_espeak_word_timestamps_expansion():
    """Words espeak expands (numbers) are merged back via per-word g2p."""
    from api.src.inference.kokoro_v1 import _espeak_word_timestamps

    # Three text words but four phoneme groups ("1863" speaks as two words).
    phonemes = "a bb cc d"
    pred_dur = torch.tensor([0, 4] + [8, 4, 4] + [8, 4, 4] + [8, 4] + [0])

    def g2p(word):
        return ("bb cc" if word == "1863" else "x", None)

    ts = _espeak_word_timestamps("en 1863 el", phonemes, pred_dur, g2p=g2p)

    assert [t.word for t in ts] == ["en", "1863", "el"]
    # "1863" spans both expanded groups.
    assert ts[1].start_time == pytest.approx(0.3)
    assert ts[1].end_time == pytest.approx(0.9)
    # Whole-string timing stays monotonic and inside the clip.
    assert ts[0].end_time <= ts[1].start_time <= ts[2].start_time


def test_espeak_word_timestamps_unreconcilable():
    """Group/word count mismatch that g2p can't explain yields None."""
    from api.src.inference.kokoro_v1 import _espeak_word_timestamps

    phonemes = "a b c"
    pred_dur = torch.tensor([0, 4, 8, 4, 8, 4, 0])

    # g2p says every word is a single group: 2 != 3 -> give up.
    ts = _espeak_word_timestamps("uno dos", phonemes, pred_dur, g2p=lambda w: (w, None))
    assert ts is None

    # No g2p available -> also None.
    assert _espeak_word_timestamps("uno dos", phonemes, pred_dur) is None


def test_espeak_word_timestamps_degenerate_inputs():
    """Missing durations or empty text return None instead of raising."""
    from api.src.inference.kokoro_v1 import _espeak_word_timestamps

    assert _espeak_word_timestamps("hola", "abc", None) is None
    assert _espeak_word_timestamps("hola", "", torch.tensor([0, 0])) is None
    assert _espeak_word_timestamps("", "abc", torch.tensor([0, 4, 4, 4, 0])) is None
    # pred_dur too short for the phoneme string.
    assert _espeak_word_timestamps("hola", "abcdef", torch.tensor([0, 4])) is None


@pytest.fixture
def restore_cudnn():
    """Restore the global flag that _configure_rocm_backend mutates."""
    previous = torch.backends.cudnn.enabled
    yield
    torch.backends.cudnn.enabled = previous


def test_configure_rocm_backend_noop_on_cuda(restore_cudnn, monkeypatch):
    """A CUDA build must keep cuDNN enabled."""
    monkeypatch.setattr(torch.version, "hip", None)
    torch.backends.cudnn.enabled = True
    _configure_rocm_backend()
    assert torch.backends.cudnn.enabled is True


def test_configure_rocm_backend_disables_miopen_on_rocm(restore_cudnn, monkeypatch):
    """A ROCm build disables MIOpen to avoid per-shape kernel compilation."""
    monkeypatch.setattr(torch.version, "hip", "7.2.0")
    monkeypatch.setattr(settings, "enable_miopen", False)
    torch.backends.cudnn.enabled = True
    _configure_rocm_backend()
    assert torch.backends.cudnn.enabled is False


def test_configure_rocm_backend_opt_out(restore_cudnn, monkeypatch):
    """ENABLE_MIOPEN keeps MIOpen active."""
    monkeypatch.setattr(torch.version, "hip", "7.2.0")
    monkeypatch.setattr(settings, "enable_miopen", True)
    torch.backends.cudnn.enabled = True
    _configure_rocm_backend()
    assert torch.backends.cudnn.enabled is True
