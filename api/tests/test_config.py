"""Tests for settings loading."""

import sys
from types import SimpleNamespace

from api.src.core.config import Settings, unrecognized_env_file_keys


def _fake_torch(mps=False, cuda=False, xpu=False, has_xpu=True):
    fake = SimpleNamespace(
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: mps)),
        cuda=SimpleNamespace(is_available=lambda: cuda),
    )
    if has_xpu:
        fake.xpu = SimpleNamespace(is_available=lambda: xpu)
    return fake


# keys removed from Settings, plus ones that were never fields, that a real .env may still carry
STALE_KEYS = [
    "OUTPUT_DIR",
    "OUTPUT_DIR_SIZE_LIMIT_MB",
    "SAMPLE_RATE",
    "API_LOG_LEVEL",
    "DOWNLOAD_MODEL",
]


def test_unknown_env_file_keys_do_not_block_startup(tmp_path):
    """An upgraded install keeps its old .env, so a dropped key must not stop the server booting."""
    env_file = tmp_path / "dotenv"
    env_file.write_text(
        "\n".join(f"{k}=x" for k in STALE_KEYS) + "\nPORT=9001\n", encoding="utf-8"
    )

    settings = Settings(_env_file=str(env_file))

    assert settings.port == 9001  # real keys still load
    for key in STALE_KEYS:
        assert not hasattr(settings, key.lower())


def test_unrecognized_keys_are_reported(tmp_path, monkeypatch):
    """Ignoring a key silently would turn a typo'd setting into a wrong default with no signal."""
    env_file = tmp_path / "dotenv"
    env_file.write_text("DEFAULT_VOCE=af_bella\nPORT=9001\n", encoding="utf-8")
    monkeypatch.setitem(Settings.model_config, "env_file", str(env_file))

    assert unrecognized_env_file_keys() == ["DEFAULT_VOCE"]


def test_no_env_file_reports_nothing(tmp_path, monkeypatch):
    monkeypatch.setitem(Settings.model_config, "env_file", str(tmp_path / "absent"))
    assert unrecognized_env_file_keys() == []


def test_xpu_autodetected_when_no_other_gpu(monkeypatch):
    """Many laptops ship only an Intel iGPU, so autodetect must reach xpu instead of falling to CPU."""
    monkeypatch.setitem(sys.modules, "torch", _fake_torch(xpu=True))
    assert Settings(use_gpu=True).get_device() == "xpu"


def test_missing_xpu_attribute_falls_back_to_cpu(monkeypatch):
    """torch wheels without an xpu module must not raise during device detection."""
    monkeypatch.setitem(sys.modules, "torch", _fake_torch(has_xpu=False))
    assert Settings(use_gpu=True).get_device() == "cpu"
