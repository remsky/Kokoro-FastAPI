from pathlib import Path


def test_mac_gpu_start_script_binds_loopback_by_default():
    script = Path(__file__).resolve().parents[2] / "start-gpu_mac.sh"
    assert '--host "${HOST:-127.0.0.1}"' in script.read_text()
