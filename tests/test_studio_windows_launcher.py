"""Pure launcher regressions; actual Win32 / browser acceptance is separate."""
import importlib.util
from pathlib import Path
import socket

import pytest


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("studio_windows_launcher", ROOT / "scripts/run_studio_windows.py")
launcher = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(launcher)


def test_default_and_overridden_ports():
    assert launcher.ports({}) == (8010, 5173)
    assert launcher.ports({"RUFLEX_API_PORT": "8011", "RUFLEX_STUDIO_PORT": "05174"}) == (8011, 5174)


@pytest.mark.parametrize("value", ["0", "65536", "-1", "x", "1&2"])
def test_invalid_port(value):
    with pytest.raises(ValueError, match="Invalid RUFLEX_API_PORT"):
        launcher.ports({"RUFLEX_API_PORT": value})


def test_equal_ports_rejected():
    with pytest.raises(ValueError, match="must be different"):
        launcher.ports({"RUFLEX_API_PORT": "5173"})


def test_child_env_selects_this_source_and_agreed_urls(tmp_path):
    env = launcher.child_environment(tmp_path, {"Path": "ordinary", "PythonPath": "stale"}, 8011, 5174)
    assert env["PATH"] == "ordinary"
    assert "Path" not in env and "PythonPath" not in env
    assert env["PYTHONPATH"] == str(tmp_path / "src")
    assert env["VITE_RUFLEX_API_URL"] == "http://127.0.0.1:8011"
    assert env["RUFLEX_STUDIO_PORT"] == "5174"
    assert env["VITE_RUFLEX_UI_LANG"] == "ru"


def test_occupied_port_rejected_without_closing_listener():
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        port = listener.getsockname()[1]
        with pytest.raises(RuntimeError, match="no existing process was changed"):
            launcher.check_free(port)
        with socket.create_connection(("127.0.0.1", port), timeout=1):
            conn, _ = listener.accept()
            conn.close()
