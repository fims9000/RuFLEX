"""Linux launch contracts; the real frontend build remains a separate check."""
from pathlib import Path
import socket
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

ROOT = Path(__file__).resolve().parents[1]
# The launch module uses the existing platform-independent TCP helpers.
sys.path.insert(0, str(ROOT / "scripts"))
try:
    import run_studio_linux as launcher
finally:
    sys.path.pop(0)

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux process groups")


def test_environment_uses_this_source_and_local_mode(tmp_path):
    env = launcher.child_environment(tmp_path, {"PATH": "/bin", "PYTHONPATH": "other", "PYTHONHOME": "bad", "https_proxy": "keep", "VITE_RUFLEX_WINDOWS_ALPHA": "1"}, 8012, 5175)
    assert env["PYTHONPATH"] == str(tmp_path / "src")
    assert "PYTHONHOME" not in env
    assert env["https_proxy"] == "keep"
    assert env["VITE_RUFLEX_API_URL"] == "http://127.0.0.1:8012"
    assert env["RUFLEX_STUDIO_PORT"] == "5175"
    assert env["VITE_RUFLEX_UI_LANG"] == "ru"
    assert env["RUFLEX_WINDOWS_ALPHA"] == "1"
    assert env["VITE_RUFLEX_WINDOWS_ALPHA"] == "0"


@pytest.mark.parametrize("value", ["0", "65536", "-1", "abc", "00000001"])
def test_invalid_ports(value):
    with pytest.raises(ValueError):
        launcher.ports({"RUFLEX_STUDIO_PORT": value})


def test_equal_normalized_ports():
    with pytest.raises(ValueError):
        launcher.ports({"RUFLEX_API_PORT": "8010", "RUFLEX_STUDIO_PORT": "08010"})


@pytest.mark.parametrize("reuse", [False, True])
def test_occupied_port_is_not_touched(reuse):
    with socket.socket() as listener:
        if reuse:
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        port = listener.getsockname()[1]
        with pytest.raises(RuntimeError, match="no existing process was changed"):
            launcher.check_free(port)
        with socket.create_connection(("127.0.0.1", port), timeout=1):
            conn, _ = listener.accept()
            conn.close()


def test_can_restart_after_local_tcp_connection():
    with socket.socket() as listener:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        port = listener.getsockname()[1]
        with socket.create_connection(("127.0.0.1", port), timeout=1) as peer:
            conn, _ = listener.accept()
            with conn:
                conn.shutdown(socket.SHUT_WR)
                assert peer.recv(1) == b""
                peer.shutdown(socket.SHUT_WR)
                assert conn.recv(1) == b""
    launcher.check_free(port)


class Running:
    def poll(self):
        return None


class Exited:
    def poll(self):
        return 1


def test_detects_early_process_exit():
    with pytest.raises(RuntimeError, match="exited"):
        launcher.wait_ready("http://127.0.0.1:1", [Exited()], threading.Event())


def test_cancel_before_ready():
    stop = threading.Event()
    stop.set()
    assert launcher.wait_ready("http://127.0.0.1:1", [Running()], stop) is False


@pytest.mark.parametrize("health,body,expected", [
    (True, b'{"status":"ok","service":"ruflex-studio"}', True),
    (True, b'{"status":"ok","service":"foreign"}', False),
    (False, b'<!doctype html><html><body>Studio</body></html>', True),
    (False, b'not HTML', False),
])
def test_readiness_requires_expected_response(health, body, expected):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(body)
        def log_message(self, *args):
            pass
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            url = f"http://127.0.0.1:{server.server_port}/"
            if expected:
                assert launcher.wait_ready(url, [Running()], threading.Event(), health=health, timeout=0.5)
            else:
                with pytest.raises(RuntimeError, match="did not become ready"):
                    launcher.wait_ready(url, [Running()], threading.Event(), health=health, timeout=0.2)
        finally:
            server.shutdown()
            worker.join(2)


def test_stop_only_owned_process_groups():
    owned = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], start_new_session=True)
    foreign = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], start_new_session=True)
    try:
        launcher.stop_services([owned])
        assert owned.poll() is not None
        assert foreign.poll() is None
    finally:
        for child in (owned, foreign):
            if child.poll() is None:
                child.terminate()
            child.wait(timeout=5)
