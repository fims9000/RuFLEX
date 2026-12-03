"""Linux launch of the existing local FastAPI/Vite Studio (no installer)."""
from __future__ import annotations

from contextlib import ExitStack
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from urllib.request import build_opener, ProxyHandler

# The pure port-number helper does not use Win32. Keep its validation contract.
from run_studio_windows import ports

ROOT = Path(__file__).resolve().parents[1]


def child_environment(root: Path, inherited: dict[str, str], api: int, studio: int) -> dict[str, str]:
    env = dict(inherited)
    env.pop("PYTHONHOME", None)
    env.update(PYTHONPATH=str(root / "src"), PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1",
               RUFLEX_API_PORT=str(api), RUFLEX_STUDIO_PORT=str(studio),
               VITE_RUFLEX_API_URL=f"http://127.0.0.1:{api}")
    env.setdefault("VITE_RUFLEX_UI_LANG", "ru")
    # The existing guard and model-artifact verification are OS-independent.
    # Retain them in local Linux mode without the Windows-only UI qualification copy.
    env.update(RUFLEX_WINDOWS_ALPHA="1", VITE_RUFLEX_WINDOWS_ALPHA="0")
    return env


def check_free(port):
    # Allow a legitimate restart after TIME_WAIT, but not a live listener.
    # listen() also detects a conflicting listening socket when both use REUSEADDR.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(("127.0.0.1", port))
            sock.listen(1)
        except OSError as exc:
            raise RuntimeError(f"127.0.0.1:{port} is already in use or unavailable; no existing process was changed") from exc


def wait_ready(url, processes, stop, *, health=False, timeout=90):
    opener = build_opener(ProxyHandler({}))
    deadline = time.monotonic() + timeout
    while not stop.is_set() and time.monotonic() < deadline:
        if any(p.poll() is not None for p in processes):
            raise RuntimeError("A RuFLEX service exited during startup; inspect the logs.")
        try:
            with opener.open(url, timeout=1) as response:
                body = response.read(1024 * 1024)
                ready = response.status == 200 and (json.loads(body) == {"status": "ok", "service": "ruflex-studio"}
                                                    if health else b"<html" in body.lower())
            if ready and all(p.poll() is None for p in processes):
                return True
        except (OSError, ValueError):
            pass
        stop.wait(0.2)
    if stop.is_set():
        return False
    raise RuntimeError(f"RuFLEX service did not become ready: {url}")


def stop_services(processes):
    # All groups are created by this launcher via start_new_session=True.
    # Never find/kill processes by their listening port.
    for p in reversed(processes):
        try:
            os.killpg(p.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    deadline = time.monotonic() + 8
    for p in reversed(processes):
        try:
            p.wait(timeout=max(0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            pass
    # A service may have left an owned descendant. Terminate only these groups.
    for p in reversed(processes):
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        p.wait(timeout=5)


def main():
    if sys.platform != "linux" or sys.version_info < (3, 11):
        raise RuntimeError("Linux and Python 3.11+ are required.")
    api, studio = ports(os.environ)
    env = child_environment(ROOT, dict(os.environ), api, studio)
    node = shutil.which("node", path=env.get("PATH"))
    if not node:
        raise RuntimeError("Node.js is missing. See START_HERE_RU.md.")
    frontend = ROOT / "frontend"
    vite = frontend / "node_modules/vite/bin/vite.js"
    if not vite.is_file():
        raise RuntimeError("Frontend dependencies missing. Run bash INSTALL.sh.")
    # Check both ports before launching either process.
    for port in (api, studio):
        check_free(port)
    subprocess.run([node, str(frontend / "scripts/check-node-version.mjs")], cwd=frontend, env=env, check=True, timeout=15)
    subprocess.run([sys.executable, "-B", "-c", "import ruflex.api.main, uvicorn"], cwd=ROOT, env=env, check=True, timeout=90)
    # Do not resolve sys.executable: a venv Python may be a symlink to system Python.
    python = sys.executable
    log_dir = Path(tempfile.mkdtemp(prefix="ruflex-linux-"))
    print(f"RuFLEX Studio logs: {log_dir}", flush=True)
    stop = threading.Event()
    old_handlers = {sig: signal.signal(sig, lambda *_: stop.set()) for sig in (signal.SIGINT, signal.SIGTERM)}
    processes = []
    with ExitStack() as stack:
        def launch(label, args, cwd):
            log = stack.enter_context((log_dir / f"{label}.log").open("wb", buffering=0))
            processes.append(subprocess.Popen(args, cwd=cwd, env=env, stdin=subprocess.DEVNULL,
                                              stdout=log, stderr=subprocess.STDOUT, start_new_session=True))
        try:
            launch("api", [python, "-B", "-m", "uvicorn", "ruflex.api.main:app", "--host", "127.0.0.1", "--port", str(api)], ROOT)
            launch("studio", [node, str(vite), "--host", "127.0.0.1", "--port", str(studio), "--strictPort"], frontend)
            url = f"http://127.0.0.1:{studio}/"
            if not wait_ready(f"http://127.0.0.1:{api}/api/health", processes, stop, health=True):
                return 0
            if not wait_ready(url, processes, stop):
                return 0
            print(f"\nRuFLEX Studio is ready at {url}\nPress Ctrl-C to stop RuFLEX after saving and finishing jobs.\n", flush=True)
            # A GUI is optional; no external desktop service is killed on shutdown.
            opener = shutil.which("xdg-open")
            if env.get("RUFLEX_OPEN_BROWSER", "1") != "0" and opener and (env.get("DISPLAY") or env.get("WAYLAND_DISPLAY")):
                try:
                    subprocess.Popen([opener, url], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                     stderr=subprocess.DEVNULL, start_new_session=True)
                except OSError:
                    print(f"Open {url} in your browser.", flush=True)
            while not stop.wait(0.2):
                if any(p.poll() is not None for p in processes):
                    raise RuntimeError("A RuFLEX service exited; inspect the logs.")
        finally:
            try:
                stop_services(processes)
            finally:
                for sig, handler in old_handlers.items():
                    signal.signal(sig, handler)
    print("RuFLEX Studio stopped.", flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f"RuFLEX Studio: {exc}", file=sys.stderr, flush=True)
        raise SystemExit(1)
