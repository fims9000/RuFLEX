"""Native Windows entry point for the existing local FastAPI / Vite Studio."""
from __future__ import annotations

from contextlib import ExitStack
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from urllib.request import build_opener, ProxyHandler
import uuid

ROOT = Path(__file__).resolve().parents[1]


def ports(env):
    values = []
    for key, default in (("RUFLEX_API_PORT", "8010"), ("RUFLEX_STUDIO_PORT", "5173")):
        raw = env.get(key) or default
        if not re.fullmatch(r"[0-9]{1,5}", raw) or not 0 < int(raw) < 65536:
            raise ValueError(f"Invalid {key}: {raw!r}")
        values.append(int(raw))
    if values[0] == values[1]:
        raise ValueError("API and Studio ports must be different")
    return tuple(values)


def child_environment(root, inherited, api_port, studio_port):
    env = {key.upper(): value for key, value in inherited.items()}
    # Bind imports to this copy, not an editable installation in another tree.
    env.update(PYTHONPATH=str(root / "src"), PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1",
               RUFLEX_API_PORT=str(api_port), RUFLEX_STUDIO_PORT=str(studio_port),
               VITE_RUFLEX_API_URL=f"http://127.0.0.1:{api_port}")
    env.setdefault("VITE_RUFLEX_UI_LANG", "ru")
    env.update(RUFLEX_WINDOWS_ALPHA="1", VITE_RUFLEX_WINDOWS_ALPHA="1")
    return env


def check_free(port):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        try:
            sock.bind(("127.0.0.1", port))
        except OSError as exc:
            raise RuntimeError(f"127.0.0.1:{port} is already in use or unavailable; no existing process was changed") from exc


def wait_ready(url, processes, *, health=False, timeout=60):
    opener = build_opener(ProxyHandler({}))
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if any(process.poll() is not None for process in processes):
            raise RuntimeError("A RuFLEX service exited during startup")
        try:
            with opener.open(url, timeout=1) as response:
                body = response.read(1024 * 1024)
                ready = response.status == 200 and (
                    json.loads(body) == {"status": "ok", "service": "ruflex-studio"}
                    if health else b"<html" in body.lower()
                )
            if ready and all(process.poll() is None for process in processes):
                return
        except (OSError, ValueError):
            pass
        time.sleep(0.2)
    raise RuntimeError(f"RuFLEX service did not become ready: {url}")


def wait_for_enter(stop):
    # EOF is not an explicit stop request, e.g. a detached invocation.
    try:
        # Unbuffered input avoids holding the Python text stream lock at shutdown.
        while True:
            value = os.read(sys.stdin.fileno(), 1)
            if not value:
                return
            if value in (b"\r", b"\n"):
                stop.set()
                return
    except (OSError, ValueError):
        pass


def main():
    if os.name != "nt":
        raise RuntimeError("Use scripts/run_studio.sh on Linux")
    # Reuse the existing small Win32 adapter; no new process manager or QA runner.
    from qa._windows import OwnedJob, listening_ports

    inherited = {key.upper(): value for key, value in os.environ.items()}
    api_port, studio_port = ports(inherited)
    env = child_environment(ROOT, inherited, api_port, studio_port)
    python = Path(sys.executable).resolve()
    node = shutil.which("node.exe", path=env.get("PATH"))
    if not node:
        for key, suffix in (("PROGRAMFILES", "nodejs"), ("LOCALAPPDATA", "Programs/nodejs")):
            if env.get(key):
                directory = Path(env[key]) / suffix
                if (directory / "node.exe").is_file() and (directory / "npm.cmd").is_file():
                    env["PATH"] = str(directory) + os.pathsep + env.get("PATH", "")
                    node = str(directory / "node.exe")
                    break
    if not node:
        raise RuntimeError("Не найден Node.js. Установите поддерживаемую версию из инструкции.")
    vite = ROOT / "frontend/node_modules/vite/bin/vite.js"
    checker = ROOT / "frontend/scripts/check-node-version.mjs"
    if not vite.is_file() or not checker.is_file():
        raise RuntimeError("Не установлены зависимости интерфейса. Запустите INSTALL.cmd.")
    if sys.version_info < (3, 11):
        raise RuntimeError("Требуется Python 3.11+ x64 и локальная среда. Запустите INSTALL.cmd.")
    # Check both ports before starting either service; never kill an existing process.
    for port in (api_port, studio_port):
        check_free(port)
    subprocess.run([node, str(checker)], cwd=ROOT / "frontend", env=env, check=True, timeout=15)
    subprocess.run([str(python), "-B", "-c", "import ruflex.api.main; import uvicorn"],
                   cwd=ROOT, env=env, check=True, timeout=60)
    log_dir = Path(tempfile.mkdtemp(prefix="ruflex-studio-"))
    print(f"RuFLEX Studio logs: {log_dir}", flush=True)
    stop = threading.Event()
    with ExitStack() as stack:
        job = stack.enter_context(OwnedJob("Local\\RuFLEX.Studio." + uuid.uuid4().hex))
        devnull = stack.enter_context(open(os.devnull, "rb", buffering=0))
        processes = []
        def launch(label, args, cwd):
            stdout = stack.enter_context((log_dir / f"{label}.out.log").open("wb", buffering=0))
            stderr = stack.enter_context((log_dir / f"{label}.err.log").open("wb", buffering=0))
            child = stack.enter_context(job.start(args[0], subprocess.list2cmdline(args), cwd, env,
                                                  (devnull, stdout, stderr)))
            processes.append(child)
        try:
            launch("api", [str(python), "-B", "-m", "uvicorn", "ruflex.api.main:app", "--host", "127.0.0.1", "--port", str(api_port)], ROOT)
            launch("studio", [node, str(vite), "--host", "127.0.0.1", "--port", str(studio_port), "--strictPort"], ROOT / "frontend")
            wait_ready(f"http://127.0.0.1:{api_port}/api/health", processes, health=True)
            wait_ready(f"http://127.0.0.1:{studio_port}/", processes)
            print(f"Готово. Откройте http://127.0.0.1:{studio_port}/ (RuFLEX Studio is ready)", flush=True)
            print(f"API health: http://127.0.0.1:{api_port}/api/health", flush=True)
            print("Для остановки сохраните работу и нажмите Enter или Ctrl-C.", flush=True)
            threading.Thread(target=wait_for_enter, args=(stop,), daemon=True).start()
            while not stop.wait(0.25):
                if any(process.poll() is not None for process in processes):
                    raise RuntimeError("A RuFLEX service exited; stopping the other launcher-owned service")
        except KeyboardInterrupt:
            pass
        finally:
            if job.active():
                job.terminate()
            deadline = time.monotonic() + 10
            while job.active() and time.monotonic() < deadline:
                time.sleep(0.1)
            if job.active():
                raise RuntimeError("Owned services did not stop within the limit")
            deadline = time.monotonic() + 5
            while listening_ports((api_port, studio_port)) and time.monotonic() < deadline:
                time.sleep(0.1)
            if listening_ports((api_port, studio_port)):
                raise RuntimeError("A port remains occupied; no unrelated process was terminated")
    print("Программа остановлена. (RuFLEX Studio stopped; owned services exited.)", flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f"RuFLEX Studio: {exc}", file=sys.stderr, flush=True)
        raise SystemExit(1)
