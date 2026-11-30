"""Start the local Studio and API from Windows, macOS or Linux."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request


class StartupError(RuntimeError):
    pass


def local_port(value: str, name: str) -> int:
    if not value.isascii() or not value.isdecimal() or not 0 < int(value) < 65536:
        raise StartupError(f"{name} must be a TCP port from 1 to 65535.")
    return int(value)


def check_port(port: int) -> None:
    with socket.socket() as listener:
        try:
            listener.bind(("127.0.0.1", port))
        except OSError as error:
            raise StartupError(f"127.0.0.1:{port} is unavailable. Select another port.") from error


def stop_services(children: list[subprocess.Popen]) -> None:
    # Only direct, launcher-owned processes are stopped. Neither service uses reload.
    for child in reversed(children):
        if child.poll() is None:
            child.terminate()
    for child in reversed(children):
        try:
            child.wait(timeout=5)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()


def wait_for_services(children: list[subprocess.Popen], urls: list[str], timeout: float = 60) -> None:
    # A local health check must never be routed through an HTTP proxy.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    pending = set(urls)
    deadline = time.monotonic() + timeout
    while pending:
        for child in children:
            if child.poll() is not None:
                raise StartupError(f"A RuFLEX service exited during startup (status {child.returncode}).")
        for url in tuple(pending):
            try:
                with opener.open(url, timeout=0.5) as response:
                    if response.status == 200:
                        pending.remove(url)
            except (OSError, urllib.error.URLError):
                pass
        if pending:
            if time.monotonic() >= deadline:
                raise StartupError(f"Timed out waiting for {' and '.join(sorted(pending))}.")
            time.sleep(0.2)


def run(root: Path, environment: dict[str, str]) -> int:
    api_port = local_port(environment.get("RUFLEX_API_PORT", "8010"), "RUFLEX_API_PORT")
    studio_port = local_port(environment.get("RUFLEX_STUDIO_PORT", "5173"), "RUFLEX_STUDIO_PORT")
    if api_port == studio_port:
        raise StartupError("API and Studio ports must be different.")

    python = environment.get("RUFLEX_PYTHON")
    if not python:
        candidates = [root / ".venv" / "Scripts" / "python.exe", root / ".venv" / "bin" / "python"]
        python = next((str(path) for path in candidates if path.is_file()), None)
    if not python:
        raise StartupError("Create .venv and install '.[dev,studio]', or set RUFLEX_PYTHON.")
    node = shutil.which("node", path=environment.get("PATH"))
    if not node:
        raise StartupError("Node.js is required. Install the version declared in frontend/package.json.")
    vite = root / "frontend" / "node_modules" / "vite" / "bin" / "vite.js"
    if not vite.is_file():
        raise StartupError("Frontend dependencies are missing. Run npm ci in frontend.")

    api_environment = environment.copy()
    api_environment["PYTHONPATH"] = os.pathsep.join(
        value for value in [str(root / "src"), environment.get("PYTHONPATH")] if value
    )
    api_environment["RUFLEX_STUDIO_PORT"] = str(studio_port)
    preflight_code = (
        "import sys\n"
        "if sys.version_info < (3, 11):\n"
        "    raise SystemExit(1)\n"
        "import ruflex.api.main\n"
        "import uvicorn\n"
    )
    try:
        preflight = subprocess.run(
            [python, "-c", preflight_code],
            cwd=root, env=api_environment, check=False, timeout=60,
        )
        if preflight.returncode:
            raise StartupError("The selected Python needs Python 3.11+ and RuFLEX dependencies '.[dev,studio]'.")
        node_check = subprocess.run(
            [node, str(root / "frontend" / "scripts" / "check-node-version.mjs")],
            cwd=root, env=environment, check=False, timeout=10,
        )
        if node_check.returncode:
            raise StartupError("Node.js does not satisfy the Studio toolchain version requirement.")
    except subprocess.TimeoutExpired as error:
        raise StartupError("Dependency check timed out. Verify the selected Python and Node environment.") from error
    check_port(api_port)
    check_port(studio_port)

    studio_environment = environment.copy()
    studio_environment["VITE_RUFLEX_API_URL"] = f"http://127.0.0.1:{api_port}"
    children: list[subprocess.Popen] = []
    # Windows children ignore console Ctrl-C and are reaped by the parent finally block.
    creationflags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
    try:
        children.append(subprocess.Popen(
            [python, "-m", "uvicorn", "ruflex.api.main:app", "--host", "127.0.0.1", "--port", str(api_port)],
            cwd=root, env=api_environment, creationflags=creationflags,
        ))
        children.append(subprocess.Popen(
            [node, str(vite), "--host", "127.0.0.1", "--port", str(studio_port), "--strictPort"],
            cwd=root / "frontend", env=studio_environment, creationflags=creationflags,
        ))
        urls = [f"http://127.0.0.1:{api_port}/api/health", f"http://127.0.0.1:{studio_port}/"]
        wait_for_services(children, urls)
        print(f"\nRuFLEX Studio is ready at {urls[1]}", flush=True)
        print(f"API health: {urls[0]}\nPress Ctrl-C to stop both services.\n", flush=True)
        while all(child.poll() is None for child in children):
            time.sleep(0.2)
        raise StartupError("A RuFLEX service exited. Restart the launcher after checking the service output.")
    finally:
        stop_services(children)


def main() -> int:
    def interrupt(signum: int, frame: object) -> None:
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    if os.name == "nt":
        signal.signal(signal.SIGBREAK, interrupt)
    try:
        return run(Path(__file__).resolve().parent.parent, dict(os.environ))
    except KeyboardInterrupt:
        print("\nRuFLEX Studio stopped.", flush=True)
        return 130
    except (StartupError, OSError) as error:
        print(f"RuFLEX Studio: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
