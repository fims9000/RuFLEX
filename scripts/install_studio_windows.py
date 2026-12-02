"""Install the existing Studio into this unpacked Windows directory only.

Uses the documented venv/pip/npm ci/build commands, not a second runtime or
package resolver. The resulting frontend is still launched by START.cmd.
"""
from __future__ import annotations

import os
from pathlib import Path
import platform
import shutil
import struct
import subprocess
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
FRONTEND = ROOT / "frontend"


def find_node_and_npm(env: dict[str, str]) -> tuple[Path, Path]:
    found = shutil.which("node.exe", path=env.get("PATH"))
    candidates = [Path(found)] if found else []
    for key, suffix in (("PROGRAMFILES", "nodejs"), ("LOCALAPPDATA", "Programs/nodejs")):
        if env.get(key):
            candidates.append(Path(env[key]) / suffix / "node.exe")
    for node in candidates:
        # The official Windows Node.js installation supplies this npm entry
        # point. Calling it with node avoids cmd.exe path/quoting expansion.
        cli = node.parent / "node_modules" / "npm" / "bin" / "npm-cli.js"
        if node.is_file() and cli.is_file():
            env["PATH"] = str(node.parent) + os.pathsep + env.get("PATH", "")
            return node, cli
    raise RuntimeError("Не найден Node.js с npm. Установите официальный Node.js x64 подходящей версии (см. START_HERE_RU.md).")


def install(log) -> None:
    def say(text: str) -> None:
        print(text, flush=True)
        print(text, file=log, flush=True)

    def run(label: str, args: list[str], cwd: Path, env: dict[str, str]) -> None:
        say(f"\n[{label}] {subprocess.list2cmdline(args)}")
        with subprocess.Popen(args, cwd=cwd, env=env, stdin=subprocess.DEVNULL,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              encoding="utf-8", errors="replace") as child:
            assert child.stdout is not None
            for line in child.stdout:
                say(line.rstrip("\r\n"))
            code = child.wait()
        say(f"[{label}] exit={code}")
        if code:
            raise RuntimeError(f"Этап «{label}» завершился ошибкой {code}. См. install.log.")

    say("RuFLEX Studio 1.3 Alpha — установка в отдельную папку")
    say(f"Папка: {ROOT}\nОС: {platform.platform()}\nPython: {sys.version}")
    if os.name != "nt" or platform.machine().lower() not in {"amd64", "x86_64"}:
        raise RuntimeError("Этот установщик предназначен для Windows x64.")
    if sys.version_info < (3, 11) or struct.calcsize("P") != 8:
        raise RuntimeError("Требуется 64-разрядный Python 3.11 или новее (рекомендуется 3.13).")
    env = {key.upper(): value for key, value in os.environ.items()}
    for key in ("PYTHONHOME", "PYTHONPATH", "PIP_TARGET", "PIP_PREFIX", "PIP_USER"):
        env.pop(key, None)
    env.update(PYTHONUTF8="1", PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1",
               VITE_RUFLEX_UI_LANG="ru", VITE_RUFLEX_WINDOWS_ALPHA="1", PIP_DISABLE_PIP_VERSION_CHECK="1")
    node, npm = find_node_and_npm(env)
    run("Node.js", [str(node), "--version"], FRONTEND, env)
    run("Проверка версии Node.js", [str(node), str(FRONTEND / "scripts/check-node-version.mjs")], FRONTEND, env)
    run("npm", [str(node), str(npm), "--version"], FRONTEND, env)
    venv = ROOT / ".venv"
    python = venv / "Scripts" / "python.exe"
    if not venv.exists():
        run("Локальная среда Python", [sys.executable, "-m", "venv", str(venv)], ROOT, env)
    elif not (venv / "pyvenv.cfg").is_file() or not python.is_file():
        raise RuntimeError("Папка .venv уже существует, но не является полноценной локальной средой. Не перезаписываю её; распакуйте ZIP в новую короткую папку.")
    else:
        say("Локальная .venv уже существует: повтор установки в этой копии, не чистая установка.")
    # pip is only called via this venv and will refuse to run outside a venv.
    env["PIP_REQUIRE_VIRTUALENV"] = "1"
    run("Проверка локальной среды", [str(python), "-c", "import sys,struct; assert sys.prefix != sys.base_prefix and sys.version_info >= (3,11) and struct.calcsize('P') == 8; print(sys.version)"], ROOT, env)
    run("Зависимости Python (интернет)", [str(python), "-m", "pip", "install", "-e", ".[dev,studio]"], ROOT, env)
    run("Проверка Python-зависимостей", [str(python), "-m", "pip", "check"], ROOT, env)
    run("Версии Python-пакетов", [str(python), "-m", "pip", "freeze"], ROOT, env)
    run("Импорт API", [str(python), "-c", "import ruflex.api.main, uvicorn; print('RuFLEX API import OK')"], ROOT, env)
    run("Зависимости интерфейса (npm ci, интернет)", [str(node), str(npm), "ci"], FRONTEND, env)
    run("Сборка интерфейса (TypeScript + Vite)", [str(node), str(npm), "run", "build"], FRONTEND, env)
    say("INSTALL_OK: зависимости и сборка проверены.")


def main() -> int:
    with (ROOT / "install.log").open("w", encoding="utf-8") as log:
        try:
            install(log)
        except (OSError, RuntimeError, subprocess.SubprocessError, KeyboardInterrupt) as exc:
            text = f"INSTALL_FAILED: {exc}"
            print(text, file=sys.stderr, flush=True)
            print(text, file=log, flush=True)
            traceback.print_exc(file=log)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
