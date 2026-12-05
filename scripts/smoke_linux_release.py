"""Qualification of the real installed Linux Studio, without a frontend double."""
from __future__ import annotations

import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
import time
from urllib.request import build_opener, ProxyHandler, Request

ROOT = Path(__file__).resolve().parents[1]
OPENER = build_opener(ProxyHandler({}))


def port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def request(url: str, data=None, origin=None):
    headers = {"Content-Type": "application/json"}
    if origin:
        headers["Origin"] = origin
    with OPENER.open(Request(url, None if data is None else json.dumps(data).encode(), headers), timeout=15) as response:
        raw = response.read()
        return response.status, json.loads(raw) if raw else None, response.headers


def main() -> None:
    api, studio = port(), port()
    while api == studio:
        studio = port()
    origin = f"http://127.0.0.1:{studio}"
    base = f"http://127.0.0.1:{api}/api"
    env = dict(os.environ, RUFLEX_API_PORT=str(api), RUFLEX_STUDIO_PORT=str(studio),
               RUFLEX_OPEN_BROWSER="0", VITE_RUFLEX_UI_LANG="ru")
    with tempfile.TemporaryDirectory(prefix="ruflex-release-") as directory:
        temp = Path(directory)
        log = temp / "launcher.log"
        with log.open("w", encoding="utf-8") as output:
            proc = subprocess.Popen(["bash", str(ROOT / "START.sh")], cwd=temp, env=env,
                                    stdout=output, stderr=subprocess.STDOUT)
            try:
                deadline = time.monotonic() + 120
                while "RuFLEX Studio is ready" not in log.read_text(encoding="utf-8"):
                    if proc.poll() is not None or time.monotonic() >= deadline:
                        raise RuntimeError(log.read_text(encoding="utf-8"))
                    time.sleep(0.25)
                code, health, headers = request(base + "/health", origin=origin)
                assert code == 200 and health == {"status": "ok", "service": "ruflex-studio"}
                assert headers["Access-Control-Allow-Origin"] == origin
                # A browser must execute the real Vite/React application, not just receive HTML.
                browser_script = """
import { chromium } from '@playwright/test';
const browser = await chromium.launch({headless:true});
try {
  const page = await browser.newPage();
  await page.goto(process.env.RUFLEX_SMOKE_URL);
  await page.getByLabel('Папка проекта').waitFor({state:'visible', timeout:30000});
  await page.getByRole('button', {name:'Создать проект', exact:true}).waitFor({state:'visible'});
} finally { await browser.close(); }
"""
                subprocess.run(["node", "--input-type=module", "-e", browser_script],
                               cwd=ROOT / "frontend", env=dict(env, RUFLEX_SMOKE_URL=origin),
                               check=True, timeout=90)
                project = temp / "Проект с пробелами"
                code, created, _ = request(base + "/projects", {"path": str(project), "name": "Linux alpha smoke"})
                assert code == 201
                assert request(base + "/projects/close", {"session_id": created["session_id"]})[0] == 204
                code, reopened, _ = request(base + "/projects/open", {"path": str(project), "read_only": True})
                assert code == 200 and reopened["project_id"] == created["project_id"]
                assert request(base + "/projects/" + reopened["session_id"] + "/integrity")[1]["status"] == "PASS"
                assert request(base + "/projects/close", {"session_id": reopened["session_id"]})[0] == 204
                conflict = subprocess.run(["bash", str(ROOT / "START.sh")], cwd=temp, env=env,
                                          capture_output=True, text=True, timeout=20)
                assert conflict.returncode and "no existing process was changed" in conflict.stdout + conflict.stderr
                assert request(base + "/health")[0] == 200
            finally:
                if proc.poll() is None:
                    proc.send_signal(signal.SIGINT)
                try:
                    code = proc.wait(timeout=25)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                    raise
                print(log.read_text(encoding="utf-8"))
            assert code == 0
            for p in (api, studio):
                with socket.socket() as sock:
                    sock.settimeout(1)
                    assert sock.connect_ex(("127.0.0.1", p)) != 0, f"Port {p} still occupied"
    print("PASS: real Linux launcher, React, API, custom-port CORS, project reopen, conflict and shutdown.")


if __name__ == "__main__":
    main()
