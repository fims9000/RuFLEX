from __future__ import annotations

import importlib.util
from pathlib import Path
import socket
import subprocess
import sys

import pytest


spec = importlib.util.spec_from_file_location(
    "studio_launcher", Path(__file__).resolve().parents[1] / "scripts" / "run_studio.py"
)
launcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)


@pytest.fixture
def installed_launcher(tmp_path: Path, monkeypatch) -> Path:
    vite = tmp_path / "frontend" / "node_modules" / "vite" / "bin" / "vite.js"
    vite.parent.mkdir(parents=True)
    vite.write_text("", encoding="utf-8")
    monkeypatch.setattr(launcher.shutil, "which", lambda *args, **kwargs: "node")
    return tmp_path


@pytest.mark.parametrize("value", ["0", "65536", "-1", "8010.0", " 8010", "８０１０", ""])
def test_invalid_ports_are_rejected_before_services_start(value: str, monkeypatch) -> None:
    def unexpected_spawn(*args, **kwargs):
        pytest.fail("An invalid port must not start a child process")

    monkeypatch.setattr(launcher.subprocess, "Popen", unexpected_spawn)
    with pytest.raises(launcher.StartupError, match="TCP port"):
        launcher.run(Path.cwd(), {"RUFLEX_API_PORT": value})


def test_equivalent_port_spellings_cannot_start_two_services() -> None:
    with pytest.raises(launcher.StartupError, match="different"):
        launcher.run(Path.cwd(), {"RUFLEX_API_PORT": "08010", "RUFLEX_STUDIO_PORT": "8010"})


def test_occupied_port_is_detected_without_stopping_its_owner() -> None:
    with socket.socket() as owner:
        owner.bind(("127.0.0.1", 0))
        owner.listen()
        port = owner.getsockname()[1]
        with pytest.raises(launcher.StartupError, match="unavailable"):
            launcher.check_port(port)
        with socket.create_connection(("127.0.0.1", port), timeout=1):
            pass


def test_cleanup_reaps_running_children_and_accepts_exited_children() -> None:
    children = [subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"]) for _ in range(2)]
    try:
        children[0].terminate()
        children[0].wait(timeout=5)
        launcher.stop_services(children)
        assert all(child.poll() is not None for child in children)
        launcher.stop_services(children)
    finally:
        for child in children:
            if child.poll() is None:
                child.kill()
                child.wait()


def test_early_service_exit_is_reported_before_readiness() -> None:
    child = subprocess.Popen([sys.executable, "-c", "raise SystemExit(7)"])
    child.wait(timeout=5)
    with pytest.raises(launcher.StartupError, match="status 7"):
        launcher.wait_for_services([child], ["http://127.0.0.1:1"], timeout=1)


def test_unresponsive_service_has_bounded_startup_time() -> None:
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        with socket.socket() as unavailable:
            unavailable.bind(("127.0.0.1", 0))
            port = unavailable.getsockname()[1]
            with pytest.raises(launcher.StartupError, match="Timed out"):
                launcher.wait_for_services([child], [f"http://127.0.0.1:{port}"], timeout=0)
    finally:
        launcher.stop_services([child])


def test_missing_environment_explains_setup(tmp_path: Path) -> None:
    with pytest.raises(launcher.StartupError, match="Create .venv"):
        launcher.run(tmp_path, {})


def test_missing_frontend_dependencies_are_reported(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(launcher.shutil, "which", lambda *args, **kwargs: "node")
    with pytest.raises(launcher.StartupError, match="npm ci"):
        launcher.run(tmp_path, {"RUFLEX_PYTHON": sys.executable})


def test_missing_node_is_reported_before_services_start(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(launcher.shutil, "which", lambda *args, **kwargs: None)
    with pytest.raises(launcher.StartupError, match="Node.js is required"):
        launcher.run(tmp_path, {"RUFLEX_PYTHON": sys.executable})


@pytest.mark.parametrize("statuses, message", [([1], "Python 3.11"), ([0, 1], "Node.js does not satisfy")])
def test_failed_dependency_check_does_not_start_services(installed_launcher: Path, monkeypatch, statuses, message) -> None:
    results = iter(statuses)
    monkeypatch.setattr(launcher.subprocess, "run", lambda *args, **kwargs: subprocess.CompletedProcess(args, next(results)))

    def unexpected_spawn(*args, **kwargs):
        pytest.fail("Failed dependency checks must not start a service")

    monkeypatch.setattr(launcher.subprocess, "Popen", unexpected_spawn)
    with pytest.raises(launcher.StartupError, match=message):
        launcher.run(installed_launcher, {"RUFLEX_PYTHON": sys.executable})


@pytest.mark.parametrize("failure_call", [1, 2])
def test_dependency_check_timeout_is_reported_without_starting_services(installed_launcher: Path, monkeypatch, failure_call) -> None:
    timeouts = []

    def dependency_check(command, **kwargs):
        timeouts.append(kwargs["timeout"])
        if len(timeouts) == failure_call:
            raise subprocess.TimeoutExpired(command, kwargs["timeout"])
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(launcher.subprocess, "run", dependency_check)
    with pytest.raises(launcher.StartupError, match="Dependency check timed out"):
        launcher.run(installed_launcher, {"RUFLEX_PYTHON": sys.executable})
    assert timeouts == [60, 10][:failure_call]


def test_second_spawn_failure_stops_the_started_api(installed_launcher: Path, monkeypatch) -> None:
    monkeypatch.setattr(launcher.subprocess, "run", lambda *args, **kwargs: subprocess.CompletedProcess(args, 0))
    monkeypatch.setattr(launcher, "check_port", lambda port: None)
    real_popen = subprocess.Popen
    child = real_popen([sys.executable, "-c", "import time; time.sleep(30)"])
    requests = []

    def spawn(command, **kwargs):
        requests.append((command, kwargs))
        if len(requests) == 1:
            return child
        raise OSError("frontend executable disappeared")

    monkeypatch.setattr(launcher.subprocess, "Popen", spawn)
    try:
        with pytest.raises(OSError, match="disappeared"):
            launcher.run(installed_launcher, {"RUFLEX_PYTHON": sys.executable, "RUFLEX_STUDIO_PORT": "5191"})
        assert child.poll() is not None
        assert requests[0][1]["env"]["RUFLEX_STUDIO_PORT"] == "5191"
        assert requests[1][1]["env"]["VITE_RUFLEX_API_URL"] == "http://127.0.0.1:8010"
        assert requests[1][0][-1] == "--strictPort"
    finally:
        launcher.stop_services([child])


def test_service_crash_after_readiness_stops_the_other_service(installed_launcher: Path, monkeypatch) -> None:
    monkeypatch.setattr(launcher.subprocess, "run", lambda *args, **kwargs: subprocess.CompletedProcess(args, 0))
    monkeypatch.setattr(launcher, "check_port", lambda port: None)
    real_popen = subprocess.Popen
    children = []

    def spawn(command, **kwargs):
        child = real_popen([sys.executable, "-c", "import time; time.sleep(30)"])
        children.append(child)
        return child

    def become_ready(processes, urls):
        processes[0].terminate()
        processes[0].wait(timeout=5)

    monkeypatch.setattr(launcher.subprocess, "Popen", spawn)
    monkeypatch.setattr(launcher, "wait_for_services", become_ready)
    try:
        with pytest.raises(launcher.StartupError, match="service exited"):
            launcher.run(installed_launcher, {"RUFLEX_PYTHON": sys.executable})
        assert len(children) == 2
        assert all(child.poll() is not None for child in children)
    finally:
        launcher.stop_services(children)
