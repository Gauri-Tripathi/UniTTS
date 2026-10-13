"""Shared installer and diagnostics for isolated Python model environments."""

from __future__ import annotations

import ctypes.util
import hashlib
import importlib.util
import json
import logging
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from unitts.managed.process import child_environment
from unitts.managed.profiles import PROFILES

logger = logging.getLogger(__name__)
WORKER_SCRIPT = Path(__file__).resolve().parents[1] / "workers" / "provider.py"


def cache_root(path: str | Path | None = None) -> Path:
    return Path(path or os.environ.get("UNITTS_CACHE_DIR") or Path.home() / ".cache" / "unitts").expanduser().resolve()


def uv_command() -> list[str]:
    # The base package installs this version. A different uv on PATH may be older.
    if importlib.util.find_spec("uv"):
        return [sys.executable, "-m", "uv"]
    executable = shutil.which("uv")
    if executable:
        return [executable]
    raise ImportError("UniTTS installation is incomplete. Run: %pip install -U uv filelock  (notebook), or python -m pip install -U uv filelock")


class Environment:
    label = "UniTTS"
    install_dir: Path
    log_path: Path

    def _run(self, command: list[str], *, timeout: float, cwd: Path | None = None) -> None:
        self.install_dir.mkdir(parents=True, exist_ok=True)
        logger.warning("%s setup: %s; log: %s", self.label, Path(command[0]).name, self.log_path)
        with self.log_path.open("a", encoding="utf-8") as log:
            try:
                subprocess.run(command, cwd=cwd, env=child_environment(), stdout=log, stderr=log, check=True, timeout=timeout,
                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            except (OSError, subprocess.SubprocessError) as exc:
                log.flush()
                with self.log_path.open("rb") as reader:
                    reader.seek(max(0, self.log_path.stat().st_size - 3000))
                    tail = reader.read().decode("utf-8", errors="replace")
                raise RuntimeError(f"{self.label} setup failed. Log: {self.log_path}\n{tail}") from exc

    def ensure_system(self, binaries: tuple[str, ...], *, timeout: float, install: bool = True) -> None:
        missing = [name for name in binaries if not shutil.which(name)]
        if sys.platform == "linux":
            missing += [package for lib, package in (("sndfile", "libsndfile1"), ("gomp", "libgomp1")) if not ctypes.util.find_library(lib)]
        if not missing:
            return
        colab = bool(os.environ.get("COLAB_RELEASE_TAG") or os.environ.get("COLAB_BACKEND_VERSION"))
        if not colab:
            try:
                colab = importlib.util.find_spec("google.colab") is not None
            except (ModuleNotFoundError, ValueError):
                colab = False
        if install and sys.platform == "linux" and colab and os.geteuid() == 0:
            self._run(["apt-get", "update", "-qq"], timeout=timeout)
            self._run(["apt-get", "install", "-y", "--no-install-recommends", *missing], timeout=timeout)
            return
        raise RuntimeError(f"{self.label} needs system programs: {', '.join(missing)}. On Ubuntu/WSL run: sudo apt-get install {' '.join(missing)}. Colab installs these automatically.")


class ProviderEnvironment(Environment):
    def __init__(self, provider: str, root: str | Path | None = None, *, device: str = "auto") -> None:
        self.label = provider
        self.profile = PROFILES[provider]
        self.root = cache_root(root)
        self.backend = "cpu" if device == "cpu" and self.profile.backend else self.profile.backend
        if self.profile.backend == "cpu" and device == "cuda":
            self.backend = "cu124"
        if sys.platform == "darwin":
            self.backend = None  # Use PyPI's macOS wheels, including MPS support.
        self.lock = Path(__file__).with_name("locks") / f"{provider}.txt"
        recipe = json.dumps([self.profile.packages, self.backend, "3.11", sys.platform, platform.machine().lower()]).encode()
        if self.lock.exists():
            recipe += self.lock.read_bytes()
        self.revision = hashlib.sha256(recipe).hexdigest()[:12]
        self.install_dir = self.root / "engines" / provider / self.revision
        self.python = self.install_dir / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        self.log_path = self.install_dir / "setup.log"
        self.marker = self.install_dir / "installed.json"

    def status(self) -> dict[str, Any]:
        try:
            marker = json.loads(self.marker.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            marker = {}
        return {
            "provider": self.label, "managed": True,
            "installed": self.python.is_file() and marker.get("revision") == self.revision,
            "python": str(self.python), "python_version": "3.11", "revision": self.revision,
            "backend": self.backend, "setup_log": str(self.log_path),
            "missing_system_programs": [p for p in self.profile.binaries if not shutil.which(p)],
        }

    def command(self, *args: str) -> list[str]:
        return [str(self.python), "-I", str(WORKER_SCRIPT), "--package-root", str(WORKER_SCRIPT.parents[2]), "--provider", self.label, *args]

    def ensure(self, *, device: str, timeout: float, install: bool = True) -> dict[str, Any]:
        if not self.status()["installed"] and not install:
            raise RuntimeError(f"{self.label} is not installed. Run: unitts setup {self.label}")
        self.ensure_system(self.profile.binaries, timeout=timeout, install=install)
        from filelock import FileLock

        self.install_dir.mkdir(parents=True, exist_ok=True)
        with FileLock(str(self.install_dir / "install.lock"), timeout=timeout):
            if not self.status()["installed"]:
                self._install(timeout)
            # Hardware and imports are checked using the model's interpreter.
            try:
                self._run(self.command("--check", device), timeout=120)
            except BaseException:
                self.marker.unlink(missing_ok=True)
                raise
            self.marker.write_text(json.dumps({"revision": self.revision}), encoding="utf-8")
        return self.status()

    def _install(self, timeout: float) -> None:
        uv = uv_command()
        repair = self.python.is_file()
        self._run(uv + ["python", "install", "3.11"], timeout=timeout)
        if not self.python.is_file():
            self._run(uv + ["venv", "--python", "3.11", str(self.python.parent.parent)], timeout=timeout)
        linux_lock = sys.platform == "linux" and platform.machine().lower() in {"x86_64", "amd64"} and self.backend == self.profile.backend
        if linux_lock and self.lock.is_file():
            requirements = self.lock
        else:
            # Other OS/CPU-wheel variants resolve inside their own environment;
            # persist that exact resolution for subsequent reinstalls.
            source = self.install_dir / "requirements.in"
            source.write_text("\n".join(self.profile.packages) + "\n", encoding="utf-8")
            requirements = self.install_dir / "requirements.txt"
            command = uv + ["pip", "compile", str(source), "--python", str(self.python), "--output-file", str(requirements), "--emit-index-url", "--no-sources"]
            if self.backend:
                command += ["--torch-backend", self.backend]
            self._run(command, timeout=timeout)
        command = uv + ["pip", "sync", "--python", str(self.python), str(requirements), "--no-sources"]
        if repair:
            command.append("--reinstall")
        if self.backend:
            command += ["--torch-backend", self.backend]
        self._run(command, timeout=timeout)
        self._run(uv + ["pip", "check", "--python", str(self.python)], timeout=60)
