"""Persistent JSON-line worker with bounded waits and explicit process cleanup."""

from __future__ import annotations

import atexit
import json
import os
import queue
import subprocess
import threading
from pathlib import Path
from typing import Any

from unitts.workers.protocol import read_response, request_message


def child_environment() -> dict[str, str]:
    """Prevent host virtualenv settings from leaking into any managed worker."""
    env = dict(os.environ)
    prefixes = [env[key] for key in ("VIRTUAL_ENV", "CONDA_PREFIX") if env.get(key)]
    for key in ("PATH", "LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH"):
        if key in env:
            env[key] = os.pathsep.join(part for part in env[key].split(os.pathsep)
                                      if not any(Path(part).is_relative_to(Path(prefix)) for prefix in prefixes)
                                      and (key == "PATH" or not any(p in part for p in ("site-packages", "dist-packages"))))
    for key in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "UV_PROJECT_ENVIRONMENT", "UV_PROJECT", "UV_PYTHON"):
        env.pop(key, None)
    for key in ("CONDA_PREFIX", "CONDA_DEFAULT_ENV", "CONDA_PROMPT_MODIFIER"):
        env.pop(key, None)
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    return env


class WorkerProcess:
    def __init__(self, command: list[str], *, cwd: Path, log_path: Path, label: str = "Engine", max_response_chars: int = 128 * 1024 * 1024) -> None:
        if max_response_chars <= 0:
            raise ValueError("Worker response limit must be positive")
        self.label = label
        self.log_path = log_path
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log = log_path.open("a", encoding="utf-8")
        try:
            self.process = subprocess.Popen(
                command, cwd=cwd, env=child_environment(), stdin=subprocess.PIPE,
                stdout=subprocess.PIPE, stderr=self._log, text=True, encoding="utf-8", bufsize=1,
            )
        except BaseException:
            self._log.close()
            raise
        self._responses: queue.Queue[str | Exception | None] = queue.Queue(maxsize=2)
        self._lock = threading.RLock()
        self._stopped = threading.Event()
        self._closed = False
        self._max_response_chars = max_response_chars
        self._reader = threading.Thread(target=self._read, daemon=True)
        self._reader.start()
        atexit.register(self.close)

    def _read(self) -> None:
        def deliver(item: str | Exception | None) -> None:
            while not self._stopped.is_set():
                try:
                    self._responses.put(item, timeout=0.1)
                    return
                except queue.Full:
                    pass

        try:
            assert self.process.stdout is not None
            while not self._stopped.is_set():
                line = self.process.stdout.readline(self._max_response_chars + 1)
                if not line:
                    break
                if len(line) > self._max_response_chars:
                    deliver(RuntimeError("worker response exceeded the protocol size limit"))
                    break
                deliver(line)
        except Exception as exc:
            if not self._stopped.is_set():
                deliver(exc)
        finally:
            deliver(None)

    def call(self, payload: dict[str, Any], *, timeout: float) -> dict[str, Any]:
        with self._lock:
            try:
                if self.process.poll() is not None:
                    raise RuntimeError("worker exited")
                assert self.process.stdin is not None
                message = request_message(payload)
                self.process.stdin.write(json.dumps(message) + "\n")
                self.process.stdin.flush()
                line = self._responses.get(timeout=timeout)
                if line is None:
                    raise RuntimeError("worker exited before responding")
                if isinstance(line, Exception):
                    raise line
                return read_response(line, message["message_id"])
            except Exception as exc:
                self.close()
                reason = f"timed out after {timeout:g}s" if isinstance(exc, queue.Empty) else str(exc)
                raise RuntimeError(f"{self.label} {reason}. Worker stopped; next call starts a fresh worker. Log: {self.log_path}") from exc
            except BaseException:
                self.close()
                raise

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._stopped.set()
            if self.process.poll() is None:
                self.process.terminate()
                try:
                    self.process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait(timeout=5)
            # Termination closes the pipe; join before closing the TextIO wrapper.
            self._reader.join(timeout=5)
            for stream in (self.process.stdin, self.process.stdout):
                if stream:
                    stream.close()
            self._log.close()
            while not self._responses.empty():
                try:
                    self._responses.get_nowait()
                except queue.Empty:
                    break
            self._closed = True
            atexit.unregister(self.close)
