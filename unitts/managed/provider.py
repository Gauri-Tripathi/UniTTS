"""One SDK adapter for every recipe-backed local provider."""

from __future__ import annotations

import base64
import threading
import weakref
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from unitts.core.provider import BaseProvider
from unitts.core.schemas import AudioChunk, TTSRequest, TTSResponse
from unitts.managed.environment import ProviderEnvironment
from unitts.managed.process import WorkerProcess


class ManagedSettings(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    auto_install: bool = True
    setup_timeout: float = Field(default=1800, gt=0, le=86400)
    load_timeout: float = Field(default=600, gt=0, le=86400)
    timeout: float = Field(default=1200, gt=0, le=86400)


class ManagedProvider(BaseProvider):
    manages_device = True

    def __init__(self, provider_class: type[BaseProvider], *, device: str, **options: Any) -> None:
        if device not in {"auto", "cpu", "cuda", "mps"}:
            raise ValueError("device must be auto, cpu, cuda, or mps")
        self.name = provider_class.name
        self.capabilities = provider_class.configured_capabilities(options)
        self.settings = ManagedSettings.model_validate(options)
        options = dict(options)
        for field in ManagedSettings.model_fields:
            options.pop(field, None)
        root = options.pop("cache_dir", None)
        self.environment = ProviderEnvironment(self.name, root, device=device)
        options["model_cache"] = str(Path(options.get("model_cache") or self.environment.root / "models" / self.name).expanduser().resolve())
        if isinstance(options.get("model"), (str, Path)) and Path(options["model"]).expanduser().exists():
            options["model"] = str(Path(options["model"]).expanduser().resolve())
        super().__init__(device=device, **options)
        self._worker: WorkerProcess | None = None
        self._lock = threading.RLock()
        self._finalizer: weakref.finalize | None = None
        self._info: dict[str, Any] = {}

    def status(self) -> dict[str, Any]:
        return {**self.environment.status(), "configured_device": self.device,
                "worker_running": self._worker is not None and self._worker.process.poll() is None}

    def setup(self) -> dict[str, Any]:
        return self.environment.ensure(device=self.device, timeout=self.settings.setup_timeout, install=self.settings.auto_install)

    def _call(self, operation: str, **payload: Any) -> dict[str, Any]:
        with self._lock:
            if self._worker is None:
                self.setup()
                worker = WorkerProcess(self.environment.command(), cwd=self.environment.install_dir,
                                       log_path=self.environment.install_dir / "worker.log", label=self.name)
                try:
                    self._info = worker.call({"operation": "load", "device": self.device, "options": self.options}, timeout=self.settings.load_timeout)
                except BaseException:
                    worker.close()
                    raise
                self._worker = worker
                self._finalizer = weakref.finalize(self, worker.close)
            try:
                return self._worker.call({"operation": operation, **payload}, timeout=self.settings.timeout)
            except BaseException:
                self.cleanup()
                raise

    def synthesize(self, request: TTSRequest) -> TTSResponse:
        if request.stream:
            raise ValueError("Use tts.stream() to consume streaming audio")
        if request.output_format.value not in self.capabilities.output_formats:
            raise ValueError(f"{self.name} supports: {', '.join(self.capabilities.output_formats)}")
        values = request.model_dump(mode="json", exclude_unset=True)
        if request.reference_audio:
            paths = [p.expanduser().resolve() for p in request.reference_audio]
            for path in paths:
                if not path.is_file():
                    raise ValueError(f"Reference audio file not found: {path}")
            values["reference_audio"] = [str(p) for p in paths]
        response = self._call("generate", request=values)
        audio = base64.b64decode(response.pop("audio_base64"), validate=True)
        result = TTSResponse(audio=audio, **response)
        result.metadata.update(self._info, managed=True, worker_python=str(self.environment.python))
        return result

    def list_voices(self) -> list[dict[str, Any]]:
        return self._call("voices")["voices"]

    def stream(self, request: TTSRequest):
        values = request.model_dump(mode="json", exclude_unset=True)
        if request.reference_audio:
            paths = [p.expanduser().resolve() for p in request.reference_audio]
            for path in paths:
                if not path.is_file():
                    raise ValueError(f"Reference audio file not found: {path}")
            values["reference_audio"] = [str(path) for path in paths]
        with self._lock:
            self._call("stream_start", request=values)
            try:
                while True:
                    response = self._call("stream_next")
                    if response.get("done"):
                        break
                    data = base64.b64decode(response.pop("audio_base64"), validate=True)
                    chunk = AudioChunk(data=data, **response)
                    if chunk.final:
                        break
                    yield chunk
            finally:
                if self._worker is not None:
                    self._call("stream_close")

    def cleanup(self) -> None:
        with self._lock:
            if self._worker is not None:
                self._worker.close()
            self._worker = None
            if self._finalizer is not None:
                self._finalizer.detach()
                self._finalizer = None
