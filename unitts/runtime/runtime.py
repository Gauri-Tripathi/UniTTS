from __future__ import annotations

import asyncio
import subprocess
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import aclosing, asynccontextmanager
from typing import Any

from unitts.contracts import (
    AdmissionError,
    AudioChunk,
    AudioResult,
    EngineManifest,
    InferenceContext,
    LoadContext,
    ReplicaState,
    SynthesisRequest,
    UnsupportedCapabilityError,
)
from unitts.runtime.registry import EngineRegistry
from unitts.runtime.worker import EngineWorker
from unitts.utils.tasks import await_owned


class UniTTSRuntime:
    """Run one CUDA request and one non-CUDA request concurrently."""

    def __init__(
        self, registry: EngineRegistry, *, gpu_memory_mb: dict[str, int] | None = None,
        max_active: int = 32, max_active_per_tenant: int = 4,
    ) -> None:
        if min(max_active, max_active_per_tenant) <= 0:
            raise ValueError("Admission limits must be positive")
        self.registry = registry
        self.max_active = max_active
        self.max_active_per_tenant = max_active_per_tenant
        self._admitted: dict[str, int] = {}
        self._workers: dict[str, EngineWorker] = {}
        self._cpu_lock = asyncio.Lock()
        self._gpu_lock = asyncio.Lock()
        self._closed = False
        self.gpu_memory_mb = dict(gpu_memory_mb or {})
        if any(value <= 0 for value in self.gpu_memory_mb.values()):
            raise ValueError("GPU memory budgets must be positive MB values")

    @asynccontextmanager
    async def _reserve(
        self, request: SynthesisRequest, tenant_id: str, *, streaming: bool = False,
    ) -> AsyncIterator[tuple[EngineWorker, InferenceContext]]:
        if self._closed:
            raise AdmissionError("Runtime is closed")
        manifest = self.registry.require_runnable(request.engine_id or "dummy")
        if streaming and not manifest.capabilities.streaming:
            raise UnsupportedCapabilityError("This engine does not implement streaming")

        # Count waiters too. No await between checking capacity and claiming it.
        active = self._admitted.get(tenant_id, 0)
        if sum(self._admitted.values()) >= self.max_active:
            raise AdmissionError("Global concurrency quota exceeded")
        if active >= self.max_active_per_tenant:
            raise AdmissionError("Tenant concurrency quota exceeded", details={"tenant_id": tenant_id})
        self._admitted[tenant_id] = active + 1
        try:
            lock = self._gpu_lock if manifest.hardware.accelerator == "cuda" else self._cpu_lock
            async with lock:
                if self._closed:
                    raise AdmissionError("Runtime is closed")
                worker = await self._worker(manifest, request)
                yield worker, InferenceContext(request_id=request.request_id, tenant_id=tenant_id)
        finally:
            self._admitted[tenant_id] -= 1
            if not self._admitted[tenant_id]:
                del self._admitted[tenant_id]

    async def _worker(self, manifest: EngineManifest, request: SynthesisRequest) -> EngineWorker:
        engine_id = manifest.engine_id
        gpu = manifest.hardware.accelerator == "cuda"
        worker = self._workers.get(engine_id)
        if worker is not None and worker.state in {ReplicaState.FAILED, ReplicaState.UNLOADED}:
            await await_owned(worker.unload())
            del self._workers[engine_id]
            worker = None
        if worker is None:
            worker = EngineWorker(self.registry.create(engine_id))
            if gpu:
                required = max(
                    self.gpu_memory_mb.get(engine_id, 0),
                    int(manifest.hardware.min_vram_gb * 1024),
                    manifest.hardware.peak_load_memory_mb,
                    worker.engine.estimate_resources(request).gpu_memory_mb,
                )
                if required <= 0:
                    raise AdmissionError(f"No measured GPU memory budget for {engine_id}; configure gpu_memory_mb={{'{engine_id}': <MB>}}")
                # Keep at most one GPU engine resident. There is no speculative packing.
                for key, resident in list(self._workers.items()):
                    if self.registry.get(key).hardware.accelerator == "cuda":
                        await await_owned(resident.unload())
                        del self._workers[key]
                await asyncio.to_thread(self._check_gpu_memory, required)
            try:
                await await_owned(worker.load(LoadContext(device="cuda" if gpu else "cpu")))
            except BaseException:
                await await_owned(worker.unload())
                raise
            self._workers[engine_id] = worker
        elif gpu:
            await asyncio.to_thread(self._check_gpu_memory, 0)
        return worker

    @staticmethod
    def _check_gpu_memory(required_mb: int) -> None:
        try:
            result = subprocess.run(
                ["nvidia-smi", "--id=0", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, check=True, timeout=5,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            available = int(result.stdout.strip())
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            raise AdmissionError("Cannot inspect GPU 0 free VRAM with nvidia-smi; GPU admission is unavailable") from exc
        if required_mb + 512 > available:
            raise AdmissionError("Insufficient free GPU memory", details={"required_mb": required_mb, "safety_margin_mb": 512, "free_mb": available})

    async def readiness(self, engine_id: str | None = None) -> dict[str, Any]:
        engines: dict[str, dict[str, Any]] = {}
        for key, worker in list(self._workers.items()):
            try:
                health = await worker.health()
            except Exception as exc:
                engines[key] = {"healthy": False, "state": worker.state.value, "message": str(exc)}
                continue
            if health.healthy and self.registry.get(key).hardware.accelerator == "cuda":
                try:
                    await asyncio.to_thread(self._check_gpu_memory, 0)
                except AdmissionError as exc:
                    health = health.model_copy(update={"healthy": False, "message": str(exc)})
            engines[key] = health.model_dump(mode="json")
        ready = not self._closed and bool(self.registry.list()) and all(h["healthy"] for h in engines.values())
        if engine_id is not None:
            ready = ready and engine_id in engines and engines[engine_id]["healthy"]
        return {"ready": ready, "loaded_engines": engines}

    async def generate(self, request: SynthesisRequest, *, tenant_id: str = "local") -> AudioResult:
        async with self._reserve(request, tenant_id) as (worker, context):
            return await await_owned(worker.generate(request, context))

    async def stream(self, request: SynthesisRequest, *, tenant_id: str = "local") -> AsyncGenerator[AudioChunk, None]:
        async with self._reserve(request, tenant_id, streaming=True) as (worker, context):
            async with aclosing(worker.stream(request, context)) as stream:
                async for chunk in stream:
                    yield chunk

    async def close(self) -> None:
        self._closed = True
        await await_owned(self._close_workers())

    async def _close_workers(self) -> None:
        async with self._cpu_lock, self._gpu_lock:
            errors = []
            for key, worker in list(self._workers.items()):
                try:
                    await worker.unload()
                except Exception as exc:
                    errors.append(exc)
                else:
                    del self._workers[key]
            if errors:
                raise ExceptionGroup("Engine cleanup failed", errors)
