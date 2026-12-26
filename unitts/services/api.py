import asyncio
import base64
import json
from contextlib import aclosing, asynccontextmanager
from dataclasses import dataclass, field
from time import monotonic
from typing import Any
from uuid import uuid4

from unitts.contracts import AdmissionError, AudioChunk, EngineError, StreamBackpressureError, SynthesisRequest
from unitts.engines import DummyEngine
from unitts.runtime import UniTTSRuntime
from unitts.runtime.registry import EngineRegistry


def build_registry() -> EngineRegistry:
    registry = EngineRegistry()
    registry.register_factory("dummy", DummyEngine)
    from unitts.engines.indextts import IndexTTSEngine
    registry.register_factory("indextts-2.5", IndexTTSEngine)
    from unitts.engines.qwen3_tts import Qwen3TTSEngine
    registry.register_factory("qwen3-tts", Qwen3TTSEngine)
    from unitts.engines.piper import PiperEngine
    registry.register_factory("piper", PiperEngine)
    return registry


@dataclass
class Job:
    job_id: str
    request: SynthesisRequest
    status: str = "queued"
    result: Any = None
    error: dict[str, Any] | None = None
    task: asyncio.Task[Any] | None = field(default=None, repr=False)
    finished_at: float | None = None
    chunks: list[AudioChunk] = field(default_factory=list, repr=False)
    stream_bytes: int = 0
    changed: asyncio.Event = field(default_factory=asyncio.Event, repr=False)


class JobStore:
    """Event-loop confined; mutations are synchronous and contain no suspension points."""

    def __init__(self, *, max_jobs: int = 128, max_audio_bytes: int = 64 * 1024 * 1024, ttl_seconds: float = 900, max_stream_chunks: int = 32768) -> None:
        if min(max_jobs, max_audio_bytes, ttl_seconds, max_stream_chunks) <= 0:
            raise ValueError("Job retention limits must be positive")
        self.max_jobs, self.max_audio_bytes, self.ttl_seconds = max_jobs, max_audio_bytes, ttl_seconds
        self.jobs: dict[str, Job] = {}
        self.max_stream_chunks = max_stream_chunks

    def discard(self, job: Job) -> None:
        self.jobs.pop(job.job_id, None)
        job.chunks.clear()
        job.stream_bytes = 0
        job.result = None
        job.changed.set()

    def retained_bytes(self) -> int:
        return sum(j.stream_bytes + (len(j.result.data) if j.result is not None else 0) for j in self.jobs.values())

    def prune(self, incoming_bytes: int = 0, incoming_chunks: int = 0) -> None:
        now = monotonic()
        for job in list(self.jobs.values()):
            if job.finished_at is not None and now - job.finished_at >= self.ttl_seconds:
                self.discard(job)
        completed = sorted((j for j in self.jobs.values() if j.finished_at is not None), key=lambda j: j.finished_at or 0)
        audio_bytes = self.retained_bytes() + incoming_bytes
        chunk_count = sum(len(j.chunks) for j in self.jobs.values()) + incoming_chunks
        for job in completed:
            if len(self.jobs) <= self.max_jobs and audio_bytes <= self.max_audio_bytes and chunk_count <= self.max_stream_chunks:
                break
            audio_bytes -= job.stream_bytes + (len(job.result.data) if job.result is not None else 0)
            chunk_count -= len(job.chunks)
            self.discard(job)

    def append_chunk(self, job: Job, chunk: AudioChunk) -> None:
        if self.jobs.get(job.job_id) is not job:
            raise RuntimeError("Generation was removed")
        if len(job.chunks) >= self.max_stream_chunks:
            raise StreamBackpressureError("Stream exceeded the chunk-retention limit; partial chunks remain available")
        if not chunk.data and not chunk.final:
            raise RuntimeError("Provider emitted an empty non-final chunk")
        if chunk.sequence != len(job.chunks) or chunk.encoding.value != "pcm_s16le" or len(chunk.data) % 2:
            raise RuntimeError("Invalid streaming chunk order or encoding")
        if chunk.start_sample != job.stream_bytes // 2 or (job.chunks and chunk.sample_rate != job.chunks[0].sample_rate):
            raise RuntimeError("Invalid streaming sample offset or rate")
        if job.chunks and job.chunks[-1].final:
            raise RuntimeError("Provider emitted audio after the final marker")
        self.prune(len(chunk.data), 1)
        if sum(len(j.chunks) for j in self.jobs.values()) >= self.max_stream_chunks:
            raise StreamBackpressureError("Stream exceeded the global chunk-retention limit; partial chunks remain available")
        if self.retained_bytes() + len(chunk.data) > self.max_audio_bytes:
            raise StreamBackpressureError("Stream exceeded the service audio-retention limit; partial chunks remain available")
        job.chunks.append(chunk)
        job.stream_bytes += len(chunk.data)
        job.changed.set()

    def finish(self, job: Job) -> None:
        job.finished_at = monotonic()
        job.task = None
        if job.result is not None and len(job.result.data) > self.max_audio_bytes:
            job.result = None
            job.status = "failed"
            job.error = {"code": "result_too_large", "message": "Generated audio exceeds the service retention limit"}
        self.prune()
        job.changed.set()

    def create(self, request: SynthesisRequest) -> Job:
        self.prune()
        if len(self.jobs) >= self.max_jobs:
            completed = next((j for j in self.jobs.values() if j.finished_at is not None), None)
            if completed is None:
                raise AdmissionError("Job capacity reached; retry after a running generation completes")
            self.discard(completed)
        job = Job(job_id=str(uuid4()), request=request.model_copy(deep=True))
        self.jobs[job.job_id] = job
        return job

    def get(self, job_id: str) -> Job:
        self.prune()
        try:
            return self.jobs[job_id]
        except KeyError as exc:
            raise KeyError("generation not found") from exc


class ServiceLimits:
    """Bound request parsing and subscribers before allocating jobs or model work."""

    def __init__(self, app: Any, *, max_request_bytes: int, max_subscribers: int, max_subscribers_per_job: int) -> None:
        if min(max_request_bytes, max_subscribers, max_subscribers_per_job) <= 0:
            raise ValueError("Service limits must be positive")
        self.app = app
        self.max_request_bytes = max_request_bytes
        self.max_subscribers = max_subscribers
        self.max_subscribers_per_job = max_subscribers_per_job
        self.subscribers: dict[str, int] = {}

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        kind = scope["type"]
        if kind not in {"http", "websocket"}:
            return await self.app(scope, receive, send)

        async def reject(status: int, message: str) -> None:
            if kind == "websocket":
                await send({"type": "websocket.close", "code": 1013, "reason": message})
            else:
                data = json.dumps({"detail": message}).encode()
                await send({"type": "http.response.start", "status": status, "headers": [(b"content-type", b"application/json")]})
                await send({"type": "http.response.body", "body": data})

        if kind == "http" and scope["method"] in {"POST", "PUT", "PATCH"}:
            body = bytearray()
            try:
                async with asyncio.timeout(30):
                    while True:
                        message = await receive()
                        if message["type"] == "http.disconnect":
                            return
                        part = message.get("body", b"")
                        if len(body) + len(part) > self.max_request_bytes:
                            await reject(413, "Request body exceeds the service limit")
                            return
                        body.extend(part)
                        if not message.get("more_body", False):
                            break
            except TimeoutError:
                await reject(408, "Request body timed out")
                return
            original_receive = receive
            pending_body = bytes(body)
            delivered = False

            async def replay():
                nonlocal delivered
                if not delivered:
                    delivered = True
                    return {"type": "http.request", "body": pending_body, "more_body": False}
                return await original_receive()

            receive = replay
        path = scope["path"]
        subscription = path.startswith("/v1/speech/generations/") and path.endswith("/stream")
        if subscription:
            active = self.subscribers.get(path, 0)
            if active >= self.max_subscribers_per_job or sum(self.subscribers.values()) >= self.max_subscribers:
                await reject(429, "Stream subscriber capacity reached")
                return
            self.subscribers[path] = active + 1
        try:
            await self.app(scope, receive, send)
        finally:
            if subscription:
                remaining = self.subscribers[path] - 1
                if remaining:
                    self.subscribers[path] = remaining
                else:
                    del self.subscribers[path]


def create_app(
    *,
    max_jobs: int = 128,
    max_audio_bytes: int = 64 * 1024 * 1024,
    job_ttl_seconds: float = 900,
    gpu_memory_mb: dict[str, int] | None = None,
    max_stream_chunks: int = 32768,
    max_request_bytes: int = 1024 * 1024,
    max_subscribers: int = 128,
    max_subscribers_per_job: int = 8,
    max_active: int = 32,
    max_active_per_tenant: int = 4,
) -> Any:
    """Create the optional FastAPI service without making FastAPI a Core dependency."""
    try:
        from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
        from fastapi.responses import JSONResponse, Response, StreamingResponse
    except ImportError as exc:
        raise ImportError("Install UniTTS with the 'service' extra to run the API") from exc

    registry = build_registry()
    runtime = UniTTSRuntime(
        registry, gpu_memory_mb=gpu_memory_mb, max_active=max_active, max_active_per_tenant=max_active_per_tenant,
    )
    store = JobStore(max_jobs=max_jobs, max_audio_bytes=max_audio_bytes, ttl_seconds=job_ttl_seconds, max_stream_chunks=max_stream_chunks)

    async def prune_jobs() -> None:
        while True:
            await asyncio.sleep(min(30, job_ttl_seconds))
            store.prune()

    @asynccontextmanager
    async def lifespan(_app: Any):
        app.state.accepting = True
        reaper = asyncio.create_task(prune_jobs())
        try:
            yield
        finally:
            app.state.accepting = False
            reaper.cancel()
            await asyncio.gather(reaper, return_exceptions=True)
            tasks = [j.task for j in store.jobs.values() if j.task is not None]
            for job in store.jobs.values():
                if job.request.streaming and job.task is not None:
                    job.task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            await runtime.close()

    app = FastAPI(title="UniTTS", version="1.0", lifespan=lifespan)
    app.add_middleware(ServiceLimits, max_request_bytes=max_request_bytes, max_subscribers=max_subscribers, max_subscribers_per_job=max_subscribers_per_job)
    app.state.runtime = runtime
    app.state.registry = registry
    app.state.jobs = store
    app.state.accepting = False

    async def run_job(job: Job) -> None:
        if job.status == "cancelled":
            return
        job.status = "running"
        try:
            if job.request.streaming:
                async with aclosing(runtime.stream(job.request)) as stream:
                    async for chunk in stream:
                        if job.status == "cancelling":
                            break
                        store.append_chunk(job, chunk)
                if job.status != "cancelling" and (not job.chunks or not job.chunks[-1].final):
                    raise RuntimeError("Provider ended the stream without a final marker")
                job.status = "cancelled" if job.status == "cancelling" else "succeeded"
                return
            result = await runtime.generate(job.request)
            if job.status == "cancelling":
                job.status = "cancelled"
            else:
                job.result = result
                job.status = "succeeded"
        except asyncio.CancelledError:
            job.status = "cancelled"
            raise
        except EngineError as exc:
            job.error = exc.as_dict()
            job.status = "failed"
        except Exception as exc:
            job.error = {"code": "internal_error", "message": str(exc)}
            job.status = "failed"

    def finished(job: Job, task: asyncio.Task[Any]) -> None:
        if task.cancelled():
            job.status = "cancelled"
        store.finish(job)

    def payload(job: Job) -> dict[str, Any]:
        result = None
        if job.result is not None:
            result = job.result.model_dump(exclude={"data"}, mode="json")
            result["audio_base64"] = base64.b64encode(job.result.data).decode("ascii")
        return {"job_id": job.job_id, "status": job.status, "result": result, "error": job.error,
                "stream": {"chunks": len(job.chunks), "bytes": job.stream_bytes} if job.request.streaming else None}

    @app.post("/v1/speech/generations", status_code=202)
    async def create_generation(request: SynthesisRequest) -> dict[str, Any]:
        if not app.state.accepting:
            raise HTTPException(status_code=503, detail="Service is shutting down")
        try:
            manifest = registry.require_runnable(request.engine_id or "dummy")
            if request.streaming:
                if request.ssml or request.phonemes:
                    raise HTTPException(status_code=422, detail="Streaming requires plain text")
                if not manifest.capabilities.streaming:
                    raise HTTPException(status_code=422, detail="This engine does not support streaming")
                if "output_format" in request.model_fields_set and request.output_format.value != "pcm_s16le":
                    raise HTTPException(status_code=422, detail="Streaming outputs PCM S16LE; omit output_format or use pcm_s16le")
                if not 256 <= request.chunk_size <= 65536:
                    raise HTTPException(status_code=422, detail="Streaming chunk_size must be between 256 and 65536 bytes")
            job = store.create(request)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except AdmissionError as exc:
            raise HTTPException(status_code=429, detail=exc.as_dict()) from exc
        job.task = asyncio.create_task(run_job(job))
        job.task.add_done_callback(lambda task: finished(job, task))
        return payload(job)

    @app.get("/v1/speech/generations/{job_id}")
    async def get_generation(job_id: str) -> dict[str, Any]:
        try:
            return payload(store.get(job_id))
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.delete("/v1/speech/generations/{job_id}", status_code=202)
    async def cancel_generation(job_id: str) -> dict[str, Any]:
        try:
            job = store.get(job_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        if job.status == "queued" and job.task and not job.task.done():
            job.task.cancel()
            job.status = "cancelled"
        elif job.status == "running":
            # A synchronous model call must finish before its GPU slot is released.
            job.status = "cancelling"
            if job.task is not None:
                job.task.cancel()
        return payload(job)

    async def stream_events(job: Job, after: int):
        cursor = after + 1
        while True:
            job.changed.clear()
            if store.jobs.get(job.job_id) is not job:
                yield {"type": "status", "status": "expired", "error": {"code": "generation_expired"}}
                return
            while cursor < len(job.chunks):
                chunk = job.chunks[cursor]
                cursor += 1
                yield {"type": "audio", **chunk.model_dump(exclude={"data"}, mode="json"),
                       "audio_base64": base64.b64encode(chunk.data).decode("ascii")}
            if store.jobs.get(job.job_id) is not job:
                yield {"type": "status", "status": "expired", "error": {"code": "generation_expired"}}
                return
            if job.status in {"succeeded", "failed", "cancelled"}:
                yield {"type": "status", "status": job.status, "error": job.error}
                return
            try:
                await asyncio.wait_for(job.changed.wait(), timeout=1)
            except TimeoutError:
                yield {"type": "heartbeat"}

    def streaming_job(job_id: str, after: int) -> Job:
        try:
            job = store.get(job_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        if not job.request.streaming:
            raise HTTPException(status_code=409, detail="Create the job with streaming=true")
        if after < -1:
            raise HTTPException(status_code=422, detail="after must be at least -1")
        return job

    @app.get("/v1/speech/generations/{job_id}/stream")
    async def http_stream(job_id: str, after: int = -1):
        job = streaming_job(job_id, after)

        async def lines():
            async for event in stream_events(job, after):
                yield json.dumps(event) + "\n"

        return StreamingResponse(lines(), media_type="application/x-ndjson", headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})

    @app.websocket("/v1/speech/generations/{job_id}/stream")
    async def websocket_stream(websocket: WebSocket, job_id: str, after: int = -1):
        await websocket.accept()
        try:
            job = streaming_job(job_id, after)
            async for event in stream_events(job, after):
                await asyncio.wait_for(websocket.send_json(event), timeout=5)
        except HTTPException as exc:
            await websocket.send_json({"type": "error", "status_code": exc.status_code, "message": exc.detail})
        except (WebSocketDisconnect, TimeoutError):
            pass
        finally:
            try:
                await websocket.close()
            except RuntimeError:
                pass

    @app.get("/v1/engines")
    async def list_engines() -> list[dict[str, Any]]:
        return [item.model_dump(mode="json") for item in registry.list()]

    @app.get("/v1/engines/{engine_id}")
    async def get_engine(engine_id: str) -> dict[str, Any]:
        try:
            return registry.require_runnable(engine_id).model_dump(mode="json")
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/ready")
    async def ready(engine_id: str | None = None) -> Any:
        status = await runtime.readiness(engine_id)
        store.prune()
        available = len(store.jobs) < store.max_jobs or any(j.finished_at is not None for j in store.jobs.values())
        is_ready = app.state.accepting and status["ready"] and available
        return JSONResponse(
            content={"status": "ready" if is_ready else "not_ready", **status, "accepting_jobs": available and app.state.accepting},
            status_code=200 if is_ready else 503,
        )

    @app.post("/v1/audio/speech")
    async def openai_speech(body: dict[str, Any]) -> Any:
        if body.get("stream") or body.get("streaming"):
            raise HTTPException(status_code=422, detail="Use /v1/speech/generations with streaming=true, then subscribe to its /stream URL")
        if not app.state.accepting:
            raise HTTPException(status_code=503, detail="Service is shutting down")
        request = SynthesisRequest(text=str(body.get("input", "")), engine_id=str(body.get("model", "dummy")), voice=body.get("voice"))
        try:
            result = await runtime.generate(request)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except AdmissionError as exc:
            raise HTTPException(status_code=429, detail=exc.as_dict()) from exc
        return Response(content=result.data, media_type="audio/wav")

    return app


def main() -> None:
    try:
        import uvicorn
    except ImportError as exc:
        raise SystemExit("Install UniTTS with the 'service' extra") from exc
    uvicorn.run("unitts.services.api:create_app", factory=True, host="127.0.0.1", port=8000)


if __name__ == "__main__":
    main()
