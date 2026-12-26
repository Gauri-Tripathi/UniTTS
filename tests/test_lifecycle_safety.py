"""Concurrency regressions using gates rather than model downloads or timing guesses."""

import asyncio
import sys
import threading
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from unitts import AudioChunk, TTSResponse, UniTTS
from unitts.contracts import AdmissionError, InferenceContext, LoadContext, StreamBackpressureError, SynthesisRequest
from unitts.engines.dummy import DummyEngine
from unitts.engines.piper import PiperEngine
from unitts.managed.process import WorkerProcess
from unitts.providers.local import PiperProvider
from unitts.runtime import UniTTSRuntime
from unitts.runtime.registry import EngineRegistry
from unitts.services.api import JobStore, ServiceLimits, create_app


@pytest.mark.asyncio
async def test_repeated_cancellation_does_not_release_inference_or_cancel_model():
    entered, release, second_entered = asyncio.Event(), asyncio.Event(), asyncio.Event()

    class Gated(DummyEngine):
        async def generate(self, request, context):
            if request.text == "first":
                entered.set()
                await release.wait()
            else:
                second_entered.set()
            return await super().generate(request, context)

    registry = EngineRegistry()
    registry.register_factory("dummy", Gated)
    runtime = UniTTSRuntime(registry)
    first = asyncio.create_task(runtime.generate(SynthesisRequest(text="first")))
    await asyncio.wait_for(entered.wait(), 1)
    second = asyncio.create_task(runtime.generate(SynthesisRequest(text="second")))
    try:
        for _ in range(5):
            first.cancel()
            await asyncio.sleep(0)
        assert not first.done() and not second_entered.is_set()
        assert runtime._admitted == {"local": 2}
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await first
        await asyncio.wait_for(second, 1)
        assert second_entered.is_set()
        assert runtime._admitted == {}
    finally:
        release.set()
        await asyncio.gather(first, second, return_exceptions=True)
        await runtime.close()


def test_sdk_cleanup_switch_and_synthesis_cannot_race(monkeypatch):
    entered, release = threading.Event(), threading.Event()
    cleanup = Mock()

    def synthesize(self, request):
        entered.set()
        assert release.wait(2)
        return TTSResponse(audio=b"audio")

    monkeypatch.setattr(PiperProvider, "synthesize", synthesize)
    monkeypatch.setattr(PiperProvider, "cleanup", cleanup)
    tts = UniTTS(provider="piper", managed=False)
    errors = []

    def run():
        try:
            tts.synthesize("first")
        except BaseException as exc:
            errors.append(exc)

    thread = threading.Thread(target=run)
    thread.start()
    try:
        assert entered.wait(1)
        for operation in (tts.cleanup, lambda: tts.set_provider("piper", managed=False), lambda: tts.synthesize("second")):
            with pytest.raises(RuntimeError, match="busy"):
                operation()
        cleanup.assert_not_called()
    finally:
        release.set()
        thread.join(2)
        tts.cleanup()
    assert not thread.is_alive() and not errors
    cleanup.assert_called_once()


def test_stream_owns_sdk_until_closed(monkeypatch):
    def stream(self, request):
        yield AudioChunk(data=b"12" * 128, sample_rate=24000)

    monkeypatch.setattr(PiperProvider, "stream", stream)
    with UniTTS(provider="piper", managed=False) as tts:
        iterator = tts.stream("first")
        assert next(iterator).data
        with pytest.raises(RuntimeError, match="busy"):
            tts.cleanup()
        iterator.close()
        tts.set_provider("piper", managed=False)


def test_chunk_metadata_and_empty_chunks_cannot_bypass_audio_budget():
    store = JobStore(max_audio_bytes=100000, max_stream_chunks=2)
    job = store.create(SynthesisRequest(text="test", streaming=True))
    with pytest.raises(RuntimeError, match="empty"):
        store.append_chunk(job, AudioChunk(data=b"", sample_rate=24000))
    for index in range(2):
        store.append_chunk(job, AudioChunk(data=b"12", sample_rate=24000, sequence=index, start_sample=index))
    with pytest.raises(StreamBackpressureError, match="chunk-retention"):
        store.append_chunk(job, AudioChunk(data=b"12", sample_rate=24000, sequence=2, start_sample=2))
    assert len(job.chunks) == 2 and store.retained_bytes() == 4


def test_chunk_metadata_limit_is_global_across_jobs():
    store = JobStore(max_stream_chunks=2)
    jobs = [store.create(SynthesisRequest(text="test", streaming=True)) for _ in range(3)]
    for job in jobs[:2]:
        store.append_chunk(job, AudioChunk(data=b"12", sample_rate=24000))
    with pytest.raises(StreamBackpressureError, match="global"):
        store.append_chunk(jobs[2], AudioChunk(data=b"12", sample_rate=24000))
    jobs[0].status = "succeeded"
    store.finish(jobs[0])
    store.append_chunk(jobs[2], AudioChunk(data=b"12", sample_rate=24000))
    assert jobs[0].job_id not in store.jobs
    assert sum(len(job.chunks) for job in store.jobs.values()) == 2


@pytest.mark.asyncio
async def test_repeated_stream_cancel_joins_producer_before_releasing_owner(monkeypatch):
    entered, release, closed = threading.Event(), threading.Event(), threading.Event()

    def stream(self, request):
        try:
            yield AudioChunk(data=b"12" * 128, sample_rate=24000)
            entered.set()
            assert release.wait(3)
            yield AudioChunk(data=b"34" * 128, sample_rate=24000)
        finally:
            closed.set()

    monkeypatch.setattr(PiperProvider, "stream", stream)
    engine = PiperEngine()
    await engine.load(LoadContext(settings={"managed": False}))
    iterator = engine.stream(SynthesisRequest(text="test", streaming=True), InferenceContext(request_id="test"))
    pending = None
    try:
        assert (await anext(iterator)).data
        assert await asyncio.to_thread(entered.wait, 1)
        pending = asyncio.create_task(anext(iterator))
        await asyncio.sleep(0)
        for _ in range(5):
            pending.cancel()
            await asyncio.sleep(0)
        assert not pending.done() and not closed.is_set()
        with pytest.raises(RuntimeError, match="busy"):
            engine._tts.cleanup()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await pending
        assert closed.is_set()
    finally:
        release.set()
        if pending is not None:
            await asyncio.gather(pending, return_exceptions=True)
        await iterator.aclose()
        await engine.unload()


@pytest.mark.asyncio
async def test_admission_counts_waiters_and_releases_cancelled_requests():
    registry = EngineRegistry()
    registry.register_factory("dummy", DummyEngine)
    runtime = UniTTSRuntime(registry, max_active=2, max_active_per_tenant=1)
    request = SynthesisRequest(text="test")
    stream = runtime.stream(request.model_copy(update={"streaming": True}), tenant_id="first")
    await anext(stream)
    try:
        with pytest.raises(AdmissionError, match="Tenant"):
            await runtime.generate(request, tenant_id="first")
        waiting = asyncio.create_task(runtime.generate(request, tenant_id="second"))
        try:
            await asyncio.sleep(0)
            assert runtime._admitted == {"first": 1, "second": 1}
            with pytest.raises(AdmissionError, match="Global"):
                await runtime.generate(request, tenant_id="third")
        finally:
            waiting.cancel()
            with pytest.raises(asyncio.CancelledError):
                await waiting
        assert runtime._admitted == {"first": 1}
    finally:
        await stream.aclose()
        await runtime.close()
    assert runtime._admitted == {}


@pytest.mark.asyncio
async def test_shutdown_unloads_other_engines_when_one_cleanup_fails():
    registry = EngineRegistry()
    registry.register_factory("dummy", DummyEngine)
    runtime = UniTTSRuntime(registry)
    events = []

    class Worker:
        async def unload(self):
            events.append("bad")
            raise RuntimeError("failed cleanup")

    class Other:
        async def unload(self):
            events.append("good")

    runtime._workers.update(bad=Worker(), good=Other())
    with pytest.raises(ExceptionGroup):
        await runtime.close()
    assert events == ["bad", "good"]
    assert list(runtime._workers) == ["bad"]
    with pytest.raises(AdmissionError, match="closed"):
        await runtime.generate(SynthesisRequest(text="after close"))


def test_worker_flood_is_bounded_and_close_joins_reader(tmp_path):
    worker = WorkerProcess([sys.executable, "-I", "-c", "print('x'*1000, flush=True); import time; time.sleep(60)"],
                           cwd=tmp_path, log_path=tmp_path / "worker.log", max_response_chars=128)
    with pytest.raises(RuntimeError, match="protocol size limit"):
        worker.call({"operation": "test"}, timeout=3)
    worker.close()
    assert worker.process.poll() is not None
    assert not worker._reader.is_alive()
    assert worker._log.closed and worker._responses.empty()


def test_service_rejects_large_requests_before_job_allocation():
    app = create_app(max_request_bytes=100)
    with TestClient(app) as client:
        assert client.post("/v1/speech/generations", json={"text": "x" * 101}).status_code == 413
        assert not app.state.jobs.jobs
        assert client.post("/v1/speech/generations", json={"text": "ok"}).status_code == 202


@pytest.mark.asyncio
async def test_subscriber_limits_reclaim_slots_on_disconnect_and_cancellation():
    entered, release = asyncio.Event(), asyncio.Event()

    async def app(scope, receive, send):
        entered.set()
        await release.wait()

    limits = ServiceLimits(app, max_request_bytes=100, max_subscribers=1, max_subscribers_per_job=1)
    scope = {"type": "websocket", "path": "/v1/speech/generations/id/stream"}
    messages = []

    async def send(message):
        messages.append(message)

    first = asyncio.create_task(limits(scope, None, send))
    await asyncio.wait_for(entered.wait(), 1)
    await limits(scope, None, send)
    assert messages[0]["code"] == 1013
    first.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first
    assert limits.subscribers == {}
    release.set()
    await limits(scope, None, send)
    assert limits.subscribers == {}
