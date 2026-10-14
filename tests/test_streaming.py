"""Streaming regressions across SDK, managed IPC, and job subscribers."""

import asyncio
import base64
import io
import json
import sys
import threading
import wave
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from unitts import AudioChunk, TTSRequest, TTSResponse, UniTTS
from unitts.contracts import InferenceContext, LoadContext, SynthesisRequest
from unitts.core.capabilities import Capabilities
from unitts.core.provider import BaseProvider, stream_provider
from unitts.engines.dummy import DummyEngine
from unitts.engines.piper import PiperEngine
from unitts.managed.process import WorkerProcess
from unitts.providers.indextts import IndexTTSProvider
from unitts.providers.local import PiperProvider
from unitts.providers.open_weights import KokoroProvider, Qwen3TTSProvider
from unitts.services.api import create_app


class IncrementalProvider(BaseProvider):
    name = "incremental"
    capabilities = Capabilities(streaming=True, streaming_mode="native")

    def synthesize(self, request):
        raise AssertionError("Batch inference must not be used")

    def stream(self, request):
        self.events = ["first"]
        try:
            yield AudioChunk(data=b"\x01\x00" * 128, sample_rate=22050)
            self.events.append("second")
            yield AudioChunk(data=b"\x02\x00" * 128, sample_rate=22050)
        finally:
            self.events.append("closed")


def test_first_chunk_is_incremental_and_early_close_stops_generation():
    provider = IncrementalProvider()
    with closing(stream_provider(provider, TTSRequest(text="hello", chunk_size=256))) as chunks:
        assert next(chunks).data == b"\x01\x00" * 128
        assert provider.events == ["first"]
    assert provider.events == ["first", "closed"]


def test_order_offsets_native_rate_and_single_final_marker():
    chunks = list(stream_provider(IncrementalProvider(), TTSRequest(text="hello", chunk_size=256)))
    assert [c.sequence for c in chunks] == [0, 1, 2]
    assert [c.start_sample for c in chunks] == [0, 128, 256]
    assert all(c.sample_rate == 22050 for c in chunks)
    assert chunks[-1].final and chunks[-1].data == b""
    assert not any(c.final for c in chunks[:-1])


@pytest.mark.parametrize("kwargs,match", [
    ({"output_format": "wav"}, "PCM"),
    ({"chunk_size": 2}, "chunk_size"),
    ({"sample_rate": 24000}, "native 22050"),
])
def test_invalid_stream_format_or_rate_is_rejected(kwargs, match):
    with pytest.raises(ValueError, match=match):
        list(stream_provider(IncrementalProvider(), TTSRequest(text="hello", **kwargs)))


def test_unsupported_stream_fails_before_managed_install(tmp_path, monkeypatch):
    with UniTTS(provider="f5-tts", cache_dir=tmp_path) as tts:
        install = Mock(side_effect=AssertionError("unexpected setup"))
        monkeypatch.setattr(tts.provider, "setup", install)
        with pytest.raises(ValueError, match="not supported"):
            list(tts.stream("hello"))
        install.assert_not_called()


@pytest.mark.parametrize("provider_cls,name", [(Qwen3TTSProvider, "qwen3-tts"), (IndexTTSProvider, "indextts")])
def test_segmented_models_emit_before_next_segment_is_synthesized(monkeypatch, provider_cls, name):
    texts = []

    def synthesize(self, request):
        texts.append(request.text)
        assert not request.stream and request.output_format.value == "wav"
        output = io.BytesIO()
        with wave.open(output, "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(24000)
            wav.writeframes(b"\x01\x00" * 128)
        return TTSResponse(audio=output.getvalue())

    monkeypatch.setattr(provider_cls, "synthesize", synthesize)
    text = "A sentence with words. " * 20
    with UniTTS(provider=name, device="cpu", managed=False) as tts:
        with closing(tts.stream(text)) as chunks:
            first = next(chunks)
            assert not first.data.startswith(b"RIFF")
            assert len(texts) == 1 and len(texts[0]) <= 160
            rest = list(chunks)
        assert rest[-1].final
    assert "".join(texts).rstrip() == text.rstrip()


def test_piper_stream_uses_its_generator_instead_of_batch(monkeypatch):
    import numpy as np

    events = []

    def generate(*args, **kwargs):
        for index in (1, 2):
            events.append(index)
            yield SimpleNamespace(audio_float_array=np.ones(128) * 0.1)

    monkeypatch.setitem(sys.modules, "piper.config", SimpleNamespace(SynthesisConfig=SimpleNamespace))
    provider = PiperProvider()
    monkeypatch.setattr(provider, "_voice_for", lambda request: SimpleNamespace(config=SimpleNamespace(sample_rate=22050), synthesize=generate))
    with closing(stream_provider(provider, TTSRequest(text="one. two."))) as chunks:
        assert next(chunks).sample_rate == 22050
        assert events == [1]
        assert list(chunks)[-1].final
    assert events == [1, 2]


def test_kokoro_stream_does_not_consume_subsequent_model_results(monkeypatch):
    import numpy as np

    provider = KokoroProvider()
    events = []

    def segments(request):
        for index in (1, 2):
            events.append(index)
            yield "text", "phonemes", np.ones(128) * 0.1

    monkeypatch.setattr(provider, "_segments", segments)
    with closing(stream_provider(provider, TTSRequest(text="one. two."))) as chunks:
        assert next(chunks).data
        assert events == [1]
    assert events == [1]


def test_managed_stream_transport_is_pull_based_and_close_preserves_worker(tmp_path):
    root = Path(__file__).resolve().parents[1]
    code = (
        "import sys, asyncio\n"
        f"sys.path.insert(0, {str(root)!r})\n"
        "import unitts.providers\n"
        "from unitts.workers import provider\n"
        "from unitts.core.provider import BaseProvider\n"
        "from unitts.core.capabilities import Capabilities\n"
        "from unitts.core.schemas import AudioChunk\n"
        "from unitts.core.registry import ProviderRegistry\n"
        "provider.preflight=lambda *a: {'device':'cpu'}\n"
        "class Fake(BaseProvider):\n"
        " name='piper'\n"
        " capabilities=Capabilities(streaming=True,streaming_mode='native')\n"
        " def synthesize(self,r): raise AssertionError('batch called')\n"
        " def stream(self,r):\n"
        "  print('model log')\n"
        "  yield AudioChunk(data=b'12'*128,sample_rate=24000)\n"
        "  yield AudioChunk(data=b'34'*128,sample_rate=24000)\n"
        "ProviderRegistry._providers['piper']=Fake\n"
        "asyncio.run(provider.serve('piper'))\n"
    )
    worker = WorkerProcess([sys.executable, "-I", "-c", code], cwd=tmp_path, log_path=tmp_path / "worker.log")
    try:
        worker.call({"operation": "load", "device": "cpu", "options": {"model_cache": str(tmp_path)}}, timeout=10)
        for _ in range(2):
            worker.call({"operation": "stream_start", "request": {"text": "hello"}}, timeout=10)
            chunk = worker.call({"operation": "stream_next"}, timeout=10)
            assert base64.b64decode(chunk["audio_base64"]) == b"12" * 128
            assert worker.call({"operation": "stream_close"}, timeout=10)["closed"]
        assert worker.process.poll() is None
    finally:
        worker.close()


def test_two_subscribers_and_late_replay_share_one_inference(monkeypatch):
    gate = {}
    calls = []

    async def stream(self, request, context):
        calls.append("stream")
        gate["loop"] = asyncio.get_running_loop()
        gate["release"] = asyncio.Event()
        yield AudioChunk(request_id=request.request_id, sequence=0, start_sample=0, sample_rate=24000, data=b"12" * 128)
        await gate["release"].wait()
        yield AudioChunk(request_id=request.request_id, sequence=1, start_sample=128, sample_rate=24000, data=b"34" * 128, final=True)

    async def forbidden(*args):
        raise AssertionError("Batch inference called for streaming job")

    monkeypatch.setattr(DummyEngine, "stream", stream)
    monkeypatch.setattr(DummyEngine, "generate", forbidden)
    with TestClient(create_app()) as client:
        job = client.post("/v1/speech/generations", json={"text": "hello", "engine_id": "dummy", "streaming": True}).json()
        path = f"/v1/speech/generations/{job['job_id']}/stream"
        try:
            with client.websocket_connect(path) as left, client.websocket_connect(path) as right:
                assert left.receive_json()["sequence"] == 0
                assert right.receive_json()["sequence"] == 0
                assert calls == ["stream"]
                gate["loop"].call_soon_threadsafe(gate["release"].set)
                for subscriber in (left, right):
                    assert subscriber.receive_json()["sequence"] == 1
                    assert subscriber.receive_json()["status"] == "succeeded"
        finally:
            if "release" in gate:
                gate["loop"].call_soon_threadsafe(gate["release"].set)
        replay = [json.loads(line) for line in client.get(path + "?after=0").text.splitlines()]
        assert replay[0]["sequence"] == 1 and replay[-1]["status"] == "succeeded"
        assert calls == ["stream"]


def test_stream_retention_failure_preserves_partial_audio(monkeypatch):
    async def stream(self, request, context):
        yield AudioChunk(sequence=0, sample_rate=24000, data=b"12" * 4)
        yield AudioChunk(sequence=1, start_sample=4, sample_rate=24000, data=b"34" * 4, final=True)

    monkeypatch.setattr(DummyEngine, "stream", stream)
    with TestClient(create_app(max_audio_bytes=8)) as client:
        job = client.post("/v1/speech/generations", json={"text": "hello", "streaming": True}).json()
        lines = client.get(f"/v1/speech/generations/{job['job_id']}/stream").text.splitlines()
        events = [json.loads(line) for line in lines]
        assert events[0]["audio_base64"] == base64.b64encode(b"12" * 4).decode()
        assert events[-1]["status"] == "failed"
        assert events[-1]["error"]["code"] == "stream_backpressure"


def test_stream_subscription_validation_and_unsupported_engine():
    app = create_app()
    with TestClient(app) as client:
        job = app.state.jobs.create(SynthesisRequest(text="normal"))
        assert client.get(f"/v1/speech/generations/{job.job_id}/stream").status_code == 409
        assert client.get("/v1/speech/generations/missing/stream").status_code == 404
        with client.websocket_connect("/v1/speech/generations/missing/stream") as websocket:
            assert websocket.receive_json()["status_code"] == 404
        response = client.post("/v1/speech/generations", json={"text": "hello", "streaming": True, "output_format": "wav"})
        assert response.status_code == 422
        assert client.post("/v1/audio/speech", json={"input": "hello", "stream": True}).status_code == 422


def test_stream_error_preserves_prefix_and_has_no_success_marker(monkeypatch):
    async def stream(self, request, context):
        yield AudioChunk(sequence=0, sample_rate=24000, data=b"12" * 128)
        raise RuntimeError("model failed mid-stream")

    monkeypatch.setattr(DummyEngine, "stream", stream)
    with TestClient(create_app()) as client:
        job = client.post("/v1/speech/generations", json={"text": "hello", "streaming": True}).json()
        events = [json.loads(line) for line in client.get(f"/v1/speech/generations/{job['job_id']}/stream").text.splitlines()]
        assert events[0]["type"] == "audio" and not events[0]["final"]
        assert events[-1]["status"] == "failed"
        assert "model failed" in events[-1]["error"]["message"]


def test_cancelled_stream_stops_after_current_chunk(monkeypatch):
    gate = {}
    closed = threading.Event()

    async def stream(self, request, context):
        gate["loop"], gate["release"] = asyncio.get_running_loop(), asyncio.Event()
        try:
            yield AudioChunk(sequence=0, sample_rate=24000, data=b"12" * 128)
            await gate["release"].wait()
            yield AudioChunk(sequence=1, start_sample=128, sample_rate=24000, data=b"34" * 128, final=True)
        finally:
            closed.set()

    monkeypatch.setattr(DummyEngine, "stream", stream)
    with TestClient(create_app()) as client:
        job = client.post("/v1/speech/generations", json={"text": "hello", "streaming": True}).json()
        path = f"/v1/speech/generations/{job['job_id']}"
        with client.websocket_connect(path + "/stream") as websocket:
            assert websocket.receive_json()["sequence"] == 0
            assert client.delete(path).json()["status"] == "cancelling"
            gate["loop"].call_soon_threadsafe(gate["release"].set)
            assert websocket.receive_json()["status"] == "cancelled"
        assert closed.is_set()
        assert client.get(path).json()["stream"]["chunks"] == 1


@pytest.mark.asyncio
async def test_async_service_adapter_closes_sync_generator_on_early_exit(monkeypatch):
    closed = threading.Event()
    generated = []

    def stream(self, request):
        try:
            for _ in range(100):
                generated.append(1)
                yield AudioChunk(sample_rate=24000, data=b"12" * 128)
        finally:
            closed.set()

    monkeypatch.setattr(PiperProvider, "stream", stream)
    engine = PiperEngine()
    await engine.load(LoadContext(settings={"managed": False}))
    iterator = engine.stream(SynthesisRequest(text="hello", streaming=True), InferenceContext(request_id="r"))
    assert (await anext(iterator)).request_id == "r"
    await asyncio.sleep(0.02)
    assert len(generated) <= 4  # One consumed, two buffered, one waiting to enter the buffer.
    await iterator.aclose()
    assert closed.is_set()
    await engine.unload()


@pytest.mark.asyncio
async def test_stream_cancellation_waits_for_inflight_model_call(monkeypatch):
    entered, release, closed = threading.Event(), threading.Event(), threading.Event()

    def stream(self, request):
        try:
            yield AudioChunk(sample_rate=24000, data=b"12" * 128)
            entered.set()
            release.wait()
            yield AudioChunk(sample_rate=24000, data=b"34" * 128)
        finally:
            closed.set()

    monkeypatch.setattr(PiperProvider, "stream", stream)
    engine = PiperEngine()
    await engine.load(LoadContext(settings={"managed": False}))
    iterator = engine.stream(SynthesisRequest(text="hello", streaming=True), InferenceContext(request_id="r"))
    try:
        assert (await anext(iterator)).data
        assert await asyncio.to_thread(entered.wait, 1)
        pending = asyncio.create_task(anext(iterator))
        await asyncio.sleep(0)
        pending.cancel()
        await asyncio.sleep(0.02)
        assert not pending.done()  # The model reservation must stay occupied.
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await pending
        assert closed.is_set()
    finally:
        release.set()
        await iterator.aclose()
        await engine.unload()
