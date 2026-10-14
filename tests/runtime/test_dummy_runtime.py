import asyncio
import io
import wave
from types import SimpleNamespace

import pytest

from unitts.contracts import AdmissionError, ResourceEstimate, SynthesisRequest
from unitts.engines.dummy import DummyEngine
from unitts.runtime import UniTTSRuntime
from unitts.runtime.registry import EngineRegistry


def runtime() -> UniTTSRuntime:
    registry = EngineRegistry()
    registry.register_factory("dummy", DummyEngine)
    return UniTTSRuntime(registry)


@pytest.mark.asyncio
async def test_dummy_generation_vertical_slice_is_deterministic() -> None:
    service = runtime()
    request = SynthesisRequest(request_id="fixed", text="hello", engine_id="dummy", seed=7)
    first = await service.generate(request)
    second = await service.generate(request)
    assert first.data == second.data
    with wave.open(io.BytesIO(first.data), "rb") as reader:
        assert reader.getframerate() == 16000
        assert reader.getnframes() > 0
    await service.close()


class GPUDummy(DummyEngine):
    engine_id = "gpu-dummy"
    budget = 4096

    @classmethod
    def manifest(cls):
        manifest = super().manifest()
        manifest.engine_id = cls.engine_id
        manifest.hardware.accelerator = "cuda"
        return manifest

    def estimate_resources(self, request):
        return ResourceEstimate(gpu_memory_mb=self.budget)


@pytest.mark.asyncio
async def test_gpu_budget_enforced_before_loading_and_unknown_budget_rejected(monkeypatch):
    registry = EngineRegistry()
    registry.register_factory("gpu-dummy", GPUDummy)
    service = UniTTSRuntime(registry)
    monkeypatch.setattr("unitts.runtime.runtime.subprocess.run", lambda *a, **k: SimpleNamespace(stdout="4096"))
    with pytest.raises(AdmissionError, match="Insufficient"):
        await service.generate(SynthesisRequest(text="hello", engine_id="gpu-dummy"))
    assert not service._workers
    monkeypatch.setattr(GPUDummy, "budget", 0)
    with pytest.raises(AdmissionError, match="No measured"):
        await service.generate(SynthesisRequest(text="hello", engine_id="gpu-dummy"))
    await service.close()


@pytest.mark.asyncio
async def test_gpu_switch_unloads_previous_engine_and_releases_memory(monkeypatch):
    class OtherGPU(GPUDummy):
        engine_id = "other-gpu"

    registry = EngineRegistry()
    registry.register_factory("gpu-dummy", GPUDummy)
    registry.register_factory("other-gpu", OtherGPU)
    service = UniTTSRuntime(registry)
    monkeypatch.setattr("unitts.runtime.runtime.subprocess.run", lambda *a, **k: SimpleNamespace(stdout="10000"))
    await service.generate(SynthesisRequest(text="first", engine_id="gpu-dummy"))
    original = service._workers["gpu-dummy"].engine
    await service.generate(SynthesisRequest(text="second", engine_id="other-gpu"))
    assert not original.loaded
    assert list(service._workers) == ["other-gpu"]
    await service.close()


@pytest.mark.asyncio
async def test_missing_gpu_budget_does_not_evict_warm_engine(monkeypatch):
    class Unbudgeted(GPUDummy):
        engine_id = "unknown-budget"
        budget = 0

    registry = EngineRegistry()
    registry.register_factory("gpu-dummy", GPUDummy)
    registry.register_factory("unknown-budget", Unbudgeted)
    service = UniTTSRuntime(registry)
    monkeypatch.setattr(service, "_check_gpu_memory", lambda required: None)
    try:
        await service.generate(SynthesisRequest(text="first", engine_id="gpu-dummy"))
        original = service._workers["gpu-dummy"]
        with pytest.raises(AdmissionError, match="No measured"):
            await service.generate(SynthesisRequest(text="second", engine_id="unknown-budget"))
        assert service._workers == {"gpu-dummy": original}
        assert original.engine.loaded and not service._admitted
    finally:
        await service.close()


@pytest.mark.asyncio
async def test_gpu_stream_allows_cpu_generation_but_blocks_gpu_switch(monkeypatch):
    class OtherGPU(GPUDummy):
        engine_id = "other-gpu"

    registry = EngineRegistry()
    registry.register_factory("dummy", DummyEngine)
    registry.register_factory("gpu-dummy", GPUDummy)
    registry.register_factory("other-gpu", OtherGPU)
    service = UniTTSRuntime(registry)
    monkeypatch.setattr(service, "_check_gpu_memory", lambda required: None)
    stream = service.stream(SynthesisRequest(text="hold stream", engine_id="gpu-dummy", streaming=True))
    await anext(stream)
    original = service._workers["gpu-dummy"].engine
    switch = asyncio.create_task(service.generate(SynthesisRequest(text="switch", engine_id="other-gpu")))
    try:
        result = await asyncio.wait_for(service.generate(SynthesisRequest(text="cpu")), timeout=1)
        assert result.data.startswith(b"RIFF")
        assert original.loaded and not switch.done()
        assert "other-gpu" not in service._workers
        await stream.aclose()
        await asyncio.wait_for(switch, timeout=1)
        assert not original.loaded
        assert set(service._workers) == {"dummy", "other-gpu"}
        assert not service._admitted
    finally:
        await stream.aclose()
        await asyncio.gather(switch, return_exceptions=True)
        await service.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("first", ["dummy", "gpu-dummy"])
async def test_close_drains_both_devices_and_rejects_queued_work(monkeypatch, first):
    registry = EngineRegistry()
    registry.register_factory("dummy", DummyEngine)
    registry.register_factory("gpu-dummy", GPUDummy)
    service = UniTTSRuntime(registry)
    monkeypatch.setattr(service, "_check_gpu_memory", lambda required: None)
    streams = {
        name: service.stream(SynthesisRequest(text="hold stream", engine_id=name, streaming=True))
        for name in ("dummy", "gpu-dummy")
    }
    try:
        for stream in streams.values():
            await asyncio.wait_for(anext(stream), timeout=1)
        queued = asyncio.create_task(service.generate(SynthesisRequest(text="queued", engine_id=first)))
        await asyncio.sleep(0)
        assert service._admitted == {"local": 3}
        shutdown = asyncio.create_task(service.close())
        await asyncio.sleep(0)
        await streams[first].aclose()
        with pytest.raises(AdmissionError, match="closed"):
            await asyncio.wait_for(queued, timeout=1)
        assert not shutdown.done()
        assert all(worker.engine.loaded for worker in service._workers.values())
    finally:
        for stream in streams.values():
            await stream.aclose()
    await asyncio.wait_for(shutdown, timeout=1)
    assert not service._workers and not service._admitted


@pytest.mark.asyncio
async def test_runtime_cancellation_holds_slot_until_inference_exits():
    entered, release = asyncio.Event(), asyncio.Event()
    calls = []

    class BlockingDummy(DummyEngine):
        async def generate(self, request, context):
            calls.append(request.text)
            if request.text == "first":
                entered.set()
                await release.wait()
            return await super().generate(request, context)

    registry = EngineRegistry()
    registry.register_factory("dummy", BlockingDummy)
    service = UniTTSRuntime(registry)
    first = asyncio.create_task(service.generate(SynthesisRequest(text="first")))
    await asyncio.wait_for(entered.wait(), 1)
    first.cancel()
    second = asyncio.create_task(service.generate(SynthesisRequest(text="second")))
    await asyncio.sleep(0)
    assert calls == ["first"]
    assert not first.done()
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await first
    await asyncio.wait_for(second, 1)
    assert calls == ["first", "second"]
    await service.close()


def test_gpu_probe_failure_is_actionable(monkeypatch):
    def fail(*args, **kwargs):
        raise FileNotFoundError("nvidia-smi")

    monkeypatch.setattr("unitts.runtime.runtime.subprocess.run", fail)
    with pytest.raises(AdmissionError, match="Cannot inspect GPU"):
        UniTTSRuntime._check_gpu_memory(1024)


@pytest.mark.asyncio
async def test_dummy_stream_ordering_and_final_marker() -> None:
    service = runtime()
    chunks = [chunk async for chunk in service.stream(SynthesisRequest(text="stream me", engine_id="dummy", streaming=True))]
    assert [chunk.sequence for chunk in chunks] == list(range(len(chunks)))
    assert [chunk.start_sample for chunk in chunks] == sorted(chunk.start_sample for chunk in chunks)
    assert chunks[-1].final is True
    assert all(not chunk.final for chunk in chunks[:-1])
    await service.close()
