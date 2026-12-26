import time
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from unitts.contracts import AdmissionError, SynthesisRequest
from unitts.services.api import JobStore, create_app


def test_api_smoke_and_dummy_generation() -> None:
    with TestClient(create_app()) as client:
        assert client.get("/health").json() == {"status": "ok"}
        response = client.post("/v1/speech/generations", json={"text": "hello", "engine_id": "dummy"})
        assert response.status_code == 202
        job_id = response.json()["job_id"]
        for _ in range(100):
            payload = client.get(f"/v1/speech/generations/{job_id}").json()
            if payload["status"] == "succeeded":
                break
            time.sleep(0.01)
        assert payload["status"] == "succeeded"
        assert payload["result"]["audio_base64"]


def test_service_exposes_only_supported_execution_options():
    with TestClient(create_app()) as client:
        capabilities = client.get("/v1/engines/dummy").json()["capabilities"]
        assert capabilities["streaming"] is True
        assert "execution_strategy" not in capabilities
        assert "safe_pause_boundaries" not in capabilities
        for field, value in (("mode", "realtime"), ("priority", 1)):
            response = client.post("/v1/speech/generations", json={"text": "hello", field: value})
            assert response.status_code == 422
            assert response.json()["detail"][0]["loc"][-1] == field


def test_retention_expires_completed_jobs_without_expiring_active_ones(monkeypatch):
    clock = [100.0]
    monkeypatch.setattr("unitts.services.api.monotonic", lambda: clock[0])
    store = JobStore(ttl_seconds=10)
    done = store.create(SynthesisRequest(text="done"))
    done.status = "succeeded"
    store.finish(done)
    active = store.create(SynthesisRequest(text="active"))
    clock[0] = 111
    store.prune()
    assert list(store.jobs) == [active.job_id]


def test_job_capacity_rejects_active_overflow_and_reuses_completed_slots():
    store = JobStore(max_jobs=1)
    first = store.create(SynthesisRequest(text="first"))
    with pytest.raises(AdmissionError):
        store.create(SynthesisRequest(text="overflow"))
    first.status = "succeeded"
    store.finish(first)
    second = store.create(SynthesisRequest(text="second"))
    assert list(store.jobs) == [second.job_id]


def test_audio_budget_evicts_old_results_and_rejects_oversized_audio():
    store = JobStore(max_audio_bytes=10)
    first = store.create(SynthesisRequest(text="first"))
    first.result = SimpleNamespace(data=b"a" * 6)
    first.status = "succeeded"
    store.finish(first)
    second = store.create(SynthesisRequest(text="second"))
    second.result = SimpleNamespace(data=b"b" * 6)
    second.status = "succeeded"
    store.finish(second)
    assert first.job_id not in store.jobs
    assert second.job_id in store.jobs
    oversized = store.create(SynthesisRequest(text="oversized"))
    oversized.result = SimpleNamespace(data=b"c" * 11)
    store.finish(oversized)
    assert oversized.result is None
    assert oversized.error["code"] == "result_too_large"


def test_api_readiness_catalogue_and_capacity():
    app = create_app(max_jobs=1)
    with TestClient(app) as client:
        assert client.get("/ready").status_code == 200
        assert client.get("/ready?engine_id=qwen3-tts").status_code == 503
        assert {e["engine_id"] for e in client.get("/v1/engines").json()} == {"dummy", "piper", "indextts-2.5", "qwen3-tts"}
        assert client.get("/v1/engines/fish-s2-pro").status_code == 404
        assert client.post("/v1/speech/generations", json={"text": "hello", "engine_id": "fish-s2-pro"}).status_code == 404
        app.state.jobs.create(SynthesisRequest(text="occupy slot"))
        assert client.post("/v1/speech/generations", json={"text": "overflow"}).status_code == 429
        assert client.get("/ready").status_code == 503
        app.state.accepting = False
        assert client.post("/v1/speech/generations", json={"text": "stopping"}).status_code == 503


def test_api_reports_loaded_engine_failure():
    app = create_app()
    with TestClient(app) as client:
        response = client.post("/v1/audio/speech", json={"input": "hello", "model": "dummy"})
        assert response.status_code == 200
        assert client.get("/ready?engine_id=dummy").status_code == 200
        app.state.runtime._workers["dummy"].engine.loaded = False
        assert client.get("/ready").status_code == 503


def test_completed_job_cancellation_preserves_success():
    app = create_app()
    with TestClient(app) as client:
        job = app.state.jobs.create(SynthesisRequest(text="finished"))
        job.status = "succeeded"
        app.state.jobs.finish(job)
        response = client.delete(f"/v1/speech/generations/{job.job_id}")
        assert response.json()["status"] == "succeeded"
