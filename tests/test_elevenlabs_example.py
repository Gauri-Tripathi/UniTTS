"""Offline verification of the paid test script's budget and failure behavior."""

import json
from types import SimpleNamespace

import pytest
import requests

from examples import test_elevenlabs as suite


def test_dry_run_needs_no_key_and_never_calls_network(monkeypatch, tmp_path):
    monkeypatch.delenv("UNITTS_ELEVENLABS_API_KEY", raising=False)

    def forbidden(*args, **kwargs):
        raise AssertionError("Network used in dry run")

    monkeypatch.setattr(requests.sessions.Session, "request", forbidden)
    assert suite.main(["--output-dir", str(tmp_path)]) == 0
    assert not list(tmp_path.iterdir())
    assert sum(len(case.text.encode("utf-8")) for case in suite.cases()) == 569


def test_budget_is_reserved_before_call_and_persists_after_failure(tmp_path):
    path = tmp_path / "budget.json"
    budget = suite.Budget(path, 10)
    budget.reserve("Hello")
    resumed = suite.Budget(path, 10)
    assert resumed.start == 5
    with pytest.raises(RuntimeError, match="NOT sent"):
        resumed.reserve("Hello!")
    assert json.loads(path.read_text())["reserved_units"] == 5


def fake_voice_list(self):
    return [{"id": voice} for voice in (suite.SARAH, suite.ROGER)]


def test_complete_suite_uses_sdk_cli_and_shared_budget_without_real_http(monkeypatch, tmp_path):
    monkeypatch.setenv("UNITTS_ELEVENLABS_API_KEY", "offline-test-placeholder")
    monkeypatch.setattr(suite.ElevenLabsProvider, "list_voices", fake_voice_list)
    monkeypatch.setattr(suite.shutil, "which", lambda tool: None)
    sent = []

    def post(url, **kwargs):
        sent.append(kwargs["json"]["text"])
        ledger = json.loads((tmp_path / "budget.json").read_text())
        assert ledger["reserved_units"] == sum(len(text.encode("utf-8")) for text in sent)
        return SimpleNamespace(content=b"ID3" + b"0" * 100, raise_for_status=lambda: None)

    monkeypatch.setattr(requests, "post", post)
    assert suite.main(["--run", "--output-dir", str(tmp_path)]) == 0
    assert len(sent) == 17
    report = json.loads(next(tmp_path.glob("*/report.json")).read_text())
    assert report["reserved_this_run"] == 569
    assert len(report["offline"]) == 9
    assert all(result["status"] == "passed" for result in report["results"])
    assert len(list(tmp_path.glob("*/*.mp3"))) == 17
    # A stricter budget must stop BEFORE sending anything on a later run.
    with pytest.raises(SystemExit):
        suite.main(["--run", "--budget", "600", "--output-dir", str(tmp_path)])
    assert len(sent) == 17


def test_timeout_is_not_retried_or_refunded(monkeypatch, tmp_path):
    monkeypatch.setenv("UNITTS_ELEVENLABS_API_KEY", "offline-test-placeholder")
    monkeypatch.setattr(suite.ElevenLabsProvider, "list_voices", fake_voice_list)
    sent = []

    def timeout(url, **kwargs):
        sent.append(kwargs["json"]["text"])
        raise requests.Timeout("uncertain response")

    monkeypatch.setattr(requests, "post", timeout)
    assert suite.main(["--run", "--output-dir", str(tmp_path)]) == 1
    assert len(sent) == 1
    assert json.loads((tmp_path / "budget.json").read_text())["reserved_units"] == 18
    report = json.loads(next(tmp_path.glob("*/report.json")).read_text())
    assert report["results"] == [{"name": "baseline", "status": "failed", "error_type": "Timeout"}]


def test_active_run_lock_rejects_parallel_spending(monkeypatch, tmp_path):
    monkeypatch.setenv("UNITTS_ELEVENLABS_API_KEY", "offline-test-placeholder")
    with suite.FileLock(str(tmp_path / "budget.lock")):
        with pytest.raises(SystemExit):
            suite.main(["--run", "--output-dir", str(tmp_path)])
    assert not (tmp_path / "budget.json").exists()
