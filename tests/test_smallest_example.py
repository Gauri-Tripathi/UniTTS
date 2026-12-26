"""Paid-suite guardrails are verified without billable requests."""

import io
import json
import wave
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from types import SimpleNamespace

import pytest
import requests

from examples import test_smallest as suite


def test_plan_and_preview_are_bounded_and_offline(tmp_path, monkeypatch):
    monkeypatch.delenv("UNITTS_SMALLEST_API_KEY", raising=False)
    monkeypatch.setattr(requests, "post", lambda *a, **k: pytest.fail("Unexpected HTTP request"))
    assert suite.main(["--suite", "full", "--output-dir", str(tmp_path)]) == 0
    plan = suite.cases(True)
    assert len(plan) == 46
    assert max(len(case.text) for case in plan) == 7500
    assert sum(len(case.text.encode("utf-8")) for case in plan) * suite.RATE < Decimal("0.75")
    assert len(suite.long_text(7500)) == 7500
    assert not list(tmp_path.iterdir())


def test_parallel_budget_reservations_are_atomic_and_not_refunded(tmp_path):
    ledger = suite.Ledger(tmp_path, Decimal("0.000025"))

    def reserve(_):
        try:
            ledger.reserve({"text": "x", "model": suite.PRO})
            return True
        except RuntimeError:
            return False

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(reserve, range(2)))
    assert sum(results) == 1
    assert suite.Ledger(tmp_path, Decimal("2")).read()["estimated_usd"] == "0.000025"


def test_full_suite_runs_all_cases_and_writes_report_without_real_network(tmp_path, monkeypatch):
    monkeypatch.setenv("UNITTS_SMALLEST_API_KEY", "offline-placeholder")
    monkeypatch.setattr("unitts.core.engine.provider_options", lambda name, options: options)

    def post(url, **kwargs):
        assert url == suite.ENDPOINT
        payload = kwargs["json"]
        output = io.BytesIO()
        with wave.open(output, "wb") as audio:
            audio.setnchannels(1)
            audio.setsampwidth(2)
            audio.setframerate(payload["sample_rate"])
            audio.writeframes(b"12" * 256)
        return SimpleNamespace(content=output.getvalue(), raise_for_status=lambda: None)

    monkeypatch.setattr(requests, "post", post)
    assert suite.main(["--suite", "full", "--run", "--output-dir", str(tmp_path)]) == 0
    report = json.loads(next(tmp_path.glob("*/report.json")).read_text())
    ledger = json.loads((tmp_path / "budget.json").read_text())
    assert len(report["results"]) == len(ledger["requests"]) == 46
    assert all(result["status"] == "passed" for result in report["results"])
    assert Decimal(ledger["estimated_usd"]) < Decimal("0.75")
    assert len(list(tmp_path.glob("*/*.wav"))) == 46
    with pytest.raises(SystemExit):
        suite.main(["--suite", "full", "--run", "--budget-usd", "1", "--output-dir", str(tmp_path)])
    assert len(json.loads((tmp_path / "budget.json").read_text())["requests"]) == 46


def test_failure_stops_without_retry_and_keeps_reservation(tmp_path, monkeypatch):
    monkeypatch.setenv("UNITTS_SMALLEST_API_KEY", "offline-placeholder")
    monkeypatch.setattr("unitts.core.engine.provider_options", lambda name, options: options)
    calls = []

    def post(*args, **kwargs):
        calls.append(1)
        raise requests.Timeout("uncertain response")

    monkeypatch.setattr(requests, "post", post)
    assert suite.main(["--suite", "full", "--run", "--output-dir", str(tmp_path)]) == 1
    assert len(calls) == 1
    assert Decimal(json.loads((tmp_path / "budget.json").read_text())["estimated_usd"]) > 0
