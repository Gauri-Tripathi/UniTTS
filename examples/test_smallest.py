"""Smallest AI regression/listening suite. Preview free; --run sends paid requests.

WSL: python examples/test_smallest.py --suite full
     python examples/test_smallest.py --suite full --run

Local estimated spend persists across runs sharing --output-dir. Rates are
estimates, not verified billing. No automatic retries or balance top-ups.
"""

from __future__ import annotations

import argparse
import json
import os
import wave
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
from uuid import uuid4

from filelock import FileLock, Timeout

from unitts import UniTTS
from unitts.providers.api import SmallestAIProvider

ENDPOINT = "https://api.smallest.ai/waves/v1/tts"
# Deliberately higher than published standard/Pro rates; UTF-8 bytes overcount
# multilingual characters. This does not enforce the provider's billing policy.
RATE = Decimal("0.25") / 10000
PRO = "lightning_v3.1_pro"
PREVIEW = "lightning_v3.1_pro_10_26"
STANDARD = "lightning_v3.1"


@dataclass(frozen=True)
class Case:
    name: str
    text: str
    model: str = PRO
    voice: str = "kaitlyn"
    language: str = "en"
    speed: float = 1.0
    sample_rate: int = 24000


def long_text(length: int) -> str:
    sentence = ("The library opens at nine each morning. Visitors return their books, read the newspaper, "
                "and ask the librarian for help. Outside, sunlight falls across the quiet garden. ")
    beginning, ending = "This is the beginning of the recording. ", " This is the end of the recording."
    middle_length = length - len(beginning) - len(ending)
    middle = (sentence * (length // len(sentence) + 1))[:middle_length].rsplit(" ", 1)[0]
    return beginning + middle.ljust(middle_length) + ending


def cases(full: bool) -> list[Case]:
    result = [Case("smoke", "Hello from Smallest AI.")]
    if not full:
        return result
    for model, english, hindi in [(PRO, "kaitlyn", "meher"), (PREVIEW, "kaitlyn", "meher"),
                                   (STANDARD, "olivia", "devansh")]:
        label = model.removeprefix("lightning_")
        for name, text in [
            ("neutral", "Your package will arrive tomorrow afternoon."),
            ("happy_context", "Wonderful news! You passed! I am so happy for you!"),
            ("sad_context", "I miss you. The house feels quiet without you."),
            ("urgent_context", "Stop! There is a car coming. Please step back now!"),
            ("punctuation", "Wait... really? Yes! First, breathe. Then, begin."),
            ("numbers", "Dr. Lee paid $12.50 at 9:30 AM on October 2, 2026."),
        ]:
            result.append(Case(f"{label}_{name}", text, model=model, voice=english))
        result.append(Case(f"{label}_hindi", "नमस्ते। पुस्तकालय सुबह नौ बजे खुलता है। आपका दिन शुभ हो।",
                           model=model, voice=hindi, language="hi"))
        result.append(Case(f"{label}_mixed", "Hello! नमस्ते! Your appointment is tomorrow. धन्यवाद।",
                           model=model, voice=hindi, language="auto"))
    for voice in ["blake", "sophie", "sam"]:
        result.append(Case(f"voice_{voice}", "Welcome. How can I help you today?", voice=voice))
    for speed in [0.6, 1.0, 1.7]:
        result.append(Case(f"speed_{speed}", "Please return your books before the library closes.", speed=speed))
    for rate in [8000, 16000, 44100]:
        result.append(Case(f"rate_{rate}", "Testing the audio sample rate.", sample_rate=rate))
    for model in [PRO, PREVIEW]:
        for length in [1000, 3500, 7500]:
            result.append(Case(f"{model}_long_{length}", long_text(length), model=model))
    result.append(Case("standard_long_3500", long_text(3500), model=STANDARD, voice="olivia"))
    for number in range(3):
        result.append(Case(f"repeat_{number}", "The library closes at six."))
    result.extend([Case("parallel_a", "This is concurrent request number one."),
                   Case("parallel_b", "This is concurrent request number two.")])
    return result


class Ledger:
    def __init__(self, root: Path, limit: Decimal):
        self.root, self.limit = root, limit
        self.path = root / "budget.json"

    def read(self) -> dict:
        return json.loads(self.path.read_text()) if self.path.exists() else {"estimated_usd": "0", "requests": []}

    def reserve(self, payload: dict) -> None:
        cost = len(payload["text"].encode("utf-8")) * RATE
        with FileLock(str(self.root / "ledger.lock"), timeout=5):
            state = self.read()
            total = Decimal(state["estimated_usd"]) + cost
            if not total.is_finite() or total > self.limit:
                raise RuntimeError("Local estimated spending limit reached; request NOT sent")
            state["estimated_usd"] = str(total)
            state["requests"].append({"model": payload["model"], "bytes": len(payload["text"].encode("utf-8")),
                                      "estimated_usd": str(cost)})
            temporary = self.path.with_suffix(".tmp")
            temporary.write_text(json.dumps(state, indent=2))
            temporary.replace(self.path)


def execute(case: Case, key: str, directory: Path) -> dict:
    output = directory / f"{case.name}.wav"
    started = perf_counter()
    with UniTTS(provider="smallest", api_key=key, model=case.model, endpoint=ENDPOINT) as tts:
        response = tts.synthesize_to_file(case.text, output, voice=case.voice, language=case.language,
                                          speed=case.speed, sample_rate=case.sample_rate)
    if response.metadata.get("model") != case.model or response.voice_used != case.voice:
        raise AssertionError("Unexpected model/voice metadata")
    seconds = perf_counter() - started
    with wave.open(str(output), "rb") as audio:
        rate, frames = audio.getframerate(), audio.getnframes()
        if rate != case.sample_rate or frames <= 0 or audio.getnchannels() != 1:
            raise AssertionError("Unexpected WAV sample rate, channel count or empty audio")
        raw = audio.readframes(frames)
        if len(raw) != frames * audio.getsampwidth() or not any(raw):
            raise AssertionError("Truncated or entirely silent WAV")
    return {"name": case.name, "status": "passed", "model": case.model, "voice": case.voice,
            "language": case.language, "speed": case.speed, "characters": len(case.text),
            "seconds": round(seconds, 3), "duration_seconds": frames / rate, "sample_rate": rate,
            "real_time_factor": seconds / (frames / rate), "bytes": output.stat().st_size,
            "warnings": response.warnings, "file": str(output)}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=["smoke", "full"], default="smoke")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--budget-usd", type=Decimal, default=Decimal("2.00"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/smallest-tests"))
    args = parser.parse_args(argv)
    if not args.budget_usd.is_finite() or not Decimal("0") < args.budget_usd <= Decimal("3"):
        parser.error("--budget-usd must be greater than zero and at most 3")
    suite = cases(args.suite == "full")
    estimate = sum(len(case.text.encode("utf-8")) for case in suite) * RATE
    print(f"{len(suite)} requests; {sum(len(c.text) for c in suite):,} characters; conservative estimate ${estimate:.4f}.")
    for case in suite:
        print(f"  {case.name:42} {len(case.text):5} chars  {case.model} / {case.voice}")
    print("Tone cases test context/punctuation, not explicit emotion control. No retries.")
    print("Standard v3.1 retires Nov 30, 2026; preview ID is temporary. Check availability before later reruns.")
    if estimate > args.budget_usd:
        parser.error("Suite exceeds local spending estimate; no requests sent")
    if not args.run:
        print("DRY RUN. Add --run to send billable requests.")
        return 0
    key = os.environ.get("UNITTS_SMALLEST_API_KEY")
    if not key:
        parser.error("Export UNITTS_SMALLEST_API_KEY first")
    root = args.output_dir.expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    try:
        with FileLock(str(root / "run.lock"), timeout=0):
            ledger = Ledger(root, args.budget_usd)
            start = Decimal(ledger.read()["estimated_usd"])
            if not start.is_finite() or start < 0 or start + estimate > args.budget_usd:
                parser.error("Cumulative estimate would exceed budget; no requests sent")
            directory = root / (datetime.now(UTC).strftime("%Y%m%dT%H%M%S") + "-" + uuid4().hex[:8])
            directory.mkdir()
            report = {"results": [], "estimated_plan_usd": str(estimate), "budget_usd": str(args.budget_usd)}
            original = SmallestAIProvider._post_audio

            def guarded(provider, url, **kwargs):
                if url != ENDPOINT or kwargs["json"]["model"] not in {PRO, PREVIEW, STANDARD}:
                    raise RuntimeError("Unexpected endpoint/model; request NOT sent")
                ledger.reserve(kwargs["json"])
                return original(provider, url, **kwargs)

            def run(case):
                try:
                    return execute(case, key, directory)
                except Exception as exc:
                    return {"name": case.name, "status": "failed", "error_type": type(exc).__name__,
                            "message": str(exc).replace(key, "[redacted]")[:500]}

            def record(result):
                report["results"].append(result)
                report["estimated_cumulative_usd"] = ledger.read()["estimated_usd"]
                (directory / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
                print(f"{result['status'].upper()}: {result['name']}", flush=True)

            with patch.object(SmallestAIProvider, "_post_audio", guarded):
                for case in [c for c in suite if not c.name.startswith("parallel_")]:
                    result = run(case)
                    record(result)
                    if result["status"] == "failed":
                        print("Stopped after failure; no retry. Failed/uncertain requests stay reserved.")
                        break
                else:
                    with ThreadPoolExecutor(max_workers=2) as executor:
                        for result in executor.map(run, [c for c in suite if c.name.startswith("parallel_")]):
                            record(result)
            print(f"Report: {directory / 'report.json'}")
            print(f"Cumulative estimated spend: ${ledger.read()['estimated_usd']} (not verified account billing)")
            print("Listen for missing/repeated text, voice drift, pauses, pronunciation, and both long-text end markers.")
            return 0 if len(report["results"]) == len(suite) and all(r["status"] == "passed" for r in report["results"]) else 1
    except Timeout:
        parser.error("Another run owns this output directory; no requests sent")


if __name__ == "__main__":
    raise SystemExit(main())
