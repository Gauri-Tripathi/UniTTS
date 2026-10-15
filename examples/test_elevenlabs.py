"""Budgeted ElevenLabs checks through UniTTS. Dry run unless --run is supplied.

From the repository root:
    python examples/test_elevenlabs.py
    python examples/test_elevenlabs.py --run

Export UNITTS_ELEVENLABS_API_KEY in the shell first. The default 1500-unit ledger
is cumulative across reruns sharing outputs/elevenlabs-tests. Do not delete it or
change directories to bypass the ceiling. Usage elsewhere on the account is not
included. Optional ffmpeg/ffprobe enable full MP3 decode and duration checks.

The ledger counts UTF-8 input bytes conservatively, including failed requests.
It is a local request budget, not an authoritative billing limit. Set a credit
limit on a dedicated ElevenLabs API key for an account-side spending boundary.
No keys are stored, no paid requests are retried, and model is fixed to v2.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
from uuid import uuid4

from click.testing import CliRunner
from filelock import FileLock, Timeout

from unitts import TTSRequest, UniTTS
from unitts.cli import main as cli
from unitts.providers.api import ElevenLabsProvider

MODEL = "eleven_multilingual_v2"
SARAH = "EXAVITQu4vr4xnSDxMaL"
ROGER = "CwhRBWXzGAHq8TQ4Fs17"
MAX_BUDGET = 1999


@dataclass(frozen=True)
class Case:
    name: str
    text: str
    voice: str = SARAH
    route: str = "text"
    options: dict = field(default_factory=dict)
    expected_warnings: tuple[str, ...] = ()


def cases() -> list[Case]:
    return [
        Case("baseline", "Hello from UniTTS."),
        Case("second_voice", "Hello from UniTTS.", voice=ROGER),
        Case("punctuation", "Wait... Really? Yes! Let's go."),
        Case("numbers", "Pay $12.50 at 9:30 AM on October 2, 2026."),
        Case("abbreviations", "Dr. Lee uses NASA and CPU tools."),
        Case("unicode", "Café, naïve, résumé: welcome!"),
        Case("hindi", "नमस्ते। आपका दिन शुभ हो।"),
        Case("mixed_language", "Hello! नमस्ते! Welcome home."),
        Case("paragraph", "The library closes at six. Please return your books before then.\n"
             "Tomorrow, we open at nine. Thank you for visiting."),
        Case("short_input", "Hi."),
        Case("request_object", "This uses a request object.", route="request"),
        Case("file_output", "This checks saving audio.", route="file"),
        Case("cli", "This checks the command line.", route="cli"),
        Case("unsupported_controls", "Please read this sentence.",
             options={"speed": 1.2, "pitch": 2, "emotion": "happy"},
             expected_warnings=("speed", "pitch", "emotion")),
        Case("stability_1_0", "I found the missing book!", options={"emotion_intensity": 0.0}),
        Case("stability_0_4", "I found the missing book!", options={"emotion_intensity": 1.0}),
        Case("repeat_baseline", "Hello from UniTTS."),
    ]


class Budget:
    def __init__(self, path: Path, limit: int):
        self.path, self.limit = path, limit
        self.state = json.loads(path.read_text()) if path.exists() else {"reserved_units": 0, "requests": []}
        if not isinstance(self.state.get("reserved_units"), int) or self.state["reserved_units"] < 0:
            raise ValueError("Invalid budget ledger; inspect it before making requests")
        self.start = self.state["reserved_units"]

    def reserve(self, text: str) -> None:
        units = len(text.encode("utf-8"))
        if self.state["reserved_units"] + units > self.limit:
            raise RuntimeError("Budget exhausted; request was NOT sent")
        self.state["reserved_units"] += units
        self.state["requests"].append({"units": units, "at": datetime.now(UTC).isoformat()})
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(json.dumps(self.state, indent=2))
        temporary.replace(self.path)  # Reservation survives crashes and uncertain HTTP failures.


def offline_checks(tts: UniTTS, directory: Path) -> list[dict]:
    """These cases must fail locally without ever attempting a network request."""
    checks = [
        ("empty", lambda: tts.synthesize("")),
        ("blank", lambda: tts.synthesize("   ")),
        ("invalid_speed", lambda: tts.synthesize("Hello", speed=0)),
        ("invalid_emotion", lambda: tts.synthesize("Hello", emotion="invented")),
        ("output_is_directory", lambda: tts.synthesize_to_file("Hello", directory)),
        ("missing_output_parent", lambda: tts.synthesize_to_file("Hello", directory / "absent" / "out.mp3")),
        ("batch_stream_flag", lambda: tts.synthesize("Hello", stream=True)),
        ("unsupported_stream", lambda: list(tts.stream("Hello"))),
    ]
    results = []
    with patch("requests.sessions.Session.request", side_effect=AssertionError("Unexpected network request")) as network:
        for name, operation in checks:
            try:
                operation()
            except (ValueError, RuntimeError) as exc:
                results.append({"name": name, "status": "passed", "error_type": type(exc).__name__})
            else:
                raise AssertionError(f"Invalid input accepted: {name}")
        result = CliRunner().invoke(cli, ["synthesize", "Hello", "--provider", "elevenlabs", "--format", "wav"])
        assert result.exit_code != 0 and "supports" in result.output
        results.append({"name": "unsupported_cli_format", "status": "passed"})
        network.assert_not_called()
    return results


def inspect_audio(path: Path) -> dict:
    audio = path.read_bytes()
    if len(audio) < 64 or not (audio.startswith(b"ID3") or audio[0] == 255 and audio[1] & 224 == 224):
        raise AssertionError("Output does not have an MP3 header")
    result = {"bytes": len(audio), "decode_checked": False}
    # Optional full decode: this detects truncated audio that a header check cannot.
    ffmpeg, ffprobe = shutil.which("ffmpeg"), shutil.which("ffprobe")
    if ffmpeg and ffprobe:
        subprocess.run([ffmpeg, "-v", "error", "-xerror", "-i", str(path), "-f", "null", "-"],
                       capture_output=True, check=True, timeout=30)
        probe = subprocess.run([ffprobe, "-v", "error", "-show_entries", "format=duration", "-of", "json", str(path)],
                               capture_output=True, text=True, check=True, timeout=10)
        duration = float(json.loads(probe.stdout)["format"]["duration"])
        if duration <= 0:
            raise AssertionError("Audio is empty")
        result.update(decode_checked=True, duration_seconds=duration)
    return result


def execute_case(tts: UniTTS, case: Case, directory: Path) -> dict:
    path = directory / f"{case.name}.mp3"
    options = {"voice": case.voice, "output_format": "mp3", **case.options}
    started = perf_counter()
    warnings = []
    if case.route == "cli":
        result = CliRunner().invoke(cli, ["synthesize", case.text, "--provider", "elevenlabs",
                                         "--voice", case.voice, "--output", str(path)])
        if result.exit_code:
            raise RuntimeError("CLI synthesis failed") from result.exception
    else:
        if case.route == "request":
            response = tts.synthesize(TTSRequest(text=case.text, **options))
        elif case.route == "file":
            response = tts.synthesize_to_file(case.text, path, **options)
        else:
            response = tts.synthesize(case.text, **options)
        if case.route != "file":
            path.write_bytes(response.audio)
        assert response.output_format.value == "mp3"
        assert response.metadata["model"] == MODEL and response.voice_used == case.voice
        warnings = response.warnings
        for feature in case.expected_warnings:
            assert any(feature in warning for warning in warnings), f"Missing warning for {feature}"
    elapsed = perf_counter() - started
    return {"name": case.name, "status": "passed", "voice": case.voice, "route": case.route,
            "seconds": round(elapsed, 3), "warnings": warnings, "file": str(path), **inspect_audio(path)}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="Send billable requests; default is an offline dry run")
    parser.add_argument("--budget", type=int, default=1500, help="Cumulative UTF-8 input budget, at most 1999")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/elevenlabs-tests"))
    args = parser.parse_args(argv)
    if not 1 <= args.budget <= MAX_BUDGET:
        parser.error("--budget must be between 1 and 1999")
    suite = cases()
    planned = sum(len(case.text.encode("utf-8")) for case in suite)
    print(f"{len(suite)} live cases; {sum(len(c.text) for c in suite)} characters / {planned} conservative units.")
    print("9 offline failure checks. No retries. Model: " + MODEL)
    for case in suite:
        print(f"  {case.name:24} {len(case.text.encode('utf-8')):4} units  {case.route}")
    if planned > args.budget:
        parser.error("Planned suite exceeds --budget; no requests sent")
    if not args.run:
        print("DRY RUN: no network requests. Add --run to execute.")
        return 0
    key = os.environ.get("UNITTS_ELEVENLABS_API_KEY")
    if not key:
        parser.error("Export UNITTS_ELEVENLABS_API_KEY first")
    root = args.output_dir.expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    # Keep the lock for the full run; parallel invocations cannot race the ledger.
    try:
        with FileLock(str(root / "budget.lock"), timeout=0):
            budget = Budget(root / "budget.json", args.budget)
            if budget.start + planned > args.budget:
                parser.error(f"Persistent ledger already reserves {budget.start} units; full suite would exceed budget")
            directory = root / (datetime.now(UTC).strftime("%Y%m%dT%H%M%S") + "-" + uuid4().hex[:8])
            directory.mkdir()
            report = {"model": MODEL, "planned_units": planned, "results": []}
            report_path = directory / "report.json"
            original_post = ElevenLabsProvider._post_audio

            def guarded_post(provider, url, **kwargs):
                payload = kwargs.get("json", {})
                if payload.get("model_id") != MODEL or url not in {
                    f"https://api.elevenlabs.io/v1/text-to-speech/{voice}" for voice in (SARAH, ROGER)
                }:
                    raise RuntimeError("Unexpected model or voice; no request sent")
                budget.reserve(payload["text"])
                return original_post(provider, url, **kwargs)

            # Explicit options override local config/env. Patch applies to CLI's SDK instance too.
            with patch.dict(os.environ, {"UNITTS_ELEVENLABS_MODEL": MODEL}), \
                    patch.object(ElevenLabsProvider, "_post_audio", guarded_post), \
                    UniTTS(provider="elevenlabs", api_key=key, model=MODEL) as tts:
                try:
                    report["offline"] = offline_checks(tts, directory)
                    available = {voice["id"] for voice in tts.list_voices()}
                    if not {SARAH, ROGER} <= available:
                        raise RuntimeError("Sarah and Roger must be available; no synthesis requests sent")
                    for case in suite:
                        print(f"Running {case.name}...", flush=True)
                        try:
                            result = execute_case(tts, case, directory)
                        except Exception as exc:
                            # Avoid logging upstream exception text, which can include request details.
                            result = {"name": case.name, "status": "failed", "error_type": type(exc).__name__}
                            report["results"].append(result)
                            print(f"STOPPED: {case.name} ({type(exc).__name__}). No retry.")
                            break
                        report["results"].append(result)
                        report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
                finally:
                    report.update(reserved_this_run=budget.state["reserved_units"] - budget.start,
                                  reserved_cumulative=budget.state["reserved_units"], budget=args.budget)
                    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
                    print(f"Report: {report_path}\nCumulative reserved: {budget.state['reserved_units']}/{args.budget}")
            print("Listen to MP3s for pronunciation, missing/repeated words, voice identity, and pauses.")
            print("Automated checks cannot prove naturalness or emotion. Reserved units are not verified account charges.")
            return 0 if len(report["results"]) == len(suite) and all(r["status"] == "passed" for r in report["results"]) else 1
    except Timeout:
        parser.error("Another test run owns this output directory; no requests sent")


if __name__ == "__main__":
    sys.exit(main())
