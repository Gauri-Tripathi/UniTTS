"""Opt-in real GPU evidence. Never treat a skipped reference-dependent case as passed."""

import json
import os
import subprocess
import wave
from contextlib import closing
from pathlib import Path
from time import perf_counter

import pytest

from unitts import UniTTS

pytestmark = pytest.mark.integration
VARIANTS = ["0.6B-CustomVoice", "1.7B-CustomVoice", "0.6B-Base", "1.7B-Base", "1.7B-VoiceDesign"]


def output_directory(tmp_path):
    if os.environ.get("UNITTS_TEST_QWEN_GPU") != "1":
        pytest.skip("Set UNITTS_TEST_QWEN_GPU=1 to run real Qwen GPU inference")
    output = Path(os.environ.get("UNITTS_TEST_OUTPUT", str(tmp_path))).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    return output


def reference():
    path = Path(os.environ.get("UNITTS_TEST_REFERENCE", "")).expanduser()
    text = os.environ.get("UNITTS_TEST_REFERENCE_TEXT", "").strip()
    if not path.is_file() or not text:
        pytest.skip("Supply UNITTS_TEST_REFERENCE and its exact UNITTS_TEST_REFERENCE_TEXT")
    return path.resolve(), text


def validate_audio(path):
    with wave.open(str(path)) as reader:
        assert reader.getnframes() > 0
        assert any(reader.readframes(reader.getnframes()))


@pytest.mark.parametrize("variant", VARIANTS)
def test_qwen_gpu_synthesis(variant, tmp_path):
    output = output_directory(tmp_path)
    options = {}
    if variant.endswith("Base"):
        audio, text = reference()
        options.update(reference_audio=audio, reference_text=text)
    elif variant.endswith("VoiceDesign"):
        options["voice_description"] = "A warm adult voice with clear natural delivery."
    else:
        options["voice"] = "ryan"
    path = output / f"{variant}.wav"
    started = perf_counter()
    with UniTTS(provider="qwen3-tts", device="cuda", dtype="auto",
                model=f"Qwen/Qwen3-TTS-12Hz-{variant}", timeout=300) as tts:
        result = tts.synthesize_to_file("The library closes at six.", path, language="en", **options)
    validate_audio(path)
    assert result.metadata["dtype"] in {"float32", "bfloat16"}
    assert result.metadata["device"].startswith("cuda")
    (output / f"{variant}.json").write_text(json.dumps({
        "status": "passed", "seconds_including_first_load": perf_counter() - started,
        "metadata": result.metadata, "duration_seconds": result.duration_seconds,
        "warnings": result.warnings,
    }, indent=2), encoding="utf-8")


def test_qwen_tokenizer_gpu_roundtrip(tmp_path):
    output = output_directory(tmp_path)
    audio, _ = reference()
    # Use the isolated Qwen interpreter, not the notebook/pytest interpreter.
    with UniTTS(provider="qwen3-tts", device="cuda") as tts:
        tts.setup()
        python = tts.provider.environment.python
        script = """
import json, sys, time
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
from qwen_tts import Qwen3TTSTokenizer
torch.cuda.reset_peak_memory_stats()
start = time.perf_counter()
model = Qwen3TTSTokenizer.from_pretrained('Qwen/Qwen3-TTS-Tokenizer-12Hz', device_map='cuda:0')
encoded = model.encode(sys.argv[1])
wavs, sr = model.decode(encoded)
torch.cuda.synchronize()
audio = np.asarray(wavs[0])
assert audio.size and np.isfinite(audio).all() and np.any(audio)
sf.write(Path(sys.argv[2]) / 'tokenizer-roundtrip.wav', audio, sr)
Path(sys.argv[2], 'tokenizer-roundtrip.json').write_text(json.dumps({
    'status': 'passed', 'seconds_including_load': time.perf_counter()-start,
    'sample_rate': sr, 'duration_seconds': len(audio)/sr,
    'peak_allocated_mib': torch.cuda.max_memory_allocated()/2**20,
    'torch': torch.__version__, 'gpu': torch.cuda.get_device_name(0)
}, indent=2))
"""
        subprocess.run([str(python), "-I", "-c", script, str(audio), str(output)], check=True, timeout=900)
    validate_audio(output / "tokenizer-roundtrip.wav")


@pytest.mark.parametrize("mode", ["batch", "segments", "native"])
def test_qwen_streaming_comparison(mode, tmp_path):
    if os.environ.get("UNITTS_TEST_QWEN_STREAM") != "1":
        pytest.skip("Set UNITTS_TEST_QWEN_STREAM=1 to benchmark Qwen streaming")
    output = Path(os.environ.get("UNITTS_TEST_OUTPUT", str(tmp_path))).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    device = os.environ.get("UNITTS_TEST_QWEN_STREAM_DEVICE", "cuda")
    model = os.environ.get("UNITTS_TEST_QWEN_STREAM_MODEL", "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice")
    model_label = Path(model).name
    text = (
        "The library closes at six, but you can still return books through the main entrance. "
        "If you need a new library card, bring your identification to the help desk tomorrow morning. "
        "The staff can help you find a quiet room or reserve books for the following week."
    )
    options = {"seed": 11, "language": "en"}
    if model_label.lower().endswith("base"):
        ref_audio, ref_text = reference()
        options.update(reference_audio=ref_audio, reference_text=ref_text)
    elif model_label.lower().endswith("voicedesign"):
        options["voice_description"] = "A warm adult voice with clear natural delivery."
    else:
        options["voice"] = "ryan"

    path = output / f"{model_label}-{device}-{mode}.wav"
    pcm = bytearray()
    arrivals = []
    with UniTTS(provider="qwen3-tts", device=device, model=model,
                streaming_mode="native" if mode == "native" else "segments") as tts:
        if mode == "batch":
            tts.synthesize("The library is open.", **options)
            start = perf_counter()
            result = tts.synthesize(text, **options)
            elapsed = perf_counter() - start
            duration = result.duration_seconds
            arrivals.append((elapsed, duration))
        else:
            # Warm the specific path, including managed IPC and rolling decode.
            list(tts.stream("The library is open today.", **options))
            start = perf_counter()
            with closing(tts.stream(text, **options)) as chunks:
                for chunk in chunks:
                    if chunk.data:
                        rate = chunk.sample_rate
                        arrivals.append((perf_counter() - start, len(chunk.data) / (2 * rate)))
                        pcm.extend(chunk.data)
            elapsed = perf_counter() - start
            assert arrivals, "Streaming emitted no audio"
            duration = len(pcm) / (2 * rate)
    if mode == "batch":
        path.write_bytes(result.audio)
    else:
        with wave.open(str(path), "wb") as writer:
            writer.setparams((1, 2, rate, 0, "NONE", "not compressed"))
            writer.writeframes(pcm)
    validate_audio(path)
    first_arrival = arrivals[0][0]
    playback_end = first_arrival
    underrun = 0.0
    for arrival, seconds in arrivals:
        underrun += max(0.0, arrival - playback_end)
        playback_end = max(arrival, playback_end) + seconds
    path.with_suffix(".json").write_text(json.dumps({
        "device": device, "model": model, "mode": mode, "text": text, "seed": options["seed"],
        "first_audio_seconds": first_arrival, "generation_seconds": elapsed,
        "audio_seconds": duration, "real_time_factor": elapsed / duration,
        "max_chunk_gap_seconds": max((b[0] - a[0] for a, b in zip(arrivals, arrivals[1:], strict=False)), default=0),
        "playback_underrun_seconds_without_startup_buffer": underrun,
        "chunks": len(arrivals),
    }, indent=2), encoding="utf-8")
