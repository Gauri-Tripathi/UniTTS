# UniTTS

UniTTS provides one Python interface for local and hosted text-to-speech systems.
It includes a Python SDK, command-line interface, local web UI, and an experimental
service runtime for isolated speech engines.

> **Project status:** pre-release. Piper is the recommended local CPU path. Other
> Hosted providers require credentials; local models need network access, disk
> space and compatible hardware. UniTTS installs their Python dependencies in
> separate managed environments.

## Highlights

- Common request and response models across providers
- Lazy loading for optional CPU, GPU, and API dependencies
- Provider capability discovery from the CLI and web UI
- Reusable model sessions for repeated local inference
- Isolated engine manifests and lifecycle contracts for service deployments

## Quick start

UniTTS requires Python 3.11 or newer. From the repository root in WSL or Linux:

```bash
python3 -m venv .venv-wsl
source .venv-wsl/bin/activate
python -m pip install -e .

export UNITTS_PIPER_MODEL_CACHE="$PWD/.unitts-cache/piper"
unitts synthesize \
  "Hello from UniTTS" \
  --provider piper \
  --voice en_US-lessac-medium \
  --output hello.wav
```

The first Piper request downloads the selected voice. Later requests reuse the
cached model and run locally on CPU.

In Colab, install this checkout into the notebook kernel once:

```python
%pip install -q -e /content/UniTTS
```

Then use `UniTTS(provider="qwen3-tts", device="cuda")` or another local provider
in ordinary cells. First use creates its isolated Python 3.11 environment; the
notebook's Torch and Transformers are untouched. `tts.setup()` prepares dependencies
explicitly, and `tts.status()` inspects paths without downloads. See the
[managed provider guide](docs/gpu-providers.md) and [Colab notebook](examples/colab.ipynb).
Qwen on T4 defaults to FP32 for stability. Its Base and standalone tokenizer GPU
validation remains incomplete; see [Qwen precision and test status](docs/qwen.md).

## Python API

```python
from unitts import UniTTS

with UniTTS(
    provider="piper",
    device="cpu",
    model_cache=".unitts-cache/piper",
) as tts:
    result = tts.synthesize_to_file(
        "Hello from UniTTS",
        "hello.wav",
        voice="en_US-lessac-medium",
    )

print(result.metadata)
```

## IndexTTS-2.5

Install the lightweight managed-engine tools into your current environment:

```bash
python -m pip install -e .
```

Then use the same Python API, including in a Colab Python 3.13 notebook:

```python
from unitts import UniTTS

with UniTTS(provider="indextts") as tts:
    result = tts.synthesize_to_file(
        "Hello from IndexTTS.",
        "hello.wav",
        reference_audio="reference.wav",
        language="en",
    )
```

First use prepares a separate Python 3.11 environment, installs the pinned upstream
dependencies, downloads model files, and starts an isolated worker. Your notebook's
Torch and Transformers installations are untouched. Later calls on the same `tts`
object reuse its loaded model. `cleanup()` or the context manager stops the worker.
Git and a working NVIDIA GPU/driver are required for the default path. Downloads
require network access and several GB of free disk space.

Optionally prepare the environment ahead of first synthesis:

```bash
unitts setup indextts
unitts doctor indextts
unitts synthesize "Hello" --provider indextts --reference-audio reference.wav --output hello.wav
```

The same management operations are available as `tts.setup()` and `tts.status()`;
`tts.capabilities` describes the configured provider. Status inspection does not
download dependencies or load model weights.

The backend is experimental; real-GPU compatibility is not certified. Model code
and weights retain their upstream license. See [the IndexTTS guide](docs/indextts.md)
for Colab setup, emotion controls, cached checkpoints, logs, and limitations.

## Commands

```bash
# Inspect registered providers and capabilities.
unitts providers

# List voices exposed by a provider.
unitts voices --provider piper

# Start the local UI at http://localhost:8765.
unitts-web
```

The web UI retains the selected model between requests, reducing repeated inference
startup cost. The `unitts-api` command starts the experimental engine runtime; its
`dummy` engine generates test tones rather than speech.

The service can run a CPU request alongside a CUDA request. Calls on the same
device run one at a time, and only one GPU engine stays resident. Set
`streaming: true` on a generation request to receive chunks. The former `mode`
field is no longer accepted. GPU admission checks GPU 0 free VRAM
using `nvidia-smi`, the engine's memory budget, and a 512 MiB safety margin. These
budgets are estimates, not an OOM guarantee. Engines without a known budget,
including IndexTTS, require an explicit measured value through
`create_app(gpu_memory_mb={"indextts-2.5": measured_peak_mb})` in a custom app factory.

Job retention defaults to 128 jobs, 64 MiB of audio, and 15 minutes after completion.
Completed jobs are evicted first; a full active-job store rejects submissions with
HTTP 429. Expired/evicted job URLs return 404. Oversized audio is rejected rather
than retained. Configure limits using `create_app(max_jobs=..., max_audio_bytes=...,
job_ttl_seconds=...)`. Limits apply per service process; use a single API worker.

`/health` checks process liveness. `/ready` checks admission and loaded-engine
health; `/ready?engine_id=qwen3-tts` returns 503 until that engine has successfully
generated audio. Readiness never downloads or warms models. HTTP and WebSocket
stream subscribers share the existing job's inference and bounded replay buffer.
Cancelling running work marks it `cancelling` until its
model call finishes, then discards the result; it does not interrupt GPU kernels.

## Streaming

For Qwen3-TTS CustomVoice on a warm vLLM-Omni server, see the
[optional qwen-omni provider](docs/qwen-omni.md).

`tts.stream(text)` yields ordered `AudioChunk` objects containing mono PCM S16LE
bytes, the actual sample rate, sample offsets, and a final marker. Piper and
Kokoro emit their generated segments. Qwen and IndexTTS synthesize independent
text segments incrementally; this is segmented streaming, not token streaming.
Inspect `tts.capabilities.streaming` and `.streaming_mode` before use.

```python
from contextlib import closing
import wave
from unitts import UniTTS

with UniTTS(provider="piper", device="cpu") as tts:
    with closing(tts.stream("First sentence. Second sentence.")) as chunks:
        with wave.open("stream.wav", "wb") as output:
            output.setnchannels(1)
            output.setsampwidth(2)
            for chunk in chunks:
                if chunk.sequence == 0:
                    output.setframerate(chunk.sample_rate)
                output.writeframes(chunk.data)
```

For the service, POST a generation with `"streaming": true`, then GET or open a
WebSocket at `/v1/speech/generations/{job_id}/stream`. Both subscribe to the same
job; reconnect with `?after=<last_sequence>` to replay remaining retained chunks.
See the [streaming guide](docs/streaming.md) for framing, output, and cancellation.

## Development

```bash
python -m pip install -e ".[dev,service]"
python -m pytest -q
```

Local engines use separate managed environments because their Python and model
dependencies can conflict. `managed=False` opts into an expert-maintained
environment. Normal tests do not download model weights.

## Project layout

The SDK, CLI, web UI, and real service engines use the same `UniTTS` provider
execution path. `SynthesisRequest` adds service metadata to the shared
`TTSRequest` schema; it does not maintain separate synthesis-field validation.
`Capabilities` is the single capability schema. Older capability class names
remain aliases for compatibility. Engine manifests derive executable capabilities
from their provider, while managed and service workers share one versioned
JSON-lines protocol. IndexTTS's model environment remains isolated from the caller.

- `unitts/core` and `unitts/providers`: synchronous SDK, CLI, and web UI
- `unitts/contracts` and `unitts/engine_sdk`: engine interfaces and wire models
- `unitts/runtime` and `unitts/services`: scheduling, workers, streaming, and API
- `engines`: isolated engine manifests and packaging metadata

## License

MIT
