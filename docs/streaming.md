# Streaming audio

The SDK, managed workers and service share one streaming path. A stream produces
audio before the whole request completes. It does not wait for the entire request
to finish before splitting its audio into chunks.

| Provider | Mode | Behavior |
| --- | --- | --- |
| Piper | segments | Emits each native speech segment as Piper generates it |
| Kokoro | segments | Emits each native pipeline result without exhausting later results |
| Qwen3-TTS | segments by default, native opt-in | Synthesizes text segments or streams codec frames through the 12 Hz decoder |
| IndexTTS-2.5 | segments | Synthesizes plain-text segments of at most 160 characters independently |
| GLM-TTS | native, opt-in provider | Relays PCM from a GLM-TTS/vLLM-Omni deployment |
| Other SDK providers | unsupported | Reject streaming before managed installation |

The default Qwen/IndexTTS segment path does not maintain a continuous token decoder across
segments. Segment boundaries can affect voice prosody, and a segment must finish
before its audio becomes available. Model loading and first-use installation
still delay the first chunk. GPU streaming quality has not been validated here.

## Python SDK

```python
from contextlib import closing
import wave
from unitts import UniTTS

with UniTTS(provider="piper", device="cpu") as tts:
    with closing(tts.stream("Hello. This sentence follows the first one.")) as chunks:
        with wave.open("stream.wav", "wb") as output:
            output.setnchannels(1)
            output.setsampwidth(2)
            for chunk in chunks:
                if chunk.sequence == 0:
                    output.setframerate(chunk.sample_rate)
                output.writeframes(chunk.data)
```

Instead of writing a WAV, feed `chunk.data` to a PCM playback sink configured for
one channel, signed 16-bit little-endian samples and `chunk.sample_rate`. Raw
chunks are not separate WAV files and must not each be decoded as WAV.

The SDK supplies contiguous `sequence` and `start_sample` counters. Exactly one
empty `final=True` marker follows successful SDK generation. Errors and early
close do not emit a success marker. Close iterators when stopping early, as shown
above. Managed streams use pull requests and preserve their worker for reuse.

Streaming defaults to native sample rate. Omit `sample_rate`; an explicitly
requested incompatible native rate raises an error rather than relabeling audio.
Only plain text and `pcm_s16le` output are accepted. Default `chunk_size` is 4096
bytes; allowed sizes are 256–65536 bytes and align to complete 16-bit samples.
Use `tts.synthesize()` for complete WAV results. Passing `stream=True` to that
method reports the streaming API to use.

## Piper CPU tuning

Set a per-voice ONNX Runtime thread budget when running Piper alongside other
CPU inference work. Use `cpu_threads=0` for ONNX Runtime's default pool.
A positive value also turns off idle worker spinning in that session.

```python
from unitts import UniTTS

with UniTTS(provider="piper", cpu_threads=4, sentence_pause_seconds=0.15) as tts:
    tts.synthesize_to_file("The library is open. The help desk is upstairs.", "library.wav")
```

Both batch and streaming requests use the configured thread pool and apply
the optional pause between Piper's sentence chunks. The default pause is zero.
The CLI and service read `UNITTS_PIPER_CPU_THREADS` and
`UNITTS_PIPER_SENTENCE_PAUSE_SECONDS`. Compare thread counts with your target
number of simultaneous requests, since thread pools compete for the same CPU.

## Experimental Qwen codec streaming

Set `streaming_mode="native"` on the Qwen provider and use the same `tts.stream()`
iterator as for Piper. The managed worker runs the Talker once per request and
decodes rolling windows with a short waveform overlap. The offline
`tts.synthesize()` path continues to produce a complete WAV.

```python
from contextlib import closing
from unitts import UniTTS

with UniTTS(provider="qwen3-tts", device="auto", streaming_mode="native") as tts:
    print(tts.capabilities.streaming_mode)
    with closing(tts.stream("The library closes at six.", voice="ryan")) as chunks:
        for chunk in chunks:
            print(chunk.sequence, len(chunk.data), chunk.sample_rate)
```

| Provider option | Default | What it controls |
| --- | --- | --- |
| `stream_first_frames` | 4 | Codec frames to collect before the first decode |
| `stream_emit_frames` | 8 | New codec frames per subsequent decode |
| `stream_context_frames` | 72 | Earlier codec frames available to the decoder |

On a service using the default Qwen provider key, set
`UNITTS_QWEN3_TTS_STREAMING_MODE=native` before starting it. Use
`streaming_mode="segments"` for wrapper models without the official 12 Hz
Talker interface or when using the existing long-text segmentation. Native
mode feeds the full input into one call and is subject to Qwen's context and
generation limits. It relies on internals in the managed `qwen-tts==0.1.1`
package. During generation, close stops the Talker at the next frame boundary
and waits for current work to finish. Prompt preparation and an active GPU
kernel can delay cancellation.

The opt-in comparison writes a WAV and timing metadata for batch, segmented,
and native inference after warming the same checkpoint configuration in each
mode. Use `UNITTS_TEST_QWEN_STREAM_DEVICE=cpu` for a CPU run, or change the
device and repeat on your target hardware:

```bash
UNITTS_TEST_QWEN_STREAM=1 \
UNITTS_TEST_QWEN_STREAM_DEVICE=cuda \
UNITTS_TEST_OUTPUT=./outputs/qwen-stream \
python -m pytest tests/integration/test_qwen_gpu.py -k streaming_comparison -v
```

Use `UNITTS_TEST_QWEN_STREAM_MODEL` to select another 12 Hz checkpoint.
Base additionally uses `UNITTS_TEST_REFERENCE` and `UNITTS_TEST_REFERENCE_TEXT`.
Compare first playable audio, real-time factor, and simulated playback underrun
time together. The measured comparison depends on the selected hardware.

## Experimental GLM-TTS flow-matching streaming

Select `provider="glm-tts"` to use a separately running GLM-TTS server. The
server's autoregressive stage emits speech tokens to a DiT flow-matching
decoder and vocoder. vLLM-Omni's default GLM-TTS deployment enables async
chunking, decoder left context and crossfading. UniTTS sends one request
with text, a local reference WAV and its transcript, and forwards the server's
PCM as it arrives. [GLM-TTS serving guide][glm-serving] ? [Deployment config][glm-config]

Install [vLLM-Omni for the model host][omni-install] in its own environment.
Start the model server there:

```bash
vllm serve zai-org/GLM-TTS --omni --trust-remote-code --port 8091
```

From the UniTTS environment, use a clear 3?10 second WAV and the exact words
spoken in it:

```python
from contextlib import closing
import wave

from unitts import UniTTS

with UniTTS(provider="glm-tts", base_url="http://127.0.0.1:8091/v1") as tts:
    with closing(tts.stream(
        "The library closes at six. The return slot stays open all evening.",
        reference_audio="reference.wav",
        reference_text="The exact words spoken in the reference recording.",
    )) as chunks, wave.open("glm-stream.wav", "wb") as output:
        output.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
        for chunk in chunks:
            if chunk.data:
                output.writeframesraw(chunk.data)
```

For a complete WAV from the CLI:

```bash
unitts synthesize "The library closes at six." --provider glm-tts \
  --reference-audio reference.wav --reference-text "The exact words in the recording." \
  --output glm.wav
```

`UNITTS_GLM_TTS_BASE_URL` selects the endpoint, including its `/v1` prefix.
`UNITTS_GLM_TTS_MODEL` overrides the served model ID and
`UNITTS_GLM_TTS_API_KEY` supplies optional bearer authentication. The client
uploads the reference bytes to that endpoint. Use the SDK stream iterator to
receive mono PCM S16LE at 24 kHz. Closing early closes the HTTP response. GPU
memory, scheduling and inference cancellation are owned by the model server.

Compare time to first playable audio, real-time factor, playback underruns,
and speaker or pacing consistency against your baseline using the same text
and reference. Use warmed runs on the same hardware and record the server's
deployment settings.

[glm-serving]: https://docs.vllm.ai/projects/vllm-omni/en/latest/user_guide/examples/online_serving/text_to_speech/#glm-tts
[glm-config]: https://github.com/vllm-project/vllm-omni/blob/main/vllm_omni/deploy/glm_tts.yaml
[omni-install]: https://docs.vllm.ai/projects/vllm-omni/en/latest/getting_started/installation/

## Service: create once, subscribe afterward

Install the service extra and start `unitts-api`. A CPU model is available through
the `piper` engine. GPU models retain their configured admission requirements.

```bash
curl -X POST http://localhost:8000/v1/speech/generations \
  -H 'Content-Type: application/json' \
  -d '{"engine_id":"piper","text":"First sentence. Second sentence.","streaming":true}'

curl -N http://localhost:8000/v1/speech/generations/JOB_ID/stream
```

POST starts one background inference. HTTP GET and WebSocket connections at the
stream URL subscribe to that job; they never start another synthesis. Multiple
subscribers and late subscribers see the same retained chunks. A non-streaming
job cannot be converted by subscribing; create it with `streaming: true`.

HTTP emits newline-delimited JSON (`application/x-ndjson`). WebSocket emits the
same JSON objects. Audio events contain:

```json
{"type":"audio","sequence":0,"start_sample":0,"sample_rate":22050,"encoding":"pcm_s16le","final":false,"audio_base64":"..."}
```

Decode `audio_base64` into PCM bytes. A final status event contains
`{"type":"status","status":"succeeded","error":null}`. Failed, cancelled, and
expired streams have explicit terminal status events. Heartbeat events may appear
while waiting. The API retains chunk metadata under the job's `stream` summary;
streaming jobs do not retain a second full-audio copy in `result`.

Reconnect with `?after=12` to receive chunks after sequence 12. Replay lasts only
until normal job expiry or eviction. Retained stream bytes share the service's
global audio budget (64 MiB by default). Exceeding it fails generation with
`stream_backpressure`; already retained partial audio remains available. No chunks
are silently dropped to claim successful completion. A blocked WebSocket send
times out after five seconds without cancelling another subscriber's job.

Disconnecting a subscriber does not cancel the shared job. DELETE the generation
to request cancellation. Streaming work stops at the next available chunk
boundary, closes its producer, and holds the model reservation until any in-flight
model call returns. The async bridge has a two-chunk buffer; it does not materialize
the entire synchronous stream or release a running model into another request.

The OpenAI-compatible batch endpoint rejects streaming flags and directs clients
to the generation/stream endpoints. The local browser UI still uses batch synthesis.

## Concurrency and resource limits

Each SDK instance permits one operation at a time. Synthesis, provider switching,
cleanup and an open stream cannot overlap on the same instance; conflicting calls
raise a busy error. Close stream iterators before reuse.

The service can run one CUDA request alongside one non-CUDA request. For
example, Piper can start while Qwen is streaming. IndexTTS must wait for Qwen
to finish before switching GPU models. A cancelled request holds its device
until the model call and producer have stopped. Shutdown waits for both devices.

Admission counts running and waiting requests across both devices. Set
`max_active` and `max_active_per_tenant` on `create_app` or `UniTTSRuntime` to
change the limits. The built-in HTTP service groups all requests under
`local`, so its default effective limit is four. Set `max_active=1` to
reject additional requests while one is in progress.

For `POST /v1/speech/generations`, omit `mode` and use `streaming: true` for
chunks or omit `streaming` for a complete result. Old requests containing
`mode` return HTTP 422. Remove `execution_strategy` and `safe_pause_boundaries`
from custom manifests. Use `capabilities.streaming` and
`capabilities.streaming_mode` to inspect audio delivery support.

The service applies these defaults per process, configurable through `create_app`:

| Resource | Limit |
| --- | --- |
| Retained jobs | 128 |
| Retained audio | 64 MiB across all jobs |
| Retained stream chunks | 32,768 across all jobs, including metadata |
| HTTP request body | 1 MiB, received within 30 seconds |
| Concurrent stream subscribers | 128 overall, 8 per job |
| Admitted model requests | 32 overall, 4 per tenant |

Oversized bodies return 413 before job creation. Subscriber saturation returns
HTTP 429 or WebSocket close code 1013. Disconnecting releases the subscriber slot.
Expired or evicted jobs release their audio and chunk lists. Managed worker replies
have a bounded queue and a 128 Mi-character protocol line limit; worker cleanup
terminates the child, joins its reader and closes its pipes and log handle.

These are single-process guarantees. Run one service worker per GPU. The service
still needs an authenticated gateway and shared job/admission storage before it can
serve as a distributed, tenant-isolated SaaS. Local tests cover lifecycle behavior;
GPU stress testing and long-running memory profiling remain deployment checks.
