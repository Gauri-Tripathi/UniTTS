# Qwen3-TTS: precision, T4 status and validation

Qwen is experimental in UniTTS. A dependency/import check is not a successful
GPU synthesis test. Native Qwen benchmark results are not end-to-end UniTTS
validation, and a skipped case provides no inference evidence.

## Precision policy

The official `qwen_tts` loader defaults to `dtype="auto"`:

| Device | UniTTS selection |
| --- | --- |
| T4 / older CUDA GPUs without native BF16 (compute capability below 8) | FP32 |
| CUDA GPUs with native BF16 and runtime support | BF16 |
| CPU / MPS | FP32 |

On T4-class CUDA devices, explicit `dtype="float16"` or `"bfloat16"` is rejected
before downloading/loading weights. This applies to all five TTS variants, even
though some short 1.7B FP16 cases have succeeded. Tensor emulation support is not
treated as native BF16 hardware support. Custom `module` integrations own their
precision behavior; this policy applies to the official Qwen wrapper.

Qwen maintainers recommend FP32 on hardware without native BF16 because the
code predictor is precision-sensitive. FP16 can produce invalid sampling
probabilities (`inf`, `nan`, or negative values), followed by a device-side assert.
See [the upstream precision guidance](https://github.com/QwenLM/Qwen3-TTS/issues/43).
FP32 is a stability choice: it uses more memory and can be slower. This is not a
latency optimization or a guarantee that every checkpoint fits every GPU.

```python
from unitts import UniTTS

with UniTTS(provider="qwen3-tts", device="cuda", dtype="auto") as tts:
    result = tts.synthesize("Hello from Qwen.", voice="ryan")
    print(result.metadata)  # model, dtype, attn_implementation, managed worker/device
```

The CLI default follows the same policy. To explicitly select FP32 in Colab:

```python
%env UNITTS_QWEN3_TTS_DTYPE=float32
!unitts synthesize "Hello from Qwen." --provider qwen3-tts --voice ryan --output /content/qwen.wav
```

Use an updated checkout containing these changes. The older IndexTTS-only
`unitts setup` command is not this installer. Ordinary FlashAttention-2 is not a
required dependency; the adapter uses PyTorch SDPA by default.

## What the supplied T4 run actually established

The native benchmark from November 15, 2026 used Tesla T4, Torch 2.6.0+cu124,
FP16 and SDPA. The following counts describe that run, not the new FP32 policy:

| Official checkpoint | Supplied GPU evidence |
| --- | --- |
| `Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice` | 27 errors; logs show invalid sampling probabilities and CUDA assertions |
| `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice` | 30 native inference cases passed; one long case timed out after 300 seconds |
| `Qwen/Qwen3-TTS-12Hz-0.6B-Base` | 19 skipped: reference audio unavailable; GPU inference unverified |
| `Qwen/Qwen3-TTS-12Hz-1.7B-Base` | 19 skipped: reference audio unavailable; GPU inference unverified |
| `Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign` | 20 native inference cases passed; one long case timed out after 300 seconds |
| `Qwen/Qwen3-TTS-Tokenizer-12Hz` | Two skipped: reference audio unavailable; GPU encode/decode unverified |

No completed FP32 diagnostic was present in the supplied results. FP32 GPU
revalidation remains pending. Successful native cases do not prove word accuracy,
naturalness, speaker similarity, streaming performance or long-duration stability.

The two long requests reached the watchdog deadline with sampled device memory
around 5.16 GiB; those logs do not establish a VRAM-exhaustion failure. The
successful 1.7B cases had median generation real-time factors around 2.7. Do not
promise real-time generation on T4 based on these results.

The tokenizer is an upstream audio-codec API, not a UniTTS synthesis provider.
UniTTS does not expose tokenizer encode/decode as `provider="qwen3-tts"`.

## Recover and validate incrementally

1. After a device-side assert, discard the worker. Managed UniTTS closes a failed
   worker; the next request starts a new one. For `managed=False`, restart the
   Python process. `empty_cache()` does not repair an asserted CUDA context.
2. Run one short CustomVoice request with the default precision before a large suite.
3. Supply a clean 3–15 second speech reference and its exact transcript for Base.
   Keep it independent of a particular model succeeding; the earlier benchmark's
   reference depended on the failing 0.6B baseline.
4. Test each Base checkpoint separately, then tokenizer encode/decode. Record
   missing references as skipped, not passed. Reconstructed speech is not TTS.
5. Test longer text only after the short cases pass. A generation token cap may
   truncate audio. A larger timeout alone does not make generation faster.

Opt-in tests below save per-checkpoint WAVs and JSON metadata, fail on actual
inference errors and skip explicitly when the GPU flag/reference is missing.
They do not run in ordinary CPU CI or certify performance:

```bash
UNITTS_TEST_QWEN_GPU=1 \
UNITTS_TEST_REFERENCE=/absolute/path/reference.wav \
UNITTS_TEST_REFERENCE_TEXT="The exact spoken words in the reference." \
UNITTS_TEST_OUTPUT=/absolute/path/qwen-validation \
python -m pytest tests/integration/test_qwen_gpu.py -v
```

Install the project and pytest in the caller first; model libraries stay in the
managed environment. In Colab, shell environment variables must be set with
`%env` or `os.environ` before invoking pytest with `!python -m pytest ...`.
Keep real validation reports before changing these statuses to verified.
