# Local models and Colab

Install UniTTS once in the notebook kernel. From a checkout at `/content/UniTTS`:

```python
%pip install -q -e /content/UniTTS
```

Then use ordinary notebook cells:

```python
from unitts import UniTTS
from IPython.display import Audio, display

tts = UniTTS(provider="qwen3-tts", device="cuda")
result = tts.synthesize("Hello from my isolated model environment.", voice="ryan")
display(Audio(result.audio))
```

First use installs a separate Python 3.11 environment and the selected provider's
dependencies. Torch, Transformers, NumPy, and audio packages stay outside the
notebook kernel. No activation, Python downgrade, manual CUDA-wheel installation,
custom kernel, or user-written worker script is needed. Reuse `tts` for later
requests; call `tts.cleanup()` before switching models on a small GPU. Each
instance owns a worker and can otherwise consume extra VRAM.

Choose a GPU in **Runtime > Change runtime type** for GPU providers. UniTTS checks
CUDA inside the managed interpreter and reports an error if unavailable; there
is no silent GPU-to-CPU fallback. Explicit `device="cpu"` can be very slow.
Qwen loads directly onto the selected device using PyTorch SDPA; FlashAttention
installation is optional. It selects BF16 on supporting CUDA GPUs and FP32 otherwise.
T4-class GPUs select FP32 based on native hardware capability; explicit FP16/BF16
is rejected for the official Qwen wrapper. See the [Qwen precision and validation
guide](qwen.md) for the observed FP16 failure, recovery steps and unverified
Base/tokenizer GPU status. FP32 GPU revalidation remains pending.

| Provider | Managed dependency profile | Typical request |
| --- | --- | --- |
| `piper` | Piper 1.3.0; ONNX, no Torch | Text, optionally `voice` |
| `kokoro` | Kokoro 0.9.4; CPU Torch; pinned English spaCy model | Text, optionally `voice` |
| `qwen3-tts` / `qwen-tts` | qwen-tts 0.1.1; Transformers 4.57.3 | Named voice by default; choose Base/VoiceDesign weights for those features |
| `f5-tts` / `f5` | F5-TTS 1.1.10; matched Torch/TorchAudio/TorchCodec | Reference recording and accurate `reference_text` |
| `dia` | Fixed upstream Git revision; Torch/TorchAudio 2.6.0 | `[S1]` / `[S2]` dialogue text |
| `xtts-v2` / `xtts` | Coqui 0.27.2; Transformers 4.55.4 | Reference, language, upstream license acceptance |
| `indextts` / `indextts-2.5` | Pinned upstream source and lock | Reference; [IndexTTS guide](indextts.md) |
| `espeak` / `espeak-ng` | eSpeak system binary | Text |

Linux x86_64/Colab uses shipped dependency locks. Other platforms and CPU-wheel
variants resolve pinned primary packages separately, then save the exact result
in their cache. These combinations have not all been validated on real GPUs.
Model checkpoints download on first synthesis under their upstream licenses.
Kokoro's profile includes English phonemization; upstream Japanese/Chinese
language resources may require additional installation.

For XTTS, review the [model terms](https://huggingface.co/coqui/XTTS-v2) before
passing `accept_model_license=True` to `UniTTS`. UniTTS does not silently accept
terms or allow interactive model prompts to hang its worker protocol.

## Setup and diagnostics

Every managed provider uses the same commands:

```bash
unitts setup qwen3-tts --device cuda
unitts doctor qwen3-tts
unitts setup f5-tts --device cuda
unitts doctor f5-tts
```

The equivalent notebook API is `tts.setup()` and `tts.status()`. Generic setup
prepares dependencies and checks imports/hardware; model weights load on first
synthesis. IndexTTS also prepares its checkpoints during setup. Status never
downloads or loads models. Setup logs report stages and paths; worker errors
include their log path. Failed installs are not marked complete. Retrying reuses
download caches. Configure `setup_timeout`, `load_timeout`, and `timeout` in the
constructor when the connection or hardware needs more time.

Caches default to `~/.cache/unitts`; set `UNITTS_CACHE_DIR` or `cache_dir=...` to
change it. `model_cache=...` controls model storage. Environments are shared by
profile, while workers belong to instances. `auto_install=False` prevents automatic
installation and reports the setup command.

Missing FFmpeg, SoX, eSpeak, libsndfile, and libgomp are installed automatically
when required in root Colab runtimes. Other hosts receive the OS package command.
Dia and IndexTTS need Git. Network access, disk space, compatible GPU drivers,
and sufficient VRAM are still required.

## Existing environments and remote services

`managed=False` opts into an expert-maintained environment. Its dependencies then
become the caller's responsibility. `[cpu]`, `[gpu]`, and `[indextts]` remain
compatibility aliases; they no longer install model packages in the host kernel.
IndexTTS always uses its isolated upstream environment.

Hosted providers use credentials. `fish-speech` remains an HTTP client to a
separately managed Fish Speech server; local Fish weights are not installed.

## Validation

Offline tests cover installation commands, host isolation, aliases, locks, worker
reuse, framing, and failure cleanup. Run real setup and synthesis explicitly:

```bash
UNITTS_TEST_MANAGED_SETUP=1 UNITTS_TEST_PROVIDER=piper UNITTS_TEST_DEVICE=cpu \
  python -m pytest tests/test_managed_providers.py -m integration
```

Cloning models also need `UNITTS_TEST_REFERENCE` and, where required,
`UNITTS_TEST_REFERENCE_TEXT`. The [Colab notebook](../examples/colab.ipynb) runs
setup and real synthesis while checking that notebook package versions stay
unchanged. Dependency resolution and offline tests do not certify GPU audio quality.
