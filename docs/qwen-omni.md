# Serving Qwen3-TTS CustomVoice on one GPU

Use `qwen-omni` to stream from a running vLLM-Omni server. The existing
`qwen3-tts` provider still runs the official model locally. Only the server
needs vLLM, CUDA and the weights. Keep it warm between requests.

## Server

Use a separate Linux GPU environment with Python 3.12, CUDA 13 compatible
drivers, ffmpeg, SoX and libsndfile. The following reproduces the small
single-GPU profile used for the L4 experiment. It reads the fused deployment
template from the pinned installation and limits graph capture to two sizes.

```bash
uv venv --python 3.12 .venv-omni
source .venv-omni/bin/activate
uv pip install vllm==0.34.0 vllm-omni==0.34.0
python - <<'PY'
from importlib.util import find_spec
from pathlib import Path
import yaml

root = Path(find_spec("vllm_omni").origin).parent
config = yaml.safe_load((root / "deploy/qwen3_tts_fused_single_gpu.yaml").read_text())
stage = config["stages"][0]
stage["max_num_seqs"] = 2
stage["compilation_config"].update(cudagraph_capture_sizes=[1, 2], max_cudagraph_capture_size=2)
Path("qwen-l4.yaml").write_text(yaml.safe_dump(config))
PY

vllm serve Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice --omni \
  --host 127.0.0.1 --port 8091 --deploy-config qwen-l4.yaml
```

For the larger model, replace `0.6B` with `1.7B`. The template enables
remote model code. Review the checkpoint and template before use. For
repeatable deployments, download a reviewed snapshot and pass its directory
to `vllm serve`. Allow several minutes for first startup and compilation.

## Client

```python
from contextlib import closing
from unitts import UniTTS

with UniTTS(provider="qwen-omni", base_url="http://127.0.0.1:8091/v1") as tts:
    with closing(tts.stream("The library closes at six.", voice="ryan", seed=11)) as chunks:
        for chunk in chunks:
            if chunk.data:
                print(chunk.sequence, len(chunk.data))  # Feed to a 24 kHz mono PCM16 sink
    tts.synthesize_to_file("The library closes at six.", "demo.wav", voice="ryan")
```

The client uses the server's default model unless you pass `model=`. Set
`UNITTS_QWEN_OMNI_BASE_URL` and optionally `UNITTS_QWEN_OMNI_API_KEY` for
CLI use. The text and named speaker go to that endpoint. This adapter targets
CustomVoice. It rejects reference audio, voice descriptions, custom controls
and speed changes. It accepts complete text and returns incremental PCM.

`initial_codec_chunk_frames` controls how much audio the server should
generate before the first packet. The adapter requests six frames by default.
Use one to prioritize the earliest packet. The server profile determines
whether the override is honored. Always check the gap to the next packet.
