import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from unitts import TTSRequest
from unitts.providers.open_weights import Qwen3TTSProvider


class _CustomVoiceModel:
    def __init__(self) -> None:
        self.calls: list[dict[str, str]] = []

    def generate_custom_voice(self, **kwargs: str) -> tuple[list[object], int]:
        self.calls.append(kwargs)
        return [object()], 24000


def test_qwen_custom_voice_uses_supported_default_speaker_and_language_name() -> None:
    provider = Qwen3TTSProvider(device="cpu")
    model = _CustomVoiceModel()
    provider._model = model

    provider._call_inference(TTSRequest(text="Hello", language="en-US"))

    assert model.calls == [{"text": "Hello", "speaker": "ryan", "language": "english"}]


def test_qwen_custom_voice_rejects_voice_cloning_before_model_call() -> None:
    provider = Qwen3TTSProvider(device="cpu")
    provider._model = _CustomVoiceModel()

    with pytest.raises(ValueError, match="does not support voice cloning"):
        provider._call_inference(TTSRequest(text="Hello", reference_audio="reference.wav"))


def test_qwen_custom_voice_rejects_voice_design_before_model_call() -> None:
    provider = Qwen3TTSProvider(device="cpu")
    provider._model = _CustomVoiceModel()

    with pytest.raises(ValueError, match="does not support description-driven"):
        provider._call_inference(TTSRequest(text="Hello", voice_description="warm voice"))


@pytest.mark.parametrize("device,bf16,dtype", [("cpu", False, "fp32"), ("cuda", False, "fp32"), ("cuda", True, "bf16")])
def test_qwen_loader_places_wrapped_model_on_requested_device(monkeypatch, device, bf16, dtype):
    loaded = SimpleNamespace(device=device)  # The real wrapper doesn't implement .to().
    load = Mock(return_value=loaded)
    monkeypatch.setitem(sys.modules, "qwen_tts", SimpleNamespace(Qwen3TTSModel=SimpleNamespace(from_pretrained=load)))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(float32="fp32", bfloat16="bf16", cuda=SimpleNamespace(
        is_bf16_supported=lambda: bf16, get_device_capability=lambda device: (8, 0) if bf16 else (7, 5))))
    provider = Qwen3TTSProvider(device=device)
    assert provider._load_model() is loaded
    assert load.call_args.kwargs == {"device_map": device, "dtype": dtype, "attn_implementation": "sdpa"}


@pytest.mark.parametrize("model", ["0.6B-CustomVoice", "1.7B-CustomVoice", "0.6B-Base", "1.7B-Base", "1.7B-VoiceDesign"])
def test_t4_uses_fp32_even_if_bf16_probe_reports_emulation(monkeypatch, model):
    load = Mock(return_value=object())
    probe = Mock(return_value=True)
    monkeypatch.setitem(sys.modules, "qwen_tts", SimpleNamespace(Qwen3TTSModel=SimpleNamespace(from_pretrained=load)))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(float32="fp32", cuda=SimpleNamespace(
        is_bf16_supported=probe, get_device_capability=lambda device: (7, 5))))
    provider = Qwen3TTSProvider(device="cuda", model=f"Qwen/Qwen3-TTS-12Hz-{model}")
    provider._load_model()
    assert load.call_args.kwargs["dtype"] == "fp32"
    assert provider._runtime_info["dtype"] == "float32"
    probe.assert_not_called()


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_t4_rejects_unsafe_explicit_precision_before_weight_loading(monkeypatch, dtype):
    load = Mock()
    monkeypatch.setitem(sys.modules, "qwen_tts", SimpleNamespace(Qwen3TTSModel=SimpleNamespace(from_pretrained=load)))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=SimpleNamespace(get_device_capability=lambda device: (7, 5))))
    with pytest.raises(ValueError, match="T4-class"):
        Qwen3TTSProvider(device="cuda", dtype=dtype)._load_model()
    load.assert_not_called()


def test_cuda_assert_has_precision_and_restart_guidance_without_retry(monkeypatch):
    provider = Qwen3TTSProvider(device="cpu")
    provider._model = object()
    inference = Mock(side_effect=RuntimeError("CUDA error: device-side assert triggered"))
    monkeypatch.setattr(provider, "_call_inference", inference)
    with pytest.raises(RuntimeError, match="Restart the model worker"):
        provider.synthesize(TTSRequest(text="Hello"))
    inference.assert_called_once()


def test_explicit_fp16_on_newer_gpu_remains_an_expert_override(monkeypatch):
    load = Mock(return_value=object())
    monkeypatch.setitem(sys.modules, "qwen_tts", SimpleNamespace(Qwen3TTSModel=SimpleNamespace(from_pretrained=load)))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(float16="fp16", cuda=SimpleNamespace(
        get_device_capability=lambda device: (8, 0))))
    Qwen3TTSProvider(device="cuda", dtype="float16")._load_model()
    assert load.call_args.kwargs["dtype"] == "fp16"


def test_response_records_selected_model_precision_and_attention(monkeypatch):
    import numpy as np

    provider = Qwen3TTSProvider(device="cpu")
    provider._model = object()
    provider._runtime_info = {"model": provider._DEFAULT_MODEL, "dtype": "float32", "attn_implementation": "sdpa"}
    monkeypatch.setattr(provider, "_call_inference", lambda request: ([np.ones(128) * 0.1], 24000))
    result = provider.synthesize(TTSRequest(text="Hello", voice="ryan"))
    assert result.metadata.items() >= provider._runtime_info.items()
