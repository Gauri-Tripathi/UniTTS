import base64
import io
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import soundfile as sf

from unitts import TTSRequest
from unitts.core.schemas import TTSResponse
from unitts.providers.api import ElevenLabsProvider, FishAudioProvider
from unitts.providers.indextts import IndexTTSProvider, IndexTTSSynthesisError, _text_chunks
from unitts.providers.open_weights import F5TTSProvider, KokoroProvider, XTTSV2Provider, _write_float_wav


def wav_bytes(rate=24000, frames=2400):
    output = io.BytesIO()
    sf.write(output, np.ones(frames) * 0.1, rate, format="WAV")
    return output.getvalue()


def test_kokoro_consumes_every_segment(monkeypatch):
    monkeypatch.setitem(sys.modules, "kokoro", SimpleNamespace(KPipeline=Mock()))
    provider = KokoroProvider(device="cpu")
    provider._lang_code = "a"
    provider._pipeline = Mock(return_value=iter([
        ("first", "", np.ones(2400) * 0.1),
        ("second", "", np.ones(4800) * 0.2),
    ]))
    result = provider.synthesize(TTSRequest(text="First. Second."))
    audio, rate = sf.read(io.BytesIO(result.audio))
    assert len(audio) == 7200
    assert rate == result.sample_rate == 24000
    assert result.duration_seconds == pytest.approx(0.3)


def test_missing_resampler_preserves_native_rate(monkeypatch):
    monkeypatch.setitem(sys.modules, "librosa", None)
    result = _write_float_wav(np.ones(44100) * 0.1, 44100, {}, [], 24000)
    assert result.sample_rate == 44100
    assert result.duration_seconds == 1
    assert "native 44100" in result.warnings[0]


def test_resampling_uses_native_rate_and_time_axis(monkeypatch):
    resample = Mock(return_value=np.ones((24000, 2)) * 0.1)
    monkeypatch.setitem(sys.modules, "librosa", SimpleNamespace(resample=resample))
    audio = np.ones((44100, 2)) * 0.1
    result = _write_float_wav(audio, 44100, {}, [], 24000)
    resample.assert_called_once_with(audio, orig_sr=44100, target_sr=24000, axis=0)
    assert result.sample_rate == 24000
    assert result.duration_seconds == 1


def test_wav_header_overrides_incorrect_provider_metadata():
    result = TTSResponse(audio=wav_bytes(22050, 22050), sample_rate=24000)
    assert result.sample_rate == 22050
    assert result.duration_seconds == 1


def test_f5_and_xtts_forward_speed(monkeypatch):
    monkeypatch.setitem(sys.modules, "f5_tts.api", SimpleNamespace(F5TTS=Mock()))
    f5 = F5TTSProvider(device="cpu")
    f5._infer = SimpleNamespace(infer=Mock(return_value=(np.ones(2400) * 0.1, 24000, None)))
    f5.synthesize(TTSRequest(text="hello", speed=1.5))
    assert f5._infer.infer.call_args.kwargs["speed"] == 1.5
    monkeypatch.setitem(sys.modules, "TTS.api", SimpleNamespace(TTS=Mock()))
    xtts = XTTSV2Provider(device="cpu")

    def generate(**kwargs):
        assert kwargs["speed"] == 1.5
        sf.write(kwargs["file_path"], np.ones(2205) * 0.1, 22050)

    xtts._model = SimpleNamespace(tts_to_file=generate)
    monkeypatch.setitem(sys.modules, "librosa", None)
    result = xtts.synthesize(TTSRequest(text="hello", speed=1.5))
    assert result.sample_rate == 22050


def test_unimplemented_cloud_features_are_reported():
    request = TTSRequest(text="hello", reference_audio="reference.wav", speed=1.5)
    assert "reference_audio" in FishAudioProvider.capabilities.unsupported_request_fields(request)
    assert set(ElevenLabsProvider.capabilities.unsupported_request_fields(request)) >= {"reference_audio", "speed"}


def test_chunks_preserve_every_character_and_bound_size():
    text = ("A sentence. Another sentence! 中文文本。 " * 100) + "x" * 801
    chunks = _text_chunks(text, 400)
    assert "".join(chunks) == text
    assert max(map(len, chunks)) <= 400


@pytest.mark.parametrize("fail", [False, True])
def test_long_index_request_merges_or_preserves_partial_audio(tmp_path, fail):
    reference = tmp_path / "reference.wav"
    reference.write_bytes(wav_bytes())
    provider = IndexTTSProvider(chunk_chars=50, timeout=42)
    text = "First sentence. " * 8
    result = {"audio_base64": base64.b64encode(wav_bytes()).decode(), "sample_rate": 24000, "duration_seconds": 0.1}
    worker = Mock()
    worker.call.side_effect = [result, RuntimeError("timeout")] if fail else lambda *a, **k: result
    provider._worker = worker
    request = TTSRequest(text=text, reference_audio=reference)
    if fail:
        with pytest.raises(IndexTTSSynthesisError) as caught:
            provider.synthesize(request)
        assert caught.value.partial_response.duration_seconds == pytest.approx(0.1)
        first = worker.call.call_args_list[0].args[0]["options"]["text"]
        assert first + caught.value.remaining_text == text
        assert provider._worker is None
    else:
        response = provider.synthesize(request)
        assert response.duration_seconds == pytest.approx(0.1 * worker.call.call_count)
        assert response.metadata["chunk_count"] == worker.call.call_count > 1
        assert "".join(c.args[0]["options"]["text"] for c in worker.call.call_args_list) == text
    assert all(c.kwargs["timeout"] == 42 for c in worker.call.call_args_list)


def test_index_default_deadline_scales_with_chunk_length(tmp_path):
    reference = tmp_path / "reference.wav"
    reference.write_bytes(wav_bytes())
    provider = IndexTTSProvider()
    provider._worker = Mock()
    provider._worker.call.return_value = {"audio_base64": base64.b64encode(wav_bytes()).decode(), "sample_rate": 24000, "duration_seconds": 0.1}
    provider.synthesize(TTSRequest(text="x" * 400, reference_audio=reference, speed=0.5))
    assert provider._worker.call.call_args.kwargs["timeout"] == 2400
