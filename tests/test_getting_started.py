"""Regression coverage for CPU and API entry points (no network or weights)."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import responses
from click.testing import CliRunner

from unitts import UniTTS
from unitts.cli import main
from unitts.core.config import init_config, load_config
from unitts.core.schemas import TTSResponse
from unitts.providers.api import ElevenLabsProvider
from unitts.providers.local import PiperProvider


@pytest.mark.parametrize("empty", [False, True])
def test_piper_load_and_synthesis_without_downloads(tmp_path, monkeypatch, empty):
    np = pytest.importorskip("numpy")
    pytest.importorskip("soundfile")
    import io
    import wave

    from unitts import TTSRequest

    for suffix in (".onnx", ".onnx.json"):
        (tmp_path / f"en_US-lessac-medium{suffix}").touch()

    def synthesize(text, syn_config):
        assert syn_config.volume == 0.0
        return iter([] if empty else [SimpleNamespace(audio_float_array=np.zeros(100, dtype=np.float32)) for _ in range(2)])

    def load(model_path, config_path):
        return SimpleNamespace(config=SimpleNamespace(sample_rate=22050), synthesize=synthesize)

    monkeypatch.setitem(sys.modules, "piper.config", SimpleNamespace(SynthesisConfig=SimpleNamespace))
    monkeypatch.setitem(sys.modules, "piper.voice", SimpleNamespace(PiperVoice=SimpleNamespace(load=load)))
    monkeypatch.setitem(sys.modules, "piper.download_voices", SimpleNamespace(download_voice=Mock(side_effect=AssertionError("unexpected download"))))
    provider = PiperProvider(model_cache=tmp_path)
    if empty:
        with pytest.raises(RuntimeError, match="produced no audio"):
            provider.synthesize(TTSRequest(text="hello", volume=0.0))
    else:
        result = provider.synthesize(TTSRequest(text="hello", volume=0.0))
        with wave.open(io.BytesIO(result.audio)) as reader:
            assert reader.getframerate() == 22050
            assert reader.getnframes() == 200
        assert result.duration_seconds == 200 / 22050


def test_piper_cpu_thread_budget_and_pauses(tmp_path, monkeypatch):
    import io
    import wave

    from unitts import TTSRequest

    np = pytest.importorskip("numpy")
    pytest.importorskip("soundfile")
    model = tmp_path / "en_US-lessac-medium.onnx"
    model.touch()
    model.with_suffix(".onnx.json").write_text("{}", encoding="utf-8")
    config = SimpleNamespace(sample_rate=16000)
    audio = SimpleNamespace(audio_float_array=np.ones(320, dtype=np.float32) * 0.5)
    session_options = SimpleNamespace(add_session_config_entry=Mock())
    create_session = Mock()
    create_voice = Mock(return_value=SimpleNamespace(config=config, synthesize=lambda *args, **kwargs: iter([audio, audio])))
    monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace(
        SessionOptions=lambda: session_options, InferenceSession=create_session,
    ))
    monkeypatch.setitem(sys.modules, "piper.config", SimpleNamespace(
        SynthesisConfig=SimpleNamespace, PiperConfig=SimpleNamespace(from_dict=lambda _: config),
    ))
    monkeypatch.setitem(sys.modules, "piper.voice", SimpleNamespace(PiperVoice=create_voice))
    monkeypatch.setitem(sys.modules, "piper.download_voices", SimpleNamespace(download_voice=Mock()))

    with UniTTS(provider="piper", device="cpu", managed=False, model_cache=tmp_path,
                cpu_threads=4, sentence_pause_seconds=0.125) as tts:
        result = tts.synthesize("Hello. Again.")
        chunks = list(tts.stream(TTSRequest(text="Hello. Again.")))

    create_session.assert_called_once_with(str(model), sess_options=session_options, providers=["CPUExecutionProvider"])
    create_voice.assert_called_once_with(session=create_session.return_value, config=config)
    assert session_options.intra_op_num_threads == 4
    session_options.add_session_config_entry.assert_called_once_with("session.intra_op.allow_spinning", "0")
    assert result.metadata["cpu_threads"] == 4
    assert result.duration_seconds == 2640 / 16000
    with wave.open(io.BytesIO(result.audio)) as reader:
        wav_pcm = reader.readframes(reader.getnframes())
    for data in (wav_pcm, b"".join(chunk.data for chunk in chunks)):
        assert len(data) == 5280
        assert any(data[:640]) and any(data[4640:])
        assert data[640:4640] == bytes(4000)
    assert chunks[-1].final and chunks[-1].start_sample == 2640


@responses.activate
def test_piper_voice_list_uses_catalog_without_version_specific_helper(monkeypatch):
    catalog = "https://example.test/voices.json"
    monkeypatch.setitem(sys.modules, "piper.download_voices", SimpleNamespace(VOICES_JSON=catalog))
    responses.add(responses.GET, catalog, json={"en_US-lessac-medium": {"name": "lessac"}})
    assert PiperProvider().list_voices()[0]["id"] == "en_US-lessac-medium"


def test_config_init_is_portable_and_preserves_existing_file(tmp_path, monkeypatch):
    monkeypatch.delenv("USERPROFILE", raising=False)
    path = init_config(tmp_path / "config.yaml")
    assert "${" not in load_config(path)["defaults"]["model_cache"]
    path.write_text("providers: {}\n", encoding="utf-8")
    init_config(path)
    assert path.read_text(encoding="utf-8") == "providers: {}\n"


@pytest.mark.parametrize("provider", ["piper", "elevenlabs"])
def test_cpu_and_api_skip_gpu_detection(monkeypatch, provider):
    monkeypatch.setattr("unitts.core.engine.provider_options", lambda *args: {})
    resolve = Mock(return_value="cpu")
    monkeypatch.setattr("unitts.core.engine.resolve_device", resolve)
    with UniTTS(provider=provider):
        if provider == "piper":
            resolve.assert_not_called()  # Even CPU model packages stay outside Colab's kernel.
        else:
            resolve.assert_called_once_with("cpu", min_vram_gb=None)


def test_cli_mp3_provider_selects_matching_default(monkeypatch):
    monkeypatch.setattr("unitts.core.engine.provider_options", lambda *args: {})
    def synthesize(self, request):
        assert request.output_format.value == "mp3"
        return TTSResponse(audio=b"test-audio", output_format="mp3")
    monkeypatch.setattr(ElevenLabsProvider, "synthesize", synthesize)
    runner = CliRunner()
    with runner.isolated_filesystem():
        result = runner.invoke(main, ["synthesize", "hello", "-p", "elevenlabs"])
        assert result.exit_code == 0, result.output
        assert "output.mp3" in result.output


@pytest.mark.parametrize("args", [
    ["-p", "elevenlabs", "-o", "hello.wav"],
    ["-p", "piper", "--format", "wav", "-o", "hello.mp3"],
])
def test_cli_rejects_mismatched_formats_before_request(args):
    result = CliRunner().invoke(main, ["synthesize", "hello", *args])
    assert result.exit_code == 2
    assert "Error:" in result.output


@pytest.mark.parametrize("command", [["synthesize", "hello"], ["voices"]])
def test_cli_missing_api_key_is_readable(monkeypatch, command):
    monkeypatch.setattr("unitts.core.engine.provider_options", lambda *args: {})
    result = CliRunner().invoke(main, [*command, "-p", "elevenlabs"])
    assert result.exit_code == 1
    assert "UNITTS_ELEVENLABS_API_KEY" in result.output
    assert "Traceback" not in result.output


@responses.activate
def test_api_authentication_failure_includes_actionable_hint():
    responses.add(responses.POST, "https://api.elevenlabs.io/v1/text-to-speech/voice-id", status=401, json={"detail": "Unauthorized"})
    from unitts import TTSRequest
    with pytest.raises(RuntimeError, match="Check your API key"):
        ElevenLabsProvider(api_key="test-key").synthesize(TTSRequest(text="hello", voice="voice-id"))


@responses.activate
def test_api_request_uses_provider_voice_and_key():
    responses.add(responses.POST, "https://api.elevenlabs.io/v1/text-to-speech/voice-id", body=b"mp3-audio", content_type="audio/mpeg")
    from unitts import TTSRequest
    result = ElevenLabsProvider(api_key="test-key").synthesize(TTSRequest(text="hello", voice="voice-id", output_format="mp3"))
    assert result.audio == b"mp3-audio"
    assert result.output_format.value == "mp3"
    assert responses.calls[0].request.headers["xi-api-key"] == "test-key"
