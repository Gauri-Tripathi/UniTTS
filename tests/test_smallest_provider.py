"""Smallest API migration checks; no real credentials or billable requests."""

import json

import pytest
import responses
from click.testing import CliRunner

from unitts import TTSRequest
from unitts.cli import main
from unitts.providers.api import SmallestAIProvider

ENDPOINT = "https://api.smallest.ai/waves/v1/tts"


@responses.activate
def test_default_uses_unified_endpoint_and_pro_voice():
    responses.add(responses.POST, ENDPOINT, body=b"test-audio")
    result = SmallestAIProvider(api_key="test-placeholder").synthesize(TTSRequest(text="Hello."))
    call = responses.calls[0].request
    assert call.headers["Authorization"] == "Bearer test-placeholder"
    assert json.loads(call.body) == {
        "text": "Hello.", "voice_id": "kaitlyn", "model": "lightning_v3.1_pro",
        "sample_rate": 24000, "speed": 1.0, "output_format": "wav", "language": "en",
    }
    assert result.voice_used == "kaitlyn"
    assert result.metadata["model"] == "lightning_v3.1_pro"


@responses.activate
def test_model_voice_endpoint_and_controls_can_be_overridden():
    endpoint = "https://example.test/tts"
    responses.add(responses.POST, endpoint, body=b"mp3-audio")
    provider = SmallestAIProvider(api_key="test-placeholder", model="lightning_v3.1", endpoint=endpoint)
    result = provider.synthesize(TTSRequest(text="Hello", voice="magnus", language="hi", sample_rate=44100,
                                          speed=1.5, output_format="mp3"))
    payload = json.loads(responses.calls[0].request.body)
    assert payload["model"] == "lightning_v3.1" and payload["voice_id"] == "magnus"
    assert payload["language"] == "hi" and payload["sample_rate"] == 44100 and payload["speed"] == 1.5
    assert result.output_format.value == "mp3"


@responses.activate
def test_standard_model_gets_standard_default_voice():
    responses.add(responses.POST, ENDPOINT, body=b"audio")
    SmallestAIProvider(api_key="test", model="lightning_v3.1").synthesize(TTSRequest(text="Hello"))
    assert json.loads(responses.calls[0].request.body)["voice_id"] == "olivia"


@pytest.mark.parametrize("options,match", [
    ({"speed": 0.2}, "speed"), ({"speed": 3}, "speed"),
    ({"sample_rate": 22050}, "sample_rate"), ({"output_format": "flac"}, "wav or mp3"),
    ({"text": "x" * 8001}, "8000"),
])
@responses.activate
def test_unsupported_values_fail_before_network(options, match):
    with pytest.raises(ValueError, match=match):
        SmallestAIProvider(api_key="test").synthesize(TTSRequest(**{"text": "Hello", **options}))
    assert not responses.calls


@responses.activate
def test_wsl_cli_uses_new_default(monkeypatch, tmp_path):
    monkeypatch.setattr("unitts.core.engine.provider_options", lambda name, options: {"api_key": "test"})
    responses.add(responses.POST, ENDPOINT, body=b"audio")
    output = tmp_path / "smallest.wav"
    result = CliRunner().invoke(main, ["synthesize", "Hello from Smallest AI.", "--provider", "smallest",
                                      "--voice", "kaitlyn", "--output", str(output)])
    assert result.exit_code == 0, result.output
    assert output.read_bytes() == b"audio"
