import json
import wave
from contextlib import closing
from unittest.mock import Mock

import pytest
import responses
from click.testing import CliRunner

from unitts import UniTTS
from unitts.cli import main

_URL = "http://127.0.0.1:8091/v1/audio/speech"


@pytest.fixture
def reference(tmp_path):
    path = tmp_path / "reference.wav"
    with wave.open(str(path), "wb") as writer:
        writer.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
        writer.writeframes(b"\x21\x02" * 120)
    return path


@responses.activate
def test_glm_tts_cli_forwards_reference_and_saves_wav(reference, tmp_path):
    registered = responses.post(_URL, body=reference.read_bytes(), content_type="audio/wav")
    output = tmp_path / "output.wav"
    result = CliRunner().invoke(main, [
        "synthesize", "A sentence.", "--provider", "glm-tts",
        "--reference-audio", str(reference), "--reference-text", "Reference transcript.",
        "--output", str(output),
    ])
    assert result.exit_code == 0, result.output
    assert output.read_bytes() == reference.read_bytes()
    payload = json.loads(registered.calls[0].request.body)
    assert payload["ref_audio"].startswith("data:audio/wav;base64,")
    assert payload["ref_text"] == "Reference transcript."
    assert payload["response_format"] == "wav"
    assert payload["stream"] is False


def test_glm_tts_stream_is_incremental_and_releases_response(reference, monkeypatch):
    resume = False

    def blocks():
        yield b"a"
        yield b"bc"
        assert resume, "The SDK buffered before yielding the first playable chunk"
        yield b"d"

    from requests import Response

    response = Response()
    response.status_code = 200
    response.headers["Content-Type"] = "audio/pcm"
    response.iter_content = Mock(side_effect=lambda **kwargs: blocks())
    response.close = Mock()
    post = Mock(return_value=response)
    monkeypatch.setattr("unitts.providers.omni.requests.post", post)
    request = {"reference_audio": reference, "reference_text": "Reference transcript."}

    with UniTTS(provider="glm-tts") as tts:
        assert tts.capabilities.streaming_mode == "native"
        with closing(tts.stream("Hello", **request)) as stream:
            first = next(stream)
            assert first.data == b"ab" and first.sample_rate == 24000
            response.close.assert_not_called()
            resume = True
            second, final = list(stream)
            assert second.data == b"cd" and second.start_sample == 1
            assert final.final and final.start_sample == 2
        response.close.assert_called_once()
        with closing(tts.stream("Again", **request)) as stream:
            assert next(stream).data == b"ab"
        assert response.close.call_count == 2
    assert post.call_args.kwargs["stream"]
    assert post.call_args.kwargs["json"]["stream_format"] == "audio"
    assert post.call_args.kwargs["json"]["response_format"] == "pcm"


@responses.activate
def test_glm_tts_rejects_incomplete_pcm(reference):
    responses.post(_URL, body=b"abc", content_type="audio/pcm")
    with UniTTS(provider="glm-tts") as tts:
        with closing(tts.stream("Hello", reference_audio=reference, reference_text="Sample text")) as stream:
            assert next(stream).data == b"ab"
            with pytest.raises(RuntimeError, match="incomplete sample"):
                next(stream)
