import io
import json
import wave

import pytest
import responses

from unitts import UniTTS

URL = "http://127.0.0.1:8091/v1/audio/speech"


@responses.activate
def test_omni_stream_and_batch():
    stream = responses.post(URL, body=b"ab" * 2500, content_type="audio/pcm")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as writer:
        writer.setparams((1, 2, 24000, 0, "NONE", ""))
        writer.writeframes(b"cd" * 2400)
    batch = responses.post(URL, body=buf.getvalue(), content_type="audio/wav")
    with UniTTS("qwen-omni", api_key="test") as tts:
        chunks = list(tts.stream("hello", seed=0, language="de-DE"))
        assert chunks[-1].final and chunks[-1].start_sample == 2500
        assert b"".join(c.data for c in chunks) == b"ab" * 2500
        req = stream.calls[0].request
        assert req.headers["Authorization"] == "Bearer test"
        assert json.loads(req.body) == dict(
            input="hello", language="German", voice="ryan", seed=0, task_type="CustomVoice",
            initial_codec_chunk_frames=6, stream=True, stream_format="audio", response_format="pcm",
        )
        result = tts.synthesize("hello")
        assert result.duration_seconds == 0.1 and result.audio == buf.getvalue()
        assert result.metadata["provider"] == "qwen-omni"
        assert "initial_codec_chunk_frames" not in json.loads(batch.calls[0].request.body)


@responses.activate
def test_omni_rejects_invalid_requests_and_audio():
    with UniTTS("qwen-omni", model="custom", initial_codec_chunk_frames=1) as tts:
        for options in ({"speed": 2}, {"reference_audio": "test.wav"}, {"sample_rate": 8000}):
            with pytest.raises(ValueError):
                list(tts.stream("hello", **options))
        assert not responses.calls
        responses.post(URL, body=b"bad", content_type="application/json")
        with pytest.raises(RuntimeError, match="raw PCM"):
            list(tts.stream("hello"))
        payload = json.loads(responses.calls[0].request.body)
        assert payload["initial_codec_chunk_frames"] == 1 and payload["model"] == "custom"
