"""Speech transport shared by vLLM-Omni providers."""

import io
import wave
from collections.abc import Iterator

import requests

from unitts.core.schemas import AudioChunk, OutputFormat, TTSRequest, TTSResponse
from unitts.providers.base_http import HttpProvider

_SAMPLE_RATE = 24000
_DEFAULT_URL = "http://127.0.0.1:8091/v1"


class OmniProvider(HttpProvider):
    timeout = 300.0
    default_model: str | None = None

    def _payload(self, request: TTSRequest) -> dict:
        raise NotImplementedError

    def _request(self, request: TTSRequest, *, stream: bool) -> requests.Response:
        if not request.text or not request.text.strip() or request.ssml or request.phonemes:
            raise ValueError(f"{self.name} requires plain text")
        if request.sample_rate not in (None, _SAMPLE_RATE):
            raise ValueError(f"{self.name} uses a native 24000 Hz sample rate")
        key = self.options.get("api_key")
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        payload = self._payload(request)
        payload.update(stream=stream, response_format="pcm" if stream else "wav")
        if stream:
            payload["stream_format"] = "audio"
        base_url = str(self.options.get("base_url", _DEFAULT_URL)).rstrip("/")
        return requests.post(
            f"{base_url}/audio/speech",
            headers=headers,
            json=payload,
            stream=stream,
            timeout=self.timeout,
            allow_redirects=False,
        )

    def synthesize(self, request: TTSRequest) -> TTSResponse:
        if request.output_format != OutputFormat.WAV:
            raise ValueError(f"{self.name} batch synthesis outputs WAV")
        with self._request(request, stream=False) as response:
            self._check_response(response)
            audio = response.content
            try:
                with wave.open(io.BytesIO(audio)) as reader:
                    rate, frames = reader.getframerate(), reader.getnframes()
                    if (rate, reader.getnchannels(), reader.getsampwidth()) != (_SAMPLE_RATE, 1, 2):
                        raise RuntimeError(f"{self.name} returned WAV outside its 24 kHz mono PCM S16LE contract")
                    if not frames or len(reader.readframes(frames)) != frames * 2:
                        raise RuntimeError(f"{self.name} returned an empty or incomplete WAV")
            except (wave.Error, EOFError) as exc:
                raise RuntimeError(f"{self.name} returned invalid WAV audio") from exc
            warnings = self._warnings_for(request)
            if response.headers.get("X-Audio-Truncated", "").lower() == "true":
                warnings.append(f"{self.name} stopped at the server's generation token limit")
        return TTSResponse(
            audio=audio,
            sample_rate=rate,
            duration_seconds=frames / rate,
            metadata={"provider": self.name, "model": self.options.get("model", self.default_model)},
            warnings=warnings,
        )

    def stream(self, request: TTSRequest) -> Iterator[AudioChunk]:
        with self._request(request, stream=True) as response:
            self._check_response(response)
            media_type = response.headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
            if media_type not in {"audio/pcm", "application/octet-stream"}:
                raise RuntimeError(f"{self.name} server did not return raw PCM audio")
            rate = response.headers.get("X-Audio-Sample-Rate", str(_SAMPLE_RATE))
            channels = response.headers.get("X-Audio-Channels", "1")
            if (rate, channels) != (str(_SAMPLE_RATE), "1"):
                raise RuntimeError(f"{self.name} server did not return 24 kHz mono PCM")
            remaining = b""
            for block in response.iter_content(chunk_size=request.chunk_size):
                data = remaining + block
                boundary = len(data) - len(data) % 2
                if boundary:
                    yield AudioChunk(data=data[:boundary], sample_rate=_SAMPLE_RATE)
                remaining = data[boundary:]
            if remaining:
                raise RuntimeError(f"{self.name} PCM stream ended with an incomplete sample")
