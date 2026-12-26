"""Base provider contracts."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from collections.abc import Iterator
from typing import Any, ClassVar
from uuid import uuid4

from pydantic import BaseModel

from unitts.core.capabilities import CapabilityMatrix
from unitts.core.schemas import AudioChunk, DialogueRequest, OutputFormat, TTSRequest, TTSResponse


def text_chunks(text: str, limit: int) -> list[str]:
    chunks = []
    while len(text) > limit:
        boundaries = list(re.finditer(r"[.!?。！？؛\n](?:\s+|(?=[^\x00-\x7f])|$)", text[:limit]))
        cut = boundaries[-1].end() if boundaries else text.rfind(" ", 0, limit) + 1
        cut = cut if cut > 0 else limit
        chunks.append(text[:cut])
        text = text[cut:]
    if text:
        chunks.append(text)
    return chunks


class BaseProvider(ABC):
    """Abstract base class for all TTS providers."""

    name: str
    capabilities: CapabilityMatrix
    controls_model: ClassVar[type[BaseModel] | None] = None
    manages_device: ClassVar[bool] = False

    def __init__(self, *, device: str = "auto", **kwargs: Any) -> None:
        self.device = device
        self.options = kwargs

    @classmethod
    def configured_capabilities(cls, options: dict[str, Any]) -> CapabilityMatrix:
        """Describe capabilities that can be selected without loading the model."""
        return cls.capabilities

    def setup(self) -> dict[str, Any]:
        """Prepare a managed environment when the provider supplies one."""
        return self.status()

    def status(self) -> dict[str, Any]:
        """Inspect configuration without loading a model or making network calls."""
        return {"provider": self.name, "managed": False, "configured_device": self.device}

    @abstractmethod
    def synthesize(self, request: TTSRequest) -> TTSResponse:
        """Generate speech audio for a request."""

    def stream(self, request: TTSRequest) -> Iterator[AudioChunk]:
        """Segmented generation for explicitly declared providers; no full-audio slicing."""
        if not self.capabilities.streaming or self.capabilities.streaming_mode != "segments":
            raise NotImplementedError(f"Streaming is not implemented by {self.name}")
        if not request.text or not request.text.strip() or request.ssml or request.phonemes:
            raise ValueError("Segmented streaming requires plain text")
        from unitts.utils.audio import wav_pcm_chunk

        for text in text_chunks(request.text, 160):
            if text.strip():
                response = self.synthesize(request.model_copy(update={"text": text, "stream": False, "output_format": OutputFormat.WAV}))
                yield wav_pcm_chunk(response)

    def synthesize_dialogue(self, request: DialogueRequest) -> TTSResponse:
        """Generate a dialogue by concatenating individual turns."""

        from unitts.utils.audio import merge_wav_responses

        responses: list[TTSResponse] = []
        warnings: list[str] = []
        for turn in request.turns:
            speaker_config = request.speaker_map.get(turn.speaker, turn.voice or turn.speaker)
            if isinstance(speaker_config, dict):
                config = dict(speaker_config)
                voice = config.pop("voice", turn.voice or turn.speaker)
                turn_request = TTSRequest(text=turn.text, voice=voice, emotion=turn.emotion, **config)
            else:
                turn_request = TTSRequest(text=turn.text, voice=speaker_config, emotion=turn.emotion)
            response = self.synthesize(turn_request)
            warnings.extend(response.warnings)
            responses.append(response)
        return merge_wav_responses(responses, pause_seconds=request.pause_between_turns, warnings=warnings)

    def list_voices(self) -> list[dict[str, Any]]:
        """Return voices known by the provider."""

        return []

    def cleanup(self) -> None:
        """Release provider resources."""
        return None


def stream_provider(provider: BaseProvider, request: TTSRequest, *, packetize: bool = True) -> Iterator[AudioChunk]:
    """One normalization boundary for SDK, managed workers, and service streaming."""
    if not provider.capabilities.streaming:
        raise ValueError(f"Streaming is not supported by {provider.name}")
    if not request.text or not request.text.strip() or request.ssml or request.phonemes:
        raise ValueError("Streaming requires plain text")
    values = request.model_dump(exclude_unset=True)
    values["stream"] = True
    if "output_format" not in request.model_fields_set:
        values["output_format"] = OutputFormat.PCM_S16LE
    if "sample_rate" not in request.model_fields_set:
        values["sample_rate"] = None
    request = TTSRequest.model_validate(values)
    if request.output_format != OutputFormat.PCM_S16LE:
        raise ValueError("Streaming outputs mono PCM S16LE; use output_format='pcm_s16le'")
    if not 256 <= request.chunk_size <= 65536:
        raise ValueError("Streaming chunk_size must be between 256 and 65536 bytes")
    if provider.capabilities.max_text_length and len(request.text or "") > provider.capabilities.max_text_length:
        raise ValueError(f"Text exceeds {provider.capabilities.max_text_length} characters")
    iterator = provider.stream(request)
    sequence, start, rate = 0, 0, None
    request_id = uuid4().hex
    size = request.chunk_size - request.chunk_size % 2
    try:
        for chunk in iterator:
            if chunk.encoding != OutputFormat.PCM_S16LE or len(chunk.data) % 2:
                raise ValueError("Provider returned invalid PCM S16LE audio")
            if rate is not None and chunk.sample_rate != rate:
                raise ValueError("Provider changed sample rate during streaming")
            rate = chunk.sample_rate
            if request.sample_rate is not None and request.sample_rate != rate:
                raise ValueError(f"Streaming uses the native {rate} Hz rate; omit sample_rate")
            packet_size = size if packetize else 65536
            for offset in range(0, len(chunk.data), packet_size):
                data = chunk.data[offset:offset + packet_size]
                yield AudioChunk(request_id=request_id, sequence=sequence, start_sample=start, sample_rate=rate, data=data)
                sequence += 1
                start += len(data) // 2
    finally:
        close = getattr(iterator, "close", None)
        if close:
            close()
    if not start or rate is None:
        raise RuntimeError("Provider produced no streaming audio")
    yield AudioChunk(request_id=request_id, sequence=sequence, start_sample=start, sample_rate=rate, data=b"", final=True)
