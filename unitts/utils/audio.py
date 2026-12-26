"""Small audio utilities used by providers."""

from __future__ import annotations

import io
import wave

from unitts.core.schemas import AudioChunk, TTSResponse


def wav_pcm_chunk(response: TTSResponse) -> AudioChunk:
    with wave.open(io.BytesIO(response.audio), "rb") as reader:
        if reader.getnchannels() != 1 or reader.getsampwidth() != 2:
            raise ValueError("Streaming requires mono PCM S16LE WAV audio")
        return AudioChunk(sample_rate=reader.getframerate(), data=reader.readframes(reader.getnframes()))


def float_pcm_chunk(audio, rate: int) -> AudioChunk:
    import numpy as np

    if hasattr(audio, "detach"):
        audio = audio.detach().cpu().numpy()
    audio = np.asarray(audio).squeeze()
    if audio.ndim > 1:
        raise ValueError("Streaming requires mono audio")
    audio = audio.reshape(-1)
    if not np.isfinite(audio).all():
        raise ValueError("Provider returned non-finite streaming samples")
    data = (np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes()
    return AudioChunk(sample_rate=rate, data=data)


def merge_wav_responses(responses: list[TTSResponse], pause_seconds: float = 0.0, warnings: list[str] | None = None) -> TTSResponse:
    """Merge PCM WAV responses into a single WAV response."""

    if not responses:
        return TTSResponse(audio=b"", warnings=warnings or [])

    params: wave._wave_params | None = None
    frames: list[bytes] = []
    for response in responses:
        with wave.open(io.BytesIO(response.audio), "rb") as reader:
            current = reader.getparams()
            if params is None:
                params = current
            elif current[:3] != params[:3]:
                raise ValueError("Cannot merge WAV files with different channel/sample-width/frame-rate")
            frames.append(reader.readframes(reader.getnframes()))

    assert params is not None
    pause = b"\x00" * int(params.framerate * pause_seconds) * params.nchannels * params.sampwidth
    output = io.BytesIO()
    with wave.open(output, "wb") as writer:
        writer.setparams(params)
        for index, frame in enumerate(frames):
            if index:
                writer.writeframes(pause)
            writer.writeframes(frame)
    frame_count = sum(len(frame) // (params.nchannels * params.sampwidth) for frame in frames)
    duration = frame_count / params.framerate + pause_seconds * (len(frames) - 1)
    return TTSResponse(audio=output.getvalue(), sample_rate=params.framerate, duration_seconds=duration, warnings=warnings or [])
