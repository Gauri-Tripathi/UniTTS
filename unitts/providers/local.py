"""Local CPU providers."""

from __future__ import annotations

import io
import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from unitts.core.capabilities import CapabilityMatrix, ProviderType
from unitts.core.registry import ProviderRegistry
from unitts.core.schemas import TTSRequest, TTSResponse
from unitts.providers.base_http import HttpProvider


class PiperSettings(BaseModel):
    cpu_threads: int = Field(default=0, ge=0)
    sentence_pause_seconds: float = Field(default=0.0, ge=0.0, le=5.0)


@ProviderRegistry.register("piper")
class PiperProvider(HttpProvider):
    """Piper local CPU provider."""

    name = "piper"
    capabilities = CapabilityMatrix(
        provider_type=ProviderType.CPU,
        languages=["many"],
        speed=True,
        volume=True,
        multi_speaker=True,
        output_formats=["wav"],
        streaming=True, streaming_mode="segments",
    )

    def __init__(self, *, device: str = "auto", **kwargs: Any) -> None:
        super().__init__(device=device, **kwargs)
        self._voice: Any | None = None
        self._voice_name: str | None = None
        self._settings = PiperSettings.model_validate(kwargs)

    def synthesize(self, request: TTSRequest) -> TTSResponse:
        warnings = self._warnings_for(request)
        if request.output_format.value != "wav":
            warnings.append("Piper outputs wav; requested format was ignored")
        try:
            import soundfile as sf
            from piper.config import SynthesisConfig
        except Exception as exc:
            raise ImportError("Piper dependencies are unavailable. Use UniTTS(provider='piper') for managed setup; for managed=False install piper-tts==1.3.0 numpy soundfile in that environment.") from exc

        voice = self._voice_for(request)
        rate = voice.config.sample_rate
        output = io.BytesIO()
        frames = 0
        with sf.SoundFile(output, mode="w", samplerate=rate, channels=1, format="WAV", subtype="PCM_16") as writer:
            for audio in self._audio_segments(voice, request, SynthesisConfig):
                writer.write(audio)
                frames += len(audio)
        if not frames:
            raise RuntimeError("Piper produced no audio. Try text containing spoken words.")
        return TTSResponse(audio=output.getvalue(), sample_rate=rate, duration_seconds=frames / rate,
                           metadata={"provider": self.name, "voice": self._voice_name,
                                     "cpu_threads": self._settings.cpu_threads}, warnings=warnings)

    def _audio_segments(self, voice: Any, request: TTSRequest, config_type: Any):
        text = request.text or request.ssml or request.phonemes or ""
        config = config_type(
            length_scale=None if request.speed is None else 1.0 / request.speed,
            volume=1.0 if request.volume is None else request.volume,
        )
        pause_samples = round(self._settings.sentence_pause_seconds * voice.config.sample_rate)
        pause = None
        if pause_samples:
            import numpy as np

            pause = np.zeros(pause_samples, dtype=np.float32)

        has_audio = False
        for chunk in voice.synthesize(text, syn_config=config):
            if not len(chunk.audio_float_array):
                continue
            if has_audio and pause is not None:
                yield pause
            yield chunk.audio_float_array
            has_audio = True

    def _voice_for(self, request: TTSRequest):
        from piper.download_voices import download_voice
        from piper.voice import PiperVoice

        cache_dir = Path(self.options.get("model_cache", Path.home() / ".unitts" / "models" / "piper"))
        cache_dir.mkdir(parents=True, exist_ok=True)
        voice_name = request.voice or self.options.get("voice", "en_US-lessac-medium")
        model_path = cache_dir / f"{voice_name}.onnx"
        config_path = cache_dir / f"{voice_name}.onnx.json"
        if not model_path.exists() or not config_path.exists():
            download_voice(voice_name, cache_dir)
        if self._voice is None or self._voice_name != voice_name:
            if self._settings.cpu_threads:
                # Piper 1.3 constructs its own session in load(). Create the public
                # voice object with our session so the pool is local to this voice.
                import onnxruntime as ort
                from piper.config import PiperConfig

                config = PiperConfig.from_dict(json.loads(config_path.read_text(encoding="utf-8")))
                options = ort.SessionOptions()
                options.intra_op_num_threads = self._settings.cpu_threads
                options.add_session_config_entry("session.intra_op.allow_spinning", "0")
                session = ort.InferenceSession(str(model_path), sess_options=options, providers=["CPUExecutionProvider"])
                self._voice = PiperVoice(session=session, config=config)
            else:
                self._voice = PiperVoice.load(model_path, config_path=config_path)
            self._voice_name = voice_name
        return self._voice

    def stream(self, request: TTSRequest):
        from piper.config import SynthesisConfig

        from unitts.utils.audio import float_pcm_chunk

        voice = self._voice_for(request)
        for audio in self._audio_segments(voice, request, SynthesisConfig):
            yield float_pcm_chunk(audio, voice.config.sample_rate)

    def list_voices(self) -> list[dict[str, Any]]:
        try:
            from piper.download_voices import VOICES_JSON
        except ImportError as exc:
            raise ImportError("Piper is unavailable. Use UniTTS(provider='piper') for managed setup, or install piper-tts==1.3.0 in your explicit unmanaged environment.") from exc
        voices = self._get_json(VOICES_JSON, headers={})
        return [{"id": key, **value} for key, value in voices.items()]

    def cleanup(self) -> None:
        self._voice = None


@ProviderRegistry.register("espeak")
@ProviderRegistry.register("espeak-ng")
class EspeakProvider(HttpProvider):
    """eSpeak-NG subprocess provider."""

    name = "espeak"
    capabilities = CapabilityMatrix(
        provider_type=ProviderType.CPU,
        languages=["many"],
        speed=True,
        pitch=True,
        volume=True,
        output_formats=["wav"],
    )

    def synthesize(self, request: TTSRequest) -> TTSResponse:
        warnings = self._warnings_for(request)
        binary = self.options.get("binary") or shutil.which("espeak-ng") or shutil.which("espeak")
        if not binary:
            raise RuntimeError("eSpeak-NG is not installed or not on PATH")
        text = request.text or request.ssml or request.phonemes or ""
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as handle:
            output = Path(handle.name)
        cmd = [binary, "-w", str(output)]
        if request.language:
            cmd += ["-v", request.language]
        if request.speed:
            cmd += ["-s", str(int(175 * request.speed))]
        if request.pitch:
            cmd += ["-p", str(int(max(0, min(99, 50 + request.pitch * 2))))]
        if request.volume:
            cmd += ["-a", str(int(max(0, min(200, request.volume * 100))))]
        if request.word_gap:
            cmd += ["-g", str(int(request.word_gap * 100))]
        cmd.append(text)
        try:
            subprocess.run(cmd, check=True, capture_output=True, text=True)
            audio = output.read_bytes()
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f"eSpeak failed: {exc.stderr}") from exc
        finally:
            output.unlink(missing_ok=True)
        return TTSResponse(audio=audio, sample_rate=22050, metadata={"provider": self.name}, warnings=warnings)
