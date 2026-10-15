"""Opt-in client for GLM-TTS's streaming DiT flow-matching deployment."""

from __future__ import annotations

import base64

from unitts.core.capabilities import Capabilities, ProviderType
from unitts.core.registry import ProviderRegistry
from unitts.core.schemas import TTSRequest
from unitts.providers.omni import OmniProvider


@ProviderRegistry.register("glm-tts")
class GLMTTSProvider(OmniProvider):
    """Use a separately deployed GLM-TTS model over vLLM-Omni's speech API."""

    name = "glm-tts"
    default_model = "zai-org/GLM-TTS"
    capabilities = Capabilities(
        provider_type=ProviderType.API,
        languages=["zh", "en"],
        voices=False,
        voice_cloning=True,
        streaming=True,
        streaming_mode="native",
        output_formats=["wav"],
        notes="Experimental GLM-TTS/vLLM-Omni. Requires a WAV reference and its transcript.",
    )

    def _payload(self, request: TTSRequest) -> dict:
        if len(request.reference_audio) != 1 or not (request.reference_text or "").strip():
            raise ValueError("GLM-TTS requires one reference_audio WAV file and its reference_text transcript")
        reference = request.reference_audio[0].expanduser()
        if reference.suffix.lower() != ".wav" or not reference.is_file():
            raise ValueError("GLM-TTS reference_audio must be an existing WAV file")
        audio = reference.read_bytes()
        if not audio:
            raise ValueError("GLM-TTS reference_audio is empty")
        return {
            "model": self.options.get("model", self.default_model),
            "input": request.text,
            "ref_audio": "data:audio/wav;base64," + base64.b64encode(audio).decode("ascii"),
            "ref_text": request.reference_text,
        }
