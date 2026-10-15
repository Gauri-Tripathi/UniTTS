"""Qwen3-TTS CustomVoice via a running vLLM-Omni server."""

from unitts.core.capabilities import Capabilities, ProviderType
from unitts.core.registry import ProviderRegistry
from unitts.core.schemas import TTSRequest
from unitts.providers.omni import OmniProvider


@ProviderRegistry.register("qwen-omni")
class QwenOmniProvider(OmniProvider):
    name = "qwen-omni"
    capabilities = Capabilities(
        provider_type=ProviderType.API,
        languages=["zh", "en", "de", "it", "pt", "es", "ja", "ko", "fr", "ru"],
        streaming=True, streaming_mode="native", supports_seed=True, output_formats=["wav"],
        notes="Qwen3-TTS CustomVoice on a separately running vLLM-Omni server.",
    )

    def _payload(self, request: TTSRequest) -> dict:
        from unitts.providers.open_weights import Qwen3TTSProvider

        if request.reference_audio or request.voice_description or request.controls:
            raise ValueError("qwen-omni supports CustomVoice named speakers only")
        if request.speed not in (None, 1.0):
            raise ValueError("qwen-omni requires speed=1")
        language = (request.language or "en").lower().split("-")[0]
        payload = {
            "input": request.text,
            "voice": request.voice or self.options.get("voice", "ryan"),
            "language": Qwen3TTSProvider._LANG_MAP.get(language, language).capitalize(),
            "task_type": "CustomVoice",
        }
        if self.options.get("model"):
            payload["model"] = self.options["model"]
        if request.seed is not None:
            payload["seed"] = request.seed
        if request.stream:
            payload["initial_codec_chunk_frames"] = int(self.options.get("initial_codec_chunk_frames", 6))
        return payload
