"""CPU service adapter using the same managed Piper provider as the SDK."""

from unitts.contracts import EngineManifest, EngineStatus, LicenseInfo
from unitts.contracts.models import HardwareRequirements
from unitts.engine_sdk.provider import ProviderEngine
from unitts.providers.local import PiperProvider


class PiperEngine(ProviderEngine):
    provider_class = PiperProvider

    @classmethod
    def manifest(cls) -> EngineManifest:
        return EngineManifest(
            engine_id="piper", family="Piper", engine_version="0.1.0",
            protocol_versions=["1.0"], status=EngineStatus.EXPERIMENTAL,
            entrypoint="unitts.engines.piper:PiperEngine", upstream_code="https://github.com/OHF-Voice/piper1-gpl",
            checkpoints=["rhasspy/piper-voices"],
            capabilities=PiperProvider.capabilities.model_copy(deep=True),
            hardware=HardwareRequirements(accelerator="cpu"),
            license=LicenseInfo(code="GPL-3.0 (verify upstream)", weights="voice-specific; verify", commercial_use="verify"),
            limitations=["Streaming emits generated speech segments", "Voice licenses vary"],
        )
