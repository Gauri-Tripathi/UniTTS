"""Versioned installation recipes. Model packages never enter the caller's Python.

Upstream metadata: QwenLM/Qwen3-TTS, SWivid/F5-TTS, nari-labs/dia,
idiap/coqui-ai-TTS, hexgrad/kokoro and OHF-Voice/piper1-gpl.
The adjacent lockfiles freeze Linux/Colab transitive dependencies.
"""

from dataclasses import dataclass

CORE = ("click>=8.1,<9", "pydantic>=2.6,<3", "PyYAML>=6,<7", "requests>=2.31,<3")
PCM = ("numpy==2.2.6", "soundfile==0.13.1")
AUDIO = PCM + ("librosa==0.11.0",)
TORCH = ("torch==2.6.0", "torchaudio==2.6.0")
DIA_REVISION = "876125e461a03b157ec905b0fe8b57a0f8b9e7a0"


@dataclass(frozen=True)
class Profile:
    packages: tuple[str, ...]
    imports: tuple[str, ...]
    backend: str | None = None
    binaries: tuple[str, ...] = ()


PROFILES = {
    "piper": Profile(CORE + PCM + ("piper-tts==1.3.0",), ("piper.voice", "piper.config")),
    "kokoro": Profile(CORE + AUDIO + TORCH + ("kokoro==0.9.4", "transformers==4.57.3",
                      "en-core-web-sm @ https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl"),
                      ("kokoro",), "cpu", ("espeak-ng",)),
    "qwen3-tts": Profile(CORE + AUDIO + TORCH + ("qwen-tts==0.1.1",),
                         ("qwen_tts",), "cu124", ("ffmpeg", "sox")),
    "f5-tts": Profile(CORE + AUDIO + TORCH + ("f5-tts==1.1.10", "transformers==4.57.3", "torchcodec==0.2.1", "datasets==3.6.0"),
                       ("f5_tts.api",), "cu124", ("ffmpeg",)),
    "dia": Profile(CORE + AUDIO + TORCH + (f"nari-tts @ git+https://github.com/nari-labs/dia.git@{DIA_REVISION}",),
                   ("dia.model",), "cu126", ("ffmpeg",)),
    "xtts-v2": Profile(CORE + AUDIO + TORCH + ("coqui-tts==0.27.2", "transformers==4.55.4"),
                        ("TTS.api",), "cu124", ("ffmpeg",)),
    "espeak": Profile(CORE, ("shutil",), binaries=("espeak-ng",)),
}
