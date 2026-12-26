"""Model worker bootstrapped by absolute path in an isolated interpreter."""

from __future__ import annotations

import argparse
import asyncio
import base64
import builtins
import importlib
import json
import os
import sys
from pathlib import Path
from typing import Any


def preflight(provider: str, device: str) -> dict[str, Any]:
    from unitts.managed.profiles import PROFILES

    if sys.version_info[:2] != (3, 11):
        raise RuntimeError("Managed models require Python 3.11; rerun setup")
    profile = PROFILES[provider]
    for module in profile.imports:
        importlib.import_module(module)
    if provider != "espeak":
        importlib.import_module("soundfile")
    resolved = device
    if profile.backend:
        import torch

        if device == "auto":
            resolved = "cpu" if profile.backend == "cpu" else "cuda"
            if resolved == "cuda" and not torch.cuda.is_available() and torch.backends.mps.is_available():
                resolved = "mps"
        if resolved == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable in the model environment. In Colab choose Runtime > Change runtime type > GPU. Use device='cpu' explicitly for CPU inference.")
        if resolved == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("MPS is unavailable in the model environment")
    else:
        if device not in {"auto", "cpu"}:
            raise ValueError(f"{provider} supports CPU execution only")
        resolved = "cpu"
    return {"device": resolved, "python": sys.executable, "imports": "ok"}


async def serve(provider: str) -> None:
    from unitts.core.provider import stream_provider
    from unitts.core.registry import ProviderRegistry
    from unitts.core.schemas import TTSRequest
    from unitts.workers.protocol import serve as serve_protocol

    engine = None
    stream = None

    def dispatch(message: dict[str, Any]) -> dict[str, Any]:
        nonlocal engine, stream
        if message["operation"] == "load":
            options = message.get("options", {})
            cache = str(Path(options["model_cache"]).resolve())
            Path(cache).mkdir(parents=True, exist_ok=True)
            os.environ["HF_HOME"] = str(Path(cache) / "huggingface")
            os.environ["TTS_HOME"] = cache
            if options.pop("accept_model_license", False) is True:
                os.environ["COQUI_TOS_AGREED"] = "1"
            info = preflight(provider, message["device"])
            engine = ProviderRegistry.get(provider)(device=info["device"], **options)
            return info
        if engine is None:
            raise RuntimeError("Provider has not been loaded")
        if message["operation"] == "stream_start":
            if stream is not None:
                raise RuntimeError("A stream is already active")
            # The caller splits these chunks for its playback transport.
            stream = stream_provider(engine, TTSRequest.model_validate(message["request"]), packetize=False)
            return {"started": True}
        if message["operation"] == "stream_next":
            if stream is None:
                raise RuntimeError("No active stream")
            try:
                chunk = next(stream)
            except StopIteration:
                stream = None
                return {"done": True}
            return {**chunk.model_dump(exclude={"data"}, mode="json"), "audio_base64": base64.b64encode(chunk.data).decode("ascii")}
        if message["operation"] == "stream_close":
            if stream is not None:
                stream.close()
                stream = None
            return {"closed": True}
        if stream is not None:
            raise RuntimeError("Close the active stream before generating another request")
        if message["operation"] == "generate":
            def no_interactive_input(prompt: str = "") -> str:
                raise RuntimeError(f"The model requested interactive input: {prompt}. For XTTS, review its upstream model license, then pass accept_model_license=True to UniTTS if you accept it.")

            original_input = builtins.input
            builtins.input = no_interactive_input
            try:
                result = engine.synthesize(TTSRequest.model_validate(message["request"]))
            finally:
                builtins.input = original_input
            return {**result.model_dump(exclude={"audio"}, mode="json"), "audio_base64": base64.b64encode(result.audio).decode("ascii")}
        if message["operation"] == "voices":
            return {"voices": engine.list_voices()}
        raise ValueError(f"Unknown operation: {message['operation']}")

    try:
        await serve_protocol(dispatch, stop_on_error=True)
    finally:
        if stream is not None:
            stream.close()
        if engine is not None:
            engine.cleanup()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--package-root", required=True)
    parser.add_argument("--provider", required=True)
    parser.add_argument("--check")
    args = parser.parse_args()
    sys.path.insert(0, str(Path(args.package_root).resolve()))
    if args.check:
        print(json.dumps(preflight(args.provider, args.check)))
    else:
        asyncio.run(serve(args.provider))


if __name__ == "__main__":
    main()
