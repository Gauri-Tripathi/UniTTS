"""Isolation and installation contract tests; real setup is explicitly opt-in."""

import base64
import io
import json
import os
import sys
import wave
from contextlib import closing
from pathlib import Path
from unittest.mock import Mock

import pytest
from click.testing import CliRunner

from unitts import UniTTS
from unitts.cli import main
from unitts.managed.environment import ProviderEnvironment
from unitts.managed.process import WorkerProcess, child_environment
from unitts.managed.profiles import PROFILES
from unitts.managed.provider import ManagedProvider


@pytest.mark.parametrize("provider", [*PROFILES, "qwen-tts", "f5", "xtts", "espeak-ng"])
def test_default_local_provider_never_probes_host_torch(provider, tmp_path, monkeypatch):
    monkeypatch.setattr("unitts.core.engine.provider_options", lambda provider, options: options)
    monkeypatch.setattr("unitts.core.engine.resolve_device", Mock(side_effect=AssertionError("host Torch touched")))
    with UniTTS(provider=provider, cache_dir=tmp_path) as tts:
        assert isinstance(tts.provider, ManagedProvider)
        assert tts.status()["managed"]
        assert not tts.status()["installed"]
    assert not list(tmp_path.iterdir())


def test_explicit_unmanaged_mode_remains_available(monkeypatch):
    monkeypatch.setattr("unitts.core.engine.provider_options", lambda provider, options: options)
    with UniTTS(provider="qwen3-tts", device="cpu", managed="false") as tts:
        assert not isinstance(tts.provider, ManagedProvider)


def test_child_environment_excludes_conda_and_host_python_library_paths(tmp_path, monkeypatch):
    conda = tmp_path / "conda"
    system = str(tmp_path / "system")
    monkeypatch.setenv("CONDA_PREFIX", str(conda))
    monkeypatch.setenv("PATH", os.pathsep.join([str(conda / "bin"), system]))
    monkeypatch.setenv("LD_LIBRARY_PATH", os.pathsep.join([str(conda / "lib"), str(tmp_path / "site-packages/nvidia/lib"), system]))
    result = child_environment()
    assert "CONDA_PREFIX" not in result
    assert result["PATH"] == result["LD_LIBRARY_PATH"] == system


@pytest.mark.parametrize("provider", PROFILES)
def test_doctor_supports_every_local_profile_without_installing(provider, tmp_path, monkeypatch):
    monkeypatch.setattr(ProviderEnvironment, "ensure", Mock(side_effect=AssertionError("installation attempted")))
    result = CliRunner().invoke(main, ["doctor", provider, "--cache-dir", str(tmp_path)])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["managed"]


@pytest.mark.parametrize("provider", PROFILES)
def test_all_linux_recipes_have_frozen_transitive_dependencies(provider):
    environment = ProviderEnvironment(provider)
    assert environment.lock.is_file()
    text = environment.lock.read_text()
    assert "pydantic==" in text
    for line in text.splitlines():
        assert not line or line.startswith(("#", "--")) or "==" in line or " @ " in line


def test_installer_targets_only_its_python_and_marks_success_after_preflight(tmp_path, monkeypatch):
    environment = ProviderEnvironment("piper", tmp_path)
    commands = []
    monkeypatch.setattr(environment, "ensure_system", Mock())
    monkeypatch.setattr("unitts.managed.environment.uv_command", lambda: ["uv"])

    def run(command, **kwargs):
        commands.append(command)
        if "venv" in command:
            environment.python.parent.mkdir(parents=True)
            environment.python.touch()

    monkeypatch.setattr(environment, "_run", run)
    assert environment.ensure(device="cpu", timeout=30)["installed"]
    sync = next(c for c in commands if "sync" in c)
    assert sync[sync.index("--python") + 1] == str(environment.python)
    assert "--no-sources" in sync  # Upstream uv configuration must not replace our chosen Torch backend.
    assert commands[-1] == environment.command("--check", "cpu")
    commands.clear()
    environment.ensure(device="cpu", timeout=30)
    assert commands == [environment.command("--check", "cpu")]


def test_broken_environment_is_not_marked_reusable(tmp_path, monkeypatch):
    environment = ProviderEnvironment("piper", tmp_path)
    monkeypatch.setattr(environment, "ensure_system", Mock())
    monkeypatch.setattr(environment, "_install", Mock())
    monkeypatch.setattr(environment, "_run", Mock(side_effect=RuntimeError("incompatible import")))
    with pytest.raises(RuntimeError, match="incompatible import"):
        environment.ensure(device="cpu", timeout=30)
    assert not environment.marker.exists()


def test_auto_install_false_has_no_installation_side_effects(tmp_path, monkeypatch):
    environment = ProviderEnvironment("piper", tmp_path)
    system = Mock(side_effect=AssertionError("system packages touched"))
    monkeypatch.setattr(environment, "ensure_system", system)
    with pytest.raises(RuntimeError, match="unitts setup piper"):
        environment.ensure(device="cpu", timeout=30, install=False)
    assert not list(tmp_path.iterdir())


def test_colab_system_dependencies_are_installed_by_the_shared_installer(tmp_path, monkeypatch):
    environment = ProviderEnvironment("piper", tmp_path)
    monkeypatch.setattr("unitts.managed.environment.sys.platform", "linux")
    monkeypatch.setenv("COLAB_RELEASE_TAG", "test")
    monkeypatch.setattr("unitts.managed.environment.os.geteuid", lambda: 0, raising=False)
    monkeypatch.setattr("unitts.managed.environment.shutil.which", lambda name: None)
    monkeypatch.setattr("unitts.managed.environment.ctypes.util.find_library", lambda name: "present")
    run = Mock()
    monkeypatch.setattr(environment, "_run", run)
    environment.ensure_system(("ffmpeg",), timeout=30)
    assert run.call_args_list[0].args[0] == ["apt-get", "update", "-qq"]
    assert run.call_args_list[1].args[0][-1] == "ffmpeg"
    run.reset_mock()
    with pytest.raises(RuntimeError, match="needs system programs"):
        environment.ensure_system(("ffmpeg",), timeout=30, install=False)
    run.assert_not_called()


def test_same_worker_reused_and_reference_paths_are_absolute(tmp_path, monkeypatch):
    reference = tmp_path / "reference.wav"
    reference.touch()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(ProviderEnvironment, "ensure", Mock(return_value={"installed": True}))
    worker = Mock()
    worker.call.side_effect = [
        {"device": "cuda", "python": "isolated"},
        {"audio_base64": base64.b64encode(b"wav").decode(), "sample_rate": 24000},
        {"audio_base64": base64.b64encode(b"wav").decode(), "sample_rate": 24000},
    ]
    factory = Mock(return_value=worker)
    monkeypatch.setattr("unitts.managed.provider.WorkerProcess", factory)
    with UniTTS(provider="qwen-tts", cache_dir=tmp_path) as tts:
        for _ in range(2):
            result = tts.synthesize("hello", reference_audio="reference.wav")
            assert result.metadata["managed"] and result.metadata["device"] == "cuda"
        assert factory.call_count == 1
        request = worker.call.call_args.args[0]["request"]
        assert request["reference_audio"] == [str(reference)]
        assert "temperature" not in request  # Keep explicit-versus-default controls intact.
    worker.close.assert_called_once()


def test_provider_worker_executes_sdk_code_and_reuses_state(tmp_path):
    root = Path(__file__).resolve().parents[1]
    script = (
        "import sys, asyncio, io, wave\n"
        f"sys.path.insert(0, {str(root)!r})\n"
        "from unitts.workers import provider\n"
        "from unitts.core.registry import ProviderRegistry\n"
        "from unitts.core.schemas import TTSResponse\n"
        "import unitts.providers\n"
        "provider.preflight = lambda name, device: {'device':'cpu'}\n"
        "class Fake:\n"
        " def __init__(self, **kwargs): self.calls = 0\n"
        " def synthesize(self, request):\n"
        "  self.calls += 1\n"
        "  print('model log on stdout')\n"
        "  return TTSResponse(audio=b'wave', metadata={'calls':self.calls})\n"
        " def cleanup(self): pass\n"
        "ProviderRegistry._providers['piper'] = Fake\n"
        "asyncio.run(provider.serve('piper'))\n"
    )
    worker = WorkerProcess([sys.executable, "-I", "-c", script], cwd=tmp_path, log_path=tmp_path / "worker.log")
    try:
        worker.call({"operation": "load", "device": "cpu", "options": {"model_cache": str(tmp_path)}}, timeout=10)
        for count in (1, 2):
            response = worker.call({"operation": "generate", "request": {"text": "hello"}}, timeout=10)
            assert response["metadata"]["calls"] == count
            assert base64.b64decode(response["audio_base64"]) == b"wave"
    finally:
        worker.close()


@pytest.mark.integration
@pytest.mark.skipif(os.environ.get("UNITTS_TEST_MANAGED_SETUP") != "1", reason="Downloads and real managed inference are opt-in")
def test_real_fresh_managed_provider():
    provider = os.environ.get("UNITTS_TEST_PROVIDER", "piper")
    kwargs = {}
    if os.environ.get("UNITTS_TEST_REFERENCE"):
        kwargs["reference_audio"] = os.environ["UNITTS_TEST_REFERENCE"]
        kwargs["reference_text"] = os.environ.get("UNITTS_TEST_REFERENCE_TEXT")
    with UniTTS(provider=provider, device=os.environ.get("UNITTS_TEST_DEVICE", "cpu")) as tts:
        tts.setup()
        result = tts.synthesize("Hello from a fresh managed environment.", **kwargs)
        with wave.open(io.BytesIO(result.audio)) as wav:
            assert wav.getnframes() > 0
        assert result.metadata["managed"]
        if tts.capabilities.streaming:
            with closing(tts.stream("First sentence.\nSecond sentence.", **kwargs)) as chunks:
                first = next(chunks)
                assert first.data and not first.final
                remaining = list(chunks)
                assert remaining[-1].final
            with closing(tts.stream("Stop after the first chunk.", **kwargs)) as chunks:
                assert next(chunks).data
            assert tts.status()["worker_running"]
