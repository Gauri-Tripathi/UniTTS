import sys
import threading
from contextlib import closing
from types import SimpleNamespace

import numpy as np
import pytest

from unitts import UniTTS
from unitts.providers.open_weights import Qwen3TTSProvider


class FakeTensor(np.ndarray):
    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return np.asarray(self)


class FakeTalker:
    hook = None

    def __init__(self, frames):
        self.frames = frames

    def register_forward_hook(self, hook):
        self.hook = hook
        return SimpleNamespace(remove=lambda: setattr(self, "hook", None))

    def generate(self, *, output_hidden_states=True):
        assert self.hook is not None
        assert output_hidden_states is False
        self.hook(self, (), SimpleNamespace(hidden_states=(None, None)))
        for value in self.frames:
            if isinstance(value, Exception):
                raise value
            frame = np.array([[value, 0]]).view(FakeTensor)
            self.hook(self, (), SimpleNamespace(hidden_states=(None, frame)))


class FakeTokenizer:
    device = "cpu"
    get_model_type = staticmethod(lambda: "qwen3_tts_tokenizer_12hz")
    get_output_sample_rate = staticmethod(lambda: 1000)
    get_decode_upsample_rate = staticmethod(lambda: 80)

    def __init__(self):
        self.windows = []

    def decode(self, batch):
        window = batch[0]["audio_codes"][:, 0]
        self.windows.append(window.tolist())
        return [np.repeat(window / 100, 80)], 1000


@pytest.fixture
def native_tts(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        cat=lambda tensors: np.concatenate(tensors).view(FakeTensor),
    ))

    def make(frames, *, base=False):
        talker = FakeTalker(frames)
        tokenizer = FakeTokenizer()
        core = SimpleNamespace(
            talker=talker, speech_tokenizer=tokenizer,
            tts_model_type="base" if base else "custom_voice",
            config=SimpleNamespace(talker_config=SimpleNamespace(codec_eos_token_id=99)),
        )

        class Model:
            model = core
            prompt = None

            def create_voice_clone_prompt(self, path, *, ref_text):
                assert (path, ref_text) == ("reference.wav", "Reference")
                self.prompt = [SimpleNamespace(ref_code=np.array([[15, 0], [16, 0]]).view(FakeTensor))]
                return self.prompt

            def generate_voice_clone(self, *, voice_clone_prompt, **kwargs):
                assert voice_clone_prompt is self.prompt
                self.generate_custom_voice(**kwargs)

            def generate_custom_voice(self, **kwargs):
                talker.generate()
                pytest.fail("Native generation reached the batch waveform decoder")

        tts = UniTTS(provider="qwen3-tts", device="cpu", managed=False, streaming_mode="native",
                     stream_first_frames=2, stream_emit_frames=3, stream_context_frames=2,
                     model="Qwen/Qwen3-TTS-12Hz-0.6B-Base" if base else Qwen3TTSProvider._DEFAULT_MODEL)
        tts.provider._model = Model()
        return tts, talker, tokenizer

    return make


def test_native_stream_emits_before_generation_finishes_and_keeps_sample_count(native_tts):
    resume = threading.Event()

    def frames():
        yield from [1, 2]
        if not resume.wait(3):
            raise RuntimeError("The first audio was delayed until the end")
        yield from [3, 4, 5, 6, 99, 42]

    tts, talker, tokenizer = native_tts(frames())
    with closing(tts.stream("Hello", chunk_size=256)) as stream:
        first = next(stream)
        resume.set()
        chunks = [first, *stream]
    samples = np.frombuffer(b"".join(chunk.data for chunk in chunks), dtype="<i2")
    expected = (np.repeat(np.arange(1, 7) / 100, 80) * 32767).astype("<i2")
    np.testing.assert_array_equal(samples, expected)
    assert chunks[-1].final and chunks[-1].start_sample == 480
    assert tokenizer.windows == [[1, 2], [1, 2, 3, 4, 5], [4, 5, 6]]
    assert talker.hook is None and "generate" not in vars(talker)


def test_native_stream_primes_base_with_reference_without_emitting_it(native_tts):
    tts, _, tokenizer = native_tts([1, 2, 3], base=True)
    chunks = list(tts.stream("Hello", reference_audio="reference.wav", reference_text="Reference"))
    assert chunks[-1].start_sample == 240
    assert tokenizer.windows[0] == [15, 16, 1, 2]


def test_native_stream_close_releases_backpressure_and_restores_model(native_tts):
    tts, talker, _ = native_tts([1] * 200)
    with closing(tts.stream("Hello")) as stream:
        assert next(stream).data
    assert talker.hook is None and "generate" not in vars(talker)
    assert not any(thread.name == "qwen-codec-producer" for thread in threading.enumerate())
    talker.frames = [2]
    assert list(tts.stream("Again"))[-1].start_sample == 80


def test_native_stream_propagates_failure_and_removes_hook(native_tts):
    tts, talker, _ = native_tts([1, 2, RuntimeError("inference failed")])
    with closing(tts.stream("Hello")) as stream:
        assert next(stream).data
        with pytest.raises(RuntimeError, match="inference failed"):
            next(stream)
    assert talker.hook is None and "generate" not in vars(talker)


def test_configured_mode_visible_before_managed_worker_load(tmp_path):
    with UniTTS(provider="qwen3-tts", device="cpu", cache_dir=tmp_path, streaming_mode="native") as tts:
        assert tts.capabilities.streaming_mode == "native"
        assert not tts.status()["worker_running"]
    assert Qwen3TTSProvider.capabilities.streaming_mode == "segments"
