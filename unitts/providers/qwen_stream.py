"""Opt-in codec streaming for the Qwen3-TTS 12 Hz Talker."""

from __future__ import annotations

import queue
import threading
from contextlib import nullcontext

from unitts.utils.audio import float_pcm_chunk


class _GenerationFinished(Exception):
    """Return from Qwen's batch wrapper before its whole-utterance decode."""


def stream_qwen(model, request, generate, settings):
    import numpy as np
    import torch

    core = getattr(model, "model", None)
    talker = getattr(core, "talker", None)
    tokenizer = getattr(core, "speech_tokenizer", None)
    if (
        not callable(getattr(talker, "register_forward_hook", None))
        or not callable(getattr(tokenizer, "get_model_type", None))
        or tokenizer.get_model_type() != "qwen3_tts_tokenizer_12hz"
    ):
        raise ValueError("Native streaming requires the Qwen3-TTS 12 Hz model; use streaming_mode='segments' for other wrappers")
    rate = tokenizer.get_output_sample_rate()
    frame_samples = tokenizer.get_decode_upsample_rate()
    if request.sample_rate is not None and request.sample_rate != rate:
        raise ValueError(f"Streaming uses the native {rate} Hz rate; omit sample_rate")
    eos = core.config.talker_config.codec_eos_token_id
    history = None
    generation_options = {}
    if request.reference_audio and getattr(core, "tts_model_type", None) == "base":
        prompt = model.create_voice_clone_prompt(str(request.reference_audio[0]), ref_text=request.reference_text)
        generation_options["voice_clone_prompt"] = prompt
        if prompt[0].ref_code is not None:
            history = prompt[0].ref_code[-settings.stream_context_frames:].detach().cpu().numpy()

    # Keep ordering and backpressure with a single queued packet. Move codes off
    # the producer's device once per packet, where EOS can be checked without a
    # per-frame CUDA synchronization.
    packets = queue.Queue(maxsize=1)
    cancelled = threading.Event()

    def publish(item):
        while not cancelled.is_set():
            try:
                packets.put(item, timeout=0.05)
                return
            except queue.Full:
                pass

    def produce():
        frames = []
        emit_frames = settings.stream_first_frames
        reached_eos = False

        def flush():
            nonlocal reached_eos
            if not frames or reached_eos or cancelled.is_set():
                return
            codes = torch.cat(frames).detach().cpu().numpy()
            frames.clear()
            end = np.flatnonzero(codes[:, 0] == eos)
            if end.size:
                codes = codes[:end[0]]
                reached_eos = True
            if len(codes):
                publish(codes)

        def on_frame(_talker, _inputs, output):
            nonlocal emit_frames
            if cancelled.is_set():
                raise _GenerationFinished
            if reached_eos:
                return
            frame = output.hidden_states[-1]
            if frame is None:  # Prefill does not produce a codec frame.
                return
            if frame.ndim != 2 or frame.shape[0] != 1:
                raise RuntimeError("Unexpected Qwen Talker codec frame shape")
            frames.append(frame)
            if len(frames) == emit_frames:
                flush()
                emit_frames = settings.stream_emit_frames

        original_generate = talker.generate
        had_override = "generate" in vars(talker)

        def generate_frames(*args, **kwargs):
            # The hook receives the codec IDs directly, so Transformers need not
            # retain hidden states for every generation step.
            kwargs["output_hidden_states"] = False
            hook = talker.register_forward_hook(on_frame)
            try:
                original_generate(*args, **kwargs)
            finally:
                hook.remove()
            raise _GenerationFinished

        try:
            talker.generate = generate_frames
            try:
                generate(request, **generation_options)
            except _GenerationFinished:
                flush()
            else:
                raise RuntimeError("Qwen did not run the expected Talker generation path")
            finally:
                if had_override:
                    talker.generate = original_generate
                else:
                    del talker.generate
        except BaseException as exc:
            publish(exc)
        finally:
            publish(None)

    # CUDA can overlap independent decoder and Talker work. CPU/MPS use their
    # normal execution context. Both paths exchange only host-side codec IDs.
    decoder_stream = None
    if str(tokenizer.device).startswith("cuda"):
        decoder_stream = torch.cuda.Stream(device=tokenizer.device)
        decoder_stream.wait_stream(torch.cuda.current_stream(tokenizer.device))
    tail = None
    overlap = min(frame_samples, int(rate * 0.016))
    producer = threading.Thread(target=produce, name="qwen-codec-producer")
    producer.start()
    try:
        while (packet := packets.get()) is not None:
            if isinstance(packet, BaseException):
                raise packet

            left_samples = 0 if history is None else len(history) * frame_samples
            window = packet if history is None else np.concatenate((history, packet))
            context = torch.cuda.stream(decoder_stream) if decoder_stream is not None else nullcontext()
            with context:
                (audio,), decoded_rate = tokenizer.decode([{"audio_codes": window}])
            if decoded_rate != rate or len(audio) != len(window) * frame_samples:
                raise RuntimeError("Unexpected Qwen tokenizer sample rate or output length")
            history = window[-settings.stream_context_frames:].copy()

            audio = audio[left_samples - (0 if tail is None else len(tail)):]
            if tail is not None:
                weight = np.linspace(0, 1, len(tail), dtype=np.float32)
                audio[:len(tail)] = tail * (1 - weight) + audio[:len(tail)] * weight
            if overlap:
                audio, tail = audio[:-overlap], audio[-overlap:].copy()
            if len(audio):
                yield float_pcm_chunk(audio, rate)
        if tail is not None:
            yield float_pcm_chunk(tail, rate)
    finally:
        cancelled.set()
        producer.join()
