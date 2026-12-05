import pytest

from backend.voice.speech import (
    AdaptiveNoiseGate,
    VoskSpeech,
    _vosk_result,
    build_domain_grammar,
    denoise_pcm,
    find_vosk_model,
)


def test_adaptive_noise_gate_blocks_ambient_and_passes_speech():
    import struct

    gate = AdaptiveNoiseGate(min_rms=180.0, snr_multiplier=2.0, hangover_chunks=2)
    quiet = struct.pack("<100h", *([80, -80] * 50))
    loud = struct.pack("<100h", *([1200, -1200] * 50))

    assert gate.allow(quiet) is False
    assert gate.allow(loud) is True
    # Hangover keeps gate open briefly after speech stops, then closes again
    assert gate.allow(quiet) is True
    assert gate.allow(quiet) is True
    assert gate.allow(quiet) is False

    cleaned = denoise_pcm(loud)
    assert len(cleaned) == len(loud)


def test_domain_grammar_and_unk_filtering():
    import json

    grammar = build_domain_grammar()
    phrases = set(json.loads(grammar))
    assert "valkyrie" in phrases
    assert "skeleton army" in phrases
    assert "dart goblin" in phrases
    assert "left bridge" in phrases
    assert "more left" in phrases
    assert "e three" in phrases
    assert "echo three" in phrases
    assert "[unk]" in phrases

    text, conf = _vosk_result({
        "text": "[unk] valkyrie [unk] middle",
        "result": [
            {"word": "[unk]", "conf": 0.2},
            {"word": "valkyrie", "conf": 0.9},
            {"word": "[unk]", "conf": 0.1},
            {"word": "middle", "conf": 0.8},
        ],
    })
    assert text == "valkyrie middle"
    assert conf == pytest.approx(0.85)


def test_continuous_fast_finalization_waits_for_continuation_tails(monkeypatch):
    import sys
    from types import SimpleNamespace

    partials = iter(["knight left", "knight left", "valkyrie e three", *(["valkyrie e three"] * 6)])
    events = []

    class FakeRecognizer:
        def SetWords(self, _):
            pass

        def AcceptWaveform(self, _):
            return False

        def PartialResult(self):
            return f'{{"partial": "{next(partials, "")}"}}'

        def Reset(self):
            pass

    monkeypatch.setitem(sys.modules, "vosk", SimpleNamespace(KaldiRecognizer=lambda *_: FakeRecognizer()))
    monkeypatch.setattr(VoskSpeech, "_get_model", lambda *_: object())

    speech = VoskSpeech()
    speech._ptt = False
    recognize = speech._recognizer(None, 16000, lambda *args: events.append(args))

    # Ambiguous tail ("left" could become "left bridge") must not finalize prematurely
    recognize(b"\x01\x00" * 160)
    recognize(b"\x01\x00" * 160)
    assert all(not ev[1] for ev in events)

    # Complete command ("valkyrie e three") emits partial then finalizes after 5 stable chunks
    for _ in range(6):
        recognize(b"\x01\x00" * 160)
    finals = [ev for ev in events if ev[1]]
    assert len(finals) == 1
    assert finals[0][0] == "valkyrie e three"


def test_find_vosk_model_returns_none_when_missing(tmp_path, monkeypatch):
    monkeypatch.delenv("VOSK_MODEL", raising=False)
    monkeypatch.setattr("backend.voice.speech.MODELS_DIR", tmp_path)
    assert find_vosk_model() is None


def test_find_vosk_model_discovers_valid_directory(tmp_path, monkeypatch):
    monkeypatch.delenv("VOSK_MODEL", raising=False)
    model_dir = tmp_path / "vosk-model-small-en-us-0.15"
    (model_dir / "am").mkdir(parents=True)
    (model_dir / "am" / "final.mdl").write_bytes(b"stub")
    monkeypatch.setattr("backend.voice.speech.MODELS_DIR", tmp_path)

    assert find_vosk_model() == str(model_dir)


def test_vosk_speech_raises_clear_error_without_model(tmp_path, monkeypatch):
    monkeypatch.delenv("VOSK_MODEL", raising=False)
    monkeypatch.setattr("backend.voice.speech.MODELS_DIR", tmp_path)
    speech = VoskSpeech()
    assert speech.listening is False
    with pytest.raises(ValueError, match="No Vosk model found"):
        speech.transcribe(b"\x00\x00" * 1600)


def test_resample_16k_converts_hardware_44100_pcm():
    import numpy as np
    from backend.voice.speech import _resample_16k

    t = np.arange(4410, dtype=np.float32) / 44100.0
    sine = (np.sin(2 * np.pi * 440.0 * t) * 8000).astype("<i2").tobytes()
    out = _resample_16k(sine, 44100)
    assert len(out) == 3200  # 0.1s * 16000 samples * 2 bytes
    assert _resample_16k(out, 16000) == out


def test_continuous_noise_gate_flushes_trailing_silence_and_ptt_starts_active(monkeypatch):
    import asyncio
    import struct
    import sys
    import threading
    from types import SimpleNamespace

    callbacks = {}
    started = threading.Event()
    chunks = []

    class Stream:
        def __init__(self, **opts):
            callbacks.update(opts)

        def __enter__(self):
            started.set()
            return self

        def __exit__(self, *_):
            pass

    class FakeRec:
        def SetWords(self, _):
            pass

        def Reset(self):
            pass

        def AcceptWaveform(self, data):
            chunks.append(data)
            return False

        def PartialResult(self):
            return '{"partial": ""}'

        def FinalResult(self):
            return '{"text": "knight e three", "result": [{"word": "knight", "conf": 0.9}, {"word": "e", "conf": 0.9}, {"word": "three", "conf": 0.9}]}'

    monkeypatch.setitem(sys.modules, "sounddevice", SimpleNamespace(
        query_devices=lambda *_: {"default_samplerate": 16000}, RawInputStream=Stream,
    ))
    monkeypatch.setitem(sys.modules, "vosk", SimpleNamespace(KaldiRecognizer=lambda *_: FakeRec()))
    monkeypatch.setattr(VoskSpeech, "_get_model", lambda *_: object())

    async def exercise():
        speech = VoskSpeech()
        events = asyncio.Queue()
        # Continuous noise-gate must flush trailing silence chunks after speech ends
        speech.listen(None, None, lambda *ev: events.put_nowait(ev), pytest.fail, mode="continuous")
        assert await asyncio.to_thread(started.wait, 1)
        cb = callbacks["callback"]
        loud = struct.pack("<160h", *([1500, -1500] * 80))
        quiet = struct.pack("<160h", *([0] * 160))
        cb(loud, 0, None, None)
        speech.noise_gate._hangover = 0
        cb(quiet, 0, None, None)
        cb(quiet, 0, None, None)
        await asyncio.sleep(0.05)
        speech.stop()
        await asyncio.to_thread(speech.thread.join, 1)
        assert len(chunks) >= 3

        # Atomic PTT start with active=True immediately captures without a second RPC
        started.clear()
        chunks.clear()
        speech.listen(None, None, lambda *ev: events.put_nowait(ev), pytest.fail, mode="ptt", active=True)
        assert await asyncio.to_thread(started.wait, 1)
        callbacks["callback"](b"hi", 0, None, None)
        speech.set_push_to_talk(False)
        ev = await asyncio.wait_for(events.get(), 1)
        assert ev[:3] == ("knight e three", True, True)
        speech.stop()
        await asyncio.to_thread(speech.thread.join, 1)

    asyncio.run(exercise())


def test_domain_grammar_excludes_hijack_tokens_and_flushes_stale_partials():
    import json
    from backend.voice.speech import UtteranceEnd, VoskSpeech, build_domain_grammar

    grammar = set(json.loads(build_domain_grammar()))
    assert "ninety" not in grammar
    assert "eight" not in grammar
    assert "larrys" not in grammar

    events = []
    resets = 0
    partial_stage = 0

    class FakeRec:
        def SetWords(self, _):
            pass

        def Reset(self):
            nonlocal resets, partial_stage
            resets += 1
            partial_stage = resets

        def AcceptWaveform(self, data):
            return False

        def PartialResult(self):
            return '{"partial": "the one"}' if partial_stage <= 1 else '{"partial": "auto play"}'

        def FinalResult(self):
            if partial_stage <= 1:
                return '{"text": "the one", "result": [{"word": "the", "conf": 0.9}, {"word": "one", "conf": 0.9}]}'
            return '{"text": "auto play on", "result": [{"word": "auto", "conf": 0.9}, {"word": "play", "conf": 0.9}, {"word": "on", "conf": 0.9}]}'

    import sys
    from types import SimpleNamespace
    import backend.voice.speech as speech_mod

    orig_vosk = sys.modules.get("vosk")
    sys.modules["vosk"] = SimpleNamespace(KaldiRecognizer=lambda *_: FakeRec())
    try:
        sp = VoskSpeech()
        sp._cached_model = object()
        sp._cached_model_path = None
        orig_get = sp._get_model
        sp._get_model = lambda *_: object()
        rec = sp._recognizer(None, 16000, lambda *args: events.append(args))
        rec(b"\x00\x00" * 160)
        rec(UtteranceEnd(0.0))
        assert resets == 2  # initial Reset + UtteranceEnd Reset clearing "the one"
        assert events[-1][0] == "the one"
        assert events[-1][1] is True
    finally:
        if orig_vosk is not None:
            sys.modules["vosk"] = orig_vosk
        else:
            sys.modules.pop("vosk", None)
        _ = speech_mod, orig_get
