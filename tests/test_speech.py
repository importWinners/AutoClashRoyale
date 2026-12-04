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
