"""Offline streaming speech recognition engines (Vosk & Faster-Whisper) with noise gating."""
from array import array
import asyncio
from collections import deque
from contextlib import suppress
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import queue
import threading
from time import monotonic
from typing import Protocol

MODELS_DIR = Path(__file__).resolve().parents[2] / "assets" / "models"


def find_vosk_model(explicit_path: str | None = None) -> str | None:
    """Resolve Vosk model directory from explicit path, VOSK_MODEL env, or assets/models/."""
    candidates = [explicit_path, os.getenv("VOSK_MODEL")]
    if MODELS_DIR.is_dir():
        dirs = [p for p in sorted(MODELS_DIR.iterdir()) if p.is_dir()]
        dirs.sort(key=lambda p: ("-small-" in p.name, p.name))
        candidates.extend(str(p) for p in dirs)
    for candidate in candidates:
        if candidate and Path(candidate, "am", "final.mdl").is_file():
            return str(candidate)
    return None


class SpeechEngine(Protocol):
    """Replaceable interface for local speech recognition engines."""

    def listen(self, model_path, device, on_event, on_error) -> None: ...
    def stop(self) -> None: ...
    def transcribe(self, audio: bytes, sample_rate: int = 16000) -> tuple[str, float | None]: ...


@dataclass
class Release:
    requested_at: float


@dataclass
class UtteranceEnd:
    requested_at: float


class AdaptiveNoiseGate:
    """Tracks ambient room noise floor and gates distant chatter/hum so only nearby speech passes."""

    def __init__(self, min_rms: float = 135.0, snr_multiplier: float = 1.65, hangover_chunks: int = 9):
        self.min_rms = min_rms
        self.snr_multiplier = snr_multiplier
        self.hangover_chunks = hangover_chunks
        self.noise_floor = 95.0
        self._hangover = 0

    def allow(self, pcm_bytes: bytes) -> bool:
        samples = array("h", pcm_bytes)
        if not samples:
            return False
        rms = math.sqrt(sum(v * v for v in samples) / len(samples))
        threshold = max(self.min_rms, self.noise_floor * self.snr_multiplier)
        if rms >= threshold:
            self._hangover = self.hangover_chunks
            return True
        self.noise_floor = max(50.0, min(260.0, self.noise_floor * 0.94 + rms * 0.06))
        if self._hangover > 0:
            self._hangover -= 1
            return True
        return False


def denoise_pcm(pcm_bytes: bytes) -> bytes:
    """Remove DC offset from PCM-16 audio without attenuating vocal formants."""
    import numpy as np

    samples = np.frombuffer(pcm_bytes, dtype="<i2").astype(np.float32)
    if samples.size < 2:
        return pcm_bytes
    samples -= samples.mean()
    return np.clip(samples, -32768, 32767).astype("<i2").tobytes()


def _resample_16k(pcm_bytes: bytes, source_rate: int) -> bytes:
    """Resample PCM-16 mono audio cleanly from the hardware default rate to 16000 Hz."""
    if source_rate == 16000 or not pcm_bytes:
        return pcm_bytes
    import numpy as np

    samples = np.frombuffer(pcm_bytes, dtype="<i2").astype(np.float32)
    if samples.size < 2:
        return pcm_bytes
    target_len = max(1, round(samples.size * 16000 / source_rate))
    indices = np.arange(target_len, dtype=np.float32) * (source_rate / 16000.0)
    resampled = np.interp(indices, np.arange(samples.size, dtype=np.float32), samples)
    return np.clip(resampled, -32768, 32767).astype("<i2").tobytes()


class MicrophoneSpeech:
    """Base threaded sounddevice capture manager with adaptive noise gating and PTT."""

    def __init__(self, min_confidence: float | None = None):
        self.min_confidence = (
            float(os.getenv("VOICE_MIN_CONFIDENCE", "0.25"))
            if min_confidence is None else min_confidence
        )
        self.noise_gate_enabled = os.getenv("VOICE_NOISE_GATE", "1") == "1"
        self.noise_gate = AdaptiveNoiseGate()
        self.hand_provider = None
        self.thread: threading.Thread | None = None
        self.shutdown = threading.Event()
        self._gate = threading.Lock()
        self._ptt = False
        self._active = False
        self._audio: queue.Queue[bytes | Release | UtteranceEnd | None] = queue.Queue()

    @property
    def listening(self) -> bool:
        return bool(self.thread and self.thread.is_alive() and not self.shutdown.is_set())

    def set_push_to_talk(self, active: bool) -> None:
        with self._gate:
            if not self.listening or not self._ptt:
                raise ValueError("Start the microphone in PTT mode first.")
            if self._active and not active:
                self._audio.put_nowait(Release(monotonic()))
            self._active = active

    def listen(self, model_path, device, on_event, on_error, *, mode="continuous", active=False) -> None:
        if self.thread and self.thread.is_alive():
            raise ValueError("Microphone worker is already running or stopping.")
        import sounddevice as sd

        # Query once up front to report invalid device selections to the caller.
        if isinstance(device, str) and device.isdecimal():
            device = int(device)
        sample_rate = self._sample_rate(sd, device)
        loop = asyncio.get_running_loop()
        self._audio = queue.Queue()
        self._ptt = mode == "ptt"
        self._active = bool(self._ptt and active)
        self.shutdown.clear()
        on_level = getattr(self, "on_level", None)
        last_level = 0.0
        gate = self.noise_gate
        gate_was_open = False
        trailing_silence = 0
        pre_roll: deque[bytes] = deque(maxlen=8)

        def callback(indata, frames, timing, status):
            nonlocal last_level, gate_was_open, trailing_silence
            with self._gate:
                if self.shutdown.is_set() or (self._ptt and not self._active):
                    return
                if self._audio.qsize() >= 80:
                    with suppress(queue.Empty):
                        self._audio.get_nowait()
                raw = bytes(indata)
                if on_level is not None:
                    now = monotonic()
                    if now - last_level >= 0.09:
                        samples = array("h", raw)
                        rms = math.sqrt(sum(v * v for v in samples) / max(1, len(samples)))
                        loop.call_soon_threadsafe(on_level, min(100, round(rms / 25)))
                        last_level = now
                if not self._ptt and self.noise_gate_enabled:
                    if gate.allow(raw):
                        if not gate_was_open:
                            while pre_roll:
                                self._audio.put_nowait(_resample_16k(denoise_pcm(pre_roll.popleft()), sample_rate))
                        gate_was_open = True
                        trailing_silence = 8
                        self._audio.put_nowait(_resample_16k(denoise_pcm(raw), sample_rate))
                    else:
                        if gate_was_open or trailing_silence > 0:
                            gate_was_open = False
                            if trailing_silence > 0:
                                trailing_silence -= 1
                                self._audio.put_nowait(b"\x00" * max(2, round(len(raw) * 16000 / sample_rate)))
                                if trailing_silence == 0:
                                    self._audio.put_nowait(UtteranceEnd(monotonic()))
                        pre_roll.append(raw)
                else:
                    self._audio.put_nowait(raw if sample_rate == 16000 else _resample_16k(denoise_pcm(raw), sample_rate))

        def emit(text, final, confidence, started):
            if text and not self.shutdown.is_set():
                accepted = final and confidence is not None and confidence >= self.min_confidence
                loop.call_soon_threadsafe(
                    on_event, text, final, accepted, confidence,
                    (monotonic() - started) * 1000,
                )

        recognize = self._recognizer(model_path, 16000, emit)
        chunk_ms = 20 if self._ptt else 100

        def run():
            try:
                with sd.RawInputStream(
                    device=device, samplerate=sample_rate, blocksize=max(1, sample_rate * chunk_ms // 1000),
                    channels=1, dtype="int16", callback=callback,
                ):
                    while not self.shutdown.is_set():
                        item = self._audio.get()
                        if item is None:
                            break
                        recognize(item)
            except Exception as error:
                loop.call_soon_threadsafe(on_error, str(error))
            finally:
                with suppress(Exception):
                    release_rec = getattr(recognize, "cleanup", None)
                    if callable(release_rec):
                        release_rec()
                if on_level is not None:
                    loop.call_soon_threadsafe(on_level, 0)

        self.thread = threading.Thread(target=run, daemon=True)
        self.thread.start()

    def _sample_rate(self, sd, device) -> int:
        rate = int(sd.query_devices(device, "input")["default_samplerate"])
        return max(8000, rate)

    def stop(self) -> None:
        with self._gate:
            self.shutdown.set()
            self._active = False
            self._audio.put_nowait(None)


def _add_normalized(phrases: set[str], values, normalize_fn) -> None:
    for item in values:
        norm = normalize_fn(item)
        if norm:
            phrases.add(norm)


def build_domain_grammar() -> str:
    """Build a focused JSON grammar covering all Clash Royale cards, aliases, zones, and grids."""
    from backend.voice.macros import load_macros
    from backend.voice.parser import (
        CARDS,
        CONTROL,
        FILLER,
        POINTER_ZONES,
        RELATIVE_OFFSETS,
        ZONES,
        normalize,
    )

    row_tokens = (
        "a", "ay", "eh", "alpha",
        "b", "be", "bee", "bravo",
        "c", "see", "charlie",
        "d", "dee", "the", "delta",
        "e", "ee", "echo",
        "f", "if", "of", "foxtrot",
        "g", "gee", "ji", "golf",
        "h", "age", "each", "etch", "itch", "hotel",
    )
    num_tokens = ("one", "won", "two", "to", "too", "three", "tree", "free", "four", "for", "or", "five", "six")

    phrases: set[str] = {
        "[unk]", "then", "and", "here", "there", *FILLER,
        *row_tokens,
        *num_tokens,
    }
    for name, details in CARDS.items():
        _add_normalized(phrases, [name, *details.get("aliases", [])], normalize)
    _add_normalized(phrases, ZONES.keys() | RELATIVE_OFFSETS.keys() | POINTER_ZONES, normalize)
    _add_normalized(phrases, CONTROL, normalize)
    _add_normalized(phrases, load_macros(), normalize)

    phrases.update({
        "mini", "valk", "musket", "musk", "at", "on", "to",
        "next", "nest", "necks", "clear", "arm", "queue",
        "auto", "autoplay", "play", "off", "turn", "enable", "disable",
        "picker", "arch", "archer", "fire", "ball",
    })
    # Drop OOV slang tokens not present in the US acoustic model vocabulary.
    phrases.difference_update({"larrys", "peka", "mini peka", "skarmy", "skellies", "eight", "ninety"})
    phrases.update(f"{row} {num}" for row in row_tokens for num in num_tokens)
    return json.dumps(sorted(phrases))


def _clean_text(text: str) -> str:
    return " ".join(tok for tok in text.split() if tok != "[unk]").strip()


def _vosk_result(result: dict) -> tuple[str, float | None]:
    words = [w for w in result.get("result", []) if w.get("word") != "[unk]"]
    confidence = sum(word["conf"] for word in words) / len(words) if words else None
    return _clean_text(result.get("text", "")), confidence


class VoskSpeech(MicrophoneSpeech):
    """Default streaming speech engine."""

    def __init__(self, min_confidence: float | None = None, use_grammar: bool | None = None):
        super().__init__(min_confidence)
        self.use_grammar = (
            os.getenv("VOICE_USE_GRAMMAR", "1") == "1"
            if use_grammar is None
            else use_grammar
        )
        self._cached_model = None
        self._cached_model_path: str | None = None
        self._cached_rec = None
        self._cached_rec_key = None
        self._model_lock = threading.Lock()

    def _get_model(self, model_path: str | None = None):
        resolved = find_vosk_model(model_path)
        if not resolved:
            raise ValueError(
                "No Vosk model found. Set VOSK_MODEL or run: python scripts/download_vosk_model.py"
            )
        with self._model_lock:
            if self._cached_model is None or self._cached_model_path != resolved:
                import vosk

                vosk.SetLogLevel(-1)
                self._cached_model = vosk.Model(resolved)
                self._cached_model_path = resolved
                self._cached_rec = None
                self._cached_rec_key = None
            return self._cached_model

    def _make_recognizer(self, vosk_mod, model, sample_rate: int):
        if self.use_grammar:
            return vosk_mod.KaldiRecognizer(model, sample_rate, build_domain_grammar())
        return vosk_mod.KaldiRecognizer(model, sample_rate)

    def warmup(self, model_path: str | None = None) -> bool:
        """Pre-load the acoustic model and domain grammar FST for zero-latency PTT."""
        try:
            model = self._get_model(model_path)
            import vosk

            key = (id(model), 16000, self.use_grammar, id(vosk))
            with self._model_lock:
                if self._cached_rec is None or self._cached_rec_key != key:
                    rec = self._make_recognizer(vosk, model, 16000)
                    rec.SetWords(True)
                    self._cached_rec = rec
                    self._cached_rec_key = key
            return True
        except (ValueError, ImportError, OSError, RuntimeError):
            return False

    def transcribe(
        self, audio: bytes, sample_rate: int = 16000, model_path: str | None = None
    ) -> tuple[str, float | None]:
        """Transcribe a complete PCM-16 mono audio buffer."""
        model = self._get_model(model_path)
        import vosk

        recognizer = self._make_recognizer(vosk, model, sample_rate)
        recognizer.SetWords(True)
        recognizer.AcceptWaveform(audio)
        return _vosk_result(json.loads(recognizer.FinalResult()))

    def _recognizer(self, model_path, sample_rate, emit):
        model = self._get_model(model_path)
        import vosk

        key = (id(model), sample_rate, self.use_grammar, id(vosk))
        with self._model_lock:
            if self._cached_rec is not None and self._cached_rec_key == key:
                recognizer = self._cached_rec
                self._cached_rec = None
                self._cached_rec_key = None
            else:
                recognizer = self._make_recognizer(vosk, model, sample_rate)
        recognizer.SetWords(True)
        with suppress(Exception):
            recognizer.Reset()
        buffered_words = []
        buffered_text = []
        previous = ""
        stable_count = 0

        _CONTINUATION_TAIL = {
            "then", "and", "to", "too", "on", "in", "at", "left", "right", "behind", "front", "back",
            "next", "nest", "necks",
            "high", "own", "enemy", "defensive", "more", "little", "further", "bit", "mini",
            "mega", "hog", "goblin", "skeleton", "royal", "electro", "inferno", "ice", "baby",
            "lava", "elixir", "magic", "battle", "flying", "wall", "bridge",
            "a", "ay", "eh", "hey", "alpha",
            "b", "be", "bee", "bravo",
            "c", "see", "sea", "charlie",
            "d", "dee", "the", "they", "delta",
            "e", "ee", "he", "echo",
            "f", "ef", "if", "of", "off", "foxtrot",
            "g", "gee", "ji", "golf",
            "h", "age", "edge", "each", "etch", "itch", "hotel",
            "auto", "autoplay",
        }

        def _is_complete_command(candidate: str) -> bool:
            from backend.voice.parser import CONTROL, normalize, parse

            norm = normalize(candidate)
            if norm in CONTROL:
                return True
            if norm in {"auto", "autoplay", "auto play", "turn auto", "turn autoplay", "turn auto play"}:
                return False
            words = norm.split()
            if not words or words[-1] in _CONTINUATION_TAIL:
                return False
            try:
                hand_fn = getattr(self, "hand_provider", None)
                hand = hand_fn() if callable(hand_fn) else None
                return bool(parse(candidate, hand_cards=hand))
            except ValueError:
                return False

        def recognize(item):
            nonlocal previous, stable_count
            started = monotonic()
            if isinstance(item, UtteranceEnd):
                if previous:
                    result = json.loads(recognizer.FinalResult())
                    text, confidence = _vosk_result(result)
                    if text:
                        if _is_complete_command(text):
                            confidence = max(confidence or 0.78, 0.78)
                        emit(text, True, confidence, item.requested_at)
                recognizer.Reset()
                previous = ""
                stable_count = 0
                return
            if isinstance(item, Release):
                result = json.loads(recognizer.FinalResult())
                buffered_words.extend(result.get("result", []))
                buffered_text.append(result.get("text", ""))
                text, confidence = _vosk_result({
                    "text": " ".join(filter(None, buffered_text)),
                    "result": buffered_words,
                })
                if text and _is_complete_command(text):
                    confidence = max(confidence or 0.78, 0.78)
                recognizer.Reset()
                buffered_words.clear()
                buffered_text.clear()
                previous = ""
                stable_count = 0
                emit(text, True, confidence, item.requested_at)
                return
            if recognizer.AcceptWaveform(item):
                result = json.loads(recognizer.Result())
                if self._ptt:
                    buffered_words.extend(result.get("result", []))
                    buffered_text.append(result.get("text", ""))
                else:
                    text, confidence = _vosk_result(result)
                    if text and _is_complete_command(text):
                        confidence = max(confidence or 0.78, 0.78)
                    emit(text, True, confidence, started)
                previous = ""
                stable_count = 0
                return
            text = _clean_text(json.loads(recognizer.PartialResult()).get("partial", ""))
            if not text:
                previous = ""
                stable_count = 0
                return
            if text == previous:
                stable_count += 1
                if not self._ptt and stable_count == 5 and _is_complete_command(text):
                    recognizer.Reset()
                    previous = ""
                    stable_count = 0
                    emit(text, True, 0.85, started)
                return
            stable_count = 0
            emit(text, False, None, started)
            previous = text

        def cleanup():
            with suppress(Exception):
                recognizer.Reset()
            with self._model_lock:
                if self._cached_rec is None:
                    self._cached_rec = recognizer
                    self._cached_rec_key = key

        recognize.cleanup = cleanup
        return recognize


class FasterWhisperSpeech(MicrophoneSpeech):
    """Optional CPU speech engine using locally cached Faster-Whisper weights."""

    def __init__(self, min_confidence: float | None = None):
        super().__init__(min_confidence)
        self._model = None
        self._model_path = None
        self._model_lock = threading.Lock()

    def _decode(self, audio: bytes, sample_rate: int, model_path: str | None):
        import math
        import numpy as np

        samples = np.frombuffer(audio, dtype="<i2").astype(np.float32) / 32768
        if not samples.size or not np.any(samples):
            return "", None
        if sample_rate != 16000:
            indices = np.arange(round(samples.size * 16000 / sample_rate)) * sample_rate / 16000
            samples = np.interp(indices, np.arange(samples.size), samples).astype(np.float32)
        path = model_path or os.getenv("FASTER_WHISPER_MODEL") or "base.en"
        with self._model_lock:
            if self._model is None or self._model_path != path:
                from faster_whisper import WhisperModel

                self._model = WhisperModel(path, device="cpu", compute_type="int8", local_files_only=True)
                self._model_path = path
            segments, _ = self._model.transcribe(
                samples, language="en", vad_filter=True, condition_on_previous_text=False
            )
            segments = [segment for segment in segments if segment.text.strip()]
        duration = sum(max(0.01, s.end - s.start) for s in segments)
        confidence = (
            sum(max(0.01, s.end - s.start) * math.exp(min(0, s.avg_logprob)) for s in segments)
            / duration if duration else None
        )
        return " ".join(s.text.strip() for s in segments), confidence

    def transcribe(self, audio: bytes, sample_rate: int = 16000) -> tuple[str, float | None]:
        return self._decode(audio, sample_rate, None)

    def listen(self, model_path, device, on_event, on_error, *, mode="continuous", active=False) -> None:
        try:
            import faster_whisper
        except ImportError as error:
            raise ValueError("Install the optional faster-whisper package to use this backend.") from error
        super().listen(model_path, device, on_event, on_error, mode=mode, active=active)

    def _recognizer(self, model_path, sample_rate, emit):
        import numpy as np

        audio = bytearray()
        quiet_chunks = 0
        speech_detected = False
        max_bytes = sample_rate * 2 * 30

        def recognize(item):
            nonlocal quiet_chunks, speech_detected
            if isinstance(item, Release):
                started = item.requested_at
            else:
                started = monotonic()
                if self._ptt:
                    audio.extend(item[:max(0, max_bytes - len(audio))])
                    return
                samples = np.frombuffer(item, dtype="<i2").astype(np.float32)
                loud = bool(samples.size and np.sqrt(np.mean(samples ** 2)) >= 250)
                speech_detected = speech_detected or loud
                if not speech_detected:
                    return
                audio.extend(item)
                quiet_chunks = 0 if loud else quiet_chunks + 1
                if quiet_chunks < 6 and len(audio) < max_bytes:
                    return
            if audio:
                text, confidence = self._decode(bytes(audio), sample_rate, model_path)
                emit(text, True, confidence, started)
                audio.clear()
            quiet_chunks = 0
            speech_detected = False

        return recognize
