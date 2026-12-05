"""FastAPI control desk server for AutoClashRoyale."""
import asyncio
from contextlib import asynccontextmanager, suppress
import json
import logging
import os
from pathlib import Path
import time
from urllib.parse import urlparse

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from backend.controller.adb import AdbController, RealGameController, load_calibration
from backend.controller.phone_setup import PhoneSetup
from backend.core.engine import ANYWHERE_TROOPS, POCKET_MIN_Y, TERRITORY_SPELLS, Engine
from backend.core.tactics import recommend_counter_move
from backend.mock.game import MockGame
from backend.models import EnemyThreat, Position
from backend.routes.calibration import apply_calibration as _apply_calibration, router as calibration_router
from backend.routes.controller import (
    check_mode,
    halt_controller,
    router as controller_router,
    stop_capture,
    switch_phone_mode,
)
from backend.schemas import (
    AdbAddress,
    AutoCounterToggle,
    ControllerConnect,
    Microphone,
    ModeChange,
    NoiseFilterConfig,
    PointerUpdate,
    PushToTalk,
    SampleElixir,
    Simulation,
    Submission,
    TeachReference,
    TerritoryUpdate,
    ThreatUpdate,
    TouchInput,
    TtsToggle,
)
from backend.utils import atomic_write_json
from backend.vision.engine import VisionEngine
from backend.vision.runtime import encode_png as _encode_png, process_phone_frame, vision_loop as _vision_loop
from backend.voice.macros import load_macros, save_macros
from backend.voice.parser import CARDS, CONTROL, ZONES, grid_to_xy, normalize
from backend.voice.speech import FasterWhisperSpeech, VoskSpeech
from backend.voice.tts import SpokenConfirmation

ROOT = Path(__file__).resolve().parents[1]
ASSETS_CARDS = ROOT / "assets" / "cards"
PREFERRED_PHONE = ROOT / "data" / "phone.local.json"
_LOGGER = logging.getLogger(__name__)
_LOCAL_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
MAX_WS_CLIENTS = 16
MAX_REQUEST_BYTES = 1_048_576


def _is_allowed_origin(origin: str | None) -> bool:
    """Permit missing Origin (non-browser clients) or loopback same-machine browser origins."""
    if not origin:
        return True
    parsed = urlparse(origin)
    return parsed.scheme in {"http", "https"} and (parsed.hostname or "").lower() in _LOCAL_HOSTS


def save_preferred_phone(serial: str | None = None, size: tuple[int, int] | None = None, model: str | None = None) -> None:
    """Atomically persist the last connected ADB device preferences."""
    atomic_write_json(PREFERRED_PHONE, {"serial": serial, "size": size, "model": model})


def _find_vosk_model() -> str | None:
    """Locate configured or local bundled Vosk acoustic model directory."""
    configured = os.getenv("VOSK_MODEL")
    if configured:
        return configured
    for base in (ROOT / "assets" / "models", ROOT.parent / "controller-models"):
        if base.is_dir():
            if (base / "am" / "final.mdl").is_file():
                return str(base)
            candidates = [
                c for c in sorted(base.iterdir())
                if c.is_dir() and (c / "am" / "final.mdl").is_file()
            ]
            # Prefer larger acoustic models (e.g. 0.22-lgraph) over -small- models
            candidates.sort(key=lambda c: ("-small-" in c.name, c.name))
            if candidates:
                return str(candidates[0])
    return None


def _restore_preferred_phone(app: FastAPI, engine: Engine) -> None:
    """Reconnect to the previously paired Android device on startup when available."""
    if not (PREFERRED_PHONE.is_file() and not PREFERRED_PHONE.is_symlink() and app.state.adb.is_installed()):
        return
    try:
        settings = json.loads(PREFERRED_PHONE.read_text(encoding="utf-8"))
        serial = settings.get("serial")
        if serial:
            width, height = settings["size"]
            controller = RealGameController(AdbController(serial), app.state.calibration)
            controller.latest_state.screen_width = width
            controller.latest_state.screen_height = height
            app.state.device_models[serial] = settings.get("model")
            engine.game = controller
            engine.mode = "Dry Run"
            app.state.vision_task = asyncio.create_task(_vision_loop(app, controller))
    except (OSError, TypeError, ValueError, KeyError) as error:
        _LOGGER.debug("Skipping saved phone restore: %s", error)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize voice, vision, mock/ADB state, and tear down background workers cleanly."""
    use_whisper = os.getenv("SPEECH_ENGINE") == "faster-whisper"
    voice = FasterWhisperSpeech() if use_whisper else VoskSpeech()
    app.state.voice_model_env = "FASTER_WHISPER_MODEL" if use_whisper else "VOSK_MODEL"
    announcer = SpokenConfirmation()
    mock_game = MockGame()
    engine = Engine(mock_game)
    engine.stop_listening = voice.stop
    engine.announce = announcer.speak

    app.state.mock_game = mock_game
    app.state.engine = engine
    app.state.voice = voice
    app.state.announcer = announcer
    app.state.adb = AdbController()
    app.state.device_models = {}
    app.state.calibration = load_calibration()
    app.state.phone_setup = PhoneSetup(ROOT / "assets" / "screenshots" / "battle-reference.json")
    app.state.vision_lock = asyncio.Lock()
    app.state.connection_lock = asyncio.Lock()
    app.state.vision_task = None
    app.state.ws_clients = 0
    app.state.shutting_down = False
    app.state.territory_override = {"left": False, "right": False}
    try:
        app.state.vision = VisionEngine(app.state.calibration, ASSETS_CARDS)
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        _LOGGER.info("Hardware vision engine disabled at startup: %s", error)
        app.state.vision = None

    _restore_preferred_phone(app, engine)
    warmup_task = None
    if hasattr(voice, "warmup") and (os.getenv(app.state.voice_model_env) or _find_vosk_model()):
        model_arg = os.getenv(app.state.voice_model_env) or _find_vosk_model()
        warmup_task = asyncio.create_task(asyncio.to_thread(voice.warmup, model_arg))
    try:
        yield
    finally:
        app.state.shutting_down = True
        if warmup_task and not warmup_task.done():
            warmup_task.cancel()
            await asyncio.gather(warmup_task, return_exceptions=True)
        voice.stop()
        announcer.close()
        async with engine.preview_condition:
            engine.preview_condition.notify_all()
        if app.state.vision_task:
            app.state.vision_task.cancel()
            await asyncio.gather(app.state.vision_task, return_exceptions=True)
        worker = engine.worker
        engine.emergency()
        if worker:
            await asyncio.gather(worker, return_exceptions=True)


app = FastAPI(title="AutoClashRoyale", lifespan=lifespan)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "::1", "testserver"])


@app.middleware("http")
async def _security_headers(request, call_next):
    """Enforce request size limit, same-origin state mutations, and OWASP security headers."""
    content_length = request.headers.get("content-length")
    if content_length:
        try:
            if int(content_length) > MAX_REQUEST_BYTES:
                return JSONResponse({"detail": "Request payload too large."}, status_code=413)
        except ValueError:
            return JSONResponse({"detail": "Invalid Content-Length header."}, status_code=400)
    if request.method in {"POST", "PUT", "PATCH", "DELETE"} and not _is_allowed_origin(request.headers.get("origin")):
        return JSONResponse({"detail": "Cross-origin state mutation forbidden."}, status_code=403)
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "no-referrer")
    response.headers.setdefault("Permissions-Policy", "camera=(), geolocation=(), payment=()")
    response.headers.setdefault("Cross-Origin-Opener-Policy", "same-origin")
    response.headers.setdefault("Cross-Origin-Resource-Policy", "same-origin")
    response.headers.setdefault("X-Permitted-Cross-Domain-Policies", "none")
    response.headers.setdefault(
        "Content-Security-Policy",
        "default-src 'self'; script-src 'self'; style-src 'self'; "
        "img-src 'self' data: blob:; connect-src 'self' ws: wss:; "
        "object-src 'none'; frame-ancestors 'none'; base-uri 'self'",
    )
    if request.url.path.startswith("/api/") or request.url.path in {"/", "/index.html", "/style.css", "/app.js"} or request.url.path.startswith("/js/"):
        response.headers.setdefault("Cache-Control", "no-store")
    return response


app.include_router(calibration_router)
app.include_router(controller_router)


def snapshot() -> dict:
    """Build the complete JSON telemetry, queue, calibration, and AI suggestion state."""
    engine: Engine = app.state.engine
    game_state = engine.game.state()
    hardware = isinstance(engine.game, RealGameController)
    serial = engine.game.adb.serial if hardware else None
    model = app.state.device_models.get(serial) if serial else None
    taught_cards = app.state.vision.template_counts() if app.state.vision else {}
    reference = app.state.phone_setup.reference if getattr(app.state, "phone_setup", None) else None
    return {
        "mode": engine.mode,
        "listening": app.state.voice.listening,
        "stopped": engine.stopped,
        "state": game_state.model_dump(),
        "ai_suggestion": recommend_counter_move(game_state),
        "auto_counter": engine.auto_counter,
        "leak_shield": engine.leak_shield,
        "pending": [item.model_dump() for item, _ in engine.pending],
        "current": engine.current.model_dump() if engine.current else None,
        "next_command": engine.next_command.model_dump() if engine.next_command else None,
        "history": list(engine.history),
        "events": list(engine.events),
        "metrics": engine.metrics(),
        "frame_id": engine.frame_id,
        "frame_available": (
            engine.latest_frame_png is not None
            or engine.latest_frame_bgr is not None
            or engine.latest_preview_jpeg is not None
        ),
        "preview_video": engine.capture_source == "USB video",
        "capture_source": engine.capture_source,
        "vision_ms": engine.vision_ms,
        "capture_ms": engine.capture_ms,
        "capture_fps": engine.capture_fps,
        "controller_error": engine.controller_error,
        "mic_level": engine.mic_level,
        "tts_enabled": app.state.announcer.enabled,
        "device_serial": serial,
        "device_model": model,
        "speech_engine": "Faster-Whisper" if app.state.voice_model_env == "FASTER_WHISPER_MODEL" else "Vosk",
        "live_input_enabled": os.getenv("ALLOW_LIVE_INPUT") == "1",
        "vision_available": app.state.vision is not None,
        "calibration": app.state.calibration,
        "taught_cards": taught_cards,
        "battle_reference": reference["bounds"] if reference else None,
        "territory_rules": {
            "anywhere_troops": sorted(ANYWHERE_TROOPS),
            "territory_spells": sorted(TERRITORY_SPELLS),
            "pocket_min_y": POCKET_MIN_Y,
        },
        "presets": list(ZONES),
        "zones": list(ZONES),
        "queue_wait_remaining_s": engine.wait_remaining_s(),
        "queue_wait_timeout_s": engine.wait_timeout_s,
        "pointer": engine.pointer_position.model_dump() if engine.pointer_position else None,
    }


@app.get("/api/health")
def health() -> dict:
    """Return service health status."""
    return {"status": "ok"}


@app.get("/api/state")
async def state() -> dict:
    """Return full current controller snapshot."""
    return snapshot()


@app.get("/api/cards")
def cards() -> dict:
    """Return supported Clash Royale card catalog."""
    return CARDS


@app.get("/api/macros")
def macros() -> dict[str, str]:
    """Return configured voice command macros."""
    return load_macros()


@app.post("/api/macros")
def update_macros(macros: dict[str, str]) -> dict[str, str]:
    """Validate and save user voice macros."""
    try:
        return save_macros(macros)
    except ValueError as error:
        _LOGGER.warning("Macro save rejected: %s", error)
        raise HTTPException(422, "Invalid macro configuration.") from error
    except OSError as error:
        _LOGGER.warning("Macro file write error: %s", error)
        raise HTTPException(503, "Could not save the macro map.") from error


@app.post("/api/tts")
def toggle_tts(body: TtsToggle) -> dict:
    """Enable or disable spoken TTS confirmations."""
    app.state.announcer.enabled = body.enabled
    return {"enabled": app.state.announcer.enabled}


@app.post("/api/listening/noise-filter")
def set_noise_filter(body: NoiseFilterConfig) -> dict:
    """Configure ambient noise gate and wake-word requirement."""
    voice = app.state.voice
    if hasattr(voice, "noise_gate_enabled"):
        voice.noise_gate_enabled = body.noise_gate
    app.state.require_wake_word = body.require_wake_word
    return {"noise_gate": body.noise_gate, "require_wake_word": body.require_wake_word}


@app.get("/api/metrics")
async def metrics() -> dict:
    """Return controller and speech performance metrics."""
    return app.state.engine.metrics()


@app.post("/api/commands")
async def submit(body: Submission) -> dict:
    """Parse and enqueue text or voice-equivalent deployment commands."""
    if app.state.connection_lock.locked():
        raise HTTPException(409, "Wait for the phone mode to finish changing.")
    try:
        return {"commands": [cmd.model_dump() for cmd in app.state.engine.submit(body.text, pointer=body.pointer)]}
    except ValueError as error:
        _LOGGER.debug("Command rejected: %s", error)
        raise HTTPException(422, "Command could not be parsed or queued.") from error


@app.post("/api/pointer")
async def update_pointer(body: PointerUpdate) -> dict:
    """Update hover pointer coordinates for relative 'here' deployments."""
    app.state.engine.pointer_position = Position(zone=body.zone or "pointer", x=body.x, y=body.y)
    return {"pointer": app.state.engine.pointer_position.model_dump()}


@app.post("/api/queue/clear")
async def clear() -> dict:
    """Cancel all pending actions in the queue."""
    app.state.engine.clear()
    return snapshot()


@app.delete("/api/next")
async def clear_next_plan() -> dict:
    """Disarm any pre-marked Next-card priority deployment."""
    app.state.engine.clear_next()
    return snapshot()


@app.post("/api/emergency-stop")
async def stop() -> dict:
    """Immediately halt voice listening and cancel all pending/active deployments."""
    app.state.voice.stop()
    app.state.engine.emergency()
    return snapshot()


@app.post("/api/resume")
async def resume() -> dict:
    """Clear emergency-stop hold and allow new submissions."""
    app.state.engine.stopped = False
    app.state.engine.emit("resumed", message="Controller resumed.")
    return snapshot()


@app.post("/api/simulation")
async def simulation(config: Simulation) -> dict:
    """Update simulated arena match state, elixir, and tower destruction flags."""
    game = app.state.mock_game
    game.active = config.active
    game.connected = config.connected
    game.elixir = float(config.elixir)
    if config.enemy_left_destroyed is not None:
        game.enemy_left_destroyed = config.enemy_left_destroyed
    if config.enemy_right_destroyed is not None:
        game.enemy_right_destroyed = config.enemy_right_destroyed
    game.last_update = time.monotonic()
    app.state.engine.maybe_promote_next()
    return snapshot()


@app.post("/api/territory")
async def update_territory(body: TerritoryUpdate) -> dict:
    """Update opponent Princess Tower destroyed state to unlock pocket placement."""
    engine: Engine = app.state.engine
    if isinstance(engine.game, RealGameController):
        override = app.state.territory_override
        if body.enemy_left_destroyed is not None:
            override["left"] = body.enemy_left_destroyed
        if body.enemy_right_destroyed is not None:
            override["right"] = body.enemy_right_destroyed
        st = engine.game.latest_state
        engine.game.publish(st.model_copy(update={
            "enemy_left_destroyed": override["left"],
            "enemy_right_destroyed": override["right"],
        }), engine.game.slot_images)
    else:
        game = app.state.mock_game
        if body.enemy_left_destroyed is not None:
            game.enemy_left_destroyed = body.enemy_left_destroyed
        if body.enemy_right_destroyed is not None:
            game.enemy_right_destroyed = body.enemy_right_destroyed
    engine.emit(
        "vision",
        source="territory",
        enemy_left_destroyed=bool(engine.game.state().enemy_left_destroyed),
        enemy_right_destroyed=bool(engine.game.state().enemy_right_destroyed),
    )
    return snapshot()


@app.post("/api/threats")
async def update_threats(body: ThreatUpdate) -> dict:
    """Set enemy threat grid locations and evaluate auto-counter triggers."""
    engine: Engine = app.state.engine
    threats: list[EnemyThreat] = []
    for raw_zone in body.zones[:4]:
        zone = raw_zone.strip().upper()
        try:
            x, y = grid_to_xy(zone)
        except ValueError as err:
            _LOGGER.warning("Invalid threat cell submitted: %s", zone)
            raise HTTPException(422, "Invalid threat grid cell.") from err
        lane = "left" if x < 0.42 else "right" if x > 0.58 else "center"
        severity = "high" if y >= 0.50 else "medium" if y >= 0.30 else "low"
        threats.append(EnemyThreat(zone=zone, x=x, y=y, lane=lane, severity=severity))
    if isinstance(engine.game, RealGameController):
        st = engine.game.latest_state
        updated = st.model_copy(update={"enemy_threats": threats})
        engine.game.publish(updated, engine.game.slot_images)
        engine.maybe_auto_counter(updated)
    else:
        app.state.mock_game.enemy_threats = threats
        engine.maybe_auto_counter(app.state.mock_game.state())
    engine.emit("vision", source="threats", count=len(threats))
    return snapshot()


@app.post("/api/ai/execute")
async def ai_execute() -> dict:
    """Submit the highest-value recommended AI counter move immediately."""
    engine: Engine = app.state.engine
    if app.state.connection_lock.locked():
        raise HTTPException(409, "Wait for the phone mode to finish changing.")
    try:
        cmds = engine.submit_ai_move()
        return {"commands": [cmd.model_dump() for cmd in cmds], "state": snapshot()}
    except ValueError as error:
        _LOGGER.debug("AI move unavailable: %s", error)
        raise HTTPException(422, "No valid AI counter move is currently available.") from error


@app.post("/api/ai/auto")
async def ai_auto_toggle(body: AutoCounterToggle) -> dict:
    """Enable or disable automatic AI defense counters."""
    engine: Engine = app.state.engine
    if body.enabled and engine.stopped:
        raise HTTPException(409, "Resume before enabling Auto-Counter.")
    engine.auto_counter = body.enabled
    if body.enabled:
        engine.maybe_auto_counter()
    return snapshot()


def _build_voice_callback(engine: Engine, voice):
    """Build callback translating live speech transcripts into validated engine submissions."""
    def transcription(text, final, accepted, confidence, latency):
        if not voice.listening or engine.stopped:
            return
        if final:
            engine.speech_latencies.append(latency)
        engine.emit(
            "transcription",
            text=text,
            final=final,
            confidence=confidence,
            latency_ms=latency,
        )
        if not accepted:
            return
        if getattr(app.state, "require_wake_word", False):
            norm = normalize(text)
            wake_prefixes = ("drop ", "play ", "deploy ", "place ", "put ")
            if norm not in CONTROL and not norm.startswith(wake_prefixes):
                return
        try:
            engine.submit(text, from_voice=True, speech_latency_ms=latency)
        except ValueError as error:
            if len(text.split()) >= 2:
                engine.emit("voice_error", message=str(error))

    return transcription


@app.post("/api/listening/start")
async def start_listening(body: Microphone) -> dict:
    """Start microphone audio capture and offline speech recognition."""
    engine, voice = app.state.engine, app.state.voice
    if app.state.connection_lock.locked():
        raise HTTPException(409, "Wait for the phone mode to finish changing.")
    if engine.stopped:
        raise HTTPException(409, "Resume before starting the microphone.")

    try:
        model_path = os.getenv(app.state.voice_model_env)
        if not model_path and app.state.voice_model_env == "VOSK_MODEL":
            model_path = _find_vosk_model()
        voice.on_level = lambda level: setattr(engine, "mic_level", level)
        voice.hand_provider = lambda: [card.card for card in engine.game.state().hand if card.card]
        voice.listen(
            model_path,
            body.device,
            _build_voice_callback(engine, voice),
            lambda message: engine.emit("voice_error", message=message),
            mode=body.mode,
        )
        if body.active and body.mode == "ptt":
            voice.set_push_to_talk(True)
    except (OSError, RuntimeError, ValueError, ImportError) as error:
        _LOGGER.warning("Speech engine startup failed: %s", error)
        raise HTTPException(503, "Speech recognition engine could not start.") from error
    return {"status": "starting"}


@app.post("/api/listening/push-to-talk")
async def push_to_talk(body: PushToTalk) -> dict:
    """Engage or release hardware push-to-talk gating."""
    try:
        app.state.voice.set_push_to_talk(body.active)
    except ValueError as error:
        _LOGGER.debug("Push-to-talk rejected: %s", error)
        raise HTTPException(409, "Start voice capture in push-to-talk mode first.") from error
    return {"active": body.active}


@app.post("/api/listening/stop")
async def stop_listening() -> dict:
    """Stop active microphone listening and clear input meter."""
    app.state.voice.stop()
    app.state.engine.mic_level = 0
    return {"status": "stopping"}


@app.websocket("/ws/events")
async def events(socket: WebSocket) -> None:
    """Stream live telemetry snapshots over a same-origin bounded WebSocket channel."""
    if not _is_allowed_origin(socket.headers.get("origin")):
        await socket.close(code=1008)
        return
    if app.state.ws_clients >= MAX_WS_CLIENTS:
        await socket.close(code=1013)
        return
    app.state.ws_clients += 1
    await socket.accept()
    try:
        while True:
            snap = snapshot()
            await socket.send_json(snap)
            ws_interval = 0.06 if snap["state"]["match_active"] else 0.15
            with suppress(TimeoutError):
                message = await asyncio.wait_for(socket.receive(), timeout=ws_interval)
                if message["type"] == "websocket.disconnect":
                    return
    except (WebSocketDisconnect, OSError):
        return
    finally:
        app.state.ws_clients = max(0, app.state.ws_clients - 1)


app.mount("/", StaticFiles(directory=ROOT / "frontend", html=True), name="dashboard")
