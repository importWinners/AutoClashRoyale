"""Phone capture, frame decoding, and live vision loop runtime."""
import asyncio
import logging
import struct
import time

from fastapi import FastAPI

from backend.controller.adb import RealGameController
from backend.controller.phone_setup import PhoneSetup
from backend.controller.video import PhoneVideo
from backend.core.engine import Engine

_LOGGER = logging.getLogger(__name__)


def encode_png(bgr) -> bytes | None:
    """Encode a BGR numpy image to PNG bytes with fast lossless compression."""
    if bgr is None:
        return None
    import cv2

    ok, encoded = cv2.imencode(".png", bgr, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    return encoded.tobytes() if ok else None


def process_phone_frame(vision, setup, video_frame, png, analyze_now, static_frame=False, battle_bounds=None):
    """Decode a captured phone frame and optionally run template, elixir, and threat analysis."""
    import cv2

    if static_frame and not analyze_now:
        return None, None, None, None, None, None, None
    if video_frame:
        frame = video_frame[0].to_ndarray(format="bgr24")
    else:
        frame = setup.decode(png) if setup is not None else PhoneSetup.decode(png)
    jpeg = None
    if not static_frame:
        ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        jpeg = encoded.tobytes() if ok else None
    if not analyze_now:
        return jpeg, None, None, frame, None, None, None

    start = time.monotonic()
    match_visible = setup.match_visible(frame) if setup is not None else True
    state, debug = vision.analyze_with_debug(
        frame, match_active=match_visible, draw=True, battle_bounds=battle_bounds,
    )
    if not match_visible:
        vision.elixir_history.clear()
    slot_images = None
    if setup is not None and match_visible:
        try:
            slot_images = [setup.sample(frame, box) for box in vision.config["slots"]]
        except ValueError:
            slot_images = None
    elapsed = round((time.monotonic() - start) * 1000, 1)
    ok_dbg, encoded_dbg = cv2.imencode(".jpg", debug, [cv2.IMWRITE_JPEG_QUALITY, 80])
    debug_jpeg = encoded_dbg.tobytes() if ok_dbg else None
    return jpeg, debug_jpeg, state, frame, debug, elapsed, slot_images


async def _capture_next_frame(video, stream, controller: RealGameController, sequence: int, had_tick: bool):
    video_frame = None
    static_frame = False
    if stream and not stream.done():
        try:
            sequence, video_frame = await video.wait_for_frame(sequence, 0.65 if had_tick else 0.40)
        except TimeoutError:
            if video.frame is not None and (time.monotonic() - getattr(video, "last_frame_monotonic", 0.0) <= 4.0):
                video_frame = video.frame
                static_frame = True
    if video_frame:
        decoded, frame_time = video_frame
        return sequence, video_frame, None, static_frame, decoded.width, decoded.height, frame_time, "USB video"
    frame_time = time.time()
    png = await controller.adb.capture()
    if len(png) < 24 or not png.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("Invalid PNG signature received from ADB screencap.")
    width, height = struct.unpack(">II", png[16:24])
    return sequence, None, png, False, width, height, frame_time, "USB snapshots"


def _store_frame_buffers(engine: Engine, png, raw_bgr, debug_bgr) -> None:
    if png is not None:
        engine.latest_frame_png = png
        engine.latest_frame_bgr = raw_bgr
        if debug_bgr is not None:
            engine.latest_debug_bgr = debug_bgr
            engine.latest_debug_png = None
        engine.frame_id += 1
    elif raw_bgr is not None:
        engine.latest_frame_bgr = raw_bgr
        engine.latest_frame_png = None
        if debug_bgr is not None:
            engine.latest_debug_bgr = debug_bgr
            engine.latest_debug_png = None
        engine.frame_id += 1


def _publish_vision_state(
    app: FastAPI,
    engine: Engine,
    controller: RealGameController,
    state,
    slot_images,
    native: tuple[int, int],
    width: int,
    height: int,
    has_png: bool,
    frame_time: float,
    vision_ms: float | None,
) -> tuple[int, int]:
    resolution = native if (width > height) == (native[0] > native[1]) else native[::-1]
    if has_png:
        resolution = (width, height)
        native = resolution
    override = getattr(app.state, "territory_override", {"left": False, "right": False})
    if not state.match_active:
        override["left"] = False
        override["right"] = False
    published_state = state.model_copy(update={
        "timestamp": frame_time,
        "screen_width": resolution[0],
        "screen_height": resolution[1],
        "enemy_left_destroyed": bool(state.match_active and (state.enemy_left_destroyed or override["left"])),
        "enemy_right_destroyed": bool(state.match_active and (state.enemy_right_destroyed or override["right"])),
    })
    controller.publish(published_state, slot_images)
    engine.maybe_promote_next(published_state)
    engine.maybe_auto_counter(published_state)
    if vision_ms is not None:
        engine.vision_ms = vision_ms
    return native


def _update_capture_telemetry(
    engine: Engine,
    last_tick: float,
    prev_fps: float,
    source: str,
    static_frame: bool,
    captured_at: float,
    frame_time: float,
    has_video: bool,
) -> tuple[float, float]:
    now = time.monotonic()
    fps = prev_fps
    if not static_frame:
        if last_tick and source == engine.capture_source:
            sample = min(60.0, 1.0 / max(0.001, now - last_tick))
            fps = sample if fps == 0 else fps * 0.90 + sample * 0.10
        else:
            fps = 0.0
        last_tick = now
        engine.capture_fps = round(fps, 1) if fps else None
    engine.capture_ms = 0.0 if static_frame else round(
        ((time.time() if has_video else captured_at) - frame_time) * 1000, 1
    )
    engine.capture_source = source
    engine.controller_error = None
    return last_tick, fps


async def _run_vision_analysis(app: FastAPI, engine: Engine, setup, vision_lock: asyncio.Lock, video_frame, png, analyze_now: bool, static_frame: bool, controller: RealGameController):
    """Run CPU-bound vision frame decoding/matching off the event loop and update preview streams."""
    if app.state.vision is None:
        state = controller.state().model_copy(update={"connected": True, "match_active": False})
        return state, None, None, None, None

    battle_bounds = setup.reference["bounds"] if (setup and setup.reference) else None
    async with vision_lock:
        task = asyncio.create_task(asyncio.to_thread(
            process_phone_frame, app.state.vision, setup,
            video_frame, png, analyze_now, static_frame, battle_bounds,
        ))
        try:
            jpeg, debug_jpeg, state, raw_bgr, debug_bgr, vision_ms, slot_images = await asyncio.shield(task)
        except asyncio.CancelledError:
            await asyncio.gather(task, return_exceptions=True)
            raise
    async with engine.preview_condition:
        if jpeg is not None:
            engine.latest_preview_jpeg = jpeg
            engine.preview_version += 1
        if debug_jpeg is not None:
            engine.latest_debug_jpeg = debug_jpeg
            engine.debug_version += 1
        if jpeg is not None or debug_jpeg is not None:
            engine.preview_condition.notify_all()
    return state, raw_bgr, debug_bgr, vision_ms, slot_images


async def vision_loop(app: FastAPI, controller: RealGameController | None = None):
    """Stream phone video or snapshots, run computer vision, and publish arena state."""
    engine: Engine = app.state.engine
    if controller is None:
        controller = engine.game
    setup = getattr(app.state, "phone_setup", None)
    vision_lock = getattr(app.state, "vision_lock", None) or asyncio.Lock()
    native = (controller.state().screen_width, controller.state().screen_height)
    video = PhoneVideo(controller.adb) if hasattr(controller, "adb") else None
    stream = asyncio.create_task(video.run()) if (video and app.state.vision) else None
    sequence = 0
    consecutive_errors = 0
    last_tick = last_analysis = fps = 0.0
    last_vision_sig = last_error_sig = None

    try:
        while engine.game is controller:
            video_frame = None
            try:
                (
                    sequence, video_frame, png, static_frame,
                    width, height, frame_time, source,
                ) = await _capture_next_frame(video, stream, controller, sequence, bool(last_tick))
                consecutive_errors = 0
                analysis_interval = 0.45 if static_frame else 0.08
                analyze_now = source != engine.capture_source or time.monotonic() - last_analysis >= analysis_interval
                captured_at = time.time()

                state, raw_bgr, debug_bgr, vision_ms, slot_images = await _run_vision_analysis(
                    app, engine, setup, vision_lock, video_frame, png, analyze_now, static_frame, controller,
                )
                _store_frame_buffers(engine, png, raw_bgr, debug_bgr)
                if state is not None:
                    native = _publish_vision_state(
                        app, engine, controller, state, slot_images, native,
                        width, height, png is not None, frame_time, vision_ms,
                    )
                    last_analysis = time.monotonic()

                last_tick, fps = _update_capture_telemetry(
                    engine, last_tick, fps, source, static_frame, captured_at, frame_time, bool(video_frame),
                )
                last_error_sig = None
                if state is not None:
                    sig = (source, bool(state.match_active), bool(state.connected))
                    if sig != last_vision_sig:
                        last_vision_sig = sig
                        engine.emit(
                            "vision",
                            source=source,
                            match_active=bool(state.match_active),
                            connected=bool(state.connected),
                        )
            except asyncio.CancelledError:
                raise
            except (RuntimeError, OSError, TimeoutError, ValueError, struct.error, AttributeError) as exc:
                consecutive_errors += 1
                _LOGGER.warning("Phone capture cycle interrupted (%s): %s", consecutive_errors, exc)
                if consecutive_errors >= 3:
                    err_msg = "Phone capture interrupted."
                    engine.controller_error = err_msg
                    engine.capture_source = None
                    engine.capture_fps = None
                    if err_msg != last_error_sig:
                        last_error_sig = err_msg
                        engine.emit("vision_error", message=err_msg)
                    controller.publish(controller.state().model_copy(update={"connected": False, "match_active": False}))
                await asyncio.sleep(0.45 if consecutive_errors < 3 else 0.75)
            if not video_frame:
                await asyncio.sleep(0.05)
    finally:
        if stream:
            stream.cancel()
            await asyncio.gather(stream, return_exceptions=True)
