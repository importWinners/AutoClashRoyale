"""Procedural vision fixtures and an opt-in processing benchmark."""
import asyncio
import json
import os
import subprocess
import sys
import tracemalloc
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from backend.controller.adb import RealGameController, load_calibration
from backend.core.engine import Engine, InsufficientElixirError, validate
from backend.main import _vision_loop
from backend.models import Command, GameState, Position
from backend.vision.engine import VisionEngine
from backend.voice.parser import CARDS
from scripts.debug_vision import benchmark


DECK = tuple(CARDS)


def card_art(seed):
    rng = np.random.default_rng(seed)
    tiles = rng.integers(24, 224, size=(12, 12, 3), dtype=np.uint8)
    return cv2.resize(tiles, (48, 48), interpolation=cv2.INTER_NEAREST)


def make_frame(calibration, hand, elixir, size=(600, 1000), gain=1.0, offset=0):
    width, height = size
    frame = np.full((height, width, 3), 15, dtype=np.uint8)
    for index, name in enumerate(hand):
        seed = DECK.index(name) if name in DECK else len(DECK)
        crop = VisionEngine.crop(frame, calibration["slots"][index])
        art = cv2.resize(card_art(seed), (crop.shape[1], crop.shape[0]), interpolation=cv2.INTER_LINEAR)
        crop[:] = np.clip(art.astype(np.float32) * gain + offset, 0, 255).astype(np.uint8)
    bar = VisionEngine.crop(frame, calibration["elixir"])
    bar[:, :round(bar.shape[1] * elixir / 10)] = (220, 40, 220)
    return frame


def register_deck(vision, calibration, variants=1):
    for start in (0, 4):
        hand = DECK[start:start + 4]
        for variant in range(variants):
            frame = make_frame(calibration, hand, 0, gain=1 - 0.15 * variant, offset=8 * variant)
            for slot, card in enumerate(hand, 1):
                vision.register_template(frame, slot, card, f"fixture-{variant}.png")


@pytest.fixture
def calibrated_vision(tmp_path):
    calibration = load_calibration()
    vision = VisionEngine(calibration, tmp_path)
    register_deck(vision, calibration)
    return calibration, vision


@pytest.mark.parametrize("size", [(360, 640), (600, 1000), (1080, 1920)])
@pytest.mark.parametrize("gain,offset", [(1, 0), (0.28, 8), (1.15, 25)])
def test_all_slots_across_brightness_and_resolution(calibrated_vision, size, gain, offset):
    calibration, vision = calibrated_vision
    hand = DECK[:4]
    state = vision.analyze(make_frame(calibration, hand, 5, size, gain, offset))
    assert [card.card for card in state.hand] == list(hand)
    assert [card.slot for card in state.hand] == [1, 2, 3, 4]
    assert all(card.confidence >= 0.88 and card.cost == CARDS[card.card]["cost"] for card in state.hand)
    assert (state.screen_width, state.screen_height) == size
    assert state.elixir == 5


def test_hand_changes_and_unknown_card(calibrated_vision):
    calibration, vision = calibrated_vision
    first = vision.analyze(make_frame(calibration, DECK[:4], 9))
    assert [card.card for card in first.hand] == list(DECK[:4])
    next_hand = (DECK[7], DECK[5], "unknown", DECK[4])
    second, _, details = vision.diagnose(make_frame(calibration, next_hand, 2))
    assert [card.card for card in second.hand] == [DECK[7], DECK[5], None, DECK[4]]
    assert second.hand[2].confidence == 0
    assert details["slots"][2]["rejection"] == "below_threshold"
    assert second.elixir == 2


def test_reload_and_ambiguity_use_different_card_names(tmp_path):
    calibration = load_calibration()
    vision = VisionEngine(calibration, tmp_path)
    frame = make_frame(calibration, DECK[:4], 0)
    state, _, diagnostic = vision.diagnose(frame)
    assert all(card.card is None and card.confidence == 0 for card in state.hand)
    assert all(slot["rejection"] == "no_templates" for slot in diagnostic["slots"])
    name, rival = DECK[:2]
    vision.register_template(frame, 1, name, "first.png")
    vision.register_template(frame, 1, name, "second.png")
    assert vision.analyze(frame).hand[0].card == name
    vision.register_template(frame, 1, rival)
    corrupt = tmp_path / name / "invalid.png"
    corrupt.write_bytes(b"not a PNG")
    fresh_engine = VisionEngine(calibration, tmp_path)
    assert fresh_engine.reload_templates() == 3
    state, _, diagnostic = fresh_engine.diagnose(frame)
    assert state.hand[0].card is None and state.hand[0].confidence == 0
    assert diagnostic["slots"][0]["rejection"] == "ambiguous"


@pytest.mark.parametrize("frame", [None, np.zeros((0, 5, 3), np.uint8),
                                  np.zeros((5, 5), np.uint8), np.zeros((5, 5, 3), np.float32)])
def test_invalid_frame_fails_closed(tmp_path, frame):
    vision = VisionEngine(load_calibration(), tmp_path)
    state, overlay, diagnostic = vision.diagnose(frame)
    assert not state.connected and not state.match_active and overlay is None
    assert diagnostic["error"] == "invalid_frame"
    assert len(state.hand) == 4 and all(card.card is None for card in state.hand)
    assert state.elixir == state.elixir_confidence == 0
    with pytest.raises(ValueError, match="BGR"):
        vision.register_template(frame, 1, DECK[0])


def test_malformed_calibration_preserves_valid_slots(calibrated_vision):
    calibration, vision = calibrated_vision
    frame = make_frame(calibration, DECK[:4], 6)
    calibration["arena"] = "invalid"
    calibration["slots"] = [calibration["slots"][0], [0.5, 0, 0.2, 1], None]
    calibration["elixir_hsv"] = [[125, 90, 90], [250, 255, 255]]
    state, overlay, diagnostic = vision.diagnose(frame)
    assert [card.card for card in state.hand] == [DECK[0], None, None, None]
    assert overlay.shape == frame.shape
    assert not state.match_active and diagnostic["error"] == "invalid_arena_calibration"
    assert state.elixir_confidence == 0 and diagnostic["elixir"]["error"] == "invalid_elixir_hsv"
    assert diagnostic["slots"][1]["rejection"] == "invalid_slot_calibration"
    calibration["card_threshold"] = "bad"
    assert vision.diagnose(frame)[2]["slots"][0]["rejection"] == "invalid_card_threshold"
    calibration["elixir_hsv"] = [[125, 90, 90], [179, 255, 255]]
    calibration["elixir"] = [0.0, 0.0, 0.001, 0.1]
    assert vision.diagnose(frame)[2]["elixir"]["error"] == "invalid_elixir_calibration"


@pytest.mark.parametrize("size", [(360, 640), (1080, 1920)])
def test_every_elixir_level_with_gutters_and_noise(tmp_path, size):
    calibration = load_calibration()
    vision = VisionEngine(calibration, tmp_path)
    for expected in (*range(11), 3, 0):
        frame = make_frame(calibration, (), expected, size)
        bar = vision.crop(frame, calibration["elixir"])
        edges = np.rint(np.linspace(0, bar.shape[1], 11)).astype(int)
        for edge in edges[1:expected + 1]:
            bar[:, edge - 2:edge] = 15
        if expected <= 8:
            bar[:, -3:] = (220, 40, 220)
        state = vision.analyze(frame)
        assert state.elixir == expected
        assert state.elixir_confidence >= 0.78


def test_partial_elixir_segment_does_not_round_up(tmp_path):
    calibration = load_calibration()
    vision = VisionEngine(calibration, tmp_path)
    frame = make_frame(calibration, (), 2.55)
    state = vision.analyze(frame)
    assert state.elixir == 2
    assert state.elixir_confidence < 0.5


@pytest.mark.skipif(os.environ.get("VISION_BENCHMARK") != "1", reason="Set VISION_BENCHMARK=1 to measure latency")
def test_synthetic_vision_benchmark(tmp_path):
    calibration = load_calibration()
    vision = VisionEngine(calibration, tmp_path)
    register_deck(vision, calibration, variants=3)
    assert len(vision.templates) == 24
    frames = [make_frame(calibration, DECK[(index % 2) * 4:][:4], index, (1080, 1920), gain=0.55)
              for index in range(11)]
    report = {"fixture": "synthetic 1080x1920, four slots, 24 templates, elixir 0-10"}
    for draw in (False, True):
        result = benchmark(vision, frames, 500, draw)
        assert result["samples"] == 500 and 0 < result["mean_ms"] <= result["max_ms"]
        report["with_overlay" if draw else "without_overlay"] = result
    tracemalloc.start()
    try:
        vision.analyze_with_debug(frames[0])
        tracemalloc.reset_peak()
        start, _ = tracemalloc.get_traced_memory()
        for frame in frames:
            vision.analyze_with_debug(frame)
        current, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    report["memory"] = {
        "tracked_overlay_loop_peak_extra_bytes": peak - start,
        "tracked_overlay_loop_retained_delta_bytes": current - start,
        "one_input_frame_bytes": frames[0].nbytes,
        "template_matrix_bytes": vision._template_bank[1].nbytes,
    }
    print(json.dumps(report, indent=2))


def test_registration_and_debug_tools_with_local_overrides(tmp_path):
    root = Path(__file__).resolve().parents[1]
    screenshot = tmp_path / "fixture.png"
    calibration_path = tmp_path / "calibration.json"
    template_root = tmp_path / "cards"
    overlay = tmp_path / "overlay.png"
    report = tmp_path / "report.json"
    calibration = load_calibration()
    calibration_path.write_text(json.dumps(calibration), encoding="utf-8-sig")
    assert cv2.imwrite(str(screenshot), make_frame(calibration, DECK[:4], 6))
    overrides = ["--calibration", str(calibration_path), "--template-root", str(template_root)]
    register = [sys.executable, "scripts/register_card_template.py", str(screenshot),
                "--label", f"1={DECK[0]}", "--label", f"2={DECK[1]}", *overrides]
    subprocess.run(register, cwd=root, check=True, capture_output=True)
    repeated = subprocess.run(register, cwd=root, capture_output=True, text=True)
    assert repeated.returncode == 2 and "already exists" in repeated.stderr
    subprocess.run([sys.executable, "scripts/debug_vision.py", str(screenshot),
                    "--out", str(overlay), "--report", str(report), "--runs", "2", *overrides],
                   cwd=root, check=True, capture_output=True)

    output = json.loads(report.read_text(encoding="utf-8"))
    state = output["frames"][0]["state"]
    assert output["template_count"] == 2
    assert [card["card"] for card in state["hand"]] == [DECK[0], DECK[1], None, None]
    assert state["elixir"] == 6
    assert overlay.is_file()
    assert output["benchmark"]["with_overlay"]["mean_ms"] > 0


def test_flat_slot_cannot_be_registered_or_recognized(calibrated_vision):
    calibration, vision = calibrated_vision
    frame = make_frame(calibration, DECK[:4], 3)
    vision.crop(frame, calibration["slots"][0])[:] = (10, 180, 240)
    state, _, diagnostic = vision.diagnose(frame)
    assert state.hand[0].card is None and state.hand[0].confidence == 0
    assert diagnostic["slots"][0]["rejection"] == "insufficient_card_detail"
    with pytest.raises(ValueError, match="insufficient texture"):
        vision.register_template(frame, 1, DECK[0])


def test_detached_elixir_cannot_count_as_part_of_bar(tmp_path):
    calibration = load_calibration()
    frame = make_frame(calibration, (), 10)
    vision = VisionEngine(calibration, tmp_path)
    bar = vision.crop(frame, calibration["elixir"])
    bar[:, round(bar.shape[1] * 0.2):round(bar.shape[1] * 0.3)] = 15
    state, _, diagnostic = vision.diagnose(frame)
    assert diagnostic["elixir"]["raw_count"] == 10
    assert diagnostic["elixir"]["interior_gap"] == 3
    assert state.elixir == 2 and state.elixir_confidence < 0.8


@pytest.mark.parametrize("brightness", [0.45, 0.7, 1.0])
def test_elixir_within_calibrated_brightness_range(tmp_path, brightness):
    calibration = load_calibration()
    vision = VisionEngine(calibration, tmp_path)
    for count in range(11):
        frame = make_frame(calibration, (), count)
        bar = vision.crop(frame, calibration["elixir"])
        bar[:] = np.rint(bar * brightness).astype(np.uint8)
        state = vision.analyze(frame)
        assert state.elixir == count
        assert state.elixir_confidence == 1


def test_dim_elixir_is_not_reported_as_confidently_empty(tmp_path):
    calibration = load_calibration()
    vision = VisionEngine(calibration, tmp_path)
    frame = make_frame(calibration, (), 7)
    bar = vision.crop(frame, calibration["elixir"])
    bar[:] = np.rint(bar * 0.3).astype(np.uint8)
    state, _, details = vision.diagnose(frame)
    assert details["elixir"]["suspected_dim_fill"]
    assert state.elixir == 0 and state.elixir_confidence < 0.8


def test_first_confident_frame_updates_affordability(calibrated_vision):
    calibration, vision = calibrated_vision
    card = DECK[0]
    cost = CARDS[card]["cost"]
    command = Command(command_id="synthetic", card=card,
                      position=Position(zone="middle", x=0.5, y=0.75), original_text=card)
    for count in (10, 10, 10, cost - 1, cost - 1, cost - 1, cost):
        gain = 0.28 if count < cost else 1
        state = vision.analyze(make_frame(calibration, DECK[:4], count, gain=gain))
        assert state.hand[0].card == card and state.hand[0].cost == cost
        assert state.elixir == count
        if count < cost:
            with pytest.raises(InsufficientElixirError):
                validate(command, state)
        else:
            assert validate(command, state) == 1


def test_normalized_crop_and_overlay_coordinates(tmp_path):
    calibration = {
        "arena": [0.05, 0.1, 0.95, 0.6],
        "slots": [[0.1, 0.7, 0.25, 0.8], [0.3, 0.7, 0.45, 0.8],
                  [0.5, 0.7, 0.65, 0.8], [0.7, 0.7, 0.85, 0.8]],
        "elixir": [0.1, 0.9, 0.9, 0.95],
    }
    frame = np.zeros((200, 400, 3), dtype=np.uint8)
    frame[:, :, 0] = np.arange(400).astype(np.uint8)
    frame[:, :, 1] = np.arange(200).astype(np.uint8)[:, None]
    original = frame.copy()
    engine = VisionEngine(calibration, tmp_path)
    state, overlay = engine.analyze_with_debug(frame)
    assert state.match_active
    for slot, x in zip(calibration["slots"], (40, 120, 200, 280)):
        np.testing.assert_array_equal(engine.crop(frame, slot), frame[140:160, x:x + 60])
        np.testing.assert_array_equal(overlay[140, x], [80, 80, 255])
    assert engine.crop(frame, calibration["elixir"]).shape == (10, 320, 3)
    np.testing.assert_array_equal(overlay[180, 40], [220, 100, 255])
    np.testing.assert_array_equal(frame, original)


def test_frame_processing_uses_cached_templates_and_no_disk(calibrated_vision, monkeypatch):
    calibration, vision = calibrated_vision
    frame = make_frame(calibration, DECK[:4], 5)
    assert all(np.shares_memory(template, vision._template_bank[1]) for _, template in vision.templates)

    def unexpected_io(*args, **kwargs):
        pytest.fail("Vision frame processing must use in-memory data.")

    for method in ("read_bytes", "write_bytes", "glob"):
        monkeypatch.setattr(Path, method, unexpected_io)
    monkeypatch.setattr(cv2, "imread", unexpected_io)
    monkeypatch.setattr(cv2, "imwrite", unexpected_io)
    assert vision.analyze_with_debug(frame)[0].hand[0].card == DECK[0]


def test_backend_vision_loop_publishes_synthetic_frame(calibrated_vision):
    calibration, vision = calibrated_vision
    frame = make_frame(calibration, DECK[:4], 5)
    ok, png = cv2.imencode(".png", frame)
    assert ok

    class CaptureFixture:
        async def capture(self):
            if engine.frame_id:
                raise asyncio.CancelledError
            return png.tobytes()

    capture = CaptureFixture()
    controller = RealGameController(capture, calibration)
    engine = Engine(controller)
    app = SimpleNamespace(state=SimpleNamespace(engine=engine, adb=capture, vision=vision))
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(_vision_loop(app))

    state = GameState.model_validate_json(controller.latest_state.model_dump_json())
    assert [(card.slot, card.card, card.cost) for card in state.hand] == [
        (slot, card, CARDS[card]["cost"]) for slot, card in enumerate(DECK[:4], 1)
    ]
    assert state.elixir == 5 and engine.frame_id == 1 and engine.controller_error is None
    assert engine.vision_ms >= 0
    debug_bytes = engine.latest_debug_png or engine.latest_debug_jpeg
    image = cv2.imdecode(np.frombuffer(debug_bytes, np.uint8), cv2.IMREAD_COLOR)
    assert image.shape == frame.shape and not np.array_equal(image, frame)


def test_enemy_tower_collapse_detection_with_hysteresis(calibrated_vision):
    calibration, vision = calibrated_vision
    al, at, ar, ab = calibration["arena"]
    base = make_frame(calibration, DECK[:4], 6)
    h, w = base.shape[:2]

    def paint_tower(img, left=True, intact=True):
        nx = 0.20 if left else 0.80
        cx = round((al + nx * (ar - al)) * w)
        cy = round((at + 0.18 * (ab - at)) * h)
        color = (25, 25, 235) if intact else (40, 90, 40)
        cv2.rectangle(img, (cx - 16, cy - 12), (cx + 16, cy + 12), color, -1)

    intact_frame = base.copy()
    paint_tower(intact_frame, left=True, intact=True)
    paint_tower(intact_frame, left=False, intact=True)
    st0 = vision.analyze(intact_frame)
    assert st0.enemy_left_destroyed is False and st0.enemy_right_destroyed is False

    left_fallen_frame = base.copy()
    paint_tower(left_fallen_frame, left=True, intact=False)
    paint_tower(left_fallen_frame, left=False, intact=True)
    # Paint gray/brown rubble slab inside fallen left tower to ensure rubble never blocks collapse detection
    lx = round((al + 0.20 * (ar - al)) * w)
    ly = round((at + 0.16 * (ab - at)) * h)
    cv2.rectangle(left_fallen_frame, (lx - 14, ly - 10), (lx + 14, ly + 10), (95, 105, 115), -1)
    for _ in range(4):
        st_mid = vision.analyze(left_fallen_frame)
        assert st_mid.enemy_left_destroyed is False
    st_open = vision.analyze(left_fallen_frame)
    assert st_open.enemy_left_destroyed is True
    assert st_open.enemy_right_destroyed is False

    # Joining mid-match with right tower already destroyed also detects collapse after streak
    vision_mid = calibrated_vision[1].__class__(calibration, vision.template_root)
    right_already_down = base.copy()
    paint_tower(right_already_down, left=True, intact=True)
    paint_tower(right_already_down, left=False, intact=False)
    for _ in range(11):
        st_wait = vision_mid.analyze(right_already_down)
        assert st_wait.enemy_right_destroyed is False
    st_mid_open = vision_mid.analyze(right_already_down)
    assert st_mid_open.enemy_left_destroyed is False
    assert st_mid_open.enemy_right_destroyed is True


def test_enemy_threat_detection_ignores_static_towers(calibrated_vision):
    calibration, vision = calibrated_vision
    al, at, ar, ab = calibration["arena"]
    frame = make_frame(calibration, DECK[:4], 6)
    h, w = frame.shape[:2]

    # Paint static enemy tower HP bars (must be ignored)
    for nx in (0.20, 0.80):
        tx, ty = round((al + nx * (ar - al)) * w), round((at + 0.18 * (ab - at)) * h)
        cv2.rectangle(frame, (tx - 16, ty - 12), (tx + 16, ty + 12), (20, 20, 240), -1)

    # Paint a moving enemy HP bar in friendly half (~F2: x=0.25, y=0.69)
    ex, ey = round((al + 0.25 * (ar - al)) * w), round((at + 0.69 * (ab - at)) * h)
    cv2.rectangle(frame, (ex - 10, ey - 3), (ex + 10, ey + 3), (15, 15, 245), -1)

    st = vision.analyze(frame)
    assert len(st.enemy_threats) == 1
    assert st.enemy_threats[0].zone == "F2"
    assert st.enemy_threats[0].lane == "left"
    assert st.enemy_threats[0].severity == "high"
    assert 0.08 <= st.enemy_threats[0].w <= 0.16
    assert 0.09 <= st.enemy_threats[0].h <= 0.18


def test_enemy_threat_detection_ignores_red_toast_and_own_tower_rubble(calibrated_vision):
    calibration, vision = calibrated_vision
    al, at, ar, ab = calibration["arena"]
    frame = make_frame(calibration, DECK[:4], 1)
    h, w = frame.shape[:2]

    # Centered horizontal red toast text ("Not enough Elixir!" across row F/G)
    toast_y = round((at + 0.77 * (ab - at)) * h)
    for x0, x1 in ((0.27, 0.35), (0.39, 0.56), (0.60, 0.74)):
        cv2.rectangle(
            frame,
            (round((al + x0 * (ar - al)) * w), toast_y - 4),
            (round((al + x1 * (ar - al)) * w), toast_y + 4),
            (18, 18, 240),
            -1,
        )

    # Own destroyed Right Princess Tower rubble sparks (~H5/H6)
    rx = round((al + 0.80 * (ar - al)) * w)
    ry = round((at + 0.83 * (ab - at)) * h)
    cv2.rectangle(frame, (rx - 10, ry - 4), (rx + 10, ry + 4), (15, 110, 240), -1)

    # Real enemy unit at E6 (x=0.84, y=0.57)
    ex = round((al + 0.84 * (ar - al)) * w)
    ey = round((at + 0.57 * (ab - at)) * h)
    cv2.rectangle(frame, (ex - 9, ey - 3), (ex + 9, ey + 3), (15, 15, 245), -1)

    st = vision.analyze(frame)
    assert [t.zone for t in st.enemy_threats] == ["E6"]


def test_unaffordable_greyed_out_cards_still_recognized(calibrated_vision):
    calibration, vision = calibrated_vision
    frame = make_frame(calibration, DECK[:4], 1)
    # Desaturate slots into grayscale while preserving card art luminance
    for sx1, sy1, sx2, sy2 in calibration["slots"]:
        x1, y1 = round(sx1 * frame.shape[1]), round(sy1 * frame.shape[0])
        x2, y2 = round(sx2 * frame.shape[1]), round(sy2 * frame.shape[0])
        gray = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
        frame[y1:y2, x1:x2] = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    st = vision.analyze(frame)
    assert [c.card for c in st.hand] == list(DECK[:4])
