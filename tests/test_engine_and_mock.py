import asyncio
import time
import pytest

from backend.core.engine import Engine, InsufficientElixirError, validate
from backend.mock.game import MockGame
from backend.models import Command, Position


def make_cmd(card: str, zone: str = "middle", x: float = 0.5, y: float = 0.65) -> Command:
    return Command(
        command_id="test-1",
        card=card,
        position=Position(zone=zone, x=x, y=y),
        original_text=f"{card} {zone}",
    )


def test_validation_rules():
    game = MockGame(elixir=8)
    state = game.state()

    # Valid troop on own side
    assert validate(make_cmd("Valkyrie"), state) == 1

    # Spell allowed on enemy side
    assert validate(make_cmd("Fireball", "right tower", 0.77, 0.23), state) == 2

    # Troop rejected on enemy side
    with pytest.raises(ValueError, match="your side"):
        validate(make_cmd("Valkyrie", "right tower", 0.77, 0.23), state)

    # Missing card from hand
    with pytest.raises(ValueError, match="not currently in your hand"):
        validate(make_cmd("Giant"), state)

    # Insufficient elixir raises InsufficientElixirError
    low_state = state.model_copy(update={"elixir": 2.0})
    with pytest.raises(InsufficientElixirError, match="requires 4 elixir"):
        validate(make_cmd("Valkyrie"), low_state)

    # Low confidence rejected
    low_conf = state.model_copy(update={"elixir_confidence": 0.4})
    with pytest.raises(ValueError, match="confidence is too low"):
        validate(make_cmd("Valkyrie"), low_conf)

    # Stale state rejected
    stale = state.model_copy(update={"timestamp": time.time() - 5})
    with pytest.raises(ValueError, match="recent"):
        validate(make_cmd("Valkyrie"), stale)


def test_dynamic_pocket_and_special_card_rules():
    deck = ["Valkyrie", "Miner", "The Log", "Barbarian Barrel", "Giant", "Arrows", "Archers", "Zap"]
    game = MockGame(deck=deck, elixir=10)
    intact = game.state()

    # Miner tunnels anywhere, even behind intact enemy towers
    assert validate(make_cmd("Miner", "A5", 0.75, 0.06), intact) == 2

    # Rolling ground spells obey territory rules (cannot deploy deep behind intact enemy towers)
    with pytest.raises(ValueError, match="your side"):
        validate(make_cmd("The Log", "B2", 0.25, 0.19), intact)
    with pytest.raises(ValueError, match="your side"):
        validate(make_cmd("Barbarian Barrel", "D2", 0.25, 0.43), intact)

    # Left troop pocket (C1-D3) rejected while left tower intact, unlocked once destroyed
    with pytest.raises(ValueError, match="left tower"):
        validate(make_cmd("Valkyrie", "D2", 0.25, 0.43), intact)

    game.enemy_left_destroyed = True
    left_down = game.state()
    assert validate(make_cmd("Valkyrie", "D2", 0.25, 0.43), left_down) == 1
    assert validate(make_cmd("The Log", "C2", 0.25, 0.31), left_down) == 3

    # Right pocket stays locked until right tower falls; deep back (y < 0.25) stays locked
    with pytest.raises(ValueError, match="right tower"):
        validate(make_cmd("Valkyrie", "D5", 0.75, 0.43), left_down)
    with pytest.raises(ValueError, match="unlocked enemy pocket"):
        validate(make_cmd("Valkyrie", "A2", 0.25, 0.06), left_down)

    game.enemy_right_destroyed = True
    both_down = game.state()
    assert validate(make_cmd("Valkyrie", "D5", 0.75, 0.43), both_down) == 1

    # Verify all 6 left pocket cells (C1-C3, D1-D3) vs all 6 right pocket cells (C4-C6, D4-D6)
    from backend.voice.parser import parse as parse_cmd
    left_cells = ("C1", "C2", "C3", "D1", "D2", "D3")
    right_cells = ("C4", "C5", "C6", "D4", "D5", "D6")
    only_left_down = game.state().model_copy(update={"enemy_left_destroyed": True, "enemy_right_destroyed": False})
    for zone in left_cells:
        cmd = parse_cmd(f"Valkyrie {zone}")[0]
        assert validate(cmd, only_left_down) == 1
    for zone in right_cells:
        cmd = parse_cmd(f"Valkyrie {zone}")[0]
        with pytest.raises(ValueError, match="right tower"):
            validate(cmd, only_left_down)

    only_right_down = game.state().model_copy(update={"enemy_left_destroyed": False, "enemy_right_destroyed": True})
    for zone in right_cells:
        cmd = parse_cmd(f"Valkyrie {zone}")[0]
        assert validate(cmd, only_right_down) == 1
    for zone in left_cells:
        cmd = parse_cmd(f"Valkyrie {zone}")[0]
        with pytest.raises(ValueError, match="left tower"):
            validate(cmd, only_right_down)


def test_ai_tactical_counter_and_voice_trigger():
    from backend.models import EnemyThreat

    async def scenario():
        game = MockGame(elixir=8, delay=0.01, regen_seconds=100.0)
        game.enemy_threats = [EnemyThreat(zone="F2", x=0.25, y=0.69, lane="left", severity="high")]
        engine = Engine(game, wait_for_elixir=False)
        cmds = engine.submit("defend", from_voice=True)
        assert len(cmds) == 1
        assert cmds[0].card in {"Valkyrie", "Knight", "Mini P.E.K.K.A", "Fireball"}
        await engine.worker
        assert engine.history[0]["status"] == "simulated"

        # Voice "AUTO PLAY ON" / "AUTO PLAY OFF" toggles engine.auto_counter
        engine.auto_counter = False
        engine.submit("AUTO PLAY ON", from_voice=True)
        assert engine.auto_counter is True
        if engine.worker:
            await engine.worker
        engine.submit("AUTO PLAY OFF", from_voice=True)
        assert engine.auto_counter is False

        # Auto-play also launches proactive tower pushes with no active threats
        game.enemy_threats = []
        game.elixir = 8.0
        engine.auto_counter = True
        engine._last_auto_at = 0.0
        auto_cmds = engine.maybe_auto_counter()
        assert len(auto_cmds) == 1
        await engine.worker
        assert engine.history[0]["status"] == "simulated"

    asyncio.run(scenario())


def test_mock_sequential_execution_and_rotation():
    async def scenario():
        game = MockGame(elixir=9, delay=0.02, regen_seconds=100.0)
        engine = Engine(game, wait_for_elixir=False)
        initial_hand = list(game.hand)

        cmds = engine.submit("Valkyrie middle, then Fireball right bridge")
        assert len(cmds) == 2
        await engine.worker

        assert len(engine.history) == 2
        assert all(row["status"] == "simulated" for row in engine.history)
        assert game.hand[0] != initial_hand[0]
        assert game.hand[1] != initial_hand[1]
        assert engine.metrics()["samples"] == 2

        # Novelty "next <card> <position>" arms upcoming card & promotes at highest priority when it enters hand
        deck = ["Knight", "Archers", "Minions", "Musketeer", "Fireball", "Giant", "Arrows", "Mini P.E.K.K.A"]
        game2 = MockGame(deck=deck, elixir=10, delay=0.01, regen_seconds=100.0)
        engine2 = Engine(game2, wait_for_elixir=False)
        armed = engine2.submit("next Fireball B5")
        assert len(armed) == 1 and armed[0].action == "next"
        assert engine2.next_command is not None and engine2.next_command.card == "Fireball"

        # Playing Knight cycles Fireball (5th in deck) into active hand -> auto-promotes & deploys Fireball B5!
        engine2.submit("Knight E3")
        while engine2.worker and not engine2.worker.done():
            await engine2.worker
        assert engine2.next_command is None
        deployed_cards = [row["card"] for row in engine2.history]
        assert deployed_cards[0] == "Fireball"
        assert engine2.history[0]["position"]["zone"] == "B5"
        assert engine.metrics()["p50_ms"] is not None

    asyncio.run(scenario())


def test_next_command_waits_for_elixir_and_confidence_then_autodeploys():
    async def scenario():
        deck = ["Knight", "Archers", "Minions", "Giant", "Fireball", "Arrows", "Musketeer", "Mini P.E.K.K.A"]
        # Giant costs 5; start at 2 elixir with 0.05s/elixir regen so it auto-deploys once >= 5
        game = MockGame(deck=deck, elixir=2.0, delay=0.01, regen_seconds=0.05)
        engine = Engine(game, wait_for_elixir=True, wait_timeout_s=0.1)
        engine.auto_counter = True

        # Low-confidence entrance or <5 elixir must keep next_command armed without dropping
        low_conf_state = game.state().model_copy(
            update={
                "elixir": 6.0,
                "hand": [
                    *game.state().hand[:3],
                    game.state().hand[3].model_copy(update={"confidence": 0.80}),
                ],
            }
        )
        armed = engine.submit("play next Giant E1")
        assert armed[0].action == "next"
        assert engine.next_command is not None
        assert engine.maybe_promote_next(low_conf_state) is False
        assert engine.next_command is not None

        # Auto-counter must hold elixir while Giant is waiting in hand
        assert engine.maybe_auto_counter(game.state()) == []

        while engine.worker and not engine.worker.done():
            await engine.worker
        assert engine.next_command is None
        assert engine.history[0]["card"] == "Giant"
        assert engine.history[0]["position"]["zone"] == "E1"
        assert engine.history[0]["status"] == "simulated"

    asyncio.run(scenario())


def test_one_word_auto_aim_and_elixir_leak_shield(monkeypatch):
    from backend.models import EnemyThreat

    async def scenario():
        deck = ["Arrows", "Archers", "Knight", "Musketeer", "Fireball", "Giant", "Minions", "Mini P.E.K.K.A"]
        game = MockGame(deck=deck, elixir=10.0, delay=0.01, regen_seconds=100.0)
        game.enemy_threats = [EnemyThreat(zone="E5", x=0.75, y=0.5625, lane="right", severity="high")]
        engine = Engine(game, wait_for_elixir=False)
        engine.auto_counter = False

        # One-word Auto-Aim for spell leads enemy threat & tags history as Auto-Aim
        cmds = engine.submit("Arrows", from_voice=True)
        assert len(cmds) == 1
        assert cmds[0].card == "Arrows"
        assert cmds[0].position.y >= 0.56
        await engine.worker
        assert engine.history[0]["tag"] == "Auto-Aim"
        assert any(ev["type"] == "auto_aim" for ev in engine.events)

        # One-word Auto-Aim for troop intercepts 1-2 tiles ahead in legal territory
        cmds_troop = engine.submit("Knight", from_voice=True)
        assert len(cmds_troop) == 1
        assert cmds_troop[0].card == "Knight"
        assert cmds_troop[0].position.y >= 0.53
        await engine.worker

        # Elixir Leak Shield triggers after >= 1.5s idle at 10 elixir even with Auto Play Off
        base_t = engine._last_voice_at + 10.0
        fake_now = [base_t]
        monkeypatch.setattr("backend.core.engine.monotonic", lambda: fake_now[0])
        game.elixir = 10.0
        game.enemy_threats = []
        assert engine.maybe_leak_shield(game.state()) == []  # starts 1.5s timer
        fake_now[0] = base_t + 1.6
        shield_cmds = engine.maybe_leak_shield(game.state())
        assert len(shield_cmds) == 1
        assert shield_cmds[0].position.zone in {"H2", "H5"}
        assert any(ev["type"] == "leak_shield" for ev in engine.events)
        await engine.worker
        assert engine.history[0]["tag"] == "Leak Shield"

    asyncio.run(scenario())


def test_waiting_queue_and_emergency_stop():
    async def scenario():
        game = MockGame(elixir=2, delay=0.01, regen_seconds=0.1)
        engine = Engine(game, wait_for_elixir=True, wait_timeout_s=2.0)

        engine.submit("Valkyrie middle")
        await engine.worker
        assert engine.history[0]["status"] == "simulated"

        assert len(engine.submit("Valkyrie middle", from_voice=True)) == 1
        assert engine.submit("Valkyrie middle", from_voice=True) == []

        engine.emergency()
        with pytest.raises(ValueError, match="Emergency stop"):
            engine.submit("Knight left")

    asyncio.run(scenario())
