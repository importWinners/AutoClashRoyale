"""Event-driven command queue, territory rules, elixir waiting, and latency metrics engine."""
import asyncio
from collections import deque
import logging
from time import monotonic, time
from typing import Literal, Protocol

_LOGGER = logging.getLogger(__name__)

from backend.models import Command, ExecutionResult, GameState, Position
from backend.voice.parser import CARDS, CONTROL, normalize, parse


class InsufficientElixirError(ValueError):
    """Raised when a command is valid except for insufficient current elixir."""


class GameController(Protocol):
    def state(self) -> GameState: ...
    async def deploy(self, slot: int, position: Position) -> tuple[str, str]: ...


ANYWHERE_TROOPS = {"Miner"}
TERRITORY_SPELLS = {"The Log", "Barbarian Barrel"}
POCKET_MIN_Y = 0.25


def card_placement_mode(card: str) -> Literal["anywhere", "territory"]:
    """Return whether a card can deploy anywhere or must obey unlocked territory."""
    if card in ANYWHERE_TROOPS:
        return "anywhere"
    details = CARDS.get(card)
    if details and details.get("type") == "spell" and card not in TERRITORY_SPELLS:
        return "anywhere"
    return "territory"


def is_position_allowed(card: str, x: float, y: float, state: GameState) -> tuple[bool, str | None]:
    """Check Clash Royale territory rules for card placement, including destroyed-tower pockets."""
    if card_placement_mode(card) == "anywhere":
        return True, None
    if y >= 0.5:
        return True, None
    if y < POCKET_MIN_Y:
        return False, f"{card} must stay on your side of the arena (or inside an unlocked enemy pocket)."
    side_destroyed = state.enemy_left_destroyed if x < 0.5 else state.enemy_right_destroyed
    if side_destroyed:
        return True, None
    side_name = "left" if x < 0.5 else "right"
    return False, (
        f"This card must be placed on your side of the arena until the opponent's {side_name} tower is destroyed."
    )


def validate(command: Command, state: GameState) -> int:
    if not state.connected or not state.match_active or time() - state.timestamp > 2:
        raise ValueError("A recent, connected, active game state is required.")
    card = next((item for item in state.hand if item.card == command.card), None)
    if card is None or card.cost is None:
        raise ValueError(f"{command.card} is not currently in your hand.")
    if card.confidence < 0.85 or state.elixir_confidence < 0.8:
        raise ValueError("Card or elixir recognition confidence is too low.")
    allowed, reason = is_position_allowed(command.card, command.position.x, command.position.y, state)
    if not allowed:
        raise ValueError(reason)
    if state.elixir < card.cost:
        raise InsufficientElixirError(
            f"{command.card} requires {card.cost} elixir; you have {int(state.elixir)}."
        )
    return card.slot


class Engine:
    """Central event-driven command validator, action queue, and metrics tracker."""

    def __init__(
        self,
        game: GameController,
        wait_for_elixir: bool = True,
        wait_timeout_s: float = 8.0,
        dedup_window_s: float = 1.5,
    ):
        self.game = game
        self.mode: Literal["Simulation", "Dry Run", "Live"] = "Simulation"
        self.wait_for_elixir = wait_for_elixir
        self.wait_timeout_s = wait_timeout_s
        self.dedup_window_s = dedup_window_s

        self.pending: deque[tuple[Command, float]] = deque()
        self.history: deque[dict] = deque(maxlen=30)
        self.events: deque[dict] = deque(maxlen=60)
        self.parse_latencies: deque[float] = deque(maxlen=50)
        self.speech_latencies: deque[float] = deque(maxlen=50)

        self.sequence = 0
        self.worker: asyncio.Task | None = None
        self.current: Command | None = None
        self.next_command: Command | None = None
        self.wait_deadline: float | None = None
        self.stopped = False
        self.auto_counter = False
        self.leak_shield = True
        self._last_auto_at = 0.0
        self._full_elixir_since: float | None = None
        self._last_leak_shield_at = 0.0
        self._threat_prev: tuple[float, float, float] | None = None
        self._threat_velocity: tuple[float, float] = (0.0, 0.0)
        self._command_tags: dict[str, str] = {}
        self.stop_listening = lambda: None
        self.announce = lambda message: None
        self.previous_position: Position | None = None
        self.pointer_position: Position | None = None

        self._last_voice_text = ""
        self._last_voice_at = 0.0

        # Live controller / vision telemetry
        self.latest_frame_png: bytes | None = None
        self.latest_debug_png: bytes | None = None
        self.latest_frame_bgr = None
        self.latest_debug_bgr = None
        self.latest_preview_jpeg: bytes | None = None
        self.latest_debug_jpeg: bytes | None = None
        self.preview_version = 0
        self.debug_version = 0
        self.preview_condition = asyncio.Condition()
        self.capture_source: str | None = None
        self.frame_id = 0
        self.vision_ms: float | None = None
        self.capture_ms: float | None = None
        self.capture_fps: float | None = None
        self.controller_error: str | None = None
        self.mic_level: int = 0

    def emit(self, kind: str, **data) -> None:
        self.sequence += 1
        self.events.append({"sequence": self.sequence, "type": kind, "timestamp": time(), **data})

    def wait_remaining_s(self) -> float | None:
        if self.wait_deadline is None or self.current is None:
            return None
        return round(max(0.0, self.wait_deadline - monotonic()), 1)

    def clear_next(self) -> None:
        """Disarm any pre-planned high-priority Next-card deployment."""
        if self.next_command is not None:
            armed = self.next_command
            self.next_command = None
            self.emit("next_cleared", card=armed.card, zone=armed.position.zone)

    def _active_hand_cards(self, state: GameState | None = None) -> list[str]:
        st = state or self.game.state()
        return [card.card for card in st.hand if card.card]

    def _arm_next_command(self, cmd: Command, st: GameState) -> None:
        """Save a Next-card deployment marker and immediately promote once card and elixir are ready."""
        allowed, reason = is_position_allowed(cmd.card, cmd.position.x, cmd.position.y, st)
        if not allowed:
            raise ValueError(reason)
        self.next_command = cmd
        self.previous_position = cmd.position
        self.emit(
            "next_armed",
            card=cmd.card,
            zone=cmd.position.zone,
            x=cmd.position.x,
            y=cmd.position.y,
        )
        promoted = self.maybe_promote_next(st)
        if not promoted and st.simulated and self.wait_for_elixir and (self.worker is None or self.worker.done()):
            self.worker = asyncio.create_task(self.run())

    def maybe_promote_next(self, state: GameState | None = None) -> bool:
        """Promote armed Next command to head of pending queue once in hand with enough elixir."""
        armed = self.next_command
        if armed is None or self.stopped:
            return False
        st = state or self.game.state()
        if not st.connected or not st.match_active or time() - st.timestamp > 2:
            return False
        slot_card = next((item for item in st.hand if item.card == armed.card and item.confidence >= 0.85), None)
        if slot_card is None or slot_card.cost is None:
            return False
        if st.elixir_confidence < 0.8 or st.elixir < slot_card.cost:
            return False
        allowed, _ = is_position_allowed(armed.card, armed.position.x, armed.position.y, st)
        if not allowed:
            return False
        self.next_command = None
        deploy_cmd = armed.model_copy(update={"action": "deploy", "timestamp": time()})
        # Highest priority: jump ahead of all queued actions and Auto-Play
        self.pending.appendleft((deploy_cmd, monotonic()))
        if self.worker is None or self.worker.done():
            self.worker = asyncio.create_task(self.run())
        self.emit("next_promoted", card=deploy_cmd.card, zone=deploy_cmd.position.zone)
        return True

    def submit(
        self,
        text: str,
        from_voice: bool = False,
        speech_latency_ms: float = 0.0,
        pointer: Position | None = None,
    ) -> list[Command]:
        normalized = normalize(text)
        control = CONTROL.get(normalized)
        if control:
            if control == "stop":
                self.stop_listening()
            elif control == "emergency":
                self.stop_listening()
                self.emergency()
            elif control == "clear_next":
                self.clear_next()
            elif control == "auto_on":
                if self.stopped:
                    raise ValueError("Emergency stop is active. Resume before enabling Auto Play.")
                self.auto_counter = True
                self.emit("auto_counter", enabled=True)
                self.maybe_auto_counter()
            elif control == "auto_off":
                self.auto_counter = False
                self.emit("auto_counter", enabled=False)
            elif control == "ai":
                if self.stopped:
                    raise ValueError("Emergency stop is active. Resume before submitting.")
                return self.submit_ai_move(from_voice=from_voice, speech_latency_ms=speech_latency_ms)
            else:
                self.clear(one=control == "cancel")
            return []
        if self.stopped:
            raise ValueError("Emergency stop is active. Resume before submitting.")
        now = monotonic()
        if from_voice and normalized == self._last_voice_text and (now - self._last_voice_at) < self.dedup_window_s:
            return []
        if from_voice:
            self._last_voice_text = normalized
            self._last_voice_at = now

        start = monotonic()
        st = self.game.state()
        active_pointer = pointer or self.pointer_position
        try:
            commands = parse(
                text,
                self.previous_position,
                active_pointer if pointer is not None else None,
                hand_cards=self._active_hand_cards(st),
            )
        except ValueError as err:
            commands = self._try_auto_aim_or_pointer(text, st, active_pointer, err)
        parse_ms = (monotonic() - start) * 1000
        self.parse_latencies.append(parse_ms)

        deploy_cmds = [cmd for cmd in commands if cmd.action != "next"]
        next_cmds = [cmd for cmd in commands if cmd.action == "next"]
        if len(self.pending) + len(deploy_cmds) > 32:
            raise ValueError("The queue is full.")
        self.previous_position = commands[-1].position
        self.emit("parsed", latency_ms=parse_ms, count=len(commands))
        if deploy_cmds:
            self.pending.extend((command, start - speech_latency_ms / 1000) for command in deploy_cmds)
            if self.worker is None or self.worker.done():
                self.worker = asyncio.create_task(self.run())
        for next_cmd in next_cmds:
            self._arm_next_command(next_cmd, st)
        return commands

    def clear(self, one: bool = False) -> None:
        while self.pending:
            command, start = self.pending.popleft()
            self.record(command, start, "cancelled", "Removed from queue.")
            if one:
                break

    def emergency(self) -> None:
        self.stopped = True
        self.auto_counter = False
        self.next_command = None
        self.wait_deadline = None
        self.clear()
        self.emit("emergency_stop", message="Emergency stop activated.")
        if self.worker and not self.worker.done():
            self.worker.cancel()
            self.worker = None

    def submit_ai_move(self, from_voice: bool = False, speech_latency_ms: float = 0.0) -> list[Command]:
        from backend.core.tactics import recommend_counter_move

        state = self.game.state()
        rec = recommend_counter_move(state)
        if rec is None:
            raise ValueError("No legal AI counter play available for current elixir, hand, or threats.")
        self.emit("ai_move", card=rec["card"], zone=rec["zone"], reason=rec["reason"])
        pointer = Position(zone=rec["zone"], x=rec["x"], y=rec["y"])
        return self.submit(
            f"{rec['card']} {rec['zone']}",
            from_voice=from_voice,
            speech_latency_ms=speech_latency_ms,
            pointer=pointer,
        )

    def _try_auto_aim_or_pointer(
        self,
        text: str,
        st: GameState,
        active_pointer: Position | None,
        original_error: ValueError,
    ) -> list[Command]:
        """Resolve bare card names via live enemy Auto-Aim first, then active mouse pointer."""
        from uuid import uuid4
        from backend.core.tactics import auto_aim_position
        from backend.voice.parser import FILLER, _strip_next_prefix, match_card, normalize

        hand = self._active_hand_cards(st)
        words = normalize(text).split()
        is_next, active_words = _strip_next_prefix(words)
        cleaned = " ".join(w for w in active_words if w not in FILLER).strip()
        if cleaned:
            target_hand = None if is_next else hand
            try:
                card, confidence = match_card(cleaned, hand_cards=target_hand)
            except ValueError:
                card = None
                confidence = 0.0
            if card is not None and st.enemy_threats:
                aim = auto_aim_position(card, st, self._threat_velocity)
                if aim is not None:
                    pos, reason = aim
                    self.emit("auto_aim", card=card, zone=pos.zone, reason=reason)
                    aim_cmd = Command(
                        command_id=str(uuid4()),
                        action="next" if is_next else "deploy",
                        card=card,
                        position=pos,
                        confidence=confidence,
                        original_text=text.strip(),
                    )
                    self._command_tags[aim_cmd.command_id] = "Auto-Aim"
                    return [aim_cmd]
        if active_pointer is not None:
            return parse(text, self.previous_position, active_pointer, hand_cards=hand)
        raise original_error

    def _update_threat_motion(self, st: GameState) -> None:
        threats = list(st.enemy_threats or [])
        if not threats:
            self._threat_prev = None
            self._threat_velocity = (0.0, 0.0)
            return
        t = threats[0]
        now = monotonic()
        if self._threat_prev is not None:
            px, py, pt = self._threat_prev
            dt = now - pt
            if 0.05 <= dt <= 1.2:
                vx = max(-0.25, min(0.25, (t.x - px) / dt))
                vy = max(-0.25, min(0.25, (t.y - py) / dt))
                self._threat_velocity = (0.5 * self._threat_velocity[0] + 0.5 * vx, 0.5 * self._threat_velocity[1] + 0.5 * vy)
            elif dt > 1.2:
                self._threat_velocity = (0.0, 0.0)
        self._threat_prev = (t.x, t.y, now)

    def maybe_leak_shield(self, state: GameState | None = None) -> list[Command]:
        """Auto-cycle a safe backline card at H2/H5 if elixir sits full at 10 for >=1.5s while idle."""
        from backend.core.tactics import recommend_leak_shield_move

        st = state or self.game.state()
        now = monotonic()
        if (
            not self.leak_shield
            or self.stopped
            or self.pending
            or self.current is not None
            or self.next_command is not None
            or not st.connected
            or not st.match_active
            or st.elixir_confidence < 0.8
            or st.elixir < 9.9
            or (now - self._last_voice_at) < 1.5
        ):
            self._full_elixir_since = None
            return []
        if self._full_elixir_since is None:
            self._full_elixir_since = now
            return []
        if (now - self._full_elixir_since) < 1.5 or (now - self._last_leak_shield_at) < 3.5:
            return []
        rec = recommend_leak_shield_move(st)
        if rec is None:
            return []
        pointer = Position(zone=rec["zone"], x=rec["x"], y=rec["y"])
        try:
            cmds = self.submit(f"{rec['card']} {rec['zone']}", pointer=pointer)
            if cmds:
                self._last_leak_shield_at = now
                self._full_elixir_since = None
                self._command_tags[cmds[0].command_id] = "Leak Shield"
                self.emit("leak_shield", card=rec["card"], zone=rec["zone"], reason=rec["reason"])
                self.announce(f"Leak Shield {rec['card']}")
            return cmds
        except ValueError:
            return []

    def maybe_auto_counter(self, state: GameState | None = None) -> list[Command]:
        st = state or self.game.state()
        self._update_threat_motion(st)
        if self.maybe_promote_next(st):
            return []
        if not self.auto_counter or self.stopped or self.pending or self.current is not None:
            self.maybe_leak_shield(st)
            return []
        # Reserve elixir when the armed Next card is already in hand waiting to deploy.
        if self.next_command is not None and any(item.card == self.next_command.card for item in st.hand):
            return []
        now = monotonic()
        if now - self._last_auto_at < 2.8:
            return []
        if not st.connected or not st.match_active:
            return []
        try:
            cmds = self.submit_ai_move()
            if cmds:
                self._last_auto_at = now
            return cmds
        except ValueError:
            self.maybe_leak_shield(st)
            return []

    def record(
        self,
        command: Command,
        start: float,
        status: str,
        message: str,
        slot: int | None = None,
        execution: float | None = None,
    ) -> None:
        result = ExecutionResult(
            command_id=command.command_id,
            card=command.card,
            status=status,
            message=message,
            slot=slot,
            execution_latency_ms=execution,
            total_latency_ms=(monotonic() - start) * 1000,
        )
        tag = self._command_tags.pop(command.command_id, None)
        entry = {
            **result.model_dump(),
            "position": command.position.model_dump(),
            "completed_at": time(),
        }
        if tag:
            entry["tag"] = tag
        self.history.appendleft(entry)
        self.emit("result", result=result.model_dump())

    async def _await_valid_slot(self, command: Command) -> int | None:
        """Wait for sufficient elixir within the queue timeout and validate placement."""
        deadline = monotonic() + self.wait_timeout_s
        while not self.stopped:
            try:
                slot = validate(command, self.game.state())
                self.wait_deadline = None
                return slot
            except InsufficientElixirError:
                if not self.wait_for_elixir or monotonic() >= deadline:
                    self.wait_deadline = None
                    raise
                self.wait_deadline = deadline
                await asyncio.sleep(0.25)
        return None

    async def _execute_command(self, command: Command, start: float) -> None:
        """Validate, execute, and record one queued deployment command."""
        try:
            slot = await self._await_valid_slot(command)
            if self.stopped or slot is None:
                self.record(command, start, "cancelled", "Emergency stop.")
                return
            execution = monotonic()
            status, message = await self.game.deploy(slot, command.position)
            if status in {"simulated", "success"}:
                self.announce(f"{command.card} deployed")
            elif status == "input_sent":
                self.announce(f"{command.card} input sent")
            self.record(command, start, status, message, slot, (monotonic() - execution) * 1000)
            if status == "unconfirmed":
                self.clear()
        except InsufficientElixirError as error:
            self.record(command, start, "rejected", str(error))
            self.announce("Not enough elixir")
        except ValueError as error:
            self.record(command, start, "rejected", str(error))
        except (OSError, RuntimeError, TimeoutError) as error:
            _LOGGER.warning("Hardware deployment failed for %s: %s", command.card, error)
            self.record(command, start, "failed", "Hardware execution error.")
            self.clear()
        except asyncio.CancelledError:
            self.record(command, start, "cancelled", "Emergency stop.")
            raise

    async def run(self) -> None:
        while (self.pending or self.next_command) and not self.stopped:
            if not self.pending and self.next_command is not None:
                if not self.maybe_promote_next():
                    st = self.game.state()
                    if (
                        st.simulated
                        and st.connected
                        and st.match_active
                        and self.wait_for_elixir
                        and any(item.card == self.next_command.card for item in st.hand)
                    ):
                        await asyncio.sleep(0.15)
                        continue
                    break
            command, start = self.pending.popleft()
            self.current = command
            try:
                await self._execute_command(command, start)
            finally:
                self.wait_deadline = None
                self.current = None
            self.maybe_promote_next()

    @staticmethod
    def _percentile(values: list[float], pct: int) -> float | None:
        if not values:
            return None
        ordered = sorted(values)
        idx = max(0, min(len(ordered) - 1, (pct * len(ordered) + 99) // 100 - 1))
        return ordered[idx]

    def metrics(self) -> dict:
        ok_statuses = {"simulated", "success", "input_sent"}
        total_latencies = [
            item["total_latency_ms"] for item in self.history if item["status"] in ok_statuses
        ]
        exec_latencies = [
            item["execution_latency_ms"]
            for item in self.history
            if item["status"] in ok_statuses and item["execution_latency_ms"] is not None
        ]
        completed = [item for item in self.history if item["status"] != "cancelled"]
        success_rate = (len(total_latencies) / len(completed)) if completed else None
        return {
            "samples": len(total_latencies),
            "success_rate": round(success_rate, 3) if success_rate is not None else None,
            "p50_ms": self._percentile(total_latencies, 50),
            "p95_ms": self._percentile(total_latencies, 95),
            "parse_p50_ms": self._percentile(list(self.parse_latencies), 50),
            "speech_p50_ms": self._percentile(list(self.speech_latencies), 50),
            "controller_p50_ms": self._percentile(exec_latencies, 50),
            "vision_ms": self.vision_ms,
            "capture_ms": self.capture_ms,
            "capture_fps": self.capture_fps,
        }
