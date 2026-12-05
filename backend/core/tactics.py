"""Real-time tactical counter and territory-aware AI move advisor."""
from backend.core.engine import TERRITORY_SPELLS, card_placement_mode, is_position_allowed
from backend.models import EnemyThreat, GameState, Position
from backend.voice.parser import CARDS, GRID_COLS, GRID_ROWS, grid_to_xy

SPLASH_AND_MELEE = {
    "Valkyrie", "Knight", "Mini P.E.K.K.A", "P.E.K.K.A", "Mega Knight", "Dark Prince",
    "Prince", "Bowler", "Lumberjack", "Skeleton Army", "Guards", "Bandit", "Royal Ghost",
    "Elite Barbarians", "Barbarians", "Goblins", "Goblin Gang",
}
DEFENSIVE_BUILDINGS = {
    "Cannon", "Tesla", "Inferno Tower", "Bomb Tower", "Tombstone", "Goblin Cage", "Furnace",
}
AIR_COUNTERS = {"Minions", "Bats", "Baby Dragon", "Flying Machine", "Electro Dragon"}
RANGED_BACKLINE = {
    "Musketeer", "Archers", "Dart Goblin", "Wizard", "Electro Wizard", "Ice Wizard",
    "Firecracker", "Hunter", "Magic Archer", "Witch", "Executioner", "Princess",
}
RANGED_OR_AIR = AIR_COUNTERS | RANGED_BACKLINE
HEAVY_SPELLS = {"Fireball", "Poison", "Rocket", "Lightning", "Arrows", "Zap", "Giant Snowball", "Tornado"}
POCKET_AGGRO = {"Knight", "Valkyrie", "Mini P.E.K.K.A", "Hog Rider", "Giant", "Ram Rider", "Elite Barbarians", "Bandit", "Royal Ghost"}
PROACTIVE_TANKS = {"Giant", "Golem", "Royal Giant", "Lava Hound", "Electro Giant", "Goblin Giant", "Mega Knight", "P.E.K.K.A"}
BRIDGE_ATTACKERS = {"Hog Rider", "Ram Rider", "Battle Ram", "Mini P.E.K.K.A", "Knight", "Valkyrie", "Prince", "Dark Prince", "Bandit", "Royal Ghost", "Elite Barbarians"}


def xy_to_grid(x: float, y: float) -> str:
    col = min(GRID_COLS, max(1, int(x * GRID_COLS) + 1))
    row = min(len(GRID_ROWS) - 1, max(0, int(y * len(GRID_ROWS))))
    return f"{GRID_ROWS[row]}{col}"


def _clamp(v: float, lo: float, hi: float) -> float:
    return round(max(lo, min(hi, v)), 4)


def _pick_card(affordable: list[str], priority_set: set[str]) -> str | None:
    return next((c for c in affordable if c in priority_set), None)


def _defensive_candidates(
    t: EnemyThreat,
    same_lane_count: int,
    affordable: list[str],
) -> list[tuple[str, float, float, str]]:
    """Build prioritized counter-play candidates when enemies threaten our half."""
    candidates: list[tuple[str, float, float, str]] = []
    if (b := _pick_card(affordable, DEFENSIVE_BUILDINGS)):
        kx = 0.50 + (-0.06 if t.lane == "right" else 0.06 if t.lane == "left" else 0.0)
        candidates.append((b, _clamp(kx, 0.36, 0.64), 0.70, f"3-4 pull {t.zone} to center"))
    if same_lane_count >= 2 and (s := _pick_card(affordable, {"Arrows", "Fireball", "Poison", "Zap", "The Log", "Barbarian Barrel"})):
        sy = _clamp(t.y, 0.52 if s in TERRITORY_SPELLS else 0.10, 0.94)
        candidates.append((s, _clamp(t.x, 0.10, 0.90), sy, f"Spell AoE vs stacked {t.zone}"))
    if (m := _pick_card(affordable, SPLASH_AND_MELEE)):
        candidates.append((m, _clamp(t.x, 0.14, 0.86), _clamp(t.y + 0.04, 0.53, 0.88), f"Intercept enemy front at {t.zone}"))
    if (a := _pick_card(affordable, AIR_COUNTERS)):
        ax = t.x + (-0.04 if t.x > 0.5 else 0.04)
        candidates.append((a, _clamp(ax, 0.14, 0.86), _clamp(t.y + 0.03, 0.53, 0.88), f"Air counter flank on {t.zone}"))
    if (r := _pick_card(affordable, RANGED_BACKLINE)):
        rx = t.x + (0.06 if t.x < 0.5 else -0.06)
        candidates.append((r, _clamp(rx, 0.15, 0.85), _clamp(t.y + 0.17, 0.65, 0.90), f"Ranged backline defense vs {t.zone}"))
    if (s := _pick_card(affordable, HEAVY_SPELLS | TERRITORY_SPELLS)):
        sy = _clamp(t.y, 0.52 if s in TERRITORY_SPELLS else 0.05, 0.95)
        candidates.append((s, _clamp(t.x, 0.08, 0.92), sy, f"Spell counter on {t.zone}"))
    return candidates


def _bridge_and_pressure_candidates(
    t: EnemyThreat,
    state: GameState,
    affordable: list[str],
) -> list[tuple[str, float, float, str]]:
    """Build counter-play candidates when enemies are still staging in their half."""
    candidates: list[tuple[str, float, float, str]] = []
    if t.y <= 0.28 and (s := _pick_card(affordable, HEAVY_SPELLS)):
        candidates.append((s, _clamp(t.x, 0.08, 0.92), _clamp(t.y, 0.06, 0.45), f"Spell value on {t.zone} + tower"))
    if state.enemy_left_destroyed and t.lane == "right" and (p := _pick_card(affordable, POCKET_AGGRO)):
        candidates.append((p, 0.22, 0.38, "Exploit open Left Pocket counter-push"))
    elif state.enemy_right_destroyed and t.lane == "left" and (p := _pick_card(affordable, POCKET_AGGRO)):
        candidates.append((p, 0.78, 0.38, "Exploit open Right Pocket counter-push"))
    if (m := _pick_card(affordable, SPLASH_AND_MELEE)):
        candidates.append((m, _clamp(t.x, 0.16, 0.84), 0.56, f"Hold bridge vs {t.zone}"))
    if (a := _pick_card(affordable, AIR_COUNTERS)):
        candidates.append((a, _clamp(t.x, 0.16, 0.84), 0.58, f"Stage air defense vs {t.zone}"))
    if (r := _pick_card(affordable, RANGED_BACKLINE)):
        candidates.append((r, _clamp(t.x, 0.18, 0.82), 0.78, f"Stage defense behind tower vs {t.zone}"))
    if (b := _pick_card(affordable, DEFENSIVE_BUILDINGS)):
        kx = 0.50 + (-0.06 if t.lane == "right" else 0.06 if t.lane == "left" else 0.0)
        candidates.append((b, _clamp(kx, 0.36, 0.64), 0.70, f"Pre-place 3-4 building vs {t.zone}"))
    return candidates


def _offensive_tower_push(state: GameState, affordable: list[str]) -> dict | None:
    """Build proactive tower-attacking moves when no immediate enemy threats require defense."""
    pocket_open = state.enemy_left_destroyed or state.enemy_right_destroyed
    if state.elixir < (5.0 if pocket_open else 7.0):
        return None

    # Target a standing Princess Tower first when both are intact; alternate lanes smoothly.
    right_lane = (
        state.enemy_left_destroyed and not state.enemy_right_destroyed
    ) or (not state.enemy_left_destroyed and not state.enemy_right_destroyed and int(state.timestamp // 12) % 2 == 1)
    bx = 0.78 if right_lane else 0.22
    lane_label = "right" if right_lane else "left"

    candidates: list[tuple[str, float, float, str]] = []
    if "Miner" in affordable:
        candidates.append(("Miner", bx, 0.21, f"Miner tower attack ({lane_label})"))
    if state.enemy_left_destroyed:
        px, pz = 0.25, "C2"
        if (p := _pick_card(affordable, POCKET_AGGRO | PROACTIVE_TANKS | SPLASH_AND_MELEE | RANGED_OR_AIR)):
            candidates.append((p, px, 0.3125, f"Attack King Tower via Left Pocket ({pz})"))
    if state.enemy_right_destroyed:
        px, pz = 0.75, "C5"
        if (p := _pick_card(affordable, POCKET_AGGRO | PROACTIVE_TANKS | SPLASH_AND_MELEE | RANGED_OR_AIR)):
            candidates.append((p, px, 0.3125, f"Attack King Tower via Right Pocket ({pz})"))

    if (tank := _pick_card(affordable, PROACTIVE_TANKS)):
        candidates.append((tank, bx, 0.55, f"Bridge tank push on {lane_label} tower"))
    if (atk := _pick_card(affordable, BRIDGE_ATTACKERS)):
        candidates.append((atk, bx, 0.56, f"Bridge attack on {lane_label} tower"))
    if (sup := _pick_card(affordable, RANGED_OR_AIR)):
        candidates.append((sup, bx, 0.65, f"Support push toward {lane_label} tower"))
    if state.elixir >= 9.0:
        troop = next((c for c in affordable if CARDS[c]["type"] == "troop"), None)
        if troop:
            candidates.append((troop, bx, 0.60, f"High-elixir push on {lane_label} tower"))
        if (spell := _pick_card(affordable, HEAVY_SPELLS)):
            sx = 0.50 if (state.enemy_left_destroyed and state.enemy_right_destroyed) else bx
            sy = 0.10 if (state.enemy_left_destroyed and state.enemy_right_destroyed) else 0.18
            candidates.append((spell, sx, sy, "Direct spell damage on enemy tower"))

    for card, x, y, reason in candidates:
        ok, _ = is_position_allowed(card, x, y, state)
        if ok:
            return {
                "card": card,
                "zone": xy_to_grid(x, y),
                "x": x,
                "y": y,
                "reason": reason,
                "threat_zone": None,
            }
    return None


def recommend_counter_move(state: GameState) -> dict | None:
    """Select the highest-value legal defense or tower-attack play from hand, elixir, and threats."""
    if not state.connected or not state.match_active:
        return None
    affordable = [
        h.card for h in state.hand
        if h.card and h.cost is not None and h.confidence >= 0.78 and h.cost <= state.elixir and h.card in CARDS
    ]
    if not affordable:
        return None

    threats: list[EnemyThreat] = list(state.enemy_threats or [])
    if threats:
        t = threats[0]
        same_lane_count = sum(1 for item in threats if item.lane == t.lane and abs(item.y - t.y) <= 0.14)
        candidates = (
            _defensive_candidates(t, same_lane_count, affordable)
            if t.y >= 0.50
            else _bridge_and_pressure_candidates(t, state, affordable)
        )
        for card, x, y, reason in candidates:
            ok, _ = is_position_allowed(card, x, y, state)
            if ok:
                return {
                    "card": card,
                    "zone": xy_to_grid(x, y),
                    "x": x,
                    "y": y,
                    "reason": reason,
                    "threat_zone": t.zone,
                }

    return _offensive_tower_push(state, affordable)


def auto_aim_position(
    card: str,
    state: GameState,
    velocity: tuple[float, float] = (0.0, 0.0),
) -> tuple[Position, str] | None:
    """Compute a smart lead/intercept target from the live detected enemy bounding box."""
    threats: list[EnemyThreat] = list(state.enemy_threats or [])
    if not threats:
        return None
    t = threats[0]
    vx, vy = velocity
    moving = abs(vx) + abs(vy) > 0.01

    if card_placement_mode(card) == "anywhere":
        # Spells lead slightly ahead of detected enemy velocity (or forward toward own side).
        lead_x = max(-0.08, min(0.08, vx * 0.45)) if moving else 0.0
        lead_y = max(-0.08, min(0.08, vy * 0.45)) if moving else 0.03
        x = _clamp(t.x + lead_x, 0.06, 0.94)
        y = _clamp(t.y + lead_y, 0.06, 0.94)
        return Position(zone=xy_to_grid(x, y), x=x, y=y), f"Auto-Aim spell lead on {t.zone}"

    if card in DEFENSIVE_BUILDINGS:
        kx = 0.50 + (-0.06 if t.lane == "right" else 0.06 if t.lane == "left" else 0.0)
        x = _clamp(kx, 0.36, 0.64)
        y = _clamp(max(0.56, t.y + 0.08), 0.56, 0.78)
    elif card in RANGED_BACKLINE:
        x = _clamp(t.x + (0.05 if t.x < 0.5 else -0.05), 0.14, 0.86)
        y = _clamp(max(0.55, t.y + 0.15), 0.55, 0.88)
    else:
        x = _clamp(t.x, 0.14, 0.86)
        # Step 1-2 tiles ahead toward our half so melee/air units cleanly intercept.
        y = _clamp(t.y + 0.09, 0.3125, 0.88)

    ok, _ = is_position_allowed(card, x, y, state)
    if not ok:
        side_open = state.enemy_left_destroyed if x < 0.5 else state.enemy_right_destroyed
        min_y = 0.3125 if (side_open and y >= 0.25) else 0.53
        y = _clamp(max(min_y, y), min_y, 0.88)
        ok, _ = is_position_allowed(card, x, y, state)
    if not ok:
        return None
    return Position(zone=xy_to_grid(x, y), x=x, y=y), f"Auto-Aim intercept on {t.zone}"


def recommend_leak_shield_move(state: GameState) -> dict | None:
    """Select the safest back-row troop at H2/H5 when elixir stays full at 10."""
    if not state.connected or not state.match_active:
        return None
    if state.elixir_confidence < 0.8 or state.elixir < 9.8:
        return None
    affordable = [
        h.card for h in state.hand
        if h.card and h.cost is not None and h.confidence >= 0.85 and h.cost <= state.elixir and h.card in CARDS
    ]
    if not affordable:
        return None

    card = (
        _pick_card(affordable, RANGED_BACKLINE)
        or _pick_card(affordable, PROACTIVE_TANKS)
        or _pick_card(affordable, SPLASH_AND_MELEE | AIR_COUNTERS)
        or next((c for c in affordable if CARDS[c]["type"] == "troop"), None)
    )
    if card is None:
        return None

    use_right = (state.enemy_left_destroyed and not state.enemy_right_destroyed) or (
        not state.enemy_right_destroyed and int(state.timestamp // 6) % 2 == 1
    )
    zone = "H5" if use_right else "H2"
    x, y = grid_to_xy(zone)
    ok, _ = is_position_allowed(card, x, y, state)
    if not ok:
        return None
    return {
        "card": card,
        "zone": zone,
        "x": x,
        "y": y,
        "reason": f"Leak Shield · {card} behind King Tower ({zone})",
    }
