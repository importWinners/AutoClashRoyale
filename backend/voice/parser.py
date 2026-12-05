import json
import re
from difflib import SequenceMatcher
from pathlib import Path
from uuid import uuid4

from backend.models import Command, Position
from backend.voice.macros import CLAUSE_SEPARATOR, expand_macros, normalize

DATA = Path(__file__).resolve().parents[2] / "data"
CARDS = json.loads((DATA / "cards.json").read_text(encoding="utf-8"))
ZONES = json.loads((DATA / "arena_config.json").read_text(encoding="utf-8"))

CONTROL = {
    "cancel the next command": "cancel",
    "cancel next command": "cancel",
    "clear next": "clear_next",
    "cancel next card": "clear_next",
    "cancel next plan": "clear_next",
    "cancel": "cancel",
    "clear the queue": "clear",
    "clear queue": "clear",
    "stop listening": "stop",
    "emergency stop": "emergency",
    "stop everything": "emergency",
    "auto play on": "auto_on",
    "autoplay on": "auto_on",
    "auto on": "auto_on",
    "turn auto play on": "auto_on",
    "turn autoplay on": "auto_on",
    "enable auto play": "auto_on",
    "enable autoplay": "auto_on",
    "auto play off": "auto_off",
    "autoplay off": "auto_off",
    "auto off": "auto_off",
    "turn auto play off": "auto_off",
    "turn autoplay off": "auto_off",
    "disable auto play": "auto_off",
    "disable autoplay": "auto_off",
    "ai move": "ai",
    "ai defend": "ai",
    "auto counter": "ai",
    "counter enemy": "ai",
    "counter": "ai",
    "defend": "ai",
    "smart play": "ai",
}

FILLER = {
    "drop",
    "deploy",
    "place",
    "put",
    "play",
    "send",
    "use",
    "throw",
    "cast",
    "spawn",
    "please",
    "a",
    "an",
    "the",
    "on",
    "in",
    "at",
    "to",
    "into",
}


RELATIVE_OFFSETS = {
    "little further left": (-0.10, 0.0),
    "more left": (-0.10, 0.0),
    "little further right": (0.10, 0.0),
    "more right": (0.10, 0.0),
    "bit higher": (0.0, -0.08),
    "further up": (0.0, -0.08),
    "bit lower": (0.0, 0.08),
    "further back": (0.0, 0.08),
}
POINTER_ZONES = {"here", "there", "pointer", "mouse", "cursor", "this spot"}


def _phonetic_key(text: str) -> str:
    """Compact phonetic skeleton tolerant of accent, silent letters, and soft consonants."""
    s = re.sub(r"[^a-z]", "", text.lower())
    if not s:
        return ""
    for src, dst in (
        ("kn", "n"),
        ("wr", "r"),
        ("ph", "f"),
        ("gh", ""),
        ("ck", "k"),
        ("qu", "k"),
        ("q", "k"),
        ("x", "ks"),
        ("dg", "j"),
        ("gi", "ji"),
        ("ge", "je"),
        ("ce", "se"),
        ("ci", "si"),
        ("cy", "sy"),
        ("c", "k"),
        ("z", "s"),
    ):
        s = s.replace(src, dst)
    # Collapse doubled letters and strip internal vowels while keeping leading character
    out = [s[0]]
    for ch in s[1:]:
        if ch != out[-1] and ch not in "aeiouy":
            out.append(ch)
    return "".join(out)


def _card_similarity(spoken: str, spoken_phon: str, name: str, aliases: list[str]) -> float:
    best = 0.0
    spoken_tokens = spoken.split()
    for candidate in (name, *aliases):
        norm = normalize(candidate)
        if not norm:
            continue
        if spoken == norm:
            return 1.0
        char_sim = SequenceMatcher(None, spoken, norm).ratio()
        c_phon = _phonetic_key(norm)
        phon_sim = SequenceMatcher(None, spoken_phon, c_phon).ratio() if spoken_phon and c_phon else 0.0
        prefix_bonus = 0.0
        if len(spoken) >= 3 and (norm.startswith(spoken) or spoken.startswith(norm)):
            prefix_bonus = 0.88
        elif spoken_tokens and len(spoken_tokens[0]) >= 3 and norm.startswith(spoken_tokens[0]):
            prefix_bonus = max(0.72, SequenceMatcher(None, spoken_tokens[0], norm.split()[0]).ratio())
        score = max(char_sim, 0.48 * char_sim + 0.52 * phon_sim, prefix_bonus)
        if score > best:
            best = score
    return best


def match_card(
    spoken: str,
    min_score: float = 0.74,
    min_margin: float = 0.08,
    hand_cards: list[str] | None = None,
) -> tuple[str, float]:
    """Match a spoken card phrase, prioritizing active 4-card hand slots with phonetic scoring."""
    spoken_norm = normalize(spoken)
    if not spoken_norm:
        raise ValueError(f"Unrecognized or ambiguous card: {spoken}")
    spoken_phon = _phonetic_key(spoken_norm)

    active_hand = list(dict.fromkeys(c for c in (hand_cards or []) if c in CARDS))
    if active_hand:
        for name in active_hand:
            if any(spoken_norm == normalize(a) for a in (name, *CARDS[name]["aliases"])):
                return name, 1.0
        hand_scores = sorted(
            (_card_similarity(spoken_norm, spoken_phon, name, CARDS[name]["aliases"]), name)
            for name in active_hand
        )
        top_hand_score, top_hand_card = hand_scores[-1]
        second_hand_score = hand_scores[-2][0] if len(hand_scores) > 1 else 0.0
        if top_hand_score >= 0.52 and (len(hand_scores) == 1 or top_hand_score - second_hand_score >= 0.05):
            return top_hand_card, round(min(1.0, top_hand_score), 4)

    for name, details in CARDS.items():
        if any(spoken_norm == normalize(alias) for alias in [name, *details["aliases"]]):
            return name, 1.0
    scores = sorted(
        (_card_similarity(spoken_norm, spoken_phon, name, details["aliases"]), name)
        for name, details in CARDS.items()
    )
    score, card = scores[-1]
    runner_up = scores[-2][0] if len(scores) > 1 else 0.0
    if score < min_score or (len(scores) > 1 and score - runner_up < min_margin):
        raise ValueError(f"Unrecognized or ambiguous card: {spoken}")
    return card, round(min(1.0, score), 4)


GRID_ROWS = "ABCDEFGH"
GRID_COLS = 6
ROW_WORDS = {
    "a": "A",
    "ay": "A",
    "eh": "A",
    "hey": "A",
    "alpha": "A",
    "b": "B",
    "be": "B",
    "bee": "B",
    "bravo": "B",
    "c": "C",
    "see": "C",
    "sea": "C",
    "charlie": "C",
    "d": "D",
    "dee": "D",
    "the": "D",
    "they": "D",
    "delta": "D",
    "e": "E",
    "ee": "E",
    "he": "E",
    "echo": "E",
    "f": "F",
    "ef": "F",
    "if": "F",
    "of": "F",
    "off": "F",
    "foxtrot": "F",
    "g": "G",
    "gee": "G",
    "ji": "G",
    "golf": "G",
    "h": "H",
    "aitch": "H",
    "age": "H",
    "edge": "H",
    "each": "H",
    "etch": "H",
    "itch": "H",
    "hotel": "H",
}
NUMBER_WORDS = {
    "one": "1",
    "won": "1",
    "two": "2",
    "to": "2",
    "too": "2",
    "three": "3",
    "tree": "3",
    "free": "3",
    "four": "4",
    "for": "4",
    "or": "4",
    "fore": "4",
    "five": "5",
    "fine": "5",
    "six": "6",
    "sick": "6",
    "sax": "6",
    "fix": "6",
    "sticks": "6",
}
_TRAILING_VOICE_FILLER = {"please", "now", "fast", "quickly", "bro", "here"}
_AMBIGUOUS_ROW_TOKENS = {"the", "he", "if", "of", "off"}


def grid_to_xy(label: str) -> tuple[float, float]:
    """Convert an A1..H6 grid label to normalized (x, y) center coordinates."""
    row_idx = GRID_ROWS.index(label[0].upper())
    col_idx = int(label[1:]) - 1
    return round((col_idx + 0.5) / GRID_COLS, 4), round((row_idx + 0.5) / len(GRID_ROWS), 4)


def _extract_grid(words: list[str]) -> tuple[str, list[str]] | None:
    """Match trailing or leading '<row><col>' / '<row> <col>' from words (tolerating trailing fillers)."""
    if not words:
        return None
    clean_words = list(words)
    while len(clean_words) >= 2 and clean_words[-1] in _TRAILING_VOICE_FILLER:
        clean_words.pop()

    # Fallback when US-English ASR blends "knight e <1-6>" into "ninety <1-6>".
    if len(clean_words) == 2 and clean_words[0] == "ninety":
        col = NUMBER_WORDS.get(clean_words[1], clean_words[1])
        if col in {"1", "2", "3", "4", "5", "6"}:
            return f"E{col}", ["knight"]

    # Connected homophone "before" -> B4 ("<card> before" or "before <card>")
    if clean_words[-1] == "before" and len(clean_words) >= 2:
        return "B4", clean_words[:-1]
    if clean_words[0] == "before" and len(clean_words) >= 2:
        return "B4", clean_words[1:]

    last = NUMBER_WORDS.get(clean_words[-1], clean_words[-1])
    if len(last) == 2 and last[0].upper() in GRID_ROWS and last[1] in "123456":
        return last.upper(), clean_words[:-1]
    if len(clean_words) >= 2:
        row_tok = clean_words[-2].lower()
        row = ROW_WORDS.get(row_tok)
        col = NUMBER_WORDS.get(clean_words[-1], clean_words[-1])
        # Avoid consuming leading filler ("the three musketeers") when no card precedes row_tok
        if row is not None and col in {"1", "2", "3", "4", "5", "6"}:
            if row_tok not in _AMBIGUOUS_ROW_TOKENS or len(clean_words) >= 3:
                rest = clean_words[:-2]
                # Collapse spelled-out "e f" (letter F) so trailing "e" does not linger in card text
                if row == "F" and rest and rest[-1].lower() in {"e", "ee", "he"} and len(rest) >= 2:
                    rest = rest[:-1]
                return f"{row}{col}", rest

    # Support leading grid format (e.g. "E3 Valkyrie", "deploy echo three giant")
    idx = 0
    while idx < len(clean_words) and clean_words[idx] in FILLER and clean_words[idx] not in ROW_WORDS:
        idx += 1
    trimmed = clean_words[idx:]
    first = NUMBER_WORDS.get(trimmed[0], trimmed[0]) if trimmed else ""
    if len(trimmed) >= 2 and len(first) == 2 and first[0].upper() in GRID_ROWS and first[1] in "123456":
        return first.upper(), trimmed[1:]
    if len(trimmed) >= 4 and trimmed[0].lower() in {"e", "ee", "he"} and trimmed[1].lower() == "f":
        col = NUMBER_WORDS.get(trimmed[2], trimmed[2])
        if col in {"1", "2", "3", "4", "5", "6"}:
            return f"F{col}", trimmed[3:]
    if len(trimmed) >= 3:
        row_tok = trimmed[0].lower()
        row = ROW_WORDS.get(row_tok)
        col = NUMBER_WORDS.get(trimmed[1], trimmed[1])
        if row is not None and row_tok not in _AMBIGUOUS_ROW_TOKENS and col in {"1", "2", "3", "4", "5", "6"}:
            return f"{row}{col}", trimmed[2:]
    return None


def _split_clauses(text: str) -> list[str]:
    """Split chained commands while keeping '<card>, <position>' intact."""
    parts = re.split(r",\s*(?=then\b)|\b(?:and then|then|and)\b", text, flags=re.I)
    clauses: list[str] = []
    for part in parts:
        sub = [s.strip() for s in part.split(",") if s.strip()]
        if len(sub) <= 1:
            if part.strip():
                clauses.append(part.strip())
            continue
        buf = sub[0]
        for nxt in sub[1:]:
            buf_words = normalize(buf).split()
            buf_clean = " ".join(w for w in buf_words if w not in FILLER)
            has_zone = (
                _extract_grid(buf_words) is not None
                or any(buf_clean.endswith(" " + z) for z in ZONES)
                or any(buf_clean.endswith(" " + r) for r in RELATIVE_OFFSETS)
                or any(buf_clean.endswith(" " + p) for p in POINTER_ZONES)
            )
            if has_zone:
                clauses.append(buf)
                buf = nxt
            else:
                buf = f"{buf} {nxt}"
        if buf.strip():
            clauses.append(buf.strip())
    return clauses


_NEXT_PREFIXES = ("next", "nest", "necks")


def _strip_next_prefix(words: list[str]) -> tuple[bool, list[str]]:
    if not words:
        return False, words
    lead_prefixes = {"arm", "queue", "prepare", "mark", "save", *FILLER}
    if len(words) >= 2 and words[0] in lead_prefixes and words[1] in _NEXT_PREFIXES:
        return True, words[2:]
    if words[0] in _NEXT_PREFIXES:
        return True, words[1:]
    return False, words


def _resolve_placement(
    words: list[str],
    previous_position: Position | None,
    pointer_position: Position | None,
    hand_cards: list[str] | None = None,
) -> tuple[str, float, Position]:
    """Resolve one parsed clause's words into (card, confidence, Position)."""
    grid_match = _extract_grid(words)
    if grid_match is not None:
        zone, rest = grid_match
        spoken = " ".join(word for word in rest if word not in FILLER).strip()
        if not spoken:
            raise ValueError("Specify a card name before the placement.")
        card, confidence = match_card(spoken, hand_cards=hand_cards)
        x, y = grid_to_xy(zone)
        return card, confidence, Position(zone=zone, x=x, y=y)

    cleaned = " ".join(word for word in words if word not in FILLER)
    all_zones = sorted(ZONES.keys() | RELATIVE_OFFSETS.keys() | POINTER_ZONES, key=len, reverse=True)
    zone = next((name for name in all_zones if cleaned.endswith(" " + name)), None)
    spoken = cleaned[: -(len(zone) + 1)].strip() if zone is not None else ""
    if zone is None:
        lead_zone = next((name for name in all_zones if cleaned.startswith(name + " ")), None)
        if lead_zone is not None:
            zone = lead_zone
            spoken = cleaned[len(lead_zone) + 1 :].strip()

    if zone is None:
        if pointer_position is None or not cleaned:
            raise ValueError("Specify a supported placement for each card.")
        try:
            card, confidence = match_card(cleaned, hand_cards=hand_cards)
        except ValueError:
            raise ValueError("Specify a supported placement for each card.")
        ptr_zone = pointer_position.zone if pointer_position.zone not in ("", "pointer") else "pointer"
        return card, confidence, Position(zone=ptr_zone, x=pointer_position.x, y=pointer_position.y)

    if not spoken:
        raise ValueError("Specify a card name before the placement.")
    card, confidence = match_card(spoken, hand_cards=hand_cards)
    if zone in POINTER_ZONES:
        if pointer_position is None:
            raise ValueError("Move the mouse pointer over the arena before deploying at pointer.")
        ptr_zone = pointer_position.zone if pointer_position.zone not in ("", "pointer") else "pointer"
        return card, confidence, Position(zone=ptr_zone, x=pointer_position.x, y=pointer_position.y)
    if zone in RELATIVE_OFFSETS:
        if previous_position is None:
            raise ValueError("Use an absolute placement before a relative placement.")
        dx, dy = RELATIVE_OFFSETS[zone]
        return card, confidence, Position(
            zone=f"relative {zone}",
            x=max(0.0, min(1.0, previous_position.x + dx)),
            y=max(0.0, min(1.0, previous_position.y + dy)),
        )
    x, y = ZONES[zone]
    return card, confidence, Position(zone=zone, x=x, y=y)


def parse(
    text: str,
    previous_position: Position | None = None,
    pointer_position: Position | None = None,
    hand_cards: list[str] | None = None,
) -> list[Command]:
    """Parse natural-language deployment text into an ordered list of Command objects."""
    commands: list[Command] = []
    for clause in _split_clauses(expand_macros(text)):
        words = normalize(clause).split()
        if not words:
            continue
        is_next, active_words = _strip_next_prefix(words)
        if is_next and not active_words:
            raise ValueError("Specify the card and position after 'next'.")
        # For 'next <card>', match across full deck catalog rather than forcing one of current 4 slots
        target_hand = None if is_next else hand_cards
        card, confidence, position = _resolve_placement(
            active_words, previous_position, pointer_position, hand_cards=target_hand,
        )
        previous_position = position
        commands.append(
            Command(
                command_id=str(uuid4()),
                action="next" if is_next else "deploy",
                card=card,
                position=position,
                confidence=confidence,
                original_text=clause.strip(),
            )
        )
    if not commands:
        raise ValueError("Enter a deployment command.")
    return commands
