import pytest

from backend.voice.parser import CONTROL, normalize, parse


def test_single_commands():
    cases = [
        ("Drop Valkyrie in the middle.", "Valkyrie", "middle"),
        ("Knight on the left bridge.", "Knight", "left bridge"),
        ("Fireball the right tower.", "Fireball", "right tower"),
        ("Put Archers behind my king tower.", "Archers", "behind my king tower"),
        ("Deploy Mini P.E.K.K.A on the right.", "Mini P.E.K.K.A", "right"),
        ("Place a Cannon in the center.", "Cannon", "center"),
    ]
    for text, expected_card, expected_zone in cases:
        cmds = parse(text)
        assert len(cmds) == 1
        assert cmds[0].card == expected_card
        assert cmds[0].position.zone == expected_zone
        assert 0 <= cmds[0].position.x <= 1
        assert 0 <= cmds[0].position.y <= 1


def test_aliases_and_fuzzy_matching():
    assert parse("valk middle")[0].card == "Valkyrie"
    assert parse("Valkyrie, middle")[0].card == "Valkyrie"
    assert parse("Hog Rider, left bridge")[0].card == "Hog Rider"
    assert parse("mini pekka left bridge")[0].card == "Mini P.E.K.K.A"
    assert parse("mini pecker bridge left")[0].card == "Mini P.E.K.K.A"
    assert parse("canon defensive center")[0].card == "Cannon"
    assert parse("night left")[0].card == "Knight"
    assert parse("please cast fire bowl at the right princess tower")[0].card == "Fireball"


def test_chained_commands():
    cmds = parse("Drop Valkyrie in the middle, then Fireball the right bridge.")
    assert len(cmds) == 2
    assert cmds[0].card == "Valkyrie"
    assert cmds[0].position.zone == "middle"
    assert cmds[1].card == "Fireball"
    assert cmds[1].position.zone == "right bridge"

    cmds2 = parse("Drop Knight left and Archers right.")
    assert len(cmds2) == 2
    assert (cmds2[0].card, cmds2[0].position.zone) == ("Knight", "left")
    assert (cmds2[1].card, cmds2[1].position.zone) == ("Archers", "right")


def test_rejects_unknown_and_missing_zone():
    with pytest.raises(ValueError, match="Unrecognized or ambiguous"):
        parse("Drop MegaSuperDragon in the middle")
    with pytest.raises(ValueError, match="supported placement"):
        parse("Drop Valkyrie somewhere")
    with pytest.raises(ValueError, match="supported placement"):
        parse("in the middle")


def test_control_phrases():
    assert CONTROL[normalize("Cancel the next command.")] == "cancel"
    assert CONTROL[normalize("Stop listening.")] == "stop"
    assert CONTROL[normalize("Clear the queue.")] == "clear"
    assert CONTROL[normalize("Emergency stop!")] == "emergency"
    assert CONTROL[normalize("AUTO PLAY ON")] == "auto_on"
    assert CONTROL[normalize("auto play off")] == "auto_off"


def test_grid_coordinates_and_spoken_numbers():
    c1 = parse("Valkyrie E3")[0]
    assert (c1.card, c1.position.zone) == ("Valkyrie", "E3")
    assert 0.35 < c1.position.x < 0.50
    assert 0.50 < c1.position.y < 0.65

    # Row 'A' must not be stripped as filler article 'a'
    c2 = parse("Fireball A 3")[0]
    assert (c2.card, c2.position.zone) == ("Fireball", "A3")
    assert c2.position.y < 0.15

    # Spoken number words from Vosk
    c3 = parse("Knight e five")[0]
    assert (c3.card, c3.position.zone) == ("Knight", "E5")

    # Chained grid commands
    chained = parse("Valkyrie E3, Fireball B5")
    assert len(chained) == 2
    assert (chained[0].card, chained[0].position.zone) == ("Valkyrie", "E3")
    assert (chained[1].card, chained[1].position.zone) == ("Fireball", "B5")


def test_pointer_target_resolution():
    from backend.models import Position

    pointer = Position(zone="E4", x=0.5833, y=0.5625)
    cmds = parse("play knight here", pointer_position=pointer)
    assert len(cmds) == 1
    assert cmds[0].card == "Knight"
    assert cmds[0].position.zone == "E4"
    assert cmds[0].position.x == pointer.x
    assert cmds[0].position.y == pointer.y

    # Bare card name uses active mouse pointer when pointer_position is set
    bare = parse("fire ball", pointer_position=pointer)
    assert len(bare) == 1
    assert bare[0].card == "Fireball"
    assert bare[0].position.zone == "E4"

    # Spoken letter homophones and numbers for Vosk grid commands
    assert parse("fire ball a four")[0].position.zone == "A4"
    assert parse("valkyrie ay one")[0].position.zone == "A1"
    assert parse("valkyrie eh two please")[0].position.zone == "A2"
    assert parse("knight be three")[0].position.zone == "B3"
    assert parse("knight the three")[0].position.zone == "D3"
    assert parse("archers see four")[0].position.zone == "C4"
    assert parse("archers edge three")[0].position.zone == "H3"
    assert parse("giant of five now")[0].position.zone == "F5"
    assert parse("minions ji six")[0].position.zone == "G6"
    assert parse("the three musketeers left bridge")[0].card == "Three Musketeers"
    assert parse("echo three valkyrie")[0].position.zone == "E3"
    assert parse("left bridge knight")[0].position.zone == "left bridge"
    assert parse("E3 Mini P.E.K.K.A")[0].card == "Mini P.E.K.K.A"

    with pytest.raises(ValueError, match="mouse pointer"):
        parse("play knight here")


def test_hand_aware_phonetic_matching_and_next_command():
    hand = ["Minions", "Musketeer", "Giant", "Knight"]
    # Accented / homophone speech matches best against the 4 active hand slots
    assert parse("millions e5", hand_cards=hand)[0].card == "Minions"
    assert parse("john e2", hand_cards=hand)[0].card == "Giant"
    assert parse("nine e3", hand_cards=hand)[0].card == "Knight"
    assert parse("musket d4", hand_cards=hand)[0].card == "Musketeer"

    # Novelty "next <card> <position>" marks upcoming card against full deck catalog
    nxt = parse("next fireball b5", hand_cards=hand)[0]
    assert (nxt.action, nxt.card, nxt.position.zone) == ("next", "Fireball", "B5")
    nxt_phon = parse("nest mini e3", hand_cards=hand)[0]
    assert (nxt_phon.action, nxt_phon.card, nxt_phon.position.zone) == ("next", "Mini P.E.K.K.A", "E3")


def test_all_48_grid_positions_and_asr_homophone_fixes():
    from backend.voice.parser import ROW_WORDS

    assert "eight" not in ROW_WORDS
    for row in "ABCDEFGH":
        for col in "123456":
            cmd = parse(f"archers {row.lower()} {col}")[0]
            assert cmd.position.zone == f"{row}{col}"

    f4 = parse("archers e f four")[0]
    assert (f4.card, f4.position.zone) == ("Archers", "F4")
    b4 = parse("knight before")[0]
    assert (b4.card, b4.position.zone) == ("Knight", "B4")
    e4 = parse("ninety four")[0]
    assert (e4.card, e4.position.zone) == ("Knight", "E4")
    h2 = parse("archers itch two")[0]
    assert (h2.card, h2.position.zone) == ("Archers", "H2")
