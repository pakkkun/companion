"""Компактный формат действий: serialize/parse round-trip, квантование, repair."""

from __future__ import annotations

import pytest

from companion.embodiment.action_format import (
    ALLOWED_VERBS,
    parse_action_text,
    quantize_amount,
    quantize_vector,
    repair_action_text,
    serialize_action,
)
from companion.embodiment.contracts import BodyAction, Vec3


def test_serialize_omits_zero_values():
    action = BodyAction("lift", Vec3(0, 0, 0), "entity-a", 1.0)
    assert serialize_action(action) == "lift entity=entity-a amount=1"


def test_serialize_full_action():
    action = BodyAction("move", Vec3(1.99, -0.29, 0), "", 0.0)
    assert serialize_action(action) == "move dir=1.99,-0.29,0"


def test_round_trip_preserves_semantics():
    action = BodyAction("throw", Vec3(1.5, -0.25, 2), "entity-e", 0.5)
    parsed = parse_action_text(serialize_action(action))
    assert parsed == {
        "verb": "throw",
        "direction": {"x": 1.5, "y": -0.25, "z": 2.0},
        "entity_id": "entity-e",
        "amount": 0.5,
    }


def test_round_trip_minimal_action():
    parsed = parse_action_text("wait")
    assert parsed == {
        "verb": "wait",
        "direction": {"x": 0.0, "y": 0.0, "z": 0.0},
        "entity_id": "",
        "amount": 0.0,
    }


def test_quantization_applied_on_serialize():
    action = BodyAction("move", Vec3(1.9880053962313662, -0.294, 0), "", 0.123456)
    assert serialize_action(action) == "move dir=1.99,-0.29,0 amount=0.12"


def test_quantize_helpers():
    assert quantize_vector(Vec3(1.23456, -0.0000001, 2)) == Vec3(1.23, 0.0, 2.0)
    assert quantize_amount(0.999) == 1.0
    assert repr(quantize_vector(Vec3(-0.0, 0.0, 0.0))) == repr(Vec3(0.0, 0.0, 0.0))


def test_parse_rejects_empty_text():
    with pytest.raises(ValueError, match="generated_text_without_action"):
        parse_action_text("   ")


def test_parse_rejects_pair_without_separator():
    with pytest.raises(ValueError, match="invalid_action_fields"):
        parse_action_text("move dir")


def test_parse_rejects_duplicate_keys():
    with pytest.raises(ValueError, match="invalid_action_fields"):
        parse_action_text("move dir=1,0,0 dir=0,1,0")


def test_parse_rejects_unknown_key():
    with pytest.raises(ValueError, match="invalid_action_fields"):
        parse_action_text("lift speed=2")


def test_parse_rejects_broken_direction():
    with pytest.raises(ValueError, match="invalid_direction"):
        parse_action_text("move dir=1,0")
    with pytest.raises(ValueError, match="invalid_direction"):
        parse_action_text("move dir=x,0,0")


def test_parse_rejects_broken_amount():
    with pytest.raises(ValueError, match="invalid_amount"):
        parse_action_text("consume entity=entity-a amount=много")


def test_repair_finds_action_among_prose():
    text = "Sure, here is the action:\nmove dir=1.99,-0.29,0\nHope this helps."
    parsed = repair_action_text(text)
    assert parsed["verb"] == "move"
    assert parsed["direction"] == {"x": 1.99, "y": -0.29, "z": 0.0}


def test_repair_strips_fences():
    parsed = repair_action_text("```action\nlift entity=entity-a\n```")
    assert parsed["verb"] == "lift"
    assert parsed["entity_id"] == "entity-a"


def test_repair_truncates_garbage_tail():
    parsed = repair_action_text("move dir=1,0,0 и ещё какой-то мусор здесь")
    assert parsed["verb"] == "move"
    assert parsed["direction"] == {"x": 1.0, "y": 0.0, "z": 0.0}


def test_repair_without_verb_fails():
    with pytest.raises(ValueError, match="generated_text_without_action"):
        repair_action_text("Просто текст без действия и ключей")


def test_allowed_verbs_match_world():
    assert set(ALLOWED_VERBS) >= {"move", "turn", "inspect", "lift", "drop", "throw"}
