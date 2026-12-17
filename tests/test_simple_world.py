"""Причинность и сенсорные границы лёгкого reference-мира."""

from __future__ import annotations

import math

from companion.embodiment import BodyAction, ObjectSpec, SimpleWorld, Vec3


def _move(x: float, y: float) -> BodyAction:
    return BodyAction("move", direction=Vec3(x, y))


def test_reset_is_reproducible_and_seed_changes_layout():
    first = SimpleWorld().reset(seed=17, episode_id="a")
    second = SimpleWorld().reset(seed=17, episode_id="a")
    changed = SimpleWorld().reset(seed=18, episode_id="a")
    assert first.to_dict() == second.to_dict()
    assert first.visible != changed.visible


def test_reset_clears_previous_episode_body_and_objects():
    world = SimpleWorld()
    world.step(_move(1, 0))
    world.step(BodyAction("consume", entity_id="entity-a"))
    reset = world.reset(seed=0, episode_id="fresh")
    assert reset.tick == 0
    assert reset.episode_id == "fresh"
    assert reset.position == Vec3()
    assert any(item.entity_id == "entity-a" for item in reset.visible)


def test_vision_has_fov_but_hearing_works_behind_the_body():
    world = SimpleWorld()
    initial = world.observe()
    visible_ids = {item.entity_id for item in initial.visible}
    assert "entity-f" not in visible_ids
    assert any(cue.entity_id == "entity-f" for cue in initial.sounds)
    turned = world.step(BodyAction("turn", amount=math.pi / 2)).observation
    assert any(item.entity_id == "entity-f" for item in turned.visible)
    assert turned.unavailable == ("smell", "taste")


def test_movement_has_external_outcome_and_contact_is_not_success():
    world = SimpleWorld()
    moved = world.step(_move(1, 0))
    assert moved.accepted
    assert moved.observation.position.x > 0.0
    assert moved.observation.energy < 1.0
    blocked = world.step(_move(1, 0))
    assert not blocked.accepted
    assert blocked.reason == "contact"
    assert blocked.events[0].kind == "contact"
    assert blocked.observation.position == moved.observation.position


def test_properties_are_learned_by_interaction_not_visible_up_front():
    world = SimpleWorld()
    initial = world.observe()
    visible = next(item for item in initial.visible if item.entity_id == "entity-a")
    assert not hasattr(visible, "edible")
    far = world.step(BodyAction("inspect", entity_id="entity-a"))
    assert not far.accepted and far.reason == "out_of_reach"
    world.step(_move(1, 0))
    inspected = world.step(BodyAction("inspect", entity_id="entity-a"))
    assert inspected.accepted
    assert inspected.events[0].data["edible"] is True
    assert "mass" in inspected.events[0].data


def test_consumption_transfers_energy_and_removes_entity():
    world = SimpleWorld()
    before = world.step(_move(1, 0)).observation.energy
    consumed = world.step(BodyAction("consume", entity_id="entity-a"))
    assert consumed.accepted
    assert consumed.observation.energy > before
    assert consumed.events[0].kind == "energy_transferred"
    assert all(item.entity_id != "entity-a" for item in consumed.observation.visible)
    repeated = world.step(BodyAction("consume", entity_id="entity-a"))
    assert not repeated.accepted


def test_body_strength_is_an_independent_constraint():
    world = SimpleWorld()
    for _ in range(3):
        world.step(_move(0, -1))
    result = world.step(BodyAction("lift", entity_id="entity-c"))
    assert not result.accepted
    assert result.reason == "too_heavy"
    assert result.events[0].data["mass"] > result.events[0].data["body_strength"]


def test_fragile_object_breaks_from_actual_throw():
    world = SimpleWorld()
    world.step(_move(1, 0))
    world.step(_move(0, 1))
    lifted = world.step(BodyAction("lift", entity_id="entity-e"))
    assert lifted.accepted
    thrown = world.step(BodyAction("throw", direction=Vec3(1, 0)))
    assert thrown.accepted
    assert any(event.kind == "object_broken" for event in thrown.events)
    assert all(item.entity_id != "entity-e" for item in thrown.observation.visible)


def test_hazard_changes_integrity_only_on_contact():
    world = SimpleWorld(
        (ObjectSpec("hazard", "amber_plane", Vec3(1, 0), hazard=0.2),)
    )
    result = world.step(_move(1, 0))
    assert not result.accepted
    assert result.observation.health == 0.8
    assert any(event.kind == "integrity_changed" for event in result.events)


def test_rest_wait_and_exhaustion_follow_fixed_ticks():
    world = SimpleWorld()
    world.step(_move(1, 0))
    rested = world.step(BodyAction("rest"))
    assert rested.observation.tick == 2
    assert rested.observation.sim_time == 0.2
    for _ in range(260):
        result = world.step(BodyAction("wait"))
    assert result.observation.energy == 0.0
    assert result.observation.health < 1.0


def test_snapshot_restore_matches_uninterrupted_replay():
    world = SimpleWorld()
    world.step(_move(1, 0))
    snapshot = world.snapshot()
    expected = world.step(_move(0, 1)).observation.to_dict()
    world.restore(snapshot)
    actual = world.step(_move(0, 1)).observation.to_dict()
    assert actual == expected


def test_restore_rejects_a_different_world():
    world = SimpleWorld()
    snapshot = world.snapshot()
    snapshot["world_id"] = "other"
    try:
        world.restore(snapshot)
    except ValueError as exc:
        assert "другому миру" in str(exc)
    else:
        raise AssertionError("чужой снимок принят")


def test_unknown_action_is_rejected_without_fake_success():
    result = SimpleWorld().step(BodyAction("fly"))
    assert not result.accepted
    assert result.reason == "unknown_action"
    assert result.events == ()
