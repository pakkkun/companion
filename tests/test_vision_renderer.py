"""Egocentric RGB-камера: детерминизм, скрытые свойства и occlusion."""

from __future__ import annotations

from dataclasses import replace

from companion.embodiment.contracts import Vec3
from companion.embodiment.simple_world import ObjectSpec, SimpleWorld
from companion.embodiment.vision import appearance_for, render_observation, render_rgb


def _world(*objects: ObjectSpec) -> SimpleWorld:
    world = SimpleWorld(tuple(objects))
    world.reset(seed=0)
    return world


def test_render_is_deterministic_and_rgb():
    world = _world(ObjectSpec("entity-a", "cyan_prism", Vec3(2.0, 0.0)))
    first = render_observation(world)
    second = render_observation(world)
    assert first.image.mode == "RGB"
    assert first.image.size == (first.width, first.height)
    assert first.image_sha256() == second.image_sha256()
    assert first.to_metadata() == second.to_metadata()
    assert len(first.image.getcolors(maxcolors=100000) or []) > 4


def test_object_in_front_has_ground_truth_bbox():
    world = _world(ObjectSpec("entity-a", "cyan_prism", Vec3(2.0, 0.0)))
    frame = render_observation(world)
    assert [target.entity_id for target in frame.targets] == ["entity-a"]
    target = frame.targets[0]
    x0, y0, x1, y1 = target.bbox
    assert 0 <= x0 < x1 < frame.width
    assert 0 <= y0 < y1 < frame.height
    assert target.visible_pixels == (x1 - x0 + 1) * (y1 - y0 + 1) or target.visible_pixels > 0
    center_x = (x0 + x1) / 2
    assert abs(center_x - frame.width / 2) <= 2.0


def test_hidden_properties_do_not_change_the_image():
    plain = _world(
        ObjectSpec("entity-a", "cyan_prism", Vec3(2.0, 0.0)),
    )
    secret = _world(
        ObjectSpec(
            "entity-a",
            "cyan_prism",
            Vec3(2.0, 0.0),
            mass=9.0,
            edible=True,
            fragile=True,
            hazard=0.9,
            audible=True,
        ),
    )
    first = render_observation(plain)
    second = render_observation(secret)
    assert first.image_sha256() == second.image_sha256()
    assert first.to_metadata()["targets"] == second.to_metadata()["targets"]
    assert set(first.to_metadata()["targets"][0]) == {
        "entity_id",
        "bbox",
        "visible_pixels",
        "distance",
        "dimensions_m",
        "volume_m3",
    }


def test_near_object_occludes_far_object():
    alone = _world(ObjectSpec("entity-a", "cyan_prism", Vec3(4.0, 0.0)))
    assert [target.entity_id for target in render_observation(alone).targets] == ["entity-a"]

    blocked = _world(
        ObjectSpec("entity-b", "gray_prism", Vec3(2.0, 0.0)),
        ObjectSpec("entity-a", "cyan_prism", Vec3(4.0, 0.0)),
    )
    frame = render_observation(blocked)
    assert [target.entity_id for target in frame.targets] == ["entity-b"]
    # Ближний объект действительно закрасил центр кадра.
    target = frame.targets[0]
    x0, y0, x1, y1 = target.bbox
    center = frame.image.getpixel(((x0 + x1) // 2, (y0 + y1) // 2))
    assert center != frame.image.getpixel((1, 1))


def test_objects_behind_camera_or_outside_fov_are_not_rendered():
    world = _world(
        ObjectSpec("entity-behind", "gray_prism", Vec3(-3.0, 0.0)),
        ObjectSpec("entity-side", "gray_prism", Vec3(1.0, 5.0)),
        ObjectSpec("entity-front", "cyan_prism", Vec3(2.0, 0.0)),
    )
    frame = render_observation(world)
    assert [target.entity_id for target in frame.targets] == ["entity-front"]


def test_near_clipping_does_not_crash():
    world = _world(ObjectSpec("entity-a", "cyan_prism", Vec3(0.02, 0.0)))
    frame = render_observation(world)
    assert frame.image.size == (frame.width, frame.height)


def test_rendering_accepts_custom_resolution_and_fov():
    world = _world(ObjectSpec("entity-a", "cyan_prism", Vec3(2.0, 0.0)))
    frame = render_rgb(world.snapshot(), width=64, height=48, fov_degrees=90.0)
    assert frame.image.size == (64, 48)
    assert frame.targets and frame.targets[0].entity_id == "entity-a"


def test_appearance_override_changes_pixels_but_not_geometry():
    world = _world(ObjectSpec("entity-a", "cyan_prism", Vec3(2.0, 0.0)))
    default = render_observation(world)
    recolored = render_observation(
        world,
        appearances={
            "entity-a": replace(appearance_for("cyan_prism"), color=(210, 80, 70)),
        },
    )
    assert recolored.targets == default.targets
    assert recolored.image_sha256() != default.image_sha256()
