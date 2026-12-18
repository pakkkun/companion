"""Детерминированная egocentric RGB-камера для SimpleWorld.

Картинка — только пиксели: в неё не попадают entity_id, подписи вида, edible,
fragile, hazard и прочие скрытые свойства. Ground-truth bbox считается отдельно
по маске видимых пикселей и нужен только evaluator, а не студенту.

Камера смотрит из глаз аватара вдоль heading, горизонт неподвижен. Объекты
рисуются как простые объёмы с затенением граней; ближние перекрывают дальние.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from .contracts import Vec3

DEFAULT_WIDTH = 96
DEFAULT_HEIGHT = 72
DEFAULT_FOV_DEGREES = 110.0
DEFAULT_EYE_HEIGHT = 0.9
_NEAR_PLANE = 0.05


@dataclass(frozen=True)
class Appearance:
    """Внешний вид signature: только то, что видно глазом."""

    width: float
    depth: float
    height: float
    color: tuple[int, int, int]
    shape: str = "box"


_APPEARANCES: dict[str, Appearance] = {
    "cyan_prism": Appearance(0.5, 0.5, 0.7, (70, 200, 210)),
    "gray_prism": Appearance(0.6, 0.6, 0.9, (150, 155, 160)),
    "violet_prism": Appearance(0.9, 0.9, 1.4, (130, 90, 190)),
    "amber_plane": Appearance(0.9, 0.9, 0.08, (220, 160, 50), shape="slab"),
    "glass_prism": Appearance(0.45, 0.45, 0.8, (165, 205, 225)),
    "pulse_signature": Appearance(0.35, 0.35, 1.1, (235, 225, 120), shape="beacon"),
}
_FALLBACK_APPEARANCE = Appearance(0.5, 0.5, 0.8, (170, 170, 170))


def appearance_for(signature: str) -> Appearance:
    """Базовый внешний вид signature; benchmark может переопределить цвет."""
    return _APPEARANCES.get(signature, _FALLBACK_APPEARANCE)


@dataclass(frozen=True)
class VisionTarget:
    """Ground truth для evaluator: где на кадре виден объект."""

    entity_id: str
    bbox: tuple[int, int, int, int]
    visible_pixels: int
    distance: float
    dimensions: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def to_dict(self) -> dict[str, Any]:
        width, depth, height = self.dimensions
        return {
            "entity_id": self.entity_id,
            "bbox": list(self.bbox),
            "visible_pixels": self.visible_pixels,
            "distance": round(self.distance, 6),
            "dimensions_m": [round(width, 6), round(depth, 6), round(height, 6)],
            "volume_m3": round(width * depth * height, 6),
        }


@dataclass(frozen=True)
class RenderedFrame:
    image: Image.Image
    targets: tuple[VisionTarget, ...]
    width: int
    height: int

    def image_sha256(self) -> str:
        return hashlib.sha256(self.image.tobytes()).hexdigest()

    def to_metadata(self) -> dict[str, Any]:
        return {
            "width": self.width,
            "height": self.height,
            "image_sha256": self.image_sha256(),
            "targets": [target.to_dict() for target in self.targets],
        }


def _subtract(left: tuple[float, float, float], right: tuple[float, float, float]) -> tuple[float, float, float]:
    return left[0] - right[0], left[1] - right[1], left[2] - right[2]


def _dot(left: tuple[float, float, float], right: tuple[float, float, float]) -> float:
    return left[0] * right[0] + left[1] * right[1] + left[2] * right[2]


def _cross(left: tuple[float, float, float], right: tuple[float, float, float]) -> tuple[float, float, float]:
    return (
        left[1] * right[2] - left[2] * right[1],
        left[2] * right[0] - left[0] * right[2],
        left[0] * right[1] - left[1] * right[0],
    )


def _face_normal(face: list[tuple[float, float, float]]) -> tuple[float, float, float]:
    a, b, c = face[0], face[1], face[2]
    return _cross(_subtract(b, a), _subtract(c, a))


def _center(points: list[tuple[float, float, float]]) -> tuple[float, float, float]:
    count = len(points)
    return (
        sum(point[0] for point in points) / count,
        sum(point[1] for point in points) / count,
        sum(point[2] for point in points) / count,
    )


def _shade(color: tuple[int, int, int], factor: float) -> tuple[int, int, int]:
    return tuple(max(0, min(255, int(channel * factor))) for channel in color)


def _clip_near(
    face: list[tuple[float, float, float]], near: float
) -> list[tuple[float, float, float]]:
    """Отсечь полигон плоскостью z=near в координатах камеры."""
    if not face:
        return []
    output: list[tuple[float, float, float]] = []
    previous = face[-1]
    previous_inside = previous[2] >= near
    for current in face:
        current_inside = current[2] >= near
        if current_inside != previous_inside:
            ratio = (near - previous[2]) / (current[2] - previous[2])
            output.append(
                (
                    previous[0] + (current[0] - previous[0]) * ratio,
                    previous[1] + (current[1] - previous[1]) * ratio,
                    near,
                )
            )
        if current_inside:
            output.append(current)
        previous = current
        previous_inside = current_inside
    return output


class _Camera:
    def __init__(self, position: Vec3, heading: float, width: int, height: int, fov_deg: float) -> None:
        self.position = position
        self.heading = heading
        self.width = width
        self.height = height
        self.eye = (position.x, position.y, position.z + DEFAULT_EYE_HEIGHT)
        self.forward = (math.cos(heading), math.sin(heading), 0.0)
        self.right = (math.sin(heading), -math.cos(heading), 0.0)
        self.up = (0.0, 0.0, 1.0)
        self.focal = (width / 2.0) / math.tan(math.radians(fov_deg) / 2.0)
        self.cx = width / 2.0
        self.cy = height / 2.0

    def to_camera(self, point: tuple[float, float, float]) -> tuple[float, float, float]:
        relative = _subtract(point, self.eye)
        return (_dot(relative, self.right), _dot(relative, self.up), _dot(relative, self.forward))

    def project(self, point: tuple[float, float, float]) -> tuple[float, float]:
        x_cam, y_cam, z_cam = point
        return (
            self.cx + self.focal * x_cam / z_cam,
            self.cy - self.focal * y_cam / z_cam,
        )

    def depth(self, point: tuple[float, float, float]) -> float:
        return _dot(_subtract(point, self.eye), self.forward)


def _box_faces(
    position: tuple[float, float, float], appearance: Appearance
) -> list[list[tuple[float, float, float]]]:
    x, y, z = position
    half_w = appearance.width / 2.0
    half_d = appearance.depth / 2.0
    if appearance.shape == "beacon":
        half_w = appearance.width / 2.0
        half_d = appearance.depth / 2.0
    z0 = z if appearance.shape != "beacon" else z
    z1 = z + appearance.height
    corners = {
        "000": (x - half_w, y - half_d, z0),
        "100": (x + half_w, y - half_d, z0),
        "110": (x + half_w, y + half_d, z0),
        "010": (x - half_w, y + half_d, z0),
        "001": (x - half_w, y - half_d, z1),
        "101": (x + half_w, y - half_d, z1),
        "111": (x + half_w, y + half_d, z1),
        "011": (x - half_w, y + half_d, z1),
    }
    faces = [
        [corners["001"], corners["101"], corners["111"], corners["011"]],
        [corners["000"], corners["010"], corners["110"], corners["100"]],
        [corners["000"], corners["100"], corners["101"], corners["001"]],
        [corners["010"], corners["011"], corners["111"], corners["110"]],
        [corners["000"], corners["001"], corners["011"], corners["010"]],
        [corners["100"], corners["110"], corners["111"], corners["101"]],
    ]
    return faces


def _background(width: int, height: int) -> Image.Image:
    array = np.zeros((height, width, 3), dtype=np.uint8)
    horizon = height // 2
    for row in range(height):
        if row < horizon:
            blend = row / max(1, horizon - 1)
            color = (
                int(26 + 18 * blend),
                int(32 + 20 * blend),
                int(48 + 24 * blend),
            )
        else:
            blend = (row - horizon) / max(1, height - horizon - 1)
            color = (
                int(34 + 14 * blend),
                int(46 + 18 * blend),
                int(36 + 10 * blend),
            )
        array[row, :, :] = color
    return Image.fromarray(array, mode="RGB")


def render_rgb(
    snapshot: dict[str, Any],
    *,
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
    fov_degrees: float = DEFAULT_FOV_DEGREES,
    appearances: dict[str, Appearance] | None = None,
) -> RenderedFrame:
    """Отрисовать кадр из глаз тела по snapshot() мира."""
    if width < 16 or height < 16:
        raise ValueError("разрешение кадра слишком мало")
    body = snapshot["body"]
    position = Vec3(**body["position"])
    heading = float(body["heading"])
    camera = _Camera(position, heading, width, height, fov_degrees)

    objects: list[dict[str, Any]] = []
    held_id = str(body.get("held_entity_id", ""))
    for item in snapshot["objects"]:
        if not item.get("active", True) or item.get("entity_id") == held_id:
            continue
        entity_id = str(item["entity_id"])
        override = (appearances or {}).get(entity_id)
        appearance = override or appearance_for(str(item.get("signature")))
        object_position = Vec3(**item["position"])
        distance = object_position.distance(position)
        objects.append(
            {
                "entity_id": str(item["entity_id"]),
                "position": object_position,
                "appearance": appearance,
                "distance": distance,
            }
        )
    objects.sort(key=lambda entry: (-entry["distance"], entry["entity_id"]))

    image = _background(width, height)
    draw = ImageDraw.Draw(image)
    mask_image = Image.new("I", (width, height), 0)
    mask_draw = ImageDraw.Draw(mask_image)

    for index, entry in enumerate(objects, start=1):
        appearance: Appearance = entry["appearance"]
        point = entry["position"]
        faces = _box_faces((point.x, point.y, point.z), appearance)
        visible_faces: list[tuple[float, list[tuple[float, float, float]], tuple[int, int, int]]] = []
        for face in faces:
            normal = _face_normal(face)
            center = _center(face)
            to_eye = _subtract(camera.eye, center)
            if _dot(normal, to_eye) <= 0.0:
                continue
            camera_face = [camera.to_camera(vertex) for vertex in face]
            clipped = _clip_near(camera_face, _NEAR_PLANE)
            if len(clipped) < 3:
                continue
            light = (0.55, 0.55, 0.9)
            normal_length = math.sqrt(_dot(normal, normal)) or 1.0
            lighting = max(0.35, min(1.0, 0.45 + 0.55 * abs(_dot(normal, light) / normal_length)))
            polygon = [camera.project(vertex) for vertex in clipped]
            average_depth = sum(vertex[2] for vertex in clipped) / len(clipped)
            visible_faces.append((average_depth, polygon, _shade(appearance.color, lighting)))
        visible_faces.sort(key=lambda item: -item[0])
        for _, polygon, color in visible_faces:
            draw.polygon(polygon, fill=color)
            mask_draw.polygon(polygon, fill=index)

    mask = np.array(mask_image, dtype=np.int32)
    targets: list[VisionTarget] = []
    for index, entry in enumerate(objects, start=1):
        ys, xs = np.nonzero(mask == index)
        if xs.size == 0:
            continue
        appearance = entry["appearance"]
        if not isinstance(appearance, Appearance):
            raise ValueError("внутренняя ошибка рендерера: appearance")
        targets.append(
            VisionTarget(
                entity_id=entry["entity_id"],
                bbox=(int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())),
                visible_pixels=int(xs.size),
                distance=entry["distance"],
                dimensions=(appearance.width, appearance.depth, appearance.height),
            )
        )
    targets.sort(key=lambda target: target.entity_id)
    return RenderedFrame(image=image, targets=tuple(targets), width=width, height=height)


def render_observation(
    world: Any,
    *,
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
    fov_degrees: float = DEFAULT_FOV_DEGREES,
    appearances: dict[str, Appearance] | None = None,
) -> RenderedFrame:
    """Удобная обёртка для SimpleWorld и любого мира с snapshot()."""
    return render_rgb(
        world.snapshot(),
        width=width,
        height=height,
        fov_degrees=fov_degrees,
        appearances=appearances,
    )


__all__ = [
    "DEFAULT_EYE_HEIGHT",
    "DEFAULT_FOV_DEGREES",
    "DEFAULT_HEIGHT",
    "DEFAULT_WIDTH",
    "Appearance",
    "RenderedFrame",
    "VisionTarget",
    "appearance_for",
    "render_observation",
    "render_rgb",
]
