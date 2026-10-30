"""Инструмент холста: она рисует по эскизу."""

from __future__ import annotations

import asyncio
import contextlib
import json
from datetime import datetime
from pathlib import Path
from typing import Any

from ..registry import READ, WRITE, Registry
from .common import _tabs

# Рисование устроено так же, как крестики-нолики: правила и геометрия — в
# коде, а модель решает, что нарисовать. Штрихи она задаёт списком, программа
# их рисует, а посмотреть на результат она может сама.
CANVAS_COLORS = {
    "чёрный": "#111111",
    "черный": "#111111",
    "белый": "#ffffff",
    "красный": "#d64545",
    "синий": "#3b6fd4",
    "голубой": "#57b6d8",
    "зелёный": "#4a9c5c",
    "зеленый": "#4a9c5c",
    "жёлтый": "#e5b93c",
    "желтый": "#e5b93c",
    "оранжевый": "#e07b39",
    "фиолетовый": "#8a5cc4",
    "розовый": "#dd87b0",
    "коричневый": "#8a6242",
    "серый": "#9a9a9a",
}


CANVAS_SIZE = (900, 600)


MAX_STROKES = 200


def _canvas_color(raw: str) -> str:
    """Цвет: по-русски или hex-кодом."""
    text = str(raw or "").strip()
    if not text:
        return "#111111"
    if text.startswith("#"):
        return text
    return CANVAS_COLORS.get(text.casefold(), "#111111")


def _canvas_plan(strokes: Any) -> dict[str, Any]:
    """Штрихи в понятном программе виде: координаты — числа, цвет — hex."""
    items: list[dict[str, Any]] = []
    for stroke in (strokes or [])[:MAX_STROKES]:
        if not isinstance(stroke, dict):
            continue
        kind = str(stroke.get("type") or "line").casefold()
        color = _canvas_color(str(stroke.get("color") or ""))
        item: dict[str, Any] = {"type": kind, "color": color}
        for key in ("x", "y", "x1", "y1", "x2", "y2", "w", "h", "cx", "cy", "r"):
            if key in stroke:
                try:
                    item[key] = float(stroke[key])
                except (TypeError, ValueError):
                    continue
        if "r" in stroke:
            with contextlib.suppress(TypeError, ValueError):
                item["r"] = float(stroke["r"])
        items.append(item)
    return {"items": items}


def _register_canvas(registry: Registry) -> None:
    """Холст: нарисовать, посмотреть и сохранить."""
    _register_canvas_draw(registry)
    _register_canvas_look(registry)
    _register_canvas_save(registry)


def _register_canvas_draw(registry: Registry) -> None:
    """Рисование на холсте."""
    from ...config import load_config

    canvas_width, canvas_height = load_config().canvas_size

    @registry.tool(
        "canvas.draw",
        f"Нарисовать на холсте. Холст {canvas_width}×{canvas_height}, начало "
        "координат — левый верхний угол. Штрихи: line (x1,y1,x2,y2), rect (x,y,w,h), "
        "fill (x,y,w,h), circle (cx,cy,r), dot (x,y,r). Цвет: «красный», «синий» и другие "
        "названия или #rrggbb. clear=true — стереть и начать заново.",
        {
            "type": "object",
            "properties": {
                "strokes": {
                    "type": "array",
                    "description": "список штрихов",
                    "items": {"type": "object"},
                },
                "clear": {
                    "type": "integer",
                    "description": "1 — стереть холст перед рисованием",
                },
            },
            "required": ["strokes"],
        },
        policy=WRITE,
        tags=["autonomy"],
    )
    async def canvas_draw(
        strokes: Any = None, clear: int = 0, ctx: Any = None, **_: Any
    ) -> dict[str, Any]:
        from ...browser import CANVAS_DRAW_JS

        tabs = _tabs(ctx)
        if tabs is None or not getattr(tabs, "available", False):
            return {"ok": False, "reason": "браузер не открыт"}
        plan = _canvas_plan(strokes)
        if not plan["items"]:
            return {"ok": False, "reason": "нет ни одного штриха"}
        page = await _canvas_page(tabs, ctx)
        if page is None:
            return {"ok": False, "reason": "холст не открылся"}
        payload = {**plan, "clear": bool(int(clear))}
        result = await tabs.evaluate(tab=page, js=CANVAS_DRAW_JS, arg=payload)
        if not result.get("ok"):
            return result
        # Штрихи остаются в её папке: работа не пропадёт, даже если вкладка закроется.
        gateway = (ctx or {}).get("gateway")
        if gateway is not None:
            from ...tools.herfiles import write_file

            write_file(
                Path(getattr(gateway, "root", ".")),
                "data/her/canvas.json",
                json.dumps(payload, ensure_ascii=False, indent=1),
            )
        return {"ok": True, "drawn": len(plan["items"]), "tab": page}


def _register_canvas_look(registry: Registry) -> None:
    """Взгляд на холст: что получилось."""

    @registry.tool(
        "canvas.look",
        "Посмотреть на свой холст и понять, что получилось. Опиши, что видишь, "
        "и честно скажи, похоже ли на то, что ты задумывала.",
        {
            "type": "object",
            "properties": {
                "question": {"type": "string", "description": "что тебя интересует в картинке"},
            },
        },
        policy=READ,
        cooldown_s=5.0,
        tags=["autonomy"],
    )
    async def canvas_look(question: str = "", ctx: Any = None, **_: Any) -> dict[str, Any]:
        tabs = _tabs(ctx)
        if tabs is None or not getattr(tabs, "available", False):
            return {"ok": False, "reason": "браузер не открыт"}
        router = (ctx or {}).get("router")
        if router is None:
            return {"ok": False, "reason": "нечем смотреть"}
        page = await _canvas_page(tabs, ctx)
        if page is None:
            return {"ok": False, "reason": "холст не открылся"}
        shot = await tabs.screenshot(tab=page)
        if not shot.get("ok"):
            return shot
        ask = question or (
            "Что нарисовано на холсте? Опиши коротко и по-честски: формы, цвета, "
            "композиция. Если это не похоже ни на что осмысленное — так и скажи."
        )
        description = await router.describe_image("vision", shot.get("image") or b"", ask)
        return {
            "ok": True,
            "tab": page,
            "description": (description or "").strip(),
        }


def _register_canvas_save(registry: Registry) -> None:
    """Сохранение нарисованного: картинка и память о ней."""

    @registry.tool(
        "canvas.save",
        "Сохранить нарисованное на холсте как картинку и прикрепить к проекту. "
        "Так схема остаётся в её памяти: её можно потом показать, сравнить и "
        "описать.",
        {
            "type": "object",
            "properties": {
                "project_id": {
                    "type": "integer",
                    "description": "номер проекта; 0 — просто сохранить",
                },
                "name": {"type": "string", "description": "название файла"},
            },
        },
        policy=WRITE,
        tags=["autonomy"],
    )
    async def canvas_save(
        project_id: int = 0,
        name: str = "",
        conn: Any = None,
        ctx: Any = None,
        **_: Any,
    ) -> dict[str, Any]:
        from ...autonomy.projects import record_evidence

        tabs = _tabs(ctx)
        if tabs is None or not getattr(tabs, "available", False):
            return {"ok": False, "reason": "браузер не открыт"}
        page = await _canvas_page(tabs, ctx)
        if page is None:
            return {"ok": False, "reason": "холст не открылся"}
        shot = await tabs.screenshot(tab=page)
        data = shot.get("image") if isinstance(shot, dict) else None
        if not data:
            return {"ok": False, "reason": "снимок холста не получился"}
        gateway = (ctx or {}).get("gateway")
        root = Path(getattr(gateway, "root", ".")) if gateway is not None else Path(".")
        stem = "".join(
            ch for ch in str(name or "схема") if ch.isalnum() or ch in " _-"
        ).strip() or "схема"
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        target = root / "data" / "her" / f"canvas-{stamp}-{stem[:40]}.png"
        try:
            await asyncio.to_thread(target.parent.mkdir, parents=True, exist_ok=True)
            await asyncio.to_thread(target.write_bytes, bytes(data))
        except OSError as exc:
            return {"ok": False, "reason": f"не сохранилось: {exc}"}
        relative = str(target.relative_to(root)) if str(target).startswith(str(root)) else str(target)
        result: dict[str, Any] = {"ok": True, "path": relative}
        # Картина остаётся в памяти даже без проекта: иначе нарисованное
        # живёт только в перезаписываемом файле холста и пропадает вместе с
        # следующей картиной.
        from ...memory import images as image_memory

        image_id = 0
        if conn is not None:
            remembered = image_memory.remember_pictures(
                conn,
                [
                    {
                        "path": str(target),
                        "data": bytes(data),
                        "description": f"Картина, нарисованная на холсте: {stem}",
                        "label": target.name,
                    }
                ],
                source="canvas",
            )
            image_id = int(remembered[0]["id"]) if remembered else 0
            if image_id:
                result["image_id"] = image_id
        if project_id and conn is not None:
            if image_id:
                image_memory.link_image(conn, image_id, "project", int(project_id), stem)
            record_evidence(conn, int(project_id), "canvas.save", stem)
            result.update({"project_id": int(project_id)})
        return result


async def _canvas_page(tabs: Any, ctx: Any) -> int | None:
    """Номер вкладки с холстом: открыть, если её ещё нет."""
    from ...config import load_config

    cfg = load_config()
    url = f"http://{cfg.service.host}:{cfg.service.port}/canvas"
    for item in await tabs.list_tabs():
        if "/canvas" in str(item.get("url") or ""):
            return int(item.get("tab") or 0)
    opened = await tabs.open(url)
    if not opened.get("ok"):
        return None
    return int(opened.get("tab") or 0)
