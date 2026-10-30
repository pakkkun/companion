"""Инструменты управления машиной: окна, клавиши, запуск программ."""

from __future__ import annotations

import asyncio
from typing import Any

from ..registry import WRITE, Registry


#
# Переключать окна, запускать приложения, печатать и нажимать. Всё это —
# вмешательство, поэтому правила лежат в политике, а ввод и нажатия
# спрашивают подтверждения: человек в этот момент может печатать сам.
def _control_denied(tool_name: str, ctx: Any) -> str:
    """Политика запретила действие? Вернём причину, иначе — пусто."""
    from ...machine.control import check_action

    allowed, reason = check_action((ctx or {}).get("policy"), tool_name)
    return "" if allowed else reason


def _register_control(registry: Registry) -> None:
    """Управление машиной: окна, запуск программ, ввод и клики."""
    _register_control_apps(registry)
    _register_control_input(registry)


def _register_control_apps(registry: Registry) -> None:
    """Окна и запуск приложений."""

    @registry.tool(
        "apps.focus",
        "Переключиться на другое окно: указать часть названия окна",
        {
            "type": "object",
            "properties": {
                "title": {
                    "type": "string",
                    "description": "часть названия окна, например «Блокнот»",
                }
            },
            "required": ["title"],
        },
        policy=WRITE,
        cooldown_s=3.0,
    )
    async def apps_focus(
        title: str = "", conn: Any = None, ctx: Any = None, **_: Any
    ) -> dict[str, Any]:
        from ...machine.input import active_window_title, focus_window

        denied = _control_denied("apps.focus", ctx)
        if denied:
            return {"ok": False, "reason": denied}
        result = await asyncio.to_thread(focus_window, title)
        if not result.get("ok"):
            return result
        result["active_window"] = await asyncio.to_thread(active_window_title)
        return result

    @registry.tool(
        "apps.launch",
        "Запустить приложение из разрешённого списка",
        {
            "type": "object",
            "properties": {
                "app": {
                    "type": "string",
                    "description": "имя приложения из списка разрешённых",
                }
            },
            "required": ["app"],
        },
        policy=WRITE,
        cooldown_s=5.0,
    )
    async def apps_launch(
        app: str = "", conn: Any = None, ctx: Any = None, **_: Any
    ) -> dict[str, Any]:
        from ...machine.control import launch_allowlist, launch_commands, resolve_launch
        from ...machine.input import launch_app

        denied = _control_denied("apps.launch", ctx)
        if denied:
            return {"ok": False, "reason": denied}
        policy = (ctx or {}).get("policy") or {}
        allowed = launch_allowlist(policy)
        if not allowed:
            # Пустой список — значит, запуск выключен: как и с действиями
            # машины. Раньше пустой список снимал проверку целиком, и
            # запускалось что угодно.
            return {
                "ok": False,
                "reason": "запуск приложений выключен политикой",
                "allowed": [],
            }
        # «Блокнот» — это notepad из списка: она говорит по-русски, а имена
        # в политике английские. Синонимы не расширяют список разрешённых.
        name = resolve_launch(policy, app)
        if not name:
            return {
                "ok": False,
                "reason": f"«{app}» не в списке разрешённых",
                "allowed": allowed,
            }
        return await asyncio.to_thread(launch_app, name, launch_commands(policy))


def _register_control_input(registry: Registry) -> None:
    """Ввод в окно: печать, клики и клавиши."""

    @registry.tool(
        "input.type",
        "Напечатать текст в окне: указать окно, чтобы текст не ушёл в чужое",
        {
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "что напечатать"},
                "window": {
                    "type": "string",
                    "description": "окно, в котором печатать: часть названия",
                },
            },
            "required": ["text"],
        },
        policy=WRITE,
        cooldown_s=2.0,
    )
    async def input_type(
        text: str = "",
        window: str = "",
        conn: Any = None,
        ctx: Any = None,
        **_: Any,
    ) -> dict[str, Any]:
        from ...machine.input import active_window_title, focus_window, type_text

        denied = _control_denied("input.type", ctx)
        if denied:
            return {"ok": False, "reason": denied}
        if window:
            # Окно указано — печатаем только в него. Не переключились: печатать
            # нельзя, иначе текст уйдёт туда, куда человек не ждёт.
            focused = await asyncio.to_thread(focus_window, window)
            if not focused.get("ok"):
                return {
                    "ok": False,
                    "reason": focused.get("reason") or "не переключилась",
                    "active_window": await asyncio.to_thread(active_window_title),
                }
        result = await asyncio.to_thread(type_text, text)
        result["active_window"] = await asyncio.to_thread(active_window_title)
        return result

    @registry.tool(
        "input.click",
        "Нажать кнопкой мыши в точке снимка экрана",
        {
            "type": "object",
            "properties": {
                "x": {
                    "type": "number",
                    "description": "координата по горизонтали на снимке экрана",
                },
                "y": {
                    "type": "number",
                    "description": "координата по вертикали на снимке экрана",
                },
                "button": {
                    "type": "string",
                    "description": "left, right или middle",
                },
                "window": {
                    "type": "string",
                    "description": "окно: координаты считаются от его угла",
                },
                "space": {
                    "type": "string",
                    "description": "image — по снимку (по умолчанию), screen — по экрану",
                },
            },
            "required": ["x", "y"],
        },
        policy=WRITE,
        cooldown_s=2.0,
    )
    async def input_click(
        x: float = 0,
        y: float = 0,
        button: str = "left",
        window: str = "",
        space: str = "image",
        conn: Any = None,
        ctx: Any = None,
        **_: Any,
    ) -> dict[str, Any]:
        from ...machine.input import active_window_title, click

        denied = _control_denied("input.click", ctx)
        if denied:
            return {"ok": False, "reason": denied}
        result = await asyncio.to_thread(
            click, int(x), int(y), button=button, window=window, space=space
        )
        result["active_window"] = await asyncio.to_thread(active_window_title)
        return result

    @registry.tool(
        "input.key",
        "Нажать клавишу или сочетание клавиш: enter, ctrl+s, alt+tab",
        {
            "type": "object",
            "properties": {
                "key": {"type": "string", "description": "клавиша или сочетание"},
            },
            "required": ["key"],
        },
        policy=WRITE,
        cooldown_s=2.0,
    )
    async def input_key(
        key: str = "", conn: Any = None, ctx: Any = None, **_: Any
    ) -> dict[str, Any]:
        from ...machine.input import active_window_title, press_key

        denied = _control_denied("input.key", ctx)
        if denied:
            return {"ok": False, "reason": denied}
        result = await asyncio.to_thread(press_key, key)
        result["active_window"] = await asyncio.to_thread(active_window_title)
        return result
