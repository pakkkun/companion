"""Что ей можно делать с машиной: правила из политики.

Политика — единственное место, где это решается. Личность на неё не влияет:
как бы она ни просила, список действий лежит в `tools_policy.yaml`, и шлюз
проверяет его перед каждым вызовом.
"""

from __future__ import annotations

from typing import Any

# Инструмент -> действие из политики. Всё, что не в этой таблице, машину
# не трогает: обычным инструментам путь сюда не открыт.
TOOL_ACTIONS: dict[str, str] = {
    "apps.focus": "focus_window",
    "apps.launch": "launch_app",
    "input.type": "type_text",
    "input.click": "click",
    "input.key": "press_key",
}


def control_policy(policy: dict[str, Any] | None) -> dict[str, Any]:
    """Раздел политики про управление машиной."""
    return (policy or {}).get("machine_control") or {}


def allowed_actions(policy: dict[str, Any] | None) -> set[str]:
    """Разрешённые действия. Пусто — управление выключено целиком."""
    return {str(item) for item in (control_policy(policy).get("allowed") or [])}


def action_for(tool_name: str) -> str:
    """Действие, которое делает инструмент. Пусто — инструмент машину не трогает."""
    return TOOL_ACTIONS.get(tool_name, "")


def check_action(policy: dict[str, Any] | None, tool_name: str) -> tuple[bool, str]:
    """Разрешено ли это действие политикой. (да, причина) — можно выполнять."""
    action = action_for(tool_name)
    if not action:
        return True, ""
    allowed = allowed_actions(policy)
    if not allowed:
        return False, "управление компьютером выключено политикой"
    if action not in allowed:
        return False, f"политика запрещает действие «{action}»"
    return True, ""


def needs_confirmation(policy: dict[str, Any] | None, tool_name: str) -> bool:
    """Требует ли действие подтверждения человека.

    Ввод текста и нажатие кнопок идут вслепую: человек в этот момент может
    печатать сам, и его правка окажется в другом окне. Поэтому такие
    действия всегда спрашивают.
    """
    action = action_for(tool_name)
    if not action:
        return False
    listed = control_policy(policy).get("always_require_confirmation") or []
    return action in {str(item) for item in listed}


def launch_allowlist(policy: dict[str, Any] | None) -> list[str]:
    """Приложения, которые можно запустить."""
    return [str(item) for item in (control_policy(policy).get("launch_allowlist") or [])]


def launch_commands(policy: dict[str, Any] | None) -> dict[str, Any]:
    """Команды запуска для имён, которых нет в PATH."""
    raw = control_policy(policy).get("launch_commands") or {}
    return raw if isinstance(raw, dict) else {}


__all__ = [
    "TOOL_ACTIONS",
    "action_for",
    "allowed_actions",
    "check_action",
    "control_policy",
    "launch_allowlist",
    "launch_commands",
    "needs_confirmation",
]
