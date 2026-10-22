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


def launch_allowlist(policy: dict[str, Any] | None) -> list[str]:
    """Приложения, которые можно запустить."""
    return [str(item) for item in (control_policy(policy).get("launch_allowlist") or [])]


def launch_commands(policy: dict[str, Any] | None) -> dict[str, Any]:
    """Команды запуска для имён, которых нет в PATH."""
    raw = control_policy(policy).get("launch_commands") or {}
    return raw if isinstance(raw, dict) else {}


def launch_aliases(policy: dict[str, Any] | None) -> dict[str, str]:
    """Как она называет приложения: «блокнот» -> notepad.

    Синонимы лежат в политике, а не в коде: список разрешённого остаётся
    один, и алиас ведёт только к тому, что в нём уже есть.
    """
    raw = control_policy(policy).get("launch_aliases") or {}
    if not isinstance(raw, dict):
        return {}
    return {str(key): str(value) for key, value in raw.items()}


def _plain(name: str) -> str:
    """Имя без лишних пробелов и с «е» вместо «ё»: для сравнения."""
    return " ".join(str(name or "").split()).casefold().replace("ё", "е")


def resolve_launch(policy: dict[str, Any] | None, app: str) -> str:
    """Имя из launch_allowlist, если приложение разрешено. Иначе пусто.

    Она говорит «запусти Блокнот», а в политике он записан как notepad.
    Проверка идёт по списку разрешённых, поэтому синоним не расширяет
    права: «фотошоп» остаётся запрещённым, даже если его добавить в алиасы.
    """
    allowed = {_plain(name): str(name) for name in launch_allowlist(policy)}
    wanted = _plain(app)
    if not wanted:
        return ""
    if wanted in allowed:
        return allowed[wanted]
    aliases = {_plain(key): value for key, value in launch_aliases(policy).items()}
    canonical = _plain(aliases.get(wanted, ""))
    return allowed.get(canonical, "")


__all__ = [
    "TOOL_ACTIONS",
    "action_for",
    "allowed_actions",
    "check_action",
    "control_policy",
    "launch_aliases",
    "launch_allowlist",
    "launch_commands",
    "resolve_launch",
]
