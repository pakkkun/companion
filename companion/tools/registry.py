"""Реестр инструментов.

Инструмент = единица действия: у него есть имя, схема аргументов и политика.
Политика важнее описания: даже если модель выдумает «удалить System32», шлюз это не выполнит.
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

log = logging.getLogger(__name__)

Handler = Callable[..., Awaitable[Any]]

READ = "read"
WRITE = "write"
DESTRUCTIVE = "destructive"

# Область файла у инструмента: песочница (по умолчанию) или отправка.
SANDBOX = "sandbox"
ATTACH = "attach"


@dataclass
class Tool:
    name: str
    description: str
    schema: dict[str, Any]
    handler: Handler
    policy: str = READ
    cooldown_s: float = 0.0
    tags: list[str] = field(default_factory=list)
    # Как шлюз смотрит на файл в аргументах: песочница (fs.*) или правило
    # отправки (свои папки и названные им файлы).
    file_scope: str = SANDBOX

    def spec(self) -> dict[str, Any]:
        return {"name": self.name, "description": self.description, "arguments": self.schema}

    def catalog_line(self) -> str:
        args = ", ".join(self.schema.get("properties", {}).keys())
        return f"- {self.name}({args}) — {self.description}"


class Registry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            log.debug("Инструмент %s перезарегистрирован", tool.name)
        self._tools[tool.name] = tool

    def tool(
        self,
        name: str,
        description: str,
        schema: dict[str, Any],
        *,
        policy: str = READ,
        cooldown_s: float = 0.0,
        tags: list[str] | None = None,
        file_scope: str = SANDBOX,
    ) -> Callable[[Handler], Handler]:
        """Декоратор для регистрации инструментов в модулях builtins."""

        def decorator(func: Handler) -> Handler:
            self.register(
                Tool(
                    name=name,
                    description=description,
                    schema=schema,
                    handler=func,
                    policy=policy,
                    cooldown_s=cooldown_s,
                    tags=tags or [],
                    file_scope=file_scope,
                )
            )
            return func

        return decorator

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def all(self) -> list[Tool]:
        return list(self._tools.values())

    def catalog(self) -> str:
        return "\n".join(f"- {tool.catalog_line()}" for tool in self._tools.values())

    def specs(self) -> list[dict[str, Any]]:
        return [tool.spec() for tool in self._tools.values()]


def validate_args(tool: Tool, args: dict[str, Any]) -> str:
    """Минимальная валидация по схеме: обязательные поля и типы верхнего уровня."""
    if not isinstance(args, dict):
        return "аргументы должны быть объектом"
    missing = [key for key in tool.schema.get("required", []) if key not in args]
    if missing:
        return f"нет обязательных аргументов: {', '.join(missing)}"
    properties = tool.schema.get("properties", {})
    for key, value in args.items():
        spec = properties.get(key)
        if not spec:
            continue
        expected = spec.get("type")
        if isinstance(expected, list):
            # "type": ["string", "boolean"] — годятся оба: модель по-разному
            # понимает «описать картинку» и не должна платить ошибкой за это.
            types = {
                "string": str,
                "boolean": bool,
                "integer": int,
                "number": (int, float),
            }
            allowed = [types.get(item, object) for item in expected]
            if not any(isinstance(value, item) for item in allowed):
                return f"аргумент {key} должен быть одним из: {', '.join(expected)}"
            continue
        if expected == "string" and not isinstance(value, str):
            return f"аргумент {key} должен быть строкой"
        if expected in ("number", "integer") and not isinstance(value, (int, float)):
            return f"аргумент {key} должен быть числом"
    return ""
