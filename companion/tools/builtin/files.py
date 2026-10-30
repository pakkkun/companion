"""Инструменты её файлов: чтение, запись, список."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..registry import READ, WRITE, Registry


def _register_files(registry: Registry) -> None:
    @registry.tool(
        "fs.write",
        "Записать файл в свою папку. Путь — относительно корня, например "
        "«data/her/заметка.md». Вне своей папки писать нельзя.",
        {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "путь файла"},
                "text": {"type": "string", "description": "что записать"},
                "append": {
                    "type": "integer",
                    "description": "1 — дописать в конец, 0 — перезаписать (по умолчанию)",
                },
            },
            "required": ["path", "text"],
        },
        policy=WRITE,
        tags=["autonomy"],
    )
    async def fs_write(
        path: str = "",
        text: str = "",
        append: int = 0,
        ctx: Any = None,
        **_: Any,
    ) -> dict[str, Any]:
        from ...tools.herfiles import write_file

        gateway = (ctx or {}).get("gateway")
        root = Path(getattr(gateway, "root", "."))
        # Сначала песочница, потом запись: иначе файл появился бы там, куда
        # писать нельзя.
        allowed, reason = gateway.check_path(str(root / path)) if gateway else (False, "нет шлюза")
        if not allowed:
            return {"ok": False, "reason": reason}
        return write_file(root, path, text, append=bool(int(append)))

    @registry.tool(
        "fs.read",
        "Прочитать свой файл.",
        {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "путь файла"},
                "limit": {"type": "integer", "description": "сколько строк, по умолчанию 400"},
            },
            "required": ["path"],
        },
        policy=READ,
        tags=["autonomy"],
    )
    async def fs_read(path: str = "", limit: int = 400, ctx: Any = None, **_: Any) -> dict[str, Any]:
        from ...tools.herfiles import read_file

        gateway = (ctx or {}).get("gateway")
        root = Path(getattr(gateway, "root", "."))
        allowed, reason = gateway.check_path(str(root / path)) if gateway else (False, "нет шлюза")
        if not allowed:
            return {"ok": False, "reason": reason}
        return read_file(root, path, limit=int(limit))

    @registry.tool(
        "fs.list",
        "Что лежит в папке: своей или вложенной.",
        {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "путь папки; пусто — своя папка"},
            },
        },
        policy=READ,
        tags=["autonomy"],
    )
    async def fs_list(path: str = "", ctx: Any = None, **_: Any) -> dict[str, Any]:
        from ...tools.herfiles import list_dir

        gateway = (ctx or {}).get("gateway")
        root = Path(getattr(gateway, "root", "."))
        target = str(root / path) if path else str(root)
        allowed, reason = gateway.check_path(target) if gateway else (False, "нет шлюза")
        if not allowed:
            return {"ok": False, "reason": reason}
        return list_dir(root, path)
