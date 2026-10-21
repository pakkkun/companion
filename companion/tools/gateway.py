"""Шлюз инструментов: политики, подтверждения, аудит.

Здесь живёт единственное место, где решается, можно ли что-то выполнить.
Личность на это влиять не может: правила в конфиге, а не в промпте.
"""

from __future__ import annotations

import logging
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..config import load_limits
from ..machine.control import check_action, needs_confirmation
from ..text import clamp
from .files import attach_roots, mentioned_files
from .registry import ATTACH, DESTRUCTIVE, READ, WRITE, Registry, Tool, validate_args

log = logging.getLogger(__name__)


@dataclass
class ToolResult:
    ok: bool
    value: Any = None
    reason: str = ""
    needs_approval: bool = False
    approval_id: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "value": self.value,
            "reason": self.reason,
            "needs_approval": self.needs_approval,
            "approval_id": self.approval_id,
        }


class ToolGateway:
    def __init__(
        self,
        registry: Registry,
        policy: dict[str, Any],
        conn: sqlite3.Connection,
        audit_enabled: bool = True,
        root: Path | None = None,
    ) -> None:
        self.registry = registry
        self.policy = policy
        self.conn = conn
        self.audit_enabled = audit_enabled
        self.root: Path = Path(root) if root is not None else Path.cwd()
        self._last_call: dict[str, float] = {}

        approval = policy.get("approval") or {}
        self.confirmation_actions: set[str] = set(approval.get("always_require_confirmation") or [])
        self.reusable_approval: bool = bool(approval.get("reusable", False))

        fs = policy.get("filesystem") or {}
        # Корни песочницы — относительно корня репозитория: в политике они
        # короткие («data/her»), а проверка идёт по абсолютному пути.
        self.sandbox_roots: list[str] = [
            str((Path(self.root) / str(p)).resolve()) for p in (fs.get("sandbox_roots") or [])
        ]
        self.forbidden: list[str] = [str(p).lower() for p in (fs.get("forbidden") or [])]
        self.forbidden_patterns: list[str] = [
            str(p).lower() for p in (fs.get("forbidden_patterns") or [])
        ]
        self.allow_delete: bool = bool(fs.get("allow_delete", False))
        self.max_file_bytes: int = int(fs.get("max_file_bytes", 50 * 1024 * 1024))
        # Папки, из которых файлы отправлять можно: это не песочница для
        # чтения и записи, а отдельный, узкий список для отправки.
        self.attach_roots: list[Path] = attach_roots(self.root, policy)

        limits = policy.get("rate_limits") or {}
        self.per_minute: dict[str, int] = {
            k: int(v) for k, v in (limits.get("per_minute") or {}).items()
        }
        self.per_hour: dict[str, int] = {
            k: int(v) for k, v in (limits.get("per_hour") or {}).items()
        }

    # --- проверки ------------------------------------------------------------

    def check_path(self, path: str) -> tuple[bool, str]:
        """Песочница: путь разрешён только внутри sandbox_roots и не в запрещённых зонах."""
        lowered = path.lower().replace("\\", "/")
        for forbidden in self.forbidden:
            if lowered.startswith(forbidden.lower()):
                return False, f"путь запрещён политикой: {forbidden}"
        for pattern in self.forbidden_patterns:
            if pattern.strip("*") and pattern.strip("*") in lowered:
                return False, "путь попадает под запрещённый шаблон"
        if not self.sandbox_roots:
            return False, "доступ к файлам выключен: песочница пуста"
        from pathlib import Path

        resolved = Path(path).resolve()
        for root in self.sandbox_roots:
            try:
                resolved.relative_to(Path(root).resolve())
                return True, ""
            except ValueError:
                continue
        return False, "путь вне песочницы"

    def check_attach_path(self, path: str) -> tuple[bool, str]:
        """Файл, который можно отправить: её собственный или названный им.

        Это отдельное правило, а не песочница: читать и писать файлы по-прежнему
        нельзя, а вот приложить один файл к сообщению — можно. Список папок —
        в политике (`filesystem.attach_roots`), а «названные им» проверяются по
        его последним сообщениям.
        """
        lowered = path.lower().replace("\\", "/")
        for forbidden in self.forbidden:
            if lowered.startswith(forbidden.lower()):
                return False, f"путь запрещён политикой: {forbidden}"
        for pattern in self.forbidden_patterns:
            if pattern.strip("*") and pattern.strip("*") in lowered:
                return False, "путь попадает под запрещённый шаблон"
        if not self.attach_roots:
            return False, "отправка файлов выключена политикой"
        try:
            resolved = Path(path).resolve()
        except OSError:
            return False, "не поняла путь"
        for folder in self.attach_roots:
            if resolved == folder or folder in resolved.parents:
                return True, ""
        named = mentioned_files(self.conn, self.root)
        if resolved in named:
            return True, ""
        return False, "это не её файл и ты его не называл"

    def _rate_ok(self, tool: Tool) -> tuple[bool, str]:
        now = time.time()
        window_min = sum(
            1 for name, ts in self._last_call.items() if now - ts < 60 and name == tool.name
        )
        limit_min = self.per_minute.get(tool.name)
        if limit_min is not None and window_min >= limit_min:
            return False, f"лимит частоты: {tool.name} (максимум {limit_min}/мин)"
        if tool.cooldown_s:
            last = self._last_call.get(tool.name)
            if last and now - last < tool.cooldown_s:
                return False, f"слишком часто: {tool.name}"
        return True, ""

    def _audit(
        self,
        tool_name: str,
        args: dict[str, Any],
        outcome: str,
        approved: int | None = None,
        summary: str = "",
    ) -> None:
        if not self.audit_enabled:
            return
        import json

        # Сколько символов хранить в журнале действий. Обрезанный аргумент в
        # панели нечитаем, а журнал — это и объяснение, что она делала.
        limits = load_limits()
        self.conn.execute(
            """
            INSERT INTO tool_audit(ts, tool, args, result_summary, approved, outcome)
            VALUES (datetime('now'), ?, ?, ?, ?, ?)
            """,
            (
                tool_name,
                json.dumps(args, ensure_ascii=False)[: limits.audit_args],
                clamp(summary, limits.audit_summary),
                approved,
                outcome,
            ),
        )

    # --- исполнение ----------------------------------------------------------

    async def execute(
        self,
        name: str,
        args: dict[str, Any],
        *,
        channel: str = "web",
        approved: bool = False,
        ctx: dict[str, Any] | None = None,
    ) -> ToolResult:
        tool = self.registry.get(name)
        if tool is None:
            self._audit(name, args, "error", summary="неизвестный инструмент")
            return ToolResult(ok=False, reason=f"нет инструмента '{name}'")

        error = validate_args(tool, args)
        if error:
            self._audit(name, args, "error", summary=error)
            return ToolResult(ok=False, reason=error)

        rate_ok, rate_reason = self._rate_ok(tool)
        if not rate_ok:
            self._audit(name, args, "denied", summary=rate_reason)
            return ToolResult(ok=False, reason=rate_reason)

        needs_approval = (
            tool.needs_approval
            or tool.policy == DESTRUCTIVE
            or tool.name in self.confirmation_actions
            or needs_confirmation(self.policy, tool.name)
        )
        if needs_approval and not approved:
            approval_id = self._request_approval(name, args, channel)
            self._audit(name, args, "pending", summary="требуется подтверждение")
            return ToolResult(
                ok=False,
                reason="нужно твоё подтверждение",
                needs_approval=True,
                approval_id=approval_id,
            )

        # Управление машиной — отдельная проверка: список действий лежит в
        # политике, и личность на него не влияет.
        allowed, control_reason = check_action(self.policy, name)
        if not allowed:
            self._audit(name, args, "denied", summary=control_reason)
            return ToolResult(ok=False, reason=control_reason)

        if tool.name.startswith("fs.") or "path" in tool.schema.get("properties", {}):
            path = str(args.get("path", ""))
            if path:
                if tool.file_scope == ATTACH:
                    allowed, reason = self.check_attach_path(path)
                else:
                    allowed, reason = self.check_path(path)
                if not allowed:
                    self._audit(name, args, "denied", summary=reason)
                    return ToolResult(ok=False, reason=reason)
        if tool.name == "fs.delete" and not self.allow_delete:
            self._audit(name, args, "denied", summary="удаление выключено политикой")
            return ToolResult(ok=False, reason="удаление выключено политикой")

        try:
            value = await tool.handler(**args, conn=self.conn, ctx=ctx or {})
        except TypeError:
            try:
                value = await tool.handler(**args)
            except Exception as exc:  # noqa: BLE001
                self._audit(name, args, "error", summary=str(exc))
                return ToolResult(ok=False, reason=str(exc))
        except Exception as exc:  # noqa: BLE001
            self._audit(name, args, "error", summary=str(exc))
            return ToolResult(ok=False, reason=str(exc))

        self._last_call[tool.name] = time.time()
        self._audit(name, args, "ok", summary=clamp(str(value), load_limits().audit_summary))
        return ToolResult(ok=True, value=value)

    def _request_approval(self, name: str, args: dict[str, Any], channel: str) -> int:
        import json

        cur = self.conn.execute(
            "INSERT INTO approvals(ts, tool, args, status) VALUES (datetime('now'), ?, ?, 'pending')",
            (name, json.dumps(args, ensure_ascii=False)[:500]),
        )
        log.info("Запрошено подтверждение инструмента %s (канал %s)", name, channel)
        return int(cur.lastrowid or 0)

    # --- работа с подтверждениями -------------------------------------------

    def pending_approvals(self) -> list[dict[str, Any]]:
        return [
            dict(row)
            for row in self.conn.execute(
                "SELECT * FROM approvals WHERE status = 'pending' ORDER BY id DESC"
            ).fetchall()
        ]

    def resolve_approval(self, approval_id: int, approved: bool) -> dict[str, Any] | None:
        row = self.conn.execute("SELECT * FROM approvals WHERE id = ?", (approval_id,)).fetchone()
        if row is None or row["status"] != "pending":
            return None
        status = "approved" if approved else "denied"
        self.conn.execute(
            "UPDATE approvals SET status = ?, resolved_at = datetime('now'), resolved_by = 'user' "
            "WHERE id = ?",
            (status, approval_id),
        )
        return {**dict(row), "status": status}

    def audit_log(self, limit: int = 50) -> list[dict[str, Any]]:
        return [
            dict(row)
            for row in self.conn.execute(
                "SELECT * FROM tool_audit ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        ]


__all__ = ["ToolGateway", "ToolResult", "READ", "WRITE", "DESTRUCTIVE"]
