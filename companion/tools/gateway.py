"""Шлюз инструментов: политики, разрешения, аудит.

Здесь живёт единственное место, где решается, можно ли что-то выполнить.
Личность на это влиять не может: правила в конфиге, а не в промпте.

Кнопок подтверждения нет: разрешение дают слова человека. Инструмент из
`approval.verbal_authorization` выполняется, только если он сам попросил об
этом в разговоре, — и проверяются именно его слова, а не её решение. Приказ
из прочитанной страницы его словами не является.
"""

from __future__ import annotations

import logging
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..config import load_limits
from ..machine.control import check_action
from ..text import clamp
from .files import attach_roots, mentioned_files
from .registry import ATTACH, DESTRUCTIVE, READ, WRITE, Registry, Tool, validate_args

log = logging.getLogger(__name__)

# Сколько секунд файл, отправленный в беседу, считается «только что отправленным».
SEND_REPEAT_SECONDS = 180.0
# Перед словом-разрешением отрицание? «не запускай» ничего не разрешает.
_NEGATIONS = ("не ", "нет ", "ни ", "без ", "запрещ", "нельзя", "не надо", "не нужно")


def _has_negation(text: str, index: int) -> bool:
    """Отрицание перед словом: «не нажми» — это запрет, а не разрешение."""
    before = text[max(0, index - 14) : index]
    return any(marker in before for marker in _NEGATIONS)


def _evidence_items(items: Any) -> list[str]:
    """Куски прочитанного из списка результатов: заголовок, текст, выдержка."""
    parts: list[str] = []
    if not isinstance(items, list):
        return parts
    for item in items:
        if isinstance(item, str):
            parts.append(item)
        elif isinstance(item, dict):
            for key in ("title", "text", "snippet", "description"):
                value_item = item.get(key)
                if isinstance(value_item, str) and value_item.strip():
                    parts.append(value_item.strip())
                    break
    return parts


def _evidence_books(books: Any) -> list[str]:
    """Куски прочитанного из книг: название и автор."""
    parts: list[str] = []
    if not isinstance(books, list):
        return parts
    for item in books:
        if isinstance(item, dict):
            title = str(item.get("title") or "").strip()
            author = str(item.get("author") or item.get("authors") or "").strip()
            parts.append(" ".join(part for part in (title, author) if part))
        elif isinstance(item, str):
            parts.append(item)
    return parts


def _evidence_text(value: Any) -> str:
    """Текст прочитанного из результата инструмента.

    Нужен для проверки, что заметка о проекте говорит о материале, а не
    просто отчиталась о чтении. Берём то, что реально прочитано: текст
    страницы, строки файла, подпись к картинке, названия книг.
    """
    if isinstance(value, str):
        return value
    if not isinstance(value, dict):
        return ""
    parts: list[str] = []
    for key in ("text", "description", "content", "body"):
        item = value.get(key)
        if isinstance(item, str) and item.strip():
            parts.append(item.strip())
    lines = value.get("lines")
    if isinstance(lines, list):
        parts.extend(str(line) for line in lines if str(line).strip())
    parts.extend(_evidence_items(value.get("items")))
    parts.extend(_evidence_books(value.get("books")))
    if parts:
        return "\n".join(parts).strip()
    # Ничего знакомого не нашлось — берём сырой результат: пусть даже он
    # технический, он всё же настоящий, а не пустота.
    return str(value)[:20000].strip()


def _mentions(text: str, words: tuple[str, ...]) -> bool:
    """Есть ли в тексте слово без отрицания перед ним.

    «не отправь» — это запрет, а не разрешение, поэтому каждое вхождение
    проверяется отдельно.
    """
    for word in words:
        start = text.find(word)
        while start != -1:
            if not _has_negation(text, start):
                return True
            start = text.find(word, start + 1)
    return False


@dataclass
class ToolResult:
    ok: bool
    value: Any = None
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "value": self.value,
            "reason": self.reason,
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
        # Отметки времени каждого вызова: по ним считается частота.
        self._calls: dict[str, list[float]] = {}
        # Что она уже отправляла и куда: повторять тот же файл в ту же беседу
        # незачем, а человеку прилетает дубль. Помним все отправки, а не
        # только последнюю: между двумя одинаковыми файлами может стоять
        # другая отправка.
        self._sent_files: dict[tuple[str, str], float] = {}

        approval = policy.get("approval") or {}
        # Инструменты, которые выполняются только по его словам: инструмент ->
        # слова, которыми он мог их разрешить.
        self.verbal_rules: dict[str, tuple[str, ...]] = {}
        # Группы слов, где нужна хотя бы одна из каждой: «отправь» вместе с
        # «снимок». Одного «отправь» мало — иначе «отправь файл» разрешило бы
        # отправку снимка экрана.
        self.verbal_groups: dict[str, tuple[tuple[str, ...], ...]] = {}
        for item in approval.get("verbal_authorization") or []:
            if not isinstance(item, dict):
                continue
            tool_name = str(item.get("tool") or "").strip()
            words = tuple(
                str(word).strip().lower() for word in (item.get("words") or []) if str(word).strip()
            )
            groups: list[tuple[str, ...]] = []
            for group in item.get("words_all") or []:
                values = tuple(
                    str(word).strip().lower() for word in (group or []) if str(word).strip()
                )
                if values:
                    groups.append(values)
            if tool_name and (words or groups):
                self.verbal_rules[tool_name] = words
                if groups:
                    self.verbal_groups[tool_name] = tuple(groups)
        self.verbal_window_minutes = float(approval.get("window_minutes", 15) or 15)

        fs = policy.get("filesystem") or {}
        # Корни, куда можно только читать: например, папка загрузок — там то,
        # что она сама скачала, чтобы потом отправить. Записать туда нельзя.
        self.read_only_roots: list[str] = [
            str((Path(self.root) / str(p)).resolve()) for p in (fs.get("read_only_roots") or [])
        ]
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

    def _forbidden_reason(self, lowered: str) -> str:
        """Почему путь запрещён политикой (пустая строка — путь разрешён).

        Проверка идёт по приведённому виду пути: сначала по тому, что прислали,
        потом — по разрешённому пути, где «..» уже схлопнулся.
        """
        for forbidden in self.forbidden:
            if lowered.startswith(forbidden.lower()):
                return f"путь запрещён политикой: {forbidden}"
        for pattern in self.forbidden_patterns:
            if pattern.strip("*") and pattern.strip("*") in lowered:
                return "путь попадает под запрещённый шаблон"
        return ""

    def check_path(self, path: str, *, writable: bool = True) -> tuple[bool, str]:
        """Песочница: путь разрешён только внутри sandbox_roots и не в запрещённых зонах.

        writable=False — пускаем ещё и корни «только для чтения»: папку
        загрузок, где лежит то, что она сама скачала. Записать туда нельзя.
        """
        lowered = path.lower().replace("\\", "/")
        reason = self._forbidden_reason(lowered)
        if reason:
            return False, reason

        try:
            resolved = Path(path).resolve()
        except OSError:
            return False, "не поняла путь"
        # Тот же запрет — по разрешённому пути: «..» схлопывается, и
        # «data/her/../../Windows/...» указывает на запрещённое место.
        reason = self._forbidden_reason(str(resolved).lower().replace("\\", "/"))
        if reason:
            return False, reason
        roots = list(self.sandbox_roots)
        if not writable:
            roots += self.read_only_roots
        if not roots:
            return False, "доступ к файлам выключен: песочница пуста"
        for root in roots:
            try:
                resolved.relative_to(Path(root).resolve())
                return True, ""
            except ValueError:
                continue
        if not writable and self.read_only_roots:
            return False, "путь вне песочницы"
        return False, "путь вне песочницы"

    def check_attach_path(self, path: str, *, channel: str = "", chat_id: str = "") -> tuple[bool, str]:
        """Файл, который можно отправить: её собственный или названный им.

        Это отдельное правило, а не песочница: читать и писать файлы по-прежнему
        нельзя, а вот приложить один файл к сообщению — можно. Список папок —
        в политике (`filesystem.attach_roots`), а «названные им» проверяются по
        его последним сообщениям в этой же беседе.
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
        # Запрет проверяется и по разрешённому пути: «data/her/../../.env»
        # после схлопывания указывает на настоящий файл с ключами.
        for forbidden in self.forbidden:
            if str(resolved).lower().replace("\\", "/").startswith(forbidden.lower()):
                return False, f"путь запрещён политикой: {forbidden}"
        for folder in self.attach_roots:
            if resolved == folder or folder in resolved.parents:
                return True, ""
        named = mentioned_files(
            self.conn,
            self.root,
            channel=channel,
            chat_id=chat_id,
            forbidden=self.forbidden,
        )
        if resolved in named:
            return True, ""
        return False, "это не её файл и ты его не называл"

    def _rate_ok(self, tool: Tool) -> tuple[bool, str]:
        """Частота вызовов: сколько раз инструмент звали за минуту и за час.

        Считаем по списку отметок времени, а не по одной метке на инструмент:
        с одной меткой счётчик никогда не доходил до лимита, и ограничение
        частоты не работало вовсе.
        """
        now = time.time()
        limit_min = self.per_minute.get(tool.name)
        limit_hour = self.per_hour.get(tool.name)
        if limit_min is None and limit_hour is None and not tool.cooldown_s:
            return True, ""
        marks = self._calls.setdefault(tool.name, [])
        marks.append(now)
        # Древние отметки больше не нужны: час — самый длинный окно.
        cutoff = now - 3600
        while marks and marks[0] < cutoff:
            marks.pop(0)
        window_min = sum(1 for ts in marks if now - ts < 60)
        if limit_min is not None and window_min >= limit_min:
            return False, f"лимит частоты: {tool.name} (максимум {limit_min}/мин)"
        if limit_hour is not None and len(marks) >= limit_hour:
            return False, f"лимит частоты: {tool.name} (максимум {limit_hour}/час)"
        if tool.cooldown_s:
            # Пауза — между выполнениями, а не между попытками: отказ по
            # политике не должен запрещать следующую настоящую просьбу.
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

    # --- разрешения -----------------------------------------------------------

    def verbal_requested(self, name: str, user_request: str) -> tuple[bool, str]:
        """Разрешено ли это его словами.

        Кнопок нет: его слова и есть разрешение. Проверяются именно его слова:
        приказ из прочитанной страницы, из поста или из чужого сообщения его
        словами не является — поэтому подделать их нельзя.

        Отрицание считается отрицанием: «не запускай» и «не нажимай» не
        разрешают ничего, хотя и содержат нужное слово.

        Инструмент может требовать и действия, и предмета: «отправь» плюс
        «снимок». Одного слова о действии мало, иначе «отправь файл» вдруг
        разрешило бы отправку снимка экрана.
        """
        words = self.verbal_rules.get(name)
        groups = self.verbal_groups.get(name)
        if not words and not groups:
            return True, ""
        reason = f"«{name}» — только если он сам попросит"
        text = " ".join(str(user_request or "").lower().split())
        if not text:
            return False, reason
        if words and not _mentions(text, words):
            return False, reason
        for group in groups or ():
            if not _mentions(text, group):
                return False, reason
        return True, ""

    # --- исполнение ----------------------------------------------------------

    def _check_permissions(
        self,
        name: str,
        tool: Tool,
        args: dict[str, Any],
        user_request: str,
    ) -> ToolResult | None:
        """Можно ли выполнять инструмент: частота, его слова, машина.

        None — можно выполнять. Иначе готовый отказ: почему именно, решает
        политика, а не личность.
        """
        rate_ok, rate_reason = self._rate_ok(tool)
        if not rate_ok:
            self._audit(name, args, "denied", summary=rate_reason)
            return ToolResult(ok=False, reason=rate_reason)

        # Его слова — разрешение. Без них действие не выполняется.
        allowed, verbal_reason = self.verbal_requested(name, user_request)
        if not allowed:
            self._audit(name, args, "denied", summary=verbal_reason)
            return ToolResult(ok=False, reason=verbal_reason)
        if tool.policy == DESTRUCTIVE and name not in self.verbal_rules:
            # Разрушительное действие — только если политика явно перечислила его
            # в словах, которыми он может разрешить. Иначе — отказ.
            self._audit(name, args, "denied", summary="разрушительное действие без прямой просьбы")
            return ToolResult(ok=False, reason="разрушительное действие — только по прямой просьбе")

        # Управление машиной — отдельная проверка: список действий лежит в
        # политике, и личность на него не влияет.
        allowed, control_reason = check_action(self.policy, name)
        if not allowed:
            self._audit(name, args, "denied", summary=control_reason)
            return ToolResult(ok=False, reason=control_reason)
        return None

    def _check_files(
        self,
        name: str,
        tool: Tool,
        args: dict[str, Any],
        *,
        channel: str,
        ctx: dict[str, Any] | None,
    ) -> ToolResult | None:
        """Файловые проверки: песочница, удаление и повтор отправки.

        None — можно выполнять. Иначе готовый отказ.
        """
        if tool.name.startswith("fs.") or "path" in tool.schema.get("properties", {}):
            path = str(args.get("path", ""))
            if path:
                if tool.file_scope == ATTACH:
                    allowed, reason = self.check_attach_path(
                        path,
                        channel=channel,
                        chat_id=str((ctx or {}).get("chat_id") or ""),
                    )
                else:
                    # Писать можно только в песочницу; читать — ещё и из корней
                    # «только для чтения» (папка загрузок).
                    allowed, reason = self.check_path(path, writable=tool.policy != READ)
                if not allowed:
                    self._audit(name, args, "denied", summary=reason)
                    return ToolResult(ok=False, reason=reason)
        if tool.name == "fs.delete" and not self.allow_delete:
            self._audit(name, args, "denied", summary="удаление выключено политикой")
            return ToolResult(ok=False, reason="удаление выключено политикой")

        if tool.name == "discord.send_file":
            repeat = self._send_repeated(args)
            if repeat:
                self._audit(name, args, "denied", summary=repeat)
                return ToolResult(ok=False, reason=repeat)
        return None

    async def _run_tool(
        self,
        name: str,
        tool: Tool,
        args: dict[str, Any],
        ctx: dict[str, Any] | None,
    ) -> ToolResult:
        """Сам вызов инструмента и запись результата в журнал."""
        try:
            value = await tool.handler(**args, conn=self.conn, ctx=ctx or {})
        except TypeError:
            try:
                value = await tool.handler(**args)
            except Exception as exc:  # noqa: BLE001 - ошибка инструмента не должна ронять шлюз
                self._audit(name, args, "error", summary=str(exc))
                return ToolResult(ok=False, reason=str(exc))
        except Exception as exc:  # noqa: BLE001 - ошибка инструмента не должна ронять шлюз
            self._audit(name, args, "error", summary=str(exc))
            return ToolResult(ok=False, reason=str(exc))

        self._last_call[tool.name] = time.time()
        if tool.name == "discord.send_file":
            self._sent_files[self._send_key(args)] = time.time()
        self._note_evidence(tool.name, ctx or {}, value)
        self._audit(name, args, "ok", summary=clamp(str(value), load_limits().audit_summary))
        return ToolResult(ok=True, value=value)

    async def execute(
        self,
        name: str,
        args: dict[str, Any],
        *,
        channel: str = "web",
        user_request: str = "",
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

        denied = self._check_permissions(name, tool, args, user_request)
        if denied is not None:
            return denied

        denied = self._check_files(name, tool, args, channel=channel, ctx=ctx)
        if denied is not None:
            return denied

        return await self._run_tool(name, tool, args, ctx)

    def _note_evidence(
        self, tool_name: str, ctx: dict[str, Any], value: Any = None
    ) -> None:
        """Прочитанное — доказательство для проекта.

        Отметка ставится всегда, когда она что-то прочитала: без привязки к
        проекту она идёт в общую отметку, с привязкой — в отметку проекта.
        Текст тоже запоминается: по нему проверяется, что заметка говорит о
        прочитанном, а не о самом факте чтения.
        """
        from ..autonomy.projects import record_evidence
        from ..config import load_config

        if tool_name not in load_config().autonomy.project_evidence_tools:
            return
        project_id = int(ctx.get("project_id") or 0)
        record_evidence(
            self.conn,
            project_id,
            tool_name,
            str(ctx.get("project_detail") or "")[:300],
            _evidence_text(value),
        )

    def _send_key(self, args: dict[str, Any]) -> tuple[str, str]:
        """Ключ отправки: тот же файл в ту же беседу.

        Путь приходит то «data/attachments/x.jpg», то «data\\attachments\\x.jpg»,
        то вовсе абсолютный — а отправка та же. Поэтому путь приводится к
        одному виду, иначе защита от дубля не срабатывает.
        """
        raw = str(args.get("path") or "").strip()
        target = str(args.get("friend") or args.get("server") or "").strip()
        if not raw:
            return raw, target
        try:
            path = Path(raw)
            if not path.is_absolute():
                path = Path(self.root) / path
            return str(path.resolve()).lower(), target
        except OSError:
            return raw.replace("\\", "/").lower(), target

    def _send_repeated(self, args: dict[str, Any]) -> str:
        """Тот же файл в ту же беседу — только что отправляли.

        Модель иногда отправляет файл дважды, будто не поверила первому разу.
        Человеку прилетает дубль, и это выглядит как сбой.
        """
        key = self._send_key(args)
        when = self._sent_files.get(key)
        if when is None:
            return ""
        if time.time() - when > SEND_REPEAT_SECONDS:
            self._sent_files.pop(key, None)
            return ""
        return "этот файл я только что отправила"

    def audit_log(self, limit: int = 50) -> list[dict[str, Any]]:
        return [
            dict(row)
            for row in self.conn.execute(
                "SELECT * FROM tool_audit ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        ]


__all__ = ["ToolGateway", "ToolResult", "READ", "WRITE", "DESTRUCTIVE"]