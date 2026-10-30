"""Сон: суточная сводка и затухание важности.

Раз в сутки она перечитывает день, собирает эпизод, затухает старые факты и
проверяет, что память не разрослась. Это и есть то, что отличает память от лога.
"""

from __future__ import annotations

import asyncio
import logging
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..core.clock import db_ts
from ..db.db import execute_async, fetch_one_async, run_db
from .disk import warn_if_heavy

if TYPE_CHECKING:
    from ..config import AppConfig
    from ..llm.router import Router

log = logging.getLogger(__name__)


class Dreamer:
    def __init__(self, config: AppConfig, conn: sqlite3.Connection, router: Router) -> None:
        self.config = config
        self.conn = conn
        self.router = router

    async def run_once(self, *, force: bool = False) -> dict[str, Any]:
        """Собрать сводку за сегодня. Повторный запуск в тот же день ничего не делает."""
        today = datetime.now().date().isoformat()
        exists = await fetch_one_async(self.conn, "SELECT 1 FROM episodes WHERE day = ?", (today,))
        if exists and not force:
            return {"ok": True, "skipped": True, "reason": "сегодня уже спала"}

        stats = await run_db(self._day_stats)
        mood = await run_db(self._day_mood)
        if not stats["messages"] and not stats["activities"]:
            # Дня не было: подводить нечего. Пустая сводка в промпте — это шум,
            # а не память.
            return {"ok": True, "skipped": True, "reason": "нечего подводить"}
        summary = await self._summarize(stats, mood)

        await execute_async(
            self.conn,
            "INSERT OR REPLACE INTO episodes(day, summary, mood_delta, topics) VALUES (?, ?, ?, ?)",
            (today, summary, mood, ", ".join(stats["topics"][:6])),
        )
        # Сон — это тоже её монолог с собой: пока она «спит», в одиночном чате
        # остаётся мысль о том, как прошёл день. Без неё её внутренняя жизнь
        # начинается только с ответа ему.
        await self._leave_thought(summary)
        await run_db(self._decay_importance)
        # Уборка файлов и копия базы имеют смысл только на живой базе: с чужой
        # (тестовой, временной) сон решит, что все картинки — сироты, и унесёт
        # их в мусорку, а настоящая база об этом не узнает.
        cleanup_ok = await run_db(self._cleanup_allowed)
        if not cleanup_ok:
            log.info("Уборка файлов пропущена: база не та, что настроена")
        images_forgotten = await run_db(self._decay_images) if cleanup_ok else 0
        await run_db(self._prune_old)
        forgotten = await run_db(self._forget_low)
        corrections = await run_db(self._purge_corrections)
        retracted = await run_db(self._purge_retracted)
        housekeeping = (
            await run_db(self._housekeeping)
            if cleanup_ok
            else {"orphans": 0, "missing": 0, "links": 0, "messages": 0}
        )
        # Уборка по возрасту: журнал вызовов, мусор и загрузки.
        audit_rows = await run_db(self._prune_audit)
        pruned_files = await run_db(self._prune_files)
        # Уборка по возрасту: таблицы, которые растут сами.
        pruned_tables = await run_db(self._prune_tables)
        # Ночная копия базы и уборка старых снимков: сон — единственный момент,
        # когда никто не работает с базой.
        backup = await run_db(self._backup) if cleanup_ok else ""
        shots = await run_db(self._prune_screenshots) if cleanup_ok else 0
        audit = await run_db(self._audit_memory)
        knowledge = await self._organize_knowledge()
        # Сколько места она занимает: лишнее убрано, но если всё равно много —
        # пусть человек знает.
        usage = await asyncio.to_thread(
            warn_if_heavy,
            self.config.paths.data_dir,
            limit_gb=self.config.paths.disk_limit_gb,
        )
        disk_note = (
            f", места {usage['total_gb']:.1f} ГБ"
            + (" — много" if usage["over_limit"] else "")
        )

        from ..memory.store import record_activity

        await run_db(
            record_activity, self.conn, "self", target="sleep", result="поспала и собрала день"
        )
        log.info(
            "Сон: сводка за %s готова (%d реплик), мусора убрано: %d, "
            "картинок забыто: %d, пометок убрано: %d, "
            "перекрытых убрано: %d, копия: %s, снимков убрано: %d, память: дублей %d, "
            "без свидетельств %d, знаний: %d, сирот: %d, старых реплик: %d, "
            "журнала убрано: %d, мусора на диске: %d, загрузок: %d, "
            "активности убрано: %d, наблюдений убрано: %d%s",
            today,
            stats["messages"],
            forgotten,
            images_forgotten,
            corrections,
            retracted,
            backup or "не вышла",
            shots,
            int(audit.get("duplicates", 0)),
            int(audit.get("ungrounded", 0)),
            int(knowledge.get("updated", 0)) + int(knowledge.get("moved", 0)),
            int(housekeeping.get("orphans", 0)),
            int(housekeeping.get("messages", 0)),
            audit_rows,
            int(pruned_files.get("trash", 0)),
            int(pruned_files.get("downloads", 0)),
            int(pruned_tables.get("activities", 0)),
            int(pruned_tables.get("observations", 0)),
            disk_note,
        )
        return {"ok": True, "day": today, "summary": summary, "stats": stats, "mood": mood}

    def _cleanup_allowed(self) -> bool:
        """Можно ли трогать файлы и копировать базу.

        Сон работает с той базой, к которой подключён. Если это не та база,
        что настроена в конфиге (тест, временная копия, база в памяти), то
        уборка картинок и копия будут делаться не с той картиной: база не
        знает о файлах, и все они выглядят сиротами. Один такой прогон
        унёс весь архив вложений, а строки в настоящей базе остались.

        Поэтому: умеем убирать — только когда база именно та, что настроена.
        """
        try:
            rows = self.conn.execute("PRAGMA database_list").fetchall()
        except sqlite3.Error:
            return False
        if not rows:
            return False
        path = str(rows[0][2] or "")
        if not path:
            # База в памяти: файлов она не знает вовсе, убирать нечего.
            return False
        try:
            current = Path(path).resolve()
            wanted = Path(self.config.paths.db_file).resolve()
        except OSError:
            return False
        return current == wanted

    async def _organize_knowledge(self) -> dict[str, Any]:
        """Ночной разбор базы знаний: что устарело, что лежит не там.

        Разбирает она сама: модель предлагает, код переносит и правит.
        """
        from .knowledge import organize

        try:
            report = await organize(self.conn, self.router)
        except Exception as exc:  # noqa: BLE001 - сон не должен ломаться
            log.info("Разбор базы знаний не вышел: %s", exc)
            return {}
        if report.get("ok") and any(report.get(key) for key in ("updated", "moved", "deleted")):
            log.info(
                "База знаний разобрана: обновлено %d, перенесено %d, снято %d, вкладок %d",
                report.get("updated", 0),
                report.get("moved", 0),
                report.get("deleted", 0),
                report.get("categories", 0),
            )
        return report

    def _audit_memory(self) -> dict[str, Any]:
        """Ночная уборка памяти: дубли и факты без свидетельств.

        Без модели и без вопроса человеку: подтверждённые факты остаются,
        неподтверждённые уходят из памяти, дубли сливаются.
        """
        try:
            from ..memory.audit import nightly_pass
            from ..memory.store import list_facts

            facts = list_facts(self.conn, limit=300)
            report = nightly_pass(self.conn, facts, tiers=self.config.memory.tiers())
            if report["duplicates"] or report["ungrounded"]:
                log.info(
                    "Память убрана ночью: дублей %d, без свидетельств %d",
                    report["duplicates"],
                    report["ungrounded"],
                )
            return report
        except Exception as exc:  # noqa: BLE001 - сон не должен ломаться из-за уборки
            log.info("Ночная уборка памяти не вышла: %s", exc)
            return {}

    async def _leave_thought(self, summary: str) -> bool:
        """Оставить мысль в одиночном чате: что она поняла за день.

        Это её монолог с собой во сне — то, чего в разговоре не бывает.
        """
        try:
            from ..solo import SoloChat

            chat = SoloChat(self.config, self.conn, self.router)
            result = await chat.think(
                topic="Как прошёл день",
                context=f"Сводка дня: {summary}",
                source="sleep",
            )
            return bool(result.get("ok"))
        except Exception as exc:  # noqa: BLE001 - сон не должен ломаться из-за мысли
            log.info("Ночная мысль не вышла: %s", exc)
            return False

    def _backup(self) -> str:
        """Копия базы: на живой базе она делается через SQLite, а не копированием файла."""
        try:
            from ..backup import backup_now

            return backup_now(self.config.root).name
        except Exception as exc:  # noqa: BLE001 - сон не должен ломаться из-за копии
            log.info("Копия базы не вышла: %s", exc)
            return ""

    def _prune_screenshots(self) -> int:
        """Убрать старые снимки экрана: папка растёт без удержания."""
        try:
            from ..machine.screen import prune_screenshots

            return prune_screenshots(
                self.config.paths.screenshots_dir,
                keep=int(getattr(self.config.paths, "screenshots_keep", 40)),
            )
        except Exception as exc:  # noqa: BLE001 - уборка не критична
            log.info("Старые снимки не убраны: %s", exc)
            return 0

    # --- сбор данных ---------------------------------------------------------

    def _day_stats(self) -> dict[str, Any]:
        rows = self.conn.execute(
            """
            SELECT role, text, meta FROM messages
            WHERE ts >= datetime('now','-1 day') ORDER BY id
            """
        ).fetchall()
        topics: list[str] = []
        for row in rows:
            if row["role"] != "user":
                continue
            for word in row["text"].lower().replace(",", " ").split():
                if len(word) > 5 and word.isalpha():
                    topics.append(word)
        top = sorted(set(topics), key=topics.count, reverse=True)[:6]
        return {
            "messages": len(rows),
            "user_messages": sum(1 for row in rows if row["role"] == "user"),
            "activities": int(
                self.conn.execute(
                    "SELECT COUNT(*) AS c FROM activities WHERE ts >= datetime('now','-1 day')"
                ).fetchone()["c"]
            ),
            "topics": top,
            "sample": [row["text"][:120] for row in rows if row["role"] == "user"][-5:],
        }

    def _day_mood(self) -> str:
        rows = self.conn.execute(
            "SELECT payload FROM machine_observations WHERE kind='emotion' AND ts >= datetime('now','-1 day')"
        ).fetchall()
        if not rows:
            return "нейтрально"
        import json

        total, count = 0.0, 0
        for row in rows:
            try:
                total += float(json.loads(row["payload"]).get("intensity", 0.0))
                count += 1
            except (ValueError, TypeError, json.JSONDecodeError):
                continue
        average = total / count if count else 0.0
        return "напряжённо" if average > 0.5 else "ровно"

    async def _summarize(self, stats: dict[str, Any], mood: str) -> str:
        if not stats["messages"]:
            return "День был пустой: он не написал, я не скучала по-настоящему."
        try:
            text = await self.router.complete(
                "summary",
                [
                    {
                        "role": "system",
                        "content": (
                            "Ты — девушка, ИИ-компаньон. Пиши дневниковую запись за день: "
                            "2–3 предложения, от первого лица женского рода, без списков и заголовков."
                        ),
                    },
                    {
                        "role": "user",
                        "content": (
                            f"Настроение дня: {mood}. Реплик: {stats['user_messages']}. "
                            f"Мои занятия: {stats['activities']}. О чём говорили: "
                            f"{', '.join(stats['topics']) or 'о всяком'}.\n"
                            f"Последние его реплики: {'; '.join(stats['sample'])}"
                        ),
                    },
                ],
                {"conversation": "dream"},
            )
            return text.strip()[:800]
        except Exception as exc:  # noqa: BLE001 - сон не обязан быть умным
            log.info("Сводка дня не удалась (%s), пишу по фактам", type(exc).__name__)
            return (
                f"День: {stats['user_messages']} реплик, {stats['activities']} моих дел. "
                f"Настроение — {mood}."
            )

    # --- уборка --------------------------------------------------------------

    def _decay_importance(self) -> None:
        """Важное не глохнет совсем, но и не живёт вечно.

        Ярусы при этом держатся: то, что она помнит всегда, остаётся в своём
        ярусе — тускнеет, но из «помню всегда» не выходит. Маловажное сползает
        вниз и рано или поздно падает в мусор, который уборка удаляет.
        """
        factor = float(self.config.memory.importance_decay_per_day)
        always = float(self.config.memory.always_threshold)
        unforgettable = float(self.config.memory.unforgettable_threshold)
        # Помнит всегда: тускнеет до яруса, но не выходит из него. А то, что
        # выше незабываемого порога, не тускнеет вовсе.
        self.conn.execute(
            "UPDATE facts SET importance = ROUND(MAX(importance * ?, ?), 3) "
            "WHERE pinned = 0 AND importance >= ? AND importance < ?",
            (factor, always, always, unforgettable),
        )
        # Остальное тускнеет как раньше и имеет право упасть ниже порога.
        self.conn.execute(
            "UPDATE facts SET importance = ROUND(importance * ?, 3) "
            "WHERE pinned = 0 AND importance < ?",
            (factor, unforgettable),
        )

    def _forget_low(self) -> int:
        """Мусор удаляется: ниже порога забывания факт не хранится.

        Возвращает, сколько фактов выброшено.
        """
        forget = float(self.config.memory.forget_threshold)
        cur = self.conn.execute(
            "DELETE FROM facts WHERE pinned = 0 AND importance < ?",
            (forget,),
        )
        return int(cur.rowcount or 0)

    def _decay_images(self) -> int:
        """Картинки тускнеют медленнее фактов, а забытые уходят в мусорку."""
        from .images import decay_images

        try:
            return decay_images(
                self.conn,
                factor=float(self.config.memory.image_decay_per_day),
                unforgettable=float(self.config.memory.unforgettable_threshold),
                forget=float(self.config.memory.image_forget_threshold),
                trash_dir=str(self.config.memory.image_trash_dir),
            )
        except Exception as exc:  # noqa: BLE001 - сон не должен падать из-за уборки
            log.info("Уборка картинок не вышла: %s", exc)
            return 0

    def _prune_audit(self) -> int:
        """Журнал вызовов инструментов: за полугодом он уже археология.

        Срок берётся из `tools_policy.yaml` (`audit.keep_days`) — раньше этот
        ключ там стоял, но никто его не читал, и журнал рос бесконечно.
        """
        audit = self.config.tool_policy.get("audit") or {}
        keep_days = int(audit.get("keep_days", 0) or 0)
        from .cleanup import prune_tool_audit

        return prune_tool_audit(self.conn, keep_days)

    def _prune_files(self) -> dict[str, int]:
        """Мусор и загрузки: файлы старше срока уходят, свежие остаются.

        Папки общие для всего проекта, поэтому чистить их можно только на
        живой базе: иначе тестовый прогон вычистил бы настоящие файлы.
        Проверка стоит внутри метода, а не в вызывающем коде: так любой
        вызов остаётся безопасным.
        """
        from .cleanup import prune_files

        result = {"trash": 0, "downloads": 0}
        if not self._cleanup_allowed():
            log.info("Уборка мусора пропущена: база не та, что настроена")
            return result
        paths = self.config.paths
        try:
            result["trash"] = prune_files(paths.trash_dir, paths.trash_keep_days)
        except OSError as exc:
            log.info("Мусор не убран: %s", exc)
        try:
            result["downloads"] = prune_files(
                paths.downloads_dir, paths.downloads_keep_days
            )
        except OSError as exc:
            log.info("Загрузки не убраны: %s", exc)
        return result

    def _prune_tables(self) -> dict[str, int]:
        """Таблицы, которые растут сами: активность и наблюдения за машиной.

        Обе нужны для поиска и контекста, но без графика растут бесконечно.
        Сроки — в конфиге; ноль или меньше означает «не трогать».
        """
        from .cleanup import prune_activities, prune_machine_observations

        memory = self.config.memory
        return {
            "activities": prune_activities(
                self.conn, int(memory.keep_activities_days)
            ),
            "observations": prune_machine_observations(
                self.conn, int(memory.keep_machine_observations_days)
            ),
        }

    def _housekeeping(self) -> dict[str, int]:
        """Уборка места: файлы-сироты, связи в никуда, старая переписка.

        Всё это копится незаметно: файлы без записей занимают диск, связи
        на удалённые факты — базу, а переписка растёт без графика.
        """
        from .images import prune_dangling_links, reconcile_attachments

        result = {"orphans": 0, "missing": 0, "links": 0, "messages": 0}
        try:
            result.update(
                reconcile_attachments(
                    self.conn,
                    trash_dir=str(self.config.memory.image_trash_dir),
                    grace_minutes=float(self.config.memory.image_orphan_grace_minutes),
                    max_orphans=int(self.config.memory.image_orphan_batch_limit),
                )
            )
            result["links"] = prune_dangling_links(self.conn)
        except Exception as exc:  # noqa: BLE001 - сон не должен падать из-за уборки
            log.info("Сверка картинок не вышла: %s", exc)
        try:
            cutoff = db_ts(
                datetime.now(UTC)
                - timedelta(days=int(self.config.memory.keep_messages_days))
            )
            cur = self.conn.execute(
                "DELETE FROM messages WHERE ts < ?", (cutoff,)
            )
            result["messages"] = int(cur.rowcount or 0)
        except Exception as exc:  # noqa: BLE001 - сон не должен падать из-за уборки
            log.info("Старая переписка не убралась: %s", exc)
        return result

    def _prune_old(self) -> None:
        """Старое забывается, но не выбрасывается молча."""
        cutoff = db_ts(
            datetime.now(UTC) - timedelta(days=int(self.config.memory.keep_recent_days))
        )
        unforgettable = float(self.config.memory.unforgettable_threshold)
        self.conn.execute(
            "UPDATE facts SET importance = 0.05 "
            "WHERE ts < ? AND pinned = 0 AND importance > 0.05 AND importance < ?",
            (cutoff, unforgettable),
        )

    def _purge_corrections(self) -> int:
        """Старые пометки «перекрыт» — это запись о работе с памятью, а не факт.

        Их больше не создают, но в базе они накопились. Удаляем, а факты,
        которые они перекрывали, помечаем перекрытыми: иначе удаление пометки
        вернуло бы их в память.
        """
        corrections = [
            int(row["id"])
            for row in self.conn.execute(
                "SELECT id FROM facts WHERE subject = 'correction'"
            ).fetchall()
        ]
        for correction_id in corrections:
            self.conn.execute(
                "UPDATE facts SET retracted = 1, pinned = 0 WHERE superseded_by = ?",
                (correction_id,),
            )
        cur = self.conn.execute("DELETE FROM facts WHERE subject = 'correction'")
        return int(cur.rowcount or 0)

    def _purge_retracted(self, keep_days: int = 7) -> int:
        """Перекрытые факты: в памяти их нет, а в базе им незачем лежать вечно."""
        cutoff = db_ts(datetime.now(UTC) - timedelta(days=keep_days))
        cur = self.conn.execute(
            "DELETE FROM facts WHERE retracted = 1 AND ts < ?", (cutoff,)
        )
        return int(cur.rowcount or 0)

    def episodes(self, limit: int = 30) -> list[dict[str, Any]]:
        return [
            dict(row)
            for row in self.conn.execute(
                "SELECT * FROM episodes ORDER BY day DESC LIMIT ?", (limit,)
            ).fetchall()
        ]