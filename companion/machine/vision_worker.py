"""Тёплый работник зрения: текст с картинки без перезапуска движка.

Движок Windows OCR поднимается в PowerShell за четверть секунды — и столько же
стоит на каждый вызов, если запускать скрипт заново. Работник живёт в фоне и
отвечает по трубе: движок поднят один раз, а кадр читается за десятые доли
секунды.

Это не «умная» часть: OCR не понимает картинку, он только достаёт буквы. Но
достаёт их **точно и одинаково** — в отличие от модели зрения, которая на
одном и том же кадре то читает «Godfrey Icon», то «Clifford Icon», а иногда
дописывает слова, которых на экране нет.
"""

from __future__ import annotations

import logging
import queue
import subprocess
import threading
from pathlib import Path

log = logging.getLogger(__name__)

SCRIPT = Path(__file__).with_name("ocr_worker.ps1")
END_MARK = "###END###"
READY_MARK = "READY"
# Сколько ждём ответа движка. Большой кадр читается доли секунды; минута —
# это уже зависший работник.
READ_TIMEOUT = 60.0


class VisionWorker:
    """Живой процесс OCR: поднимается один раз, отвечает на запросы."""

    def __init__(self, script: Path | None = None) -> None:
        self._script = script or SCRIPT
        self._process: subprocess.Popen[str] | None = None
        self._queue: queue.Queue[str | None] = queue.Queue()
        self._reader: threading.Thread | None = None
        self._ready = False

    @property
    def ready(self) -> bool:
        return self._ready

    def start(self) -> bool:
        """Поднять работника. False — если движка на этой машине нет."""
        if self._ready:
            return True
        if not self._script.exists():
            log.info("Работник OCR не найден: %s", self._script)
            return False
        try:
            self._process = subprocess.Popen(  # noqa: S603 - свой скрипт
                [
                    "powershell",
                    "-NoProfile",
                    "-NonInteractive",
                    "-ExecutionPolicy",
                    "Bypass",
                    "-File",
                    str(self._script),
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                # Работник живёт в фоне: окно консоли PowerShell ему не нужно.
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except OSError as exc:
            log.info("Работник OCR не поднялся: %s", exc)
            return False
        self._reader = threading.Thread(target=self._pump, name="ocr-worker", daemon=True)
        self._reader.start()
        # Скрипт на готовность отвечает один раз, без метки конца: дальше
        # идут строгие пары «команда — ответ».
        try:
            ready = self._queue.get(timeout=READ_TIMEOUT)
        except queue.Empty:
            log.info("Работник OCR не отвечает")
            self.stop()
            return False
        if ready is None:
            log.info("Работник OCR умер, не дождавшись готовности")
            self.stop()
            return False
        if ready == "NO_ENGINE":
            log.info("Windows OCR на этой машине недоступен: языка нет в профиле")
            self.stop()
            return False
        self._ready = True
        log.info("Работник OCR поднят")
        return True

    def read_text(self, path: Path | str) -> str:
        """Прочитать текст с картинки. Пустая строка — если не вышло."""
        if not self._ready and not self.start():
            return ""
        try:
            lines = self._ask(f"OCR {Path(path).resolve()}")
        except Exception as exc:  # noqa: BLE001 - зрение не должно ронять сервис
            log.info("Работник OCR не ответил: %s", exc)
            self.stop()
            return ""
        return "\n".join(
            line for line in lines if line and not line.startswith("ERROR")
        )

    def stop(self) -> None:
        """Остановить работника."""
        process, self._process = self._process, None
        self._ready = False
        if process is None:
            return
        try:
            if process.stdin:
                process.stdin.write("QUIT\n")
                process.stdin.flush()
        except (OSError, ValueError):
            pass
        try:
            process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            process.kill()
        except OSError:
            pass

    # --- внутреннее ----------------------------------------------------------

    def _pump(self) -> None:
        """Читать вывод работника в очередь: чтение из трубы блокирует."""
        process = self._process
        if process is None or process.stdout is None:
            return
        try:
            for line in process.stdout:
                self._queue.put(line.rstrip("\n"))
        except (OSError, ValueError):
            pass
        finally:
            self._queue.put(None)

    def _ask(self, command: str) -> list[str]:
        """Послать команду и собрать ответ до метки конца."""
        process = self._process
        if process is None or process.stdin is None:
            raise RuntimeError("работник не поднят")
        process.stdin.write(command + "\n")
        process.stdin.flush()
        lines: list[str] = []
        while True:
            try:
                line = self._queue.get(timeout=READ_TIMEOUT)
            except queue.Empty:
                raise RuntimeError("работник OCR не ответил вовремя") from None
            if line is None:
                raise RuntimeError("работник OCR умер")
            if line == END_MARK:
                return lines
            lines.append(line)


__all__ = ["VisionWorker", "END_MARK", "READY_MARK", "SCRIPT"]
