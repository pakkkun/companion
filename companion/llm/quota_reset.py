"""Сброс бесплатной квоты внешним инструментом.

Провайдер сам не возвращает бесплатные сообщения: лимит сбрасывается
отдельной утилитой на машине пользователя. Здесь только запуск этой
утилиты, без импровизации.

Правила:
  * запуск только по явному признаку free-limit, не по любому 429;
  * путь, аргументы и SHA256 — из config.yaml, а не из текста модели;
  * один запуск за раз, пауза между запусками и лимит в час;
  * вывод инструмента не попадает в лог: там могут быть токены.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import time
from pathlib import Path

from ..config import QuotaResetConfig

log = logging.getLogger(__name__)

# Сколько хранить историю запусков для часового лимита.
RUN_WINDOW_SECONDS = 3600.0


class QuotaResetService:
    """Запускает разрешённый сброс квоты и не даёт делать это бесконечно."""

    def __init__(self, config: QuotaResetConfig, root: Path) -> None:
        self.config = config
        self.root = Path(root)
        self._lock = asyncio.Lock()
        self._last_run = 0.0
        self._runs: list[float] = []
        self._last_error = ""

    @property
    def enabled(self) -> bool:
        """Сброс вообще разрешён и настроен полностью."""
        return bool(
            self.config.enabled
            and self.config.executable.strip()
            and self.config.sha256.strip()
        )

    def _path(self) -> Path:
        path = Path(self.config.executable)
        return path if path.is_absolute() else (self.root / path)

    def _hash_ok(self, path: Path) -> bool:
        expected = self.config.sha256.strip().lower()
        if not expected:
            log.warning("Сброс квоты: SHA256 не задан — запуск запрещён")
            return False
        try:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
        except OSError as exc:
            log.warning("Сброс квоты: не прочитать инструмент: %s", exc)
            return False
        if digest != expected:
            log.error(
                "Сброс квоты: SHA256 не совпал (ожидался %s, получен %s)",
                expected,
                digest,
            )
            return False
        return True

    def _within_limits(self, now: float) -> bool:
        if now - self._last_run < self.config.cooldown_seconds:
            log.info(
                "Сброс квоты: ещё не прошла пауза (%.0f с)",
                self.config.cooldown_seconds - (now - self._last_run),
            )
            return False
        self._runs = [started for started in self._runs if now - started < RUN_WINDOW_SECONDS]
        if len(self._runs) >= max(1, self.config.max_runs_per_hour):
            log.info(
                "Сброс квоты: исчерпан лимит %s запусков в час",
                self.config.max_runs_per_hour,
            )
            return False
        return True

    async def reset(self, reason: str = "free-limit") -> bool:
        """Один запуск. True — инструмент завершился успешно."""
        if not self.enabled:
            log.info("Сброс квоты: выключен в config.yaml")
            return False

        async with self._lock:
            path = self._path()
            if not path.is_file():
                log.warning("Сброс квоты: инструмент не найден: %s", path)
                return False
            if not self._hash_ok(path):
                return False
            now = time.monotonic()
            if not self._within_limits(now):
                return False

            args = [str(item) for item in self.config.args]
            log.info("Сброс квоты: запускаю инструмент (%s)", reason)
            try:
                process = await asyncio.create_subprocess_exec(
                    str(path),
                    *args,
                    cwd=str(self.root),
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
            except OSError as exc:
                log.warning("Сброс квоты: не удалось запустить инструмент: %s", exc)
                self._last_error = str(exc)
                return False

            try:
                out, err = await asyncio.wait_for(
                    process.communicate(),
                    timeout=max(1.0, self.config.timeout_seconds),
                )
            except TimeoutError:
                process.kill()
                await process.wait()
                log.warning(
                    "Сброс квоты: инструмент не уложился в %.0f с — остановлен",
                    self.config.timeout_seconds,
                )
                self._last_error = "timeout"
                return False

            self._last_run = now
            self._runs.append(now)
            output = (out + err).decode("utf-8", "replace").lower()
            markers = [
                marker.lower()
                for marker in self.config.failure_markers
                if marker.strip()
            ]
            if any(marker in output for marker in markers):
                log.warning("Сброс квоты: инструмент сообщил об ошибке")
                self._last_error = "tool reported error"
                return False
            if process.returncode != 0:
                # Вывод не печатаем: там могут быть токены или личные данные.
                log.warning(
                    "Сброс квоты: инструмент завершился с кодом %s",
                    process.returncode,
                )
                self._last_error = f"exit {process.returncode}"
                return False

            self._last_error = ""
            log.info("Сброс квоты: готово, бесплатные сообщения должны вернуться")
            return True

    def status(self) -> dict[str, object]:
        """Состояние для панели и логов: без секретов."""
        return {
            "enabled": self.enabled,
            "executable": self.config.executable,
            "cooldown_seconds": self.config.cooldown_seconds,
            "max_runs_per_hour": self.config.max_runs_per_hour,
            "runs_last_hour": len(
                [started for started in self._runs if time.monotonic() - started < RUN_WINDOW_SECONDS]
            ),
            "last_error": self._last_error,
        }
