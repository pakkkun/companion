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
import os
import time
from pathlib import Path

import httpx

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
        self._last_success = 0.0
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

    def _environment(self) -> dict[str, str]:
        """PATH для инструмента: WARP ставится отдельно и не всегда в PATH."""
        env = os.environ.copy()
        extra = self.config.extra_path.strip()
        if extra:
            current = env.get("PATH", "")
            env["PATH"] = f"{extra}{os.pathsep}{current}" if current else extra
        return env

    async def _sync_once(self, url: str) -> bool:
        try:
            async with httpx.AsyncClient(
                timeout=max(1.0, self.config.sync_timeout_seconds),
                trust_env=False,
            ) as client:
                response = await client.post(url)
        except httpx.HTTPError as exc:
            log.warning("Сброс квоты: синхронизация моделей не удалась: %s", exc)
            self._last_error = "model sync failed"
            return False
        if response.status_code >= 400:
            log.warning(
                "Сброс квоты: zen-proxy ответил %s на синхронизацию",
                response.status_code,
            )
            self._last_error = f"sync http {response.status_code}"
            return False
        try:
            payload = response.json()
        except ValueError:
            payload = {}
        if isinstance(payload, dict) and payload.get("ok") is False:
            log.warning("Сброс квоты: zen-proxy сообщил, что синхронизация не удалась")
            self._last_error = "model sync not ok"
            return False
        self._last_error = ""
        return True

    async def _sync_models(self) -> bool:
        """Перепроверить список моделей в zen-proxy после смены IP.

        Без этого прокси может держать старый список: модели уже доступны,
        а он всё ещё считает их мёртвыми. Первый запрос сразу после смены IP
        часто приходит, пока туннель ещё поднимается, поэтому есть повторы.
        """
        url = self.config.sync_url.strip()
        if not url:
            return True
        attempts = max(1, self.config.sync_attempts)
        for attempt in range(1, attempts + 1):
            log.info(
                "Сброс квоты: синхронизирую модели в zen-proxy (попытка %s/%s)",
                attempt,
                attempts,
            )
            if await self._sync_once(url):
                log.info("Сброс квоты: модели в zen-proxy синхронизированы")
                return True
            if attempt < attempts:
                await asyncio.sleep(max(0.0, self.config.sync_retry_seconds))
        return False

    async def reset(self, reason: str = "free-limit") -> bool:
        """Один запуск. True — инструмент завершился успешно."""
        if not self.enabled:
            log.info("Сброс квоты: выключен в config.yaml")
            return False

        async with self._lock:
            now = time.monotonic()
            # Пока один сброс шёл, другой ход мог тоже упереться в лимит и
            # ждать здесь. Ему не нужен второй запуск: достаточно повторить
            # запрос, сброс уже сделан.
            if self._last_success and now - self._last_success < self.config.cooldown_seconds:
                log.info("Сброс квоты: только что сбрасывали — повторный запуск не нужен")
                return True
            path = self._path()
            if not path.is_file():
                log.warning("Сброс квоты: инструмент не найден: %s", path)
                return False
            if not self._hash_ok(path):
                return False
            if not self._within_limits(now):
                return False

            args = [str(item) for item in self.config.args]
            log.info("Сброс квоты: запускаю инструмент (%s)", reason)
            try:
                process = await asyncio.create_subprocess_exec(
                    str(path),
                    *args,
                    # Как в ручной команде: сначала cd в папку инструмента.
                    cwd=str(path.parent),
                    env=self._environment(),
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
            if not await self._sync_models():
                return False
            self._last_success = time.monotonic()
            log.info("Сброс квоты: готово, бесплатные сообщения должны вернуться")
            return True

    async def reset_manual(self) -> dict[str, object]:
        """Сброс по кнопке: тот же инструмент, но с понятным ответом панели.

        Ручной запуск не обходит ограничения: пауза и лимит в час остаются.
        Иначе кнопка превращается в способ долбить провайдера без конца.
        """
        if not self.enabled:
            return {
                "ok": False,
                "reason": "сброс выключен в config.yaml",
                "status": self.status(),
            }
        now = time.monotonic()
        if self._last_success and now - self._last_success < self.config.cooldown_seconds:
            return {
                "ok": True,
                "already": True,
                "reason": "квоту уже сбрасывали только что",
                "status": self.status(),
            }
        if not self._within_limits(now):
            remaining = max(
                0.0,
                self.config.cooldown_seconds - (now - self._last_run),
            ) if self._last_run else 0.0
            if remaining > 0:
                reason = f"нужно подождать ещё {int(remaining) + 1} с"
            else:
                reason = "исчерпан лимит запусков в час"
            return {"ok": False, "reason": reason, "status": self.status()}
        ok = await self.reset("manual")
        return {
            "ok": ok,
            "reason": "" if ok else (self._last_error or "сброс не получился"),
            "status": self.status(),
        }

    def status(self) -> dict[str, object]:
        """Состояние для панели и логов: без секретов."""
        now = time.monotonic()
        last_run = self._last_run
        cooldown_remaining = (
            max(0.0, self.config.cooldown_seconds - (now - last_run)) if last_run else 0.0
        )
        return {
            "enabled": self.enabled,
            "executable": self.config.executable,
            "sync_url": self.config.sync_url,
            "cooldown_seconds": self.config.cooldown_seconds,
            # Панель по этому числу гасит кнопку, а не пытается угадать сама.
            "cooldown_remaining": round(cooldown_remaining, 1),
            "max_runs_per_hour": self.config.max_runs_per_hour,
            "runs_last_hour": len(
                [started for started in self._runs if now - started < RUN_WINDOW_SECONDS]
            ),
            "last_success_seconds_ago": (
                round(now - self._last_success, 1) if self._last_success else None
            ),
            "last_error": self._last_error,
        }
