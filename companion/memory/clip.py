"""Смысл картинки: CLIP локально, на процессоре.

Слова о картинке — это чужой пересказ: модель сказала «девушка в чёрном
платье», и дальше она помнит только эту фразу. CLIP даёт числовой отпечаток
кадра: по нему видно, что две картинки про одно и то же — тот же персонаж, та
же локация, тот же кадр, только сжатый или обрезанный.

Модель живёт в отдельном процессе (``clip_worker.py``), и это главное:
Torch и веса занимают около гигабайта, а картинки приходят редко. Когда
картинок нет, работник заканчивается, и память уходит системе целиком.
Внутри того же процесса выгрузка не помогает: Windows держит освобождённую
кучу у себя и отдаёт её только новыми запросами.

Если пакетов нет или её выключили переменной окружения
``COMPANION_CLIP=off``, память о картинках работает и без неё — просто на
словах.

Замер на этой машине (CPU, ViT-B-32): холодный старт работника ~9 с (из них
5 с — импорт Torch), один кадр 60–240 мс (медленнее — большие PNG, там
время уходит на распаковку), память работника около 1,4 ГБ. Вектор — 512
чисел.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

from . import clip_model

log = logging.getLogger(__name__)

MODEL_NAME = clip_model.MODEL_NAME
PRETRAINED = clip_model.PRETRAINED
DIM = clip_model.DIM

_lock = threading.RLock()
_worker: subprocess.Popen[bytes] | None = None
# Когда последний раз брали картинку: по этому считаем простой.
_last_used_at = 0.0
_killer: threading.Thread | None = None


def _worker_timeout() -> float:
    """Сколько ждём ответа работника: холодный старт (импорт Torch и веса) —
    около десяти секунд, сам кадр считается доли секунды.
    """
    try:
        from ..config import load_clip

        return max(5.0, float(load_clip().worker_timeout_seconds))
    except Exception:  # noqa: BLE001 - без конфига берём значение по умолчанию
        from ..config import ClipConfig

        return max(5.0, float(ClipConfig().worker_timeout_seconds))


def model_key() -> str:
    """Имя модели вместе с весами: отпечатки разных моделей несравнимы."""
    return clip_model.model_key()


def enabled() -> bool:
    """Не выключили ли её руками."""
    return clip_model.enabled()


def available() -> bool:
    """Есть ли чем считать отпечатки: пакеты на месте и модель не отключена."""
    return clip_model.available()


def _repo_root() -> Path:
    """Корень проекта: от него работник запускается со своим пакетом."""
    return Path(__file__).resolve().parents[2]


def _worker_command() -> list[str]:
    """Как запускать работника.

    Отдельная функция — чтобы протокол можно было проверить без тяжёлой
    модели: в тестах вместо работника подставляется маленький скрипт.

    Предпочитаем pythonw: он не создаёт консоль, поэтому окно не мигает
    даже на обычном python.exe.
    """
    executable = Path(sys.executable)
    silent = executable.with_name("pythonw.exe")
    if silent.exists():
        executable = silent
    return [str(executable), "-m", "companion.memory.clip_worker"]


def _worker_alive() -> bool:
    return _worker is not None and _worker.poll() is None


def loaded() -> bool:
    """Жив ли сейчас работник (то есть держит ли он память)."""
    return _worker_alive()


def idle_seconds() -> float:
    """Сколько секунд прошло с последней картинки (0 — картинок ещё не было)."""
    if not _last_used_at:
        return 0.0
    return max(0.0, time.monotonic() - _last_used_at)


def _kill_tree(process: subprocess.Popen[bytes]) -> None:
    """Убить работника вместе с потомками.

    В виртуальном окружении ``python.exe`` — это запускалка: настоящий
    интерпретатор с моделью живёт её дочерним процессом. Убить только
    запускалку — значит оставить гигабайт памяти в живом процессе.
    """
    if os.name != "nt":
        with contextlib.suppress(OSError):
            process.kill()
        return
    try:
        subprocess.run(  # свой дочерний процесс, по pid
            ["taskkill", "/T", "/F", "/PID", str(process.pid)],
            check=False,
            capture_output=True,
            timeout=15,
        )
    except (OSError, subprocess.SubprocessError):
        with contextlib.suppress(OSError):
            process.kill()


def _pump_stderr(process: subprocess.Popen[bytes]) -> None:
    """Перекладывать stderr работника в лог сервиса.

    Раньше stderr уходил в никуда: падение работника выглядело как «CLIP
    просто молчит». Теперь причина видна.
    """
    stream = process.stderr
    if stream is None:
        return
    try:
        for line in iter(stream.readline, b""):
            text = line.decode("utf-8", "replace").strip()
            if text:
                log.warning("Работник CLIP: %s", text)
    except (OSError, ValueError):
        pass


def _stop_worker() -> None:
    """Закончить работника: процесс уходит, память уходит с ним."""
    global _worker
    process, _worker = _worker, None
    if process is None:
        return
    try:
        if process.stdin:
            process.stdin.close()
    except (OSError, ValueError):
        pass
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        _kill_tree(process)
    except OSError:
        pass
    log.info("Работник CLIP остановлен: память возвращена системе")


def unload() -> bool:
    """Отпустить модель и вернуть память системе.

    True — работник был и остановлен.
    """
    global _worker
    with _lock:
        if _worker is None:
            return False
        _stop_worker()
        return True


def _start_worker() -> bool:
    """Поднять работника, если он ещё не работает."""
    global _worker
    if _worker_alive():
        return True
    root = _repo_root()
    env = dict(os.environ)
    # Работник запускается как модуль пакета: путь к проекту должен быть виден.
    python_path = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{root}{os.pathsep}{python_path}" if python_path else str(root)
    try:
        _worker = subprocess.Popen(  # свой модуль, путь под контролем
            _worker_command(),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=str(root),
            env=env,
            # Сервис живёт без окна консоли: работник не должен открывать своё.
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except OSError as exc:
        log.warning("Работник CLIP не поднялся: %s", exc)
        _worker = None
        return False
    # stderr читаем отдельным потоком: иначе причина падения пропадала бы,
    # а переполненная труба могла бы подвесить работника.
    threading.Thread(
        target=_pump_stderr, args=(_worker,), name="clip-stderr", daemon=True
    ).start()
    log.info("Работник CLIP поднят: pid %s", _worker.pid)
    _start_killer()
    return True


def _ask(payload: bytes, timeout: float) -> dict[str, Any] | None:
    """Передать кадр работнику и получить ответ."""
    process = _worker
    if process is None or process.stdin is None or process.stdout is None:
        return None
    try:
        process.stdin.write(len(payload).to_bytes(4, "little"))
        process.stdin.write(payload)
        process.stdin.flush()
    except (OSError, ValueError):
        return None

    answer: list[dict[str, Any] | None] = []

    def _read() -> None:
        try:
            header = process.stdout.read(4)
            if not header or len(header) < 4:
                answer.append(None)
                return
            size = int.from_bytes(header, "little")
            body = b""
            while len(body) < size:
                chunk = process.stdout.read(size - len(body))
                if not chunk:
                    break
                body += chunk
            answer.append(json.loads(body.decode("utf-8")) if body else None)
        except (OSError, ValueError, json.JSONDecodeError):
            answer.append(None)

    reader = threading.Thread(target=_read, name="clip-reader", daemon=True)
    reader.start()
    reader.join(timeout)
    if not answer:
        return None
    return answer[0]


def embed_image(data: bytes) -> list[float] | None:
    """Отпечаток картинки: 512 чисел, длина единица. None — не вышло."""
    global _last_used_at
    if not data or not available():
        return None
    with _lock:
        if not _start_worker():
            return None
        reply = _ask(data, _worker_timeout())
        if reply is None:
            # Работник завис или умер: следующий кадр получит свежего.
            log.warning("Работник CLIP не ответил, поднимаю нового")
            _stop_worker()
            return None
    vector = reply.get("vector")
    if not isinstance(vector, list) or not vector:
        return None
    _last_used_at = time.monotonic()
    return [float(value) for value in vector]


def similarity(left: list[float], right: list[float]) -> float:
    """Насколько две картинки про одно и то же: косинус, от -1 до 1.

    Отпечатки уже нормированы, поэтому это просто сумма произведений.
    """
    return clip_model.similarity(left, right)


# --- выгрузка по простою ----------------------------------------------------


def _idle_limit_seconds() -> float:
    """Сколько секунд простоя считается простоями (0 — не выгружать)."""
    try:
        from ..config import load_clip

        return max(0.0, float(load_clip().idle_unload_minutes)) * 60.0
    except Exception as exc:  # noqa: BLE001 - без конфига не выгружаем
        log.info("Правило выгрузки CLIP недоступно: %s", exc)
        return 0.0


def _check_interval_seconds() -> float:
    try:
        from ..config import load_clip

        return max(5.0, float(load_clip().idle_check_seconds))
    except Exception:  # noqa: BLE001 - без конфига берём значение по умолчанию
        return 60.0


def _maybe_unload() -> bool:
    """Остановить работника, если картинок давно не было.

    Отдельная функция — чтобы правило можно было проверить, не заводя поток.
    """
    if not loaded():
        return False
    limit = _idle_limit_seconds()
    if limit <= 0:
        return False
    if idle_seconds() < limit:
        return False
    with _lock:
        return unload()


def _start_killer() -> None:
    """Поднять фоновый поток, который закончит работника после простоя."""
    global _killer
    if _killer is not None:
        return
    thread = threading.Thread(target=_killer_loop, name="clip-killer", daemon=True)
    _killer = thread
    thread.start()


def _killer_loop() -> None:
    while True:
        time.sleep(_check_interval_seconds())
        try:
            _maybe_unload()
        except Exception as exc:  # noqa: BLE001 - фоновый поток не должен падать
            log.info("Выгрузка CLIP не получилась: %s", exc)


__all__ = [
    "DIM",
    "MODEL_NAME",
    "PRETRAINED",
    "available",
    "embed_image",
    "enabled",
    "idle_seconds",
    "loaded",
    "model_key",
    "similarity",
    "unload",
]
