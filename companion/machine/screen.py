"""Глаза: снимок экрана, список окон, буфер обмена.

Только чтение. Ничего не закрывается, не сворачивается и не печатается:
снимок экрана — это взгляд, а не вмешаствие. Поэтому здесь нет функций
вроде «закрыть окно» или «напечатать»: они опасны без участия человека.

Всё зависит от pywin32 и Windows. На другой системе функции честно
возвращают «ничего»: выдумывать содержимое экрана нельзя.

Снимок берётся нативно, через GDI самого Python (Pillow). Раньше для этого
поднимался PowerShell со скриптом: полсекунды и отдельный процесс на КАЖДЫЙ
кадр, а в режиме слежения кадр берётся каждые десять секунд. Теперь кадр
снимается за ~0.09 с и без единого дочернего процесса. Скрипт PowerShell
остался запасным путём: если нативный снимок не получился, пробуем его.
"""

from __future__ import annotations

import ctypes
import logging
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from . import privacy

log = logging.getLogger(__name__)

IS_WINDOWS = sys.platform == "win32"

CAPTURE_SCRIPT = Path(__file__).with_name("capture.ps1")

# Слова, которыми просят снять весь рабочий стол, а не одно окно.
# Такой снимок широкий: модель уменьшает его, мелкий текст рассыпается,
# и она читает его по-разному от раза к разу.
WHOLE_SCREEN_WORDS = (
    "весь экран",
    "весь рабочий стол",
    "рабочий стол",
    "все окна",
    "всё окно",
    "экран",
    "desktop",
    "screen",
)

# Окна без заголовка и служебные — в списке не нужны: она и так знает, что
# открыто, по одному только заголовку активного окна.
_MIN_TITLE = 2

# Во сколько раз координаты снимка меньше настоящих. Снимок уменьшают, чтобы
# картинка не съедала лимит запроса к модели, а клик должен попасть туда же.
# При натуральном снимке множитель равен единице: пиксели снимка и есть
# пиксели экрана.
_capture_scale: float = 1.0

# Откуда начинаются координаты последнего снимка, если он снят не всего
# экрана, а одного окна. Тогда клик без указания окна всё равно попадёт туда,
# куда она ткнула на картинке.
_capture_origin: tuple[int, int] | None = None

# Размер кадра в пикселях до уменьшения: пустой значит «не знаем» (снимок
# сделал скрипт PowerShell). По нему проверяется, что кадр и окна считаются
# в одной системе координат.
_grab_pixels: tuple[int, int] | None = None


def capture_scale() -> float:
    """Множитель «пиксель снимка -> пиксель экрана»."""
    return _capture_scale


# Работник OCR один на процесс: движок Windows OCR поднимается за четверть
# секунды, но на каждый вызов заново — а читать кадр он умеет за десятые доли.
_ocr_worker: Any = None


def read_text_in_image(path: Path | str) -> str:
    """Прочитать текст с картинки движком OCR.

    Модель зрения на мелком тексте додумывает: на одном и том же кадре она то
    читает «Godfrey Icon», то «Clifford Icon», а иногда добавляет слова, которых
    на экране нет. OCR читает буквы и всегда одинаково — поэтому слова на
    экране мы берём у него, а сцену описывает модель.
    """
    global _ocr_worker
    if _ocr_worker is None:
        from .vision_worker import VisionWorker

        _ocr_worker = VisionWorker()
    try:
        return _ocr_worker.read_text(path)
    except Exception as exc:  # noqa: BLE001 - зрение не должно ронять сервис
        log.info("Текст с картинки не прочитан: %s", exc)
        return ""


def stop_ocr_worker() -> bool:
    """Остановить работника OCR. True — если он был и остановлен.

    Работник — отдельный процесс PowerShell: если его не погасить, он
    переживает сервис и держит движок Windows OCR занятым.
    """
    global _ocr_worker
    worker = _ocr_worker
    _ocr_worker = None
    if worker is None:
        return False
    try:
        worker.stop()
    except Exception as exc:  # noqa: BLE001 - остановка не должна падать
        log.info("Работник OCR не остановился: %s", exc)
        return False
    return True


def ocr_status() -> dict[str, Any]:
    """Состояние движка OCR: есть ли он на этой машине и поднят ли сейчас.

    Нужен для диагностики: если чтение текста с экрана молчит, первым делом
    проверяют, есть ли движок и жив ли работник, а не ищут проблему в модели.
    """
    from .vision_worker import SCRIPT

    worker = _ocr_worker
    return {
        "available": SCRIPT.exists(),
        "started": worker is not None,
        "ready": bool(getattr(worker, "ready", False)) if worker is not None else False,
    }


def _dpi_awareness() -> int:
    """Насколько процесс чувствителен к масштабу мониторов.

    2 — по каждому монитору (PER_MONITOR_AWARE), 1 — по системе, 0 — никак.
    Windows 10 1703 и новее: GetThreadDpiAwarenessContext. Если спросить
    нельзя — возвращаем 0: тогда координаты окон и пиксели снимка могут быть
    в разных системах, и закрывать личные окна по ним нельзя.
    """
    if not IS_WINDOWS:
        return 0
    try:
        user32 = ctypes.windll.user32
        get_context = getattr(user32, "GetThreadDpiAwarenessContext", None)
        get_awareness = getattr(user32, "GetAwarenessFromDpiAwarenessContext", None)
        if get_context is None or get_awareness is None:
            return 0
        context = get_context()
        if not context:
            return 0
        return int(get_awareness(context))
    except Exception as exc:  # noqa: BLE001 - на старых Windows так
        log.debug("Масштаб мониторов не узнать: %s", exc)
        return 0


def enable_dpi_awareness() -> bool:
    """Сделать процесс DPI-осознанным: окна и координаты — в физических пикселях.

    Без этого на двух мониторах с разным масштабом снимок и клик считаются в
    разных системах координат: снимок окна получается обрезанным, а клик уходит
    правее, чем показала картинка. На мониторе 125% разница съедала целый
    столбец клеток.

    Вызывать надо самым первым делом, до создания окон.
    """
    if not IS_WINDOWS:
        return False
    try:
        user32 = ctypes.windll.user32
    except AttributeError:
        return False
    # PER_MONITOR_AWARE_V2 = -4, начиная с Windows 10 1703.
    for call, argument in (
        (getattr(user32, "SetProcessDpiAwarenessContext", None), ctypes.c_void_p(-4)),
        (getattr(user32, "SetProcessDpiAwareness", None), 2),
        (getattr(user32, "SetProcessDPIAware", None), None),
    ):
        if call is None:
            continue
        try:
            ok = call(argument) if argument is not None else call()
        except Exception:  # noqa: BLE001 - старые Windows и без прав
            continue
        if ok:
            log.info("Процесс DPI-осознанный: координаты в физических пикселях")
            return True
    log.info("Не удалось включить DPI-осознанность: клик может промахнуться")
    return False


def capture_origin() -> tuple[int, int] | None:
    """Смещение координат последнего снимка. None — снимок всего экрана."""
    return _capture_origin


def virtual_screen() -> tuple[int, int, int, int]:
    """Весь экран целиком: (лево, верх, ширина, высота).

    Несколько мониторов — один большой экран: снимок делается целиком, и
    координаты на нём считаются от левого верхнего угла этого прямоугольника.
    """
    if not IS_WINDOWS:
        return (0, 0, 0, 0)
    try:
        import win32api  # type: ignore[import-not-found]

        return (
            win32api.GetSystemMetrics(76),  # SM_XVIRTUALSCREEN
            win32api.GetSystemMetrics(77),  # SM_YVIRTUALSCREEN
            win32api.GetSystemMetrics(78),  # SM_CXVIRTUALSCREEN
            win32api.GetSystemMetrics(79),  # SM_CYVIRTUALSCREEN
        )
    except Exception as exc:  # noqa: BLE001
        log.debug("Размер экрана недоступен: %s", exc)
        return (0, 0, 0, 0)


def _png_size(path: Path) -> tuple[int, int]:
    """Размер картинки PNG по заголовку файла."""
    try:
        with path.open("rb") as handle:
            head = handle.read(24)
    except OSError:
        return (0, 0)
    if len(head) < 24 or head[:8] != b"\x89PNG\r\n\x1a\n":
        return (0, 0)
    return int.from_bytes(head[16:20], "big"), int.from_bytes(head[20:24], "big")


def _write_atomic(image: Any, dest: Path) -> None:
    """Сохранить картинку так, чтобы её нельзя было прочитать наполовину.

    Снимок читают сразу после сохранения — и в тот же момент она может
    смотреть на экран. Поэтому пишем во временный файл и переименовываем:
    недописанный снимок не должен попасть туда, откуда его уже читают.

    Сжатие PNG на минимальном уровне: пиксели от этого те же, а запись
    кадра на весь экран падает с 0.33 с до 0.14 с (и обратное чтение —
    тоже быстрее).
    """
    temp = dest.with_name(f"{dest.name}.{os.getpid()}.tmp")
    try:
        image.save(temp, format="PNG", compress_level=1)
        os.replace(temp, dest)
    finally:
        if temp.exists():
            try:
                temp.unlink()
            except OSError:
                pass


def _capture_native(
    dest: Path,
    *,
    max_width: int = 0,
    primary: bool = False,
    region: tuple[int, int, int, int] | None = None,
) -> bool:
    """Снимок средствами самой Windows. True — файл получился.

    Снимок идёт в натуральную величину: уменьшенный снимок широкого рабочего
    стола превращал подписи в кашу, и модель потом додумывала их от себя.
    MaxWidth, если задан, ограничивает ширину.
    """
    global _grab_pixels
    try:
        from PIL import Image, ImageGrab
    except Exception as exc:  # noqa: BLE001 - без Pillow снимка не будет
        log.debug("Pillow недоступен для снимка экрана: %s", exc)
        return False
    try:
        if region:
            left, top, width, height = region
            image = ImageGrab.grab(
                bbox=(int(left), int(top), int(left) + int(width), int(top) + int(height)),
                all_screens=True,
            )
        elif primary:
            image = ImageGrab.grab()
        else:
            image = ImageGrab.grab(all_screens=True)
    except Exception as exc:  # noqa: BLE001 - снимок не должен ронять сервис
        log.info("Нативный снимок экрана не удался: %s", exc)
        return False
    if image is None or not getattr(image, "width", 0):
        return False
    # Размер снимка до уменьшения: по ному видно, совпал ли кадр с той
    # системой координат, в которой считаются окна.
    _grab_pixels = (int(image.width), int(image.height))
    if max_width > 0 and image.width > int(max_width):
        scale = int(max_width) / float(image.width)
        image = image.resize(
            (int(max_width), max(1, int(image.height * scale))),
            Image.Resampling.LANCZOS,
        )
    try:
        _write_atomic(image, dest)
    except Exception as exc:  # noqa: BLE001
        log.info("Снимок экрана не сохранён: %s", exc)
        return False
    return True


def _remember_scale(dest: Path) -> None:
    """Запомнить, во сколько раз снимок меньше экрана."""
    global _capture_scale
    width, _ = _png_size(dest)
    _, _, virtual_width, _ = virtual_screen()
    if width and virtual_width:
        _capture_scale = virtual_width / width
    else:
        _capture_scale = 1.0


def shot_path(folder: Path, prefix: str = "shot", suffix: str = "") -> Path:
    """Имя нового снимка: секунды и миллисекунды.

    До миллисекунд имена совпадали у двух снимков, снятых в одну секунду:
    второй Save падал с «generic error in GDI+», а первый файл мог быть уже
    занят чтением. Кадры наблюдения и разовые снимки живут в одной папке,
    поэтому время в имени — до тысячных.
    """
    now = datetime.now()
    stamp = f"{now:%Y%m%d-%H%M%S}-{now.microsecond // 1000:03d}"
    return Path(folder) / f"{prefix}-{stamp}{suffix}.png"


def _free_name(dest: Path) -> Path:
    """Свободное имя рядом с желаемым: снимок не должен затирать чужой.

    Миллисекунды в имени почти всегда разводят два снимка, но «почти» здесь
    мало: два взгляда в одну миллисекунду затирали бы друг друга, и один из
    них читал бы не свой кадр.
    """
    if not dest.exists():
        return dest
    stem, suffix = dest.stem, dest.suffix
    for index in range(2, 100):
        candidate = dest.with_name(f"{stem}-{index}{suffix}")
        if not candidate.exists():
            return candidate
    return dest


def _capture_powershell(
    dest: Path,
    *,
    max_width: int = 0,
    primary: bool = False,
    region: tuple[int, int, int, int] | None = None,
) -> bool:
    """Запасной путь: снимок скриптом PowerShell. True — файл получился.

    Он медленнее нативного (полсекунды и отдельный процесс) и нужен только
    тогда, когда нативный снимок не удался: например, на машине без Pillow.
    """
    args = [
        "powershell",
        "-NoProfile",
        "-NonInteractive",
        "-ExecutionPolicy",
        "Bypass",
        "-File",
        str(CAPTURE_SCRIPT),
        "-Path",
        str(dest),
        "-MaxWidth",
        str(int(max_width)),
    ]
    if primary:
        args.append("-Primary")
    if region:
        left, top, width, height = region
        args += [
            "-Left",
            str(int(left)),
            "-Top",
            str(int(top)),
            "-Width",
            str(int(width)),
            "-Height",
            str(int(height)),
        ]
    try:
        proc = subprocess.run(  # noqa: S603 - свой скрипт, аргументы под контролем
            args,
            capture_output=True,
            timeout=30,
            check=False,
            # Снимок экрана берут каждые несколько секунд: окно консоли
            # от PowerShell мигало бы на каждый кадр.
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.SubprocessError) as exc:
        log.warning("Снимок экрана не сделан: %s", exc)
        return False
    if proc.returncode != 0 or not dest.exists():
        detail = proc.stderr.decode("utf-8", "replace").strip()[:200]
        log.warning("Снимок экрана не сделан: %s", detail or f"код {proc.returncode}")
        return False
    return True


def _primary_screen_size() -> tuple[int, int]:
    """Размер основного монитора: (ширина, высота)."""
    if not IS_WINDOWS:
        return (0, 0)
    try:
        import win32api  # type: ignore[import-not-found]

        return (
            int(win32api.GetSystemMetrics(0)),  # SM_CXSCREEN
            int(win32api.GetSystemMetrics(1)),  # SM_CYSCREEN
        )
    except Exception as exc:  # noqa: BLE001
        log.debug("Размер основного экрана недоступен: %s", exc)
        return (0, 0)


def _privacy_mask(
    dest: Path,
    *,
    region: tuple[int, int, int, int] | None,
    primary: bool,
) -> bool:
    """Закрыть личные окна на кадре. False — кадр непригоден.

    Закрывать надо до того, как кадр уйдёт в модель или в OCR: незакрытый
    кадр не отправляется вообще, поэтому при любой ошибке возвращаем False и
    удаляем файл. Лучше она не увидит ничего, чем увидит чужую почту.
    """
    settings = privacy.default_settings()
    if not settings.active() or not settings.mask:
        return True
    rects = privacy.mask_rects(settings, region=region)
    if not rects:
        return True
    if _dpi_awareness() != 2:
        # Окна и пиксели снимка могут быть в разных системах координат:
        # закрыть личное окно «по нему» тогда нельзя, и кадр уйдёт в модель
        # открытым. Лучше не отправить его вовсе.
        log.warning("Личные окна на кадре не закрыты: масштаб мониторов не учтён")
        return False
    width, height = _png_size(dest)
    if width <= 0 or height <= 0:
        log.warning("Личные окна на кадре не закрыты: файл нечитаем")
        return False
    if region is not None:
        origin_x, origin_y, source_width = region[0], region[1], region[2]
        source_height = region[3]
    else:
        left, top, virtual_width, virtual_height = virtual_screen()
        origin_x, origin_y, source_width = left, top, virtual_width
        source_height = virtual_height
        if primary:
            # Основной монитор всегда начинается в нуле виртуального экрана.
            origin_x, origin_y = 0, 0
            source_width, source_height = _primary_screen_size()
    if source_width <= 0:
        log.warning("Личные окна на кадре не закрыты: размер экрана неизвестен")
        return False
    if _grab_pixels is not None and _grab_pixels != (source_width, source_height):
        # Кадр снят не в тех координатах, в которых считаются окна: закрыть
        # личное окно «по нему» не получится.
        log.warning(
            "Личные окна на кадре не закрыты: кадр %s, а экран %s",
            _grab_pixels,
            (source_width, source_height),
        )
        return False
    scale = width / float(source_width)
    try:
        from PIL import Image, ImageDraw

        with Image.open(dest) as opened:
            image = opened.convert("RGB")
        draw = ImageDraw.Draw(image)
        for rect in rects:
            x0 = int(round((rect[0] - origin_x) * scale))
            y0 = int(round((rect[1] - origin_y) * scale))
            x1 = int(round((rect[0] + rect[2] - origin_x) * scale))
            y1 = int(round((rect[1] + rect[3] - origin_y) * scale))
            x0 = max(0, min(x0, width - 1))
            y0 = max(0, min(y0, height - 1))
            x1 = max(0, min(x1, width))
            y1 = max(0, min(y1, height))
            if x1 <= x0 or y1 <= y0:
                continue
            draw.rectangle((x0, y0, x1, y1), fill=(0, 0, 0))
        _write_atomic(image, dest)
    except Exception as exc:  # noqa: BLE001 - кадр без маски негоден
        log.warning("Личные окна на кадре не закрыты: %s", exc)
        return False
    privacy.note_masked(len(rects))
    log.info("На кадре закрыто личных окон: %d", len(rects))
    return True


def capture_screen(
    dest: Path,
    *,
    max_width: int = 0,
    primary: bool = False,
    region: tuple[int, int, int, int] | None = None,
    mask: bool = True,
) -> Path | None:
    """Снимок экрана в PNG. None — если снимок не получился.

    max_width=0 — снимок в натуральную величину, без уменьшения. Так мелкий
    текст остаётся читаемым: уменьшенный снимок широкого рабочего стола
    превращал подписи в кашу, и модель потом додумывала их от себя.

    region — кусок экрана (лево, верх, ширина, высота). Снимок одного окна
    в натуральную величину читается куда лучше, чем целый рабочий стол.

    Снимок берётся нативно (Pillow, GDI). Если не вышло — пробуем скрипт
    PowerShell: он лежит рядом с модулем, и одна и та же логика нужна и
    сервису, и ручной проверке из консоли.

    Личные окна (почта, диск, Discord) на кадре закрываются чёрным до
    сохранения: в модель и в OCR уходит уже закрытый кадр. Если закрыть не
    вышло — снимка не будет вовсе.

    mask=False — кадр без закрытия личных окон. Этот путь нужен только для
    прямой отправки снимка в Discord мимо модели (companion/machine/
    direct_send.py): там содержимое она не видит, а закрывать личные окна —
    решение пользователя, и оно лежит в политике.
    """
    global _capture_scale, _capture_origin, _grab_pixels
    if not IS_WINDOWS:
        return None
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest = _free_name(dest)
    # Размер кадра до уменьшения знает только нативный путь: снимок скриптом
    # PowerShell идёт через отдельный процесс, и его геометрия нам неизвестна.
    _grab_pixels = None
    if not _capture_native(
        dest, max_width=max_width, primary=primary, region=region
    ):
        if not _capture_powershell(
            dest, max_width=max_width, primary=primary, region=region
        ):
            return None
    if region:
        # Снимок куска экрана: его пиксели — пиксели экрана, без уменьшения.
        _capture_scale = 1.0
        _capture_origin = (int(region[0]), int(region[1]))
    else:
        _capture_origin = None
        _remember_scale(dest)
    if mask and not _privacy_mask(dest, region=region, primary=primary):
        # Кадр остался незакрытым: отправлять его нельзя, и на диске он тоже
        # лишний — из data/screenshots файлы уходят в Discord по прямой просьбе.
        try:
            dest.unlink()
        except OSError:  # noqa: BLE001 - чистка не критична
            pass
        return None
    return dest


def image_size(path: Path | str) -> tuple[int, int]:
    """Размер картинки в пикселях: (ширина, высота). (0, 0) — если не прочитать."""
    return _png_size(Path(path))


def prune_screenshots(folder: Path, *, keep: int = 40) -> int:
    """Убрать старые снимки экрана, оставив последние.

    Снимки копятся: каждый взгляд — файл в data/screenshots, а папка за
    месяц становится тяжёлой и бесполезной. Свежие нужны для «посмотреть
    ещё раз», старые — нет.
    """
    folder = Path(folder)
    if not folder.exists() or keep <= 0:
        return 0
    shots = sorted(
        (p for p in folder.glob("*.png") if p.is_file()),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    removed = 0
    for old in shots[keep:]:
        try:
            old.unlink()
            removed += 1
        except OSError as exc:  # noqa: BLE001 - чистка не критична
            log.debug("Старый снимок не убран: %s", exc)
    if removed:
        log.info("Снимков убрано: %d (осталось %d)", removed, min(keep, len(shots)))
    return removed


def window_rect(hwnd: int) -> tuple[int, int, int, int] | None:
    """Прямоугольник окна: (лево, верх, ширина, высота)."""
    if not IS_WINDOWS:
        return None
    try:
        import win32gui  # type: ignore[import-not-found]

        left, top, right, bottom = win32gui.GetWindowRect(hwnd)
    except Exception as exc:  # noqa: BLE001 - окно могло закрыться
        log.debug("Прямоугольник окна недоступен: %s", exc)
        return None
    width, height = right - left, bottom - top
    if width <= 0 or height <= 0:
        return None
    return left, top, width, height


# Правило для чтения снимка экрана. Модель зрения на мелком тексте
# уверенно выдумывает слова и имена, а потом их повторяют как правду.
# Поэтому неразборчивое так и помечается неразборчивым, а слова берутся из
# списка OCR, который читает движок: там буквы настоящие.
READ_SCREEN_RULES = (
    "Не выдумывай того, чего не видно. Переписывай только то, что реально "
    "прочитала. Если текст мелкий, обрезан или размыт — так и напиши "
    "«неразборчиво» вместо догадки. Имена, названия каналов и серверов "
    "переписывай дословно; если сомневаешь в слове — отметь, что не уверена. "
    "Если дан список текста, прочитанного движком: это буквально то, что на "
    "экране, и слова оттуда — настоящие. Чего в списке нет, ты не видишь: не "
    "додумывай, не называй и не пересказывай. Описывай то, что видно, и "
    "перечисляй, а не пересказывай сцену историей."
)

# Люди на кадре — часть описания, а не украшение. Без одежды описание
# игрового кадра молчит о том, что персонаж почти голый: модель отвечает
# «две девушки с оружием», и нагота пропадает из описания целиком.
PEOPLE_RULES = (
    "Если в кадре есть люди, скажи, во что они одеты. Если кто-то одет "
    "частично или почти голый, так и напиши."
)

# Слишком маленькое окно читать бесполезно — лучше снимок всего экрана.
_MIN_WINDOW = 320


def _foreground_window() -> tuple[int, str] | None:
    """Окно, в котором человек сейчас работает: (hwnd, заголовок)."""
    if not IS_WINDOWS:
        return None
    try:
        import win32gui  # type: ignore[import-not-found]

        hwnd = int(win32gui.GetForegroundWindow() or 0)
        if not hwnd:
            return None
        return hwnd, win32gui.GetWindowText(hwnd).strip()
    except Exception as exc:  # noqa: BLE001 - окно могло закрыться
        log.debug("Активное окно недоступно: %s", exc)
        return None


def foreground_window() -> tuple[int, str] | None:
    """Окно, в котором человек сейчас работает: (hwnd, заголовок).

    Именно его стоит снимать по умолчанию: снимок всего рабочего стола
    (два монитора в ряд) модель потом уменьшает до своего размера, мелкий
    текст рассыпается, и она читает его по-разному от раза к разу.
    """
    return _foreground_window()


def active_window_region() -> tuple[tuple[int, int, int, int], str] | None:
    """Прямоугольник активного окна и его заголовок.

    None — если активного окна нет или оно слишком маленькое: тогда
    снимок всего экрана лучше, чем крошечный кусок.
    """
    active = _foreground_window()
    if active is None:
        return None
    hwnd, title = active
    rect = window_rect(hwnd)
    if rect is None or rect[2] < _MIN_WINDOW or rect[3] < _MIN_WINDOW:
        return None
    return rect, title


def find_window(needle: str) -> tuple[int, str] | None:
    """Найти окно по подстроке заголовка. Возвращает (hwnd, заголовок).

    Подстрока ищется без учёта регистра: её присылает модель, и написана она
    может быть как угодно.

    Сначала смотрим на то окно, в котором человек сейчас работает: «Discord»
    должен означать тот Discord, который открыт перед ним, а не первый
    подходящий в списке.
    """
    want = (needle or "").strip().casefold()
    if not want:
        return None
    active = _foreground_window()
    if active is not None and want in active[1].casefold():
        return active
    best: tuple[int, str] | None = None
    for item in list_windows(limit=60):
        title = str(item.get("title") or "").strip()
        if not title or want not in title.casefold():
            continue
        # Самое короткое совпадение — обычно точное имя окна, а не заголовок
        # вкладки внутри него.
        if best is None or len(title) < len(best[1]):
            best = (int(item["hwnd"]), title)
    return best


def list_windows(limit: int = 20) -> list[dict[str, Any]]:
    """Открытые окна: заголовок и класс. Только то, что видно на экране."""
    if not IS_WINDOWS:
        return []
    try:
        import win32gui  # type: ignore[import-not-found]
        import win32process  # type: ignore[import-not-found]
    except Exception as exc:  # noqa: BLE001 - нет pywin32, значит нет и окон
        log.debug("Список окон недоступен: %s", exc)
        return []

    own_pid = None
    try:
        import os

        own_pid = os.getpid()
    except Exception:  # noqa: BLE001,S110 - необязательно
        pass

    out: list[dict[str, Any]] = []
    try:
        handle = win32gui.EnumWindows
    except Exception:  # noqa: BLE001
        return []

    def _collect(hwnd: int, _param: Any) -> None:
        if not win32gui.IsWindowVisible(hwnd):
            return
        if own_pid is not None:
            # Свои окна (служебные, скрытые) в список не попадают.
            try:
                _, pid = win32process.GetWindowThreadProcessId(hwnd)
                if int(pid) == own_pid:
                    return
            except Exception:  # noqa: BLE001 - не критично
                pass
        title = win32gui.GetWindowText(hwnd).strip()
        if len(title) < _MIN_TITLE:
            return
        try:
            cls = win32gui.GetClassName(hwnd)
        except Exception:  # noqa: BLE001
            cls = ""
        out.append({"title": title, "class": cls, "hwnd": int(hwnd)})

    try:
        handle(_collect, None)
    except Exception as exc:  # noqa: BLE001
        log.debug("Не удалось перечислить окна: %s", exc)
        return []
    return out[:limit]


def clipboard_text(limit: int = 4000) -> str:
    """Текст из буфера обмена. Пустая строка — если там нет текста."""
    if not IS_WINDOWS:
        return ""
    try:
        import win32clipboard  # type: ignore[import-not-found]
    except Exception as exc:  # noqa: BLE001
        log.debug("Буфер обмена недоступен: %s", exc)
        return ""
    for _ in range(3):
        try:
            win32clipboard.OpenClipboard()
            try:
                import win32con  # type: ignore[import-not-found]

                if not win32clipboard.IsClipboardFormatAvailable(win32con.CF_UNICODETEXT):
                    return ""
                text = win32clipboard.GetClipboardData(win32con.CF_UNICODETEXT)
            finally:
                win32clipboard.CloseClipboard()
            return str(text or "")[:limit]
        except Exception as exc:  # noqa: BLE001 - буфер мог занять другой процесс
            log.debug("Буфер обмена занят: %s", exc)
    return ""


def screen_size() -> str:
    """Размер экрана для контекста: «1920x1080»."""
    if not IS_WINDOWS:
        return ""
    try:
        import win32api  # type: ignore[import-not-found]

        return f"{win32api.GetSystemMetrics(0)}x{win32api.GetSystemMetrics(1)}"
    except Exception:  # noqa: BLE001
        return ""


__all__ = [
    "PEOPLE_RULES",
    "READ_SCREEN_RULES",
    "active_window_region",
    "capture_scale",
    "capture_screen",
    "clipboard_text",
    "find_window",
    "foreground_window",
    "image_size",
    "list_windows",
    "screen_size",
    "virtual_screen",
    "window_rect",
]
