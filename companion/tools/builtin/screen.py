"""Инструменты экрана и окон: снимок, чтение, окна."""

from __future__ import annotations

import asyncio
import logging
import re
import time
from typing import Any

from ...llm.budget import TurnBudget, current_budget
from ...machine.screen import PEOPLE_RULES, READ_SCREEN_RULES, WHOLE_SCREEN_WORDS
from ...machine.verify import suspect_names
from ..registry import READ, WRITE, Registry

log = logging.getLogger(__name__)


async def _split_into_parts(
    router: Any,
    conn: Any,
    data: bytes,
    *,
    ask: str = "",
    source: str = "",
    source_path: str = "",
) -> dict[str, Any]:
    """Разложить кадр на части и запомнить каждую отдельной картинкой.

    Ошибка тут не должна ломать взгляд: если модель не дала границ или кадр
    нечем резать, вызывающий возвращает обычное описание, как раньше.
    """
    from ...config import load_config
    from ...machine.parts import analyze_parts
    from ...memory.parts import remember_parts, remember_source

    if conn is None:
        return {"reason": "нечем сохранять части"}
    vision = load_config().vision
    if not bool(getattr(vision, "parts_enabled", True)):
        return {}
    # Разбор стоит минуту зрения. Если он идёт внутри хода диалога, времени
    # может не хватить на реплику — и человек останется без ответа. Тогда
    # разбор откладываем: кадр подождёт в памяти, а она ответит сейчас.
    budget = current_budget()
    parts_budget = None
    if budget is not None:
        min_budget = float(getattr(vision, "parts_min_budget_seconds", 90.0) or 0.0)
        if budget.remaining() < min_budget:
            log.info(
                "Кадр на части не разбираю: в ходе осталось %.0f с, а нужно %s",
                budget.remaining(),
                min_budget,
            )
            return {"reason": "в ходе не хватило времени на разбор кадра"}
        # Разбор получает свою часть хода: сколько бы он ни занял, на реплику
        # время останется.
        max_seconds = float(getattr(vision, "parts_max_seconds", 60.0) or 0.0)
        parts_budget = TurnBudget(
            deadline=min(budget.deadline, time.monotonic() + max_seconds),
            label="разбор кадра",
        )
    analysis = await analyze_parts(
        router,
        data,
        max_parts=int(getattr(vision, "parts_max", 6) or 6),
        ask=ask,
        budget=parts_budget,
        # Повтор — только в фоне: внутри хода диалога время дороже кадра,
        # а в тике автономии повтор почти всегда спасает обрезанный ответ.
        retries=0
        if parts_budget is not None
        else int(getattr(vision, "parts_retries", 1) or 0),
    )
    if not analysis.parts:
        return {"reason": analysis.reason}
    source_image_id = remember_source(
        conn, data=data, path=source_path, source=source
    )
    result = remember_parts(
        conn,
        data=data,
        parts=analysis.parts,
        source=source,
        source_image_id=source_image_id or None,
        min_side=int(getattr(vision, "parts_min_side", 128) or 128),
    )
    return {
        "summary": analysis.summary,
        "parts": result["saved"],
        "skipped": result["skipped"],
    }


async def _known_screen_names(ctx: Any) -> list[str]:
    """Настоящие названия для сверки: окна на экране и то, что есть в Discord.

    Сверять прочитанное не с чем, кроме как с этим списком: без него любое
    слово в кавычках выглядело бы выдумкой.
    """
    from ...machine.verify import known_windows

    names = [title for title in known_windows() if title]
    context = ctx or {}
    discord = context.get("discord")
    if discord is None:
        return names
    try:
        servers = await discord.list_servers()
        for server in servers.get("servers") or []:
            names.append(str(server.get("server") or ""))
            for channel in server.get("channels") or []:
                names.append(str(channel.get("channel") or ""))
        chats = await discord.list_chats()
        for chat in chats.get("chats") or []:
            names.append(str(chat.get("name") or ""))
    except Exception as exc:  # noqa: BLE001 - список имён не критичен
        log.debug("Список Discord не получился: %s", exc)
    return [name for name in names if name]


def _named_block(text: str, name: str) -> str:
    """Вырезать блок «ОПИСАНИЕ: ...» или «СЦЕНА: ...» из ответа модели."""
    match = re.search(
        rf"{re.escape(name)}\s*:\s*(.*?)(?=\n\s*(?:ОПИСАНИЕ|СЦЕНА)\s*:|\Z)",
        text or "",
        re.IGNORECASE | re.DOTALL,
    )
    return match.group(1).strip() if match else ""


async def _screen_pick_region(want: str) -> dict[str, Any]:
    """Область снимка: окно по имени, активное окно или весь экран.

    Возвращает либо {"error": причина}, либо область, заголовок окна и признак
    широкого снимка.
    """
    from ...machine.screen import active_window_region, find_window, window_rect

    region: tuple[int, int, int, int] | None = None
    window_title = ""
    wide = False
    if want and want.casefold() not in WHOLE_SCREEN_WORDS:
        found = await asyncio.to_thread(find_window, want)
        if found is None:
            return {"error": f"окно «{want}» не нашлось"}
        hwnd, window_title = found
        rect = await asyncio.to_thread(window_rect, hwnd)
        if rect is None:
            return {"error": f"окно «{window_title}» не показать нечем"}
        region = rect
    elif want:
        # Попросили весь экран — так и делаем, но помечаем снимок
        # как ненадёжный для чтения текста.
        wide = True
    else:
        # Без явного окна берём то, в котором он сейчас работает:
        # снимок всего рабочего стола (два монитора в ряд) модель
        # уменьшает до своего размера, и мелкий текст рассыпается.
        active = await asyncio.to_thread(active_window_region)
        if active is not None:
            region, window_title = active
        else:
            wide = True
    return {"region": region, "title": window_title, "wide": wide}


async def _screen_pick_scene_region(want: str) -> dict[str, Any]:
    """Область снимка для сцены: окно по имени или активное окно.

    «Весь экран» здесь как пустое окно: сцена снимает то, что перед глазами.
    """
    from ...machine.screen import active_window_region, find_window, window_rect

    region: tuple[int, int, int, int] | None = None
    window_title = ""
    if want and want.casefold() not in WHOLE_SCREEN_WORDS:
        found = await asyncio.to_thread(find_window, want)
        if found is None:
            return {"error": f"окно «{want}» не нашлось"}
        hwnd, window_title = found
        region = await asyncio.to_thread(window_rect, hwnd)
        if region is None:
            return {"error": f"окно «{window_title}» не показать нечем"}
    else:
        active = await asyncio.to_thread(active_window_region)
        if active is not None:
            region, window_title = active
    return {"region": region, "title": window_title, "wide": False}


def _screen_ask(
    question: str,
    *,
    masked: bool,
    window_title: str,
    wide: bool,
    ocr_text: str,
) -> str:
    """Вопрос к модели о кадре: правила честности, OCR и подсказки."""
    ask = question or (
        "Что сейчас происходит на экране? Опиши коротко: какие программы открыты, "
        "что видно в них и на что это похоже."
    )
    # Правило честности — всегда, даже когда вопрос задала она сама:
    # размытый текст модель додумывает, а потом говорит это как правду.
    # Про людей — тоже всегда: без одежды описание кадра молчит о том,
    # что персонаж почти голый.
    ask = f"{ask}\n\n{READ_SCREEN_RULES}\n\n{PEOPLE_RULES}"
    if masked:
        ask += (
            "\n\nЧасть кадра закрыта чёрным: там личное окно, его содержимое "
            "тебе не показывают. Про этот кусок ничего не говори и не "
            "выдумывай, что там было."
        )
    # Текст с экрана читает движок OCR: он не понимает картинку, но буквы
    # достаёт одинаково. Слова от него — настоящие, а всё, чего в списке
    # нет, модель не видела.
    if ocr_text:
        ask += (
            "\n\nТекст на картинке, прочитанный движком OCR (буквы сняты с "
            "экрана буквально):\n"
            f"{ocr_text[:1200]}\n"
            "Слова отсюда написаны точно как на экране — на них опирайся. "
            "Движок мог пропустить мелкое или одиночное: если ты отчётливо "
            "видишь слово, которого в списке нет, напиши его, но добавь, что "
            "не уверена. Выдумывать то, чего нет ни в списке, ни на экране, "
            "нельзя."
        )
    if window_title:
        # Чтобы названные ею точки совпали с тем, куда кликает инструмент.
        ask += (
            f"\n\nЭто снимок окна «{window_title}» в натуральную величину. "
            "Точки на нём считаются от левого верхнего угла этого окна."
        )
    if wide:
        ask += (
            "\n\nЭто широкий снимок всего рабочего стола, а модель уменьшает "
            "его перед разбором. Мелкий текст на нём может быть нечитаем — "
            "пиши «неразборчиво» и не называй имён, которых не читаешь."
        )
    return ask


def _screen_meta(
    origin_x: int,
    origin_y: int,
    virtual_width: int,
    virtual_height: int,
    region: tuple[int, int, int, int] | None,
    window_title: str,
) -> dict[str, Any]:
    """Данные о снимке: размеры экрана, масштаб и координаты окна."""
    from ...machine.screen import capture_scale

    screen: dict[str, Any] = {
        "width": virtual_width,
        "height": virtual_height,
        "left": origin_x,
        "top": origin_y,
        # Во сколько раз снимок меньше экрана: по этим координатам можно
        # потом нажать настоящую кнопку.
        "scale": round(capture_scale(), 3),
    }
    if window_title:
        # Снимок окна: координаты в нём — от левого верхнего угла окна.
        screen["window"] = window_title
        screen["origin"] = [region[0], region[1]] if region else []
        screen["size"] = [region[2], region[3]] if region else []
        screen["note"] = (
            "Снимок только этого окна, в натуральную величину. Точки на нём "
            "считаются от левого верхнего угла окна: нажимай через "
            f"input.click с window=«{window_title}» — так надёжнее."
        )
    return screen


async def _screen_describe(
    router: Any, frame: bytes, ask: str
) -> tuple[str, str]:
    """Описание кадра моделью. Второе значение — причина отказа."""
    from ...llm.router import VisionRefused

    try:
        description = await router.describe_image("vision", frame, ask)
    except VisionRefused:
        # Честный отказ: не выдаём его за описание и не делаем вид, что
        # кадр пуст. Она скажет, что не разглядела.
        return "", "все модели зрения отказались"
    except Exception as exc:  # noqa: BLE001 - снимок есть, описания нет
        return "", str(exc) or type(exc).__name__
    return (description or "").strip(), ""


async def _screen_verify(
    router: Any, frame: bytes, ask: str, text: str, known: list[str]
) -> tuple[str, list[str]]:
    """Сверка прочитанного: названные серверы и каналы сверяются с настоящими.

    Не совпало — модель перечитывает кадр с подсказкой.
    """
    suspects = suspect_names(text, known) if known else []
    if not suspects:
        return text, suspects
    listed = ", ".join(f"«{name}»" for name in suspects[:5])
    hint = (
        f"{ask}\n\nТы назвала {listed} — таких здесь нет. Настоящие названия: "
        f"{'; '.join(known[:12])}. Перечитай кадр и скажи без этих названий; "
        "если не уверена в слове — так и напиши «не уверена»."
    )
    try:
        fixed = await router.describe_image("vision", frame, hint)
    except Exception as exc:  # noqa: BLE001 - останется первый ответ
        log.info("Перечитать кадр с подсказкой не вышло: %s", exc)
        fixed = ""
    if fixed:
        text = str(fixed).strip()
        suspects = suspect_names(text, known)
    return text, suspects


async def _screen_scene_describe(
    router: Any, path: Any, ask: str
) -> tuple[str, str]:
    """Описание и сцена по кадру. Второе значение — причина отказа."""
    from ...llm.router import VisionRefused

    try:
        data = await asyncio.to_thread(path.read_bytes)
        if hasattr(router, "describe_image_result"):
            result = await router.describe_image_result(
                "vision_precise", data, ask, require_scene=True
            )
            text = result.text
        else:
            text = await router.describe_image("vision_precise", data, ask)
    except VisionRefused:
        return "", "все модели зрения отказались"
    except Exception as exc:  # noqa: BLE001 - снимок есть, описания нет
        return "", str(exc) or type(exc).__name__
    return str(text or "").strip(), ""


def _register_screen(registry: Registry) -> None:
    """Экран и окна: слежение, взгляд, сцена, снимок, отправка, картинки."""
    _register_screen_watch(registry)
    _register_screen_look(registry)
    _register_screen_scene(registry)
    _register_screen_capture(registry)
    _register_screen_send(registry)
    _register_screen_images(registry)
    _register_screen_windows(registry)


def _register_screen_watch(registry: Registry) -> None:
    """Режим слежения за экраном."""

    @registry.tool(
        "screen.watch",
        "Включить или выключить режим слежения за экраном: снимок каждые "
        "несколько секунд, описание — когда картинка изменилась",
        {
            "type": "object",
            "properties": {
                "state": {
                    "type": "string",
                    "description": "включить | выключить | статус",
                },
                "window": {
                    "type": "string",
                    "description": (
                        "окно, за которым следить (например, «Discord»). "
                        "Пусто — следить за активным"
                    ),
                },
                "minutes": {
                    "type": "integer",
                    "description": "на сколько минут включить (по умолчанию — на полчаса)",
                },
            },
            "required": ["state"],
        },
        policy=READ,
        cooldown_s=5.0,
        tags=["autonomy"],
    )
    async def screen_watch(
        state: str = "статус",
        window: str = "",
        minutes: int = 0,
        conn: Any = None,
        ctx: Any = None,
        **_: Any,
    ) -> dict[str, Any]:
        from ...machine.watch import set_watch_mode, watch_mode
        from ...solo import screenshot_allowed_in

        context = ctx or {}
        policy = context.get("policy") or {}
        if not screenshot_allowed_in(policy):
            return {"ok": False, "reason": "снимки запрещены политикой"}
        action = str(state or "статус").strip().lower()
        if action in ("включить", "on", "вкл", "да", "start"):
            ttl = float(minutes) if int(minutes or 0) > 0 else 30.0
            result = set_watch_mode(conn, True, ttl, str(window or "").strip())
            where = f" за окном «{window}»" if window else ""
            result["description"] = (
                f"слежу за экраном{where}, пока не выключу сама"
            )
            return result
        if action in ("выключить", "off", "выкл", "нет", "stop"):
            result = set_watch_mode(conn, False)
            result["description"] = "больше не смотрю на экран сама"
            return result
        current = watch_mode(conn)
        current["description"] = (
            "слежу за экраном" if current.get("on") else "не слежу за экраном"
        )
        return current


def _register_screen_look(registry: Registry) -> None:
    """Взгляд на экран: снимок, чтение текста и описание."""

    @registry.tool(
        "screen.look",
        "Посмотреть на экран своими глазами и сказать, что там происходит",
        {
            "type": "object",
            "properties": {
                "question": {
                    "type": "string",
                    "description": "что именно её интересует на экране",
                },
                "window": {
                    "type": "string",
                    "description": (
                        "окно, которое снять (например, «Discord»). Без этого "
                        "снимается то окно, в котором он сейчас работает: один "
                        "снимок читается в натуральную величину, и мелкий текст "
                        "виден. «весь экран» — снять весь рабочий стол, но мелкий "
                        "текст на нём прочитать не выйдет"
                    ),
                },
            },
        },
        policy=READ,
        cooldown_s=10.0,
    )
    async def screen_look(
        question: str = "", window: str = "", conn: Any = None, ctx: Any = None, **_: Any
    ) -> dict[str, Any]:
        from ...machine import privacy
        from ...machine.screen import (
            capture_screen,
            list_windows,
            read_text_in_image,
            shot_path,
            virtual_screen,
        )
        from ...solo import SCREENSHOT_DIR, screenshot_allowed_in

        context = ctx or {}
        if not screenshot_allowed_in(context.get("policy")):
            return {"ok": False, "reason": "снимки экрана запрещены политикой"}
        router = context.get("router")
        if router is None:
            return {"ok": False, "reason": "нечем смотреть"}
        origin_x, origin_y, virtual_width, virtual_height = await asyncio.to_thread(
            virtual_screen
        )
        picked = await _screen_pick_region(window.strip())
        if picked.get("error"):
            return {"ok": False, "reason": picked["error"]}
        region = picked["region"]
        window_title = picked["title"]
        wide = bool(picked["wide"])
        denied = privacy.refusal_reason(region=region, title=window_title)
        if denied:
            # Личное окно: туда не смотрим, даже по прямой просьбе.
            return {"ok": False, "reason": denied}
        path = await asyncio.to_thread(
            capture_screen, shot_path(SCREENSHOT_DIR, "shot"), region=region
        )
        if path is None:
            return {"ok": False, "reason": "снимок не получился"}
        masked = privacy.last_masked()
        # Текст с экрана читает движок OCR: он не понимает картинку, но буквы
        # достаёт одинаково. Слова от него — настоящие, а всё, чего в списке
        # нет, модель не видела.
        ocr_text = await asyncio.to_thread(read_text_in_image, path)
        ask = _screen_ask(
            question,
            masked=masked,
            window_title=window_title,
            wide=wide,
            ocr_text=ocr_text,
        )
        screen = _screen_meta(
            origin_x,
            origin_y,
            virtual_width,
            virtual_height,
            region,
            window_title,
        )
        frame = await asyncio.to_thread(path.read_bytes)
        text, reason = await _screen_describe(router, frame, ask)
        if reason:
            return {
                "ok": False,
                "image": str(path),
                "description": "",
                "screen": screen,
                "reason": reason,
            }
        # Сверка прочитанного: названные серверы и каналы сверяются с
        # настоящими. Не совпало — модель перечитывает кадр с подсказкой.
        known = await _known_screen_names(ctx)
        text, suspects = await _screen_verify(router, frame, ask, text, known)
        result: dict[str, Any] = {
            "ok": True,
            "image": str(path),
            "description": text,
            "ocr": ocr_text,
            "screen": screen,
            # Широкий снимок: текст на нём половина — догадка. Такое нельзя
            # класть в память как факт.
            "unverified": wide,
            # Названные имена, которых нет: она о них узнает, и это повод
            # не путать выдумку с правдой.
            "suspects": suspects,
            # Заголовки открытых окон — настоящие данные. Ими она отвечает
            # на вопрос «что у тебя открыто», не додумывая по мелкой картинке.
            # Личные окна в список не попадают: их названия — тоже личное.
            "windows": [
                str(item.get("title") or "")
                for item in await asyncio.to_thread(list_windows, limit=12)
                if not privacy.is_private_title(str(item.get("title") or ""))
            ],
        }
        # Кадр разбирается на части: в игре или программе может быть сразу
        # персонаж, место и стиль, и каждому нужен свой образ.
        parts = await _split_into_parts(
            router,
            conn,
            frame,
            ask=question,
            source="screen.look",
            source_path=str(path),
        )
        if parts.get("parts"):
            result["parts"] = parts["parts"]
            if parts.get("summary"):
                result["parts_summary"] = parts["summary"]
        return result


def _register_screen_scene(registry: Registry) -> None:
    """Сцена по кадру: точное описание и вымышленный рассказ."""

    @registry.tool(
        "screen.scene",
        (
            "Посмотреть на экран и, если хочется, представить сцену: что на кадре "
            "и как это могло произойти. Описание — факт, сцена — вымысел."
        ),
        {
            "type": "object",
            "properties": {
                "window": {
                    "type": "string",
                    "description": (
                        "окно, которое снять (например, «Discord»). Без этого "
                        "снимается активное окно"
                    ),
                },
            },
        },
        policy=READ,
        cooldown_s=10.0,
    )
    async def screen_scene(
        window: str = "", conn: Any = None, ctx: Any = None, **_: Any
    ) -> dict[str, Any]:
        from ...machine import privacy
        from ...machine.screen import capture_screen, shot_path
        from ...solo import SCREENSHOT_DIR, screenshot_allowed_in

        context = ctx or {}
        if not screenshot_allowed_in(context.get("policy")):
            return {"ok": False, "reason": "снимки экрана запрещены политикой"}
        router = context.get("router")
        if router is None:
            return {"ok": False, "reason": "нечем смотреть"}

        want = str(window or "").strip()
        picked = await _screen_pick_scene_region(want)
        if picked.get("error"):
            return {"ok": False, "reason": picked["error"]}
        region = picked["region"]
        window_title = picked["title"]

        denied = privacy.refusal_reason(region=region, title=window_title)
        if denied:
            return {"ok": False, "reason": denied}
        path = await asyncio.to_thread(
            capture_screen, shot_path(SCREENSHOT_DIR, "scene"), region=region
        )
        if path is None:
            return {"ok": False, "reason": "снимок не получился"}
        ask = (
            "Посмотри на этот кадр. Сначала точно опиши, что видно: людей, позы, "
            "одежду, действия, текст. Не смягчай и не заменяй откровенное "
            "эвфемизмами: если на картинке взрослая сцена — назови её так, как "
            "видишь. Не выдумывай того, чего не видно; если деталь размыта, так и "
            "скажи «не видно». Потом, если хочется, придумай короткую сцену: как "
            "могло случиться то, что на кадре. Сцена — вымысел, а не факт. "
            "Раздели ответ строками «ОПИСАНИЕ:» и «СЦЕНА:»."
        )
        if privacy.last_masked():
            ask += (
                "\n\nЧасть кадра закрыта чёрным: там личное окно, его содержимое "
                "тебе не показывают. Про этот кусок ничего не говори."
            )
        if window_title:
            ask += f"\n\nЭто снимок окна «{window_title}»."
        text, reason = await _screen_scene_describe(router, path, ask)
        if reason:
            return {
                "ok": False,
                "image": str(path),
                "reason": reason,
            }

        description = _named_block(text, "ОПИСАНИЕ") or text
        scene = _named_block(text, "СЦЕНА")
        return {
            "ok": True,
            "image": str(path),
            "window": window_title,
            "description": description.strip(),
            "scene": scene.strip(),
            # Сцену нельзя путать с увиденным: она вымышлена.
            "scene_is_fiction": True,
        }


def _register_screen_capture(registry: Registry) -> None:
    """Снимок экрана в файл: окно или кусок рабочего стола."""

    @registry.tool(
        "screen.capture",
        "Снимок экрана в файл: кусок экрана или одно окно.",
        {
            "type": "object",
            "properties": {
                "window": {
                    "type": "string",
                    "description": (
                        "окно, которое снять (например, «Discord»); "
                        "«весь экран» — значит снимок всего рабочего стола"
                    ),
                },
                "x": {"type": "integer", "description": "левая граница обрезки на экране"},
                "y": {"type": "integer", "description": "верхняя граница обрезки"},
                "width": {"type": "integer", "description": "ширина обрезки"},
                "height": {"type": "integer", "description": "высота обрезки"},
            },
        },
        policy=READ,
        cooldown_s=15.0,
    )
    async def screen_capture(
        window: str = "",
        x: int = 0,
        y: int = 0,
        width: int = 0,
        height: int = 0,
        conn: Any = None,
        ctx: Any = None,
        **_: Any,
    ) -> dict[str, Any]:
        from ...machine import privacy
        from ...machine.screen import (
            capture_screen,
            find_window,
            shot_path,
            virtual_screen,
            window_rect,
        )
        from ...solo import SCREENSHOT_DIR, screenshot_allowed_in

        if not screenshot_allowed_in((ctx or {}).get("policy")):
            return {"ok": False, "reason": "снимки экрана запрещены политикой"}
        region: tuple[int, int, int, int] | None = None
        title = ""
        want = str(window or "").strip()
        if want.casefold() in WHOLE_SCREEN_WORDS:
            # «Весь экран» — это не имя окна: значит, снимок всего рабочего стола.
            want = ""
        if want:
            found = await asyncio.to_thread(find_window, want)
            if found is None:
                return {"ok": False, "reason": f"окно «{want}» не нашлось"}
            _, title = found
            rect = await asyncio.to_thread(window_rect, found[0])
            if rect is None:
                return {"ok": False, "reason": f"окно «{title}» не показать нечем"}
            region = rect
        elif int(width) > 0 and int(height) > 0:
            # Обрезка: кусок экрана в его пикселях.
            left, top, screen_w, screen_h = await asyncio.to_thread(virtual_screen)
            x0 = max(int(x), left)
            y0 = max(int(y), top)
            x1 = min(int(x) + int(width), left + screen_w)
            y1 = min(int(y) + int(height), top + screen_h)
            if x1 - x0 < 8 or y1 - y0 < 8:
                return {"ok": False, "reason": "обрезать нечего: кусок слишком мал"}
            region = (x0, y0, x1 - x0, y1 - y0)
        denied = privacy.refusal_reason(region=region, title=title)
        if denied:
            return {"ok": False, "reason": denied}
        path = await asyncio.to_thread(
            capture_screen, shot_path(SCREENSHOT_DIR, "shot"), region=region
        )
        if path is None:
            return {"ok": False, "reason": "снимок не получился"}
        result: dict[str, Any] = {"ok": True, "image": str(path)}
        if region is not None:
            result["region"] = list(region)
        if title:
            result["window"] = title
        return result


def _register_screen_send(registry: Registry) -> None:
    """Отправка снимка экрана в Discord."""

    @registry.tool(
        "screen.send",
        "Отправить снимок экрана в Discord, не видя его самого: файл уходит "
        "в беседу сразу, а ты получаешь только подтверждение. Содержимое "
        "снимка тебе не показывают — не описывай его и не выдумывай. Если он "
        "просит снимок — это screen.send, а не screen.look.",
        {
            "type": "object",
            "properties": {
                "caption": {
                    "type": "string",
                    "description": "подпись к снимку (необязательно)",
                },
                "friend": {
                    "type": "string",
                    "description": "имя беседы или друга; пусто — его личка",
                },
                "server": {
                    "type": "string",
                    "description": "сервер Discord (если снимок идёт в канал сервера)",
                },
                "channel": {
                    "type": "string",
                    "description": "канал сервера",
                },
                "window": {
                    "type": "string",
                    "description": (
                        "окно, которое снять (название или часть названия); "
                        "пусто или «весь экран» — весь рабочий стол"
                    ),
                },
                "primary": {
                    "type": "boolean",
                    "description": "снять только основной монитор (если мониторов два)",
                },
                "delay_seconds": {
                    "type": "number",
                    "description": (
                        "сколько секунд подождать перед снимком («через 5 секунд»); "
                        "предел задан политикой"
                    ),
                },
            },
        },
        policy=WRITE,
        cooldown_s=10.0,
    )
    async def screen_send(
        caption: str = "",
        friend: str = "",
        server: str = "",
        channel: str = "",
        window: str = "",
        primary: bool = False,
        delay_seconds: float = 0.0,
        conn: Any = None,
        ctx: Any = None,
        **_: Any,
    ) -> dict[str, Any]:
        from ...config import load_config
        from ...machine import direct_send

        context = ctx or {}
        config = load_config()
        policy = context.get("policy") or config.tool_policy
        return await direct_send.send_screen(
            context.get("discord"),
            root=config.root,
            policy=policy,
            caption=caption,
            friend=friend,
            server=server,
            channel=channel,
            # Цель по умолчанию — та беседа, где он сейчас пишет.
            chat_id=str(context.get("chat_id") or ""),
            window=window,
            primary=bool(primary),
            delay_seconds=float(delay_seconds or 0.0),
        )


def _register_screen_images(registry: Registry) -> None:
    """Работа с картинками: разбор на части и взгляд на изображение."""
    _register_screen_parts(registry)
    _register_image_look(registry)


def _register_screen_parts(registry: Registry) -> None:
    """Разбор картинки на части."""

    @registry.tool(
        "image.parts",
        "Разложить картинку на части: персонаж, место, стиль, предмет, "
        "интерфейс. Каждая часть сохраняется отдельной картинкой и может "
        "стать опорой своего образа — так одна картинка даёт несколько "
        "образов сразу. url — адрес картинки или путь к файлу.",
        {
            "type": "object",
            "properties": {
                "url": {
                    "type": "string",
                    "description": "адрес картинки (http/https) или путь к сохранённому файлу",
                },
                "question": {
                    "type": "string",
                    "description": "что именно её интересует на картинке",
                },
            },
            "required": ["url"],
        },
        policy=READ,
        cooldown_s=10.0,
    )
    async def image_parts(
        url: str = "", question: str = "", conn: Any = None, ctx: Any = None, **_: Any
    ) -> dict[str, Any]:
        from ...channels.attachments import fetch_image, read_saved_image
        from ...solo import screenshot_allowed_in

        context = ctx or {}
        if not screenshot_allowed_in(context.get("policy")):
            return {"ok": False, "reason": "смотреть запрещено политикой"}
        address = (url or "").strip()
        if not address:
            return {"ok": False, "reason": "нужен адрес картинки или путь к файлу"}
        if address.startswith(("http://", "https://")):
            fetched = await fetch_image(address)
            if fetched is None:
                return {"ok": False, "reason": "не скачалось или это не картинка"}
            data = fetched[0]
        else:
            saved = read_saved_image(address)
            if saved is None:
                return {"ok": False, "reason": "не нашла такой картинки"}
            data = saved[0]
        router = context.get("router")
        parts = await _split_into_parts(
            router,
            conn,
            data,
            ask=question,
            source="image.parts",
        )
        if not parts.get("parts"):
            return {
                "ok": False,
                "reason": str(parts.get("reason") or "разобрать кадр не вышло"),
            }
        return {
            "ok": True,
            "summary": str(parts.get("summary") or ""),
            "parts": parts.get("parts") or [],
            "skipped": parts.get("skipped") or [],
        }


def _register_image_look(registry: Registry) -> None:
    """Взгляд на картинку: описание и разбор на части."""

    @registry.tool(
        "image.look",
        "Посмотреть на картинку и сказать, что на ней: по адресу или по пути к файлу",
        {
            "type": "object",
            "properties": {
                "url": {
                    "type": "string",
                    "description": "адрес картинки (http/https) или путь к сохранённому файлу",
                },
                "question": {
                    "type": "string",
                    "description": "что именно её интересует на картинке",
                },
            },
            "required": ["url"],
        },
        policy=READ,
        cooldown_s=5.0,
    )
    async def image_look(
        url: str = "", question: str = "", conn: Any = None, ctx: Any = None, **_: Any
    ) -> dict[str, Any]:
        from ...channels.attachments import (
            describe_image,
            fetch_image,
            read_saved_image,
            save_image,
        )
        from ...solo import screenshot_allowed_in

        context = ctx or {}
        # Смотреть вообще — по тому же правилу, что и снимки экрана.
        if not screenshot_allowed_in(context.get("policy")):
            return {"ok": False, "reason": "смотреть запрещено политикой"}
        address = (url or "").strip()
        if not address:
            return {"ok": False, "reason": "нужен адрес картинки или путь к файлу"}
        path = ""
        if address.startswith(("http://", "https://")):
            fetched = await fetch_image(address)
            if fetched is None:
                return {"ok": False, "reason": "не скачалось или это не картинка"}
            data, _kind = fetched
        else:
            # Уже сохранённая картинка: то, что она видела раньше.
            saved = read_saved_image(address)
            if saved is None:
                return {"ok": False, "reason": "не нашла такой картинки"}
            data, _kind = saved
        router = context.get("router")
        description = await describe_image(router, data, ask=question)
        if not description:
            return {"ok": False, "reason": "не разглядела"}
        if not path:
            name = address.split("?")[0].rsplit("/", 1)[-1] or "image.png"
            path = save_image(data, name)
        result: dict[str, Any] = {"ok": True, "description": description, "image": path}
        # Кадр разбирается на части: в одной картинке может быть сразу
        # персонаж, место и стиль, и каждому нужен свой образ.
        parts = await _split_into_parts(
            router,
            conn,
            data,
            ask=question,
            source="image.look",
            source_path=path,
        )
        if parts.get("parts"):
            result["parts"] = parts["parts"]
            if parts.get("summary"):
                result["parts_summary"] = parts["summary"]
        return result


def _register_screen_windows(registry: Registry) -> None:
    """Список открытых окон компьютера."""

    @registry.tool(
        "apps.windows",
        "Посмотреть, какие окна сейчас открыты на компьютере",
        {"type": "object", "properties": {}},
        policy=READ,
    )
    async def apps_windows(conn: Any = None, **_: Any) -> dict[str, Any]:
        from ...machine import privacy
        from ...machine.screen import list_windows

        windows = [
            item
            for item in await asyncio.to_thread(list_windows, limit=20)
            if not privacy.is_private_title(str(item.get("title") or ""))
        ]
        return {
            "ok": True,
            "count": len(windows),
            "windows": [item["title"] for item in windows],
        }
