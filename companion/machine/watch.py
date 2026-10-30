"""Взгляд на экран без запроса: она смотрит, когда что-то изменилось.

Постоянно смотреть дорого: один кадр — это 4-6 секунд модельного времени, а
бюджет зрения в час ограничен. Поэтому снимок активного окна делается всегда
(это дёшево и без модели), а модель зовётся только когда картинка реально
изменилась и с прошлого взгляда прошло достаточно времени.

Два уровня:
- обычный взгляд — уменьшенный кадр: хватает, чтобы понять, чем человек
  занят (передавать полный кадр смысла нет — модель всё равно уменьшает его
  у себя, и на скорость это почти не влияет);
- если в описании сказано «неразборчиво» — она просит нормальный кадр
  в натуральную величину и перечитывает его. Это дороже, но точный.

Весь рабочий стол она не смотрит: широкий снимок модель уменьшает, мелкий
текст рассыпается, и она читает его по-разному от раза к разу — вплоть до
выдуманных названий серверов. Только активное окно, в натуральную величину.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..llm.router import VisionRefused, VisionResult
from . import privacy
from .screen import (
    PEOPLE_RULES,
    READ_SCREEN_RULES,
    active_window_region,
    capture_screen,
    read_text_in_image,
    shot_path,
)
from .verify import known_windows, suspect_names

log = logging.getLogger(__name__)

# Как выглядит её собственный взгляд на экран в журнале наблюдений.
WATCH_KIND = "screen"

# Сколько секунд кадр считается свежим: его может читать второй взгляд.
FRESH_SECONDS = 120.0

# Ключ в kv: включён ли режим слежения.
MODE_KEY = "vision:watch:mode"

# Роль зрения для разовых взглядов и для режима слежения — разные:
# у слежения своя квота, разовые взгляды её не трогают.
ROLE_LOOK = "vision"
ROLE_WATCH = "vision_watch"
# Перечитывание кадра в натуральную величину: точнее и медленнее.
ROLE_PRECISE = "vision_precise"

# Отказ апстрима: насколько замедлиться. Начинаем с двух минут и не торопимся.
BACKOFF_MIN = 120
BACKOFF_MAX = 600


@dataclass
class LookOutcome:
    """Итог одного взгляда: что получилось и почему не получилось.

    Итог принадлежит конкретному вызову. Раньше он лежал в общих полях
    watcher'а (`last_error`, `last_refused_adult`), и два взгляда, идущие
    одновременно — живое слежение и прямой вопрос из диалога — затирали друг
    друга: один сбрасывал флаг отказа, пока другой его читал, и «отказ на
    откровенный кадр» превращался в «модель не описала кадр».
    """

    result: VisionResult | None = None
    error: str = ""
    refused_adult: bool = False
    timed_out: bool = False

    @property
    def ok(self) -> bool:
        """Есть ли описание кадра."""
        return self.result is not None and bool(self.result.text)

    @property
    def text(self) -> str:
        return self.result.text if self.result is not None else ""

# Слова, которыми модель признаётся, что не разобрала кадр.
UNCLEAR_MARKERS = (
    "неразборчив",
    "не разобрач",
    "не могу прочитать",
    "не уверена",
    "непонятно",
    "слишком мелк",
    "мелкий текст",
    "не видно текст",
    "размыт",
)


def watch_mode(conn: Any) -> dict[str, Any]:  # noqa: ANN401 - sqlite3.Connection
    """Включён ли режим слежения, до какого времени и за каким окном."""
    if conn is None:
        return {"on": False, "until": 0.0, "window": ""}
    from ..db.db import get_kv

    try:
        data = json.loads(get_kv(conn, MODE_KEY, "{}") or "{}")
    except json.JSONDecodeError:
        data = {}
    if not isinstance(data, dict):
        data = {}
    until = float(data.get("until") or 0.0)
    return {
        "on": bool(data.get("on")) and until > time.time(),
        "until": until,
        "window": str(data.get("window") or ""),
    }


def set_watch_mode(
    conn: Any,  # noqa: ANN401 - sqlite3.Connection
    on: bool,
    minutes: float = 30.0,
    window: str = "",
) -> dict[str, Any]:
    """Включить или выключить слежение.

    Включается сроком: забытый режим должен когда-то кончиться, иначе она
    смотрит в экран до утра без причины. Окно — то, за которым она следит:
    пусто значит активное.
    """
    if conn is None:
        return {"ok": False, "reason": "нет базы"}
    from ..db.db import set_kv

    if not on:
        set_kv(conn, MODE_KEY, json.dumps({"on": False, "until": 0.0, "window": ""}))
        return {"ok": True, "on": False, "until": 0.0, "window": ""}
    until = time.time() + max(60.0, float(minutes) * 60)
    set_kv(
        conn,
        MODE_KEY,
        json.dumps({"on": True, "until": until, "window": str(window or "")}, ensure_ascii=False),
    )
    return {"ok": True, "on": True, "until": until, "window": str(window or "")}


class ScreenWatcher:
    """Она смотрит на его экран — но только когда картинка изменилась."""

    def __init__(self, config: Any, router: Any, conn: Any = None) -> None:  # noqa: ANN401
        self.config = config
        self.router = router
        self.conn = conn
        # Кто ещё знает настоящие названия (серверы и каналы Discord) — их
        # даёт владелец watcher'а.
        self.names_provider: Any = None
        self._last_digest = ""
        self._last_look = 0.0
        self._last_describe = 0.0
        # Насколько замедлиться после отказа апстрима.
        self.backoff_seconds = 0.0
        self.last_error = ""
        # Последний отказ был именно на взрослый кадр: это сигнал «заметила»,
        # даже если детали прочитать не удалось.
        self.last_refused_adult = False
        # Общее состояние живых полей: взгляды идут одновременно, и без
        # замка один сбрасывал бы то, что поставил другой.
        self._state_lock = threading.Lock()
        # Счётчик отказов апстрима: успешный взгляд возвращает темп только
        # если с его начала никто не упёрся в лимит.
        self._backoff_epoch = 0

    # --- режим слежения -----------------------------------------------------

    def mode(self) -> dict[str, Any]:
        """Включён ли режим слежения и до какого времени."""
        return watch_mode(self.conn)

    def mode_on(self) -> bool:
        """Слежение включено и ещё не истекло."""
        return bool(self.mode().get("on"))

    def set_mode(self, on: bool, minutes: float | None = None, window: str = "") -> dict[str, Any]:
        """Включить или выключить слежение."""
        if minutes is None:
            minutes = float(self._setting("live_ttl_minutes", 30) or 30)
        return set_watch_mode(self.conn, on, minutes, window)

    def _target_region(self) -> tuple[tuple[int, int, int, int], str] | None:
        """Что снимать: окно, за которым она следит, или активное.

        Следить можно за конкретным окном («следи за Discord»), а не за тем,
        что сейчас наверху: так она видит то, о чём её просили.
        """
        wanted = str(self.mode().get("window") or "").strip()
        if wanted:
            from .screen import find_window, window_rect

            found = find_window(wanted)
            if found is not None:
                hwnd, title = found
                rect = window_rect(hwnd)
                if rect is not None:
                    return rect, title
            # Окна с таким названием нет: лучше активное, чем пустота.
            log.info("Слежение: окна «%s» не найдено, смотрю активное", wanted)
        return active_window_region()

    # --- правила ------------------------------------------------------------

    def _vision_config(self) -> Any:  # noqa: ANN401
        return getattr(self.config, "vision", None)

    def _setting(self, name: str, default: Any) -> Any:  # noqa: ANN401
        vision = self._vision_config()
        if vision is None:
            return default
        return getattr(vision, name, default)

    def _role_budget_seconds(self, role: str) -> float:
        """Весь бюджет роли в секундах: сумма поводков всех моделей цепочки.

        Роль — это каскад: основная модель, потом запасная. Ждать надо весь
        каскад, а не только самую долгую модель: иначе внешний предел обрывает
        запасную на полуслове и взгляд остаётся без ответа.
        """
        try:
            role_spec = self.router.config.role_models().get(role, {})
            per_model = role_spec.get("timeouts_ms") or {}
            default_timeout = float(role_spec.get("timeout_ms", 0) or 0)
            primary_attempts = max(1, int(role_spec.get("retries", 0) or 0) + 1)
            fallback_attempts = max(1, int(role_spec.get("fallback_retries", 0) or 0) + 1)
            chain = list(self.router.chain(role, personal=True))
            total = 0.0
            for index, spec in enumerate(chain):
                timeout = float(per_model.get(spec.alias, default_timeout) or 0)
                attempts = primary_attempts if index == 0 else fallback_attempts
                total += timeout * attempts
            return total / 1000.0
        except Exception:  # noqa: BLE001 - бюджет роли — украшение, а не причина
            try:
                return float(self.router.role_timeout_seconds(role))
            except Exception:  # noqa: BLE001
                return 0.0

    def enabled(self) -> bool:
        """Включён ли взгляд и разрешён ли снимок политикой."""
        if not bool(self._setting("watch_enabled", True)):
            return False
        policy = self.config.tool_policy.get("machine_observation") or {}
        allowed = [str(item) for item in (policy.get("allowed") or [])]
        return "screenshot" in allowed

    def _too_soon(self) -> bool:
        """Слишком рано смотреть снова: модельное время дорогое."""
        gap = float(self._setting("min_seconds_between_looks", 300) or 0)
        if gap <= 0:
            return False
        return (time.monotonic() - self._last_look) < gap

    def _note_failure(self, exc: Exception) -> None:
        """Апстрим отказал: отходим назад.

        Бесплатный пул отвечает 429, когда к нему идут часто. Долбить его
        дальше — значит выжечь квоту до конца: поэтому после отказа темп
        падает вдвое, а после удачного кадра возвращается.
        """
        text = str(exc).lower()
        if "429" not in text and "rate" not in text and "лимит" not in text:
            return
        with self._state_lock:
            self._backoff_epoch += 1
            self.backoff_seconds = min(
                max(self.backoff_seconds * 2, BACKOFF_MIN), BACKOFF_MAX
            )
            backoff = self.backoff_seconds
        log.info("Апстрим отказал: взгляд замедляю до %s с", backoff)

    def _backoff_epoch_now(self) -> int:
        """Счётчик отказов на сейчас: по нему видно, был ли отказ за время взгляда."""
        with self._state_lock:
            return self._backoff_epoch

    def _note_success(self, epoch: int) -> None:
        """Удачный кадр возвращает темп.

        Но только если с начала этого взгляда никто не упёрся в лимит:
        иначе успешный взгляд, идущий параллельно с отказом, отменял бы
        замедление, выставленное отказом.
        """
        with self._state_lock:
            if self._backoff_epoch == epoch:
                self.backoff_seconds = 0.0

    def _publish_state(self, outcome: LookOutcome) -> None:
        """Оставить в полях watcher'а последний известный итог.

        Поля остаются для диагностики, но решения по ним больше не
        принимаются: каждый взгляд смотрит на свой итог.
        """
        with self._state_lock:
            self.last_error = outcome.error
            self.last_refused_adult = outcome.refused_adult

    def _ask(self, *, precise: bool) -> str:
        """Вопрос к модели: коротко и без домыслов.

        Короткий вопрос — не лень. Пока он был длинным (правила, запреты,
        список имён), minimax уходила в размышления на шесть тысяч токенов,
        упиралась в лимит и не говорила ни слова: в логе это выглядело как
        «модель не ответила за 35 с», а на деле ответа не было вовсе.

        Поэтому всё, что добавляется, — одна короткая фраза. Правило про
        одежду тоже короткое: если после него ответы стали пустыми, его
        надо убрать, а не раздувать.
        """
        words = int(self._setting("max_words", 40) or 40)
        if precise:
            return (
                "Отвечай по-русски. Это снимок окна в натуральную величину. "
                "Прочитай, что в нём написано, дословно, и скажи, что человек "
                "в нём делает. Не додумывай то, чего не видно. "
                "Слова переписки переписывай дословно, но не пересказывай, о чём "
                "разговор: участников по окну не узнать. "
                + READ_SCREEN_RULES
            )
        # Про одежду — отдельным предложением: без него описание игрового
        # кадра сводится к «две девушки с оружием», и нагота пропадает.
        return (
            f"Отвечай по-русски. Опиши коротко, не больше {words} слов, "
            "что на экране. "
            + PEOPLE_RULES
        )

    def _ask_with_truth(self, *, precise: bool, window: str, known: list[str]) -> str:
        """Тот же вопрос, но с настоящим названием окна.

        Модель зрения на мелком тексте путает слова: окно «ELDEN RING™» она
        называла «Dark Souls». Настоящее название рядом — и путаться труднее.
        Список всех имён добавляем только к точному чтению: на коротком
        вопросе он снова разгонял размышления до пустого ответа.
        """
        ask = self._ask(precise=precise)
        if window:
            ask += f" Это окно «{window}»."
        if privacy.last_masked():
            # Чёрный прямоугольник на кадре — закрытое личное окно: без
            # подсказки модель придумает, что там было.
            ask += (
                "\n\nЧасть кадра закрыта чёрным: там личное окно, его содержимое "
                "тебе не показывают. Про этот кусок ничего не говори."
            )
        if precise and known:
            listed = "; ".join(known[:12])
            ask += (
                f"\n\nНастоящие названия, которые есть на самом деле: {listed}. "
                "Не называй других: если видишь что-то похожее, но не совпадает, "
                "так и напиши «не уверена, что это»."
            )
        return ask

    @staticmethod
    def _with_ocr(ask: str, ocr_text: str) -> str:
        """Буквы с экрана — данными, без инструкций.

        Текст от OCR точный, но инструкции вокруг него («опирайся», «не
        додумывай») reasoning-модель переваривает дольше, чем сам кадр.
        """
        if not ocr_text:
            return ask
        return ask + f"\n\nТекст с экрана: {ocr_text[:600]}"

    def _correction(self, suspects: list[str]) -> str:
        """Подсказка модели: этих названий нет."""
        listed = ", ".join(f"«{name}»" for name in suspects[:5])
        return (
            f"\n\nТы назвала {listed} — таких здесь нет. Перечитай кадр и скажи "
            "без этих названий: если не уверена в слове — так и напиши «не уверена»."
        )

    # --- взгляд -------------------------------------------------------------

    async def look(self) -> dict[str, Any]:
        """Взглянуть на экран. Пустой результат — смотреть не нужно.

        Возвращает {"ok": True, "text": ..., "window": ...} либо
        {"ok": False, "reason": ...} — почему не посмотрела.
        """
        if not self.enabled():
            return {"ok": False, "reason": "снимки запрещены политикой"}
        if self._too_soon():
            return {"ok": False, "reason": "недавно смотрела"}
        active = active_window_region()
        if active is None:
            # Активного окна нет: смотреть не на что, а весь рабочий стол
            # читается плохо. Лучше промолчать, чем выдумать.
            return {"ok": False, "reason": "нет активного окна"}
        region, title = active
        denied = privacy.refusal_reason(region=region, title=title)
        if denied:
            # Личное окно: она сама туда не смотрит.
            return {"ok": False, "reason": denied}
        shots_dir = Path(self.config.paths.screenshots_dir)
        digest, shot = self._capture(shots_dir, region)
        if shot is None:
            return {"ok": False, "reason": "снимок не получился"}
        if digest == self._last_digest:
            # Экран не изменился: модель звать незачем, а бюджет не безграничен.
            self._forget_old(shots_dir, keep=shot)
            return {"ok": False, "reason": "экран не изменился"}

        known = await self.known_names()
        # Слова с экрана читает движок OCR: он не понимает картинку, но буквы
        # достаёт одинаково. Модель на мелком тексте додумывает, и потом говорит
        # это как правду.
        ocr_text = self._ocr_text(shots_dir, region)
        ask = self._with_ocr(
            self._ask_with_truth(precise=False, window=title, known=known), ocr_text
        )
        outcome = await self._describe_result(shot, role=ROLE_LOOK, precise=False, ask=ask)
        if not outcome.ok:
            self._forget_old(shots_dir, keep=shot)
            reason = (
                "все модели зрения отказались"
                if outcome.refused_adult
                or outcome.error == "все модели зрения отказались"
                else "модель не описала кадр"
            )
            return {"ok": False, "reason": reason}
        result = outcome.result
        text = outcome.text
        suspects = suspect_names(text, known)
        if suspects:
            # Назвала то, чего нет: она перечитывает кадр с подсказкой.
            log.info("Взгляд на экран: названы несуществующие имена: %s", ", ".join(suspects))
            fixed = await self._describe_result(
                shot,
                role=ROLE_LOOK,
                precise=False,
                ask=self._ask_with_truth(
                    precise=False, window=title, known=known
                )
                + self._correction(suspects),
            )
            if fixed.ok:
                result = fixed.result
                text = fixed.text
                suspects = suspect_names(text, known)
        if self._unclear(text) and bool(self._setting("escalate", True)):
            # Что-то не разобралось: она перечитывает кадр в натуральную
            # величину. Дороже, но зато не остаётся с догадкой.
            precise_shot = self._capture_precise(shots_dir, region)
            if precise_shot is not None:
                precise = await self._describe_result(
                    precise_shot, role=ROLE_PRECISE, precise=True
                )
                if precise.ok:
                    result = precise.result
                    text = precise.text
                    shot = precise_shot
        self._last_digest = digest
        self._last_look = time.monotonic()
        self._last_describe = self._last_look
        self._forget_old(shots_dir, keep=shot)
        return {
            "ok": True,
            "text": text,
            "window": title,
            "image": str(shot),
            "suspects": suspects,
            "vague": result.vague,
            "model": result.alias,
            # Попытки зрения: кто отвечал, сколько раз и сколько это заняло.
            # Их видно в статистике роутера и в логе — по ним понятно, что
            # кадр читали три модели или одна.
            "attempts": list(result.attempts),
        }

    async def known_names(self) -> list[str]:
        """Настоящие названия: окна на экране и то, что есть в Discord.

        Сверять прочитанное не с чем, кроме как с этим списком: без него
        любое слово в кавычках выглядело бы выдумкой.
        """
        names = [title for title in known_windows() if title]
        provider = self.names_provider
        if provider is not None:
            try:
                extra = await provider()
            except Exception as exc:  # noqa: BLE001 - список имён не критичен
                log.debug("Список настоящих имён не получился: %s", exc)
                extra = []
            names.extend(str(name) for name in (extra or []) if str(name or "").strip())
        return names

    async def look_live(self) -> dict[str, Any]:
        """Взгляд в режиме слежения: снимок часто, описание — когда изменилось.

        Счётчик у этого режима свой (`vision_watch`), поэтому он не съедает
        квоту разовых взглядов.
        """
        if not bool(self._setting("live_enabled", True)):
            return {"ok": False, "reason": "режим слежения выключен"}
        if not self.enabled():
            return {"ok": False, "reason": "снимки запрещены политикой"}
        gap = float(self._setting("live_describe_seconds", 30) or 0)
        if gap > 0 and (time.monotonic() - self._last_describe) < gap:
            return {"ok": False, "reason": "недавно описывала"}
        active = self._target_region()
        if active is None:
            return {"ok": False, "reason": "нет активного окна"}
        region, title = active
        denied = privacy.refusal_reason(region=region, title=title)
        if denied:
            # Личное окно: за ним она не следит.
            return {"ok": False, "reason": denied}
        shots_dir = Path(self.config.paths.screenshots_dir)
        digest, shot = self._capture(shots_dir, region)
        if shot is None:
            return {"ok": False, "reason": "снимок не получился"}
        if digest == self._last_digest:
            self._forget_old(shots_dir, keep=shot)
            return {"ok": False, "reason": "экран не изменился"}
        known = await self.known_names()
        ocr_text = self._ocr_text(shots_dir, region)
        ask = self._with_ocr(
            self._ask_with_truth(precise=False, window=title, known=known), ocr_text
        )
        outcome = await self._describe_result(shot, role=ROLE_WATCH, precise=False, ask=ask)
        if not outcome.ok:
            self._forget_old(shots_dir, keep=shot)
            if outcome.refused_adult:
                # Отказ — это уже «заметила». Деталей основная модель не дала, но
                # факт откровенного кадра честнее сохранить с пометкой, чем
                # делать вид, что ничего не было.
                self._last_digest = digest
                self._last_look = time.monotonic()
                self._last_describe = self._last_look
                return {
                    "ok": True,
                    "text": "",
                    "noticed": True,
                    "refused": True,
                    "vague": True,
                    "window": title,
                    "image": str(shot),
                    "ocr": ocr_text,
                    "suspects": [],
                }
            return {"ok": False, "reason": "модель не описала кадр"}
        result = outcome.result
        text = outcome.text
        suspects = suspect_names(text, known)
        if suspects:
            log.info("Слежение: названы несуществующие имена: %s", ", ".join(suspects))
            fixed = await self._describe_result(
                shot,
                role=ROLE_WATCH,
                precise=False,
                ask=self._ask_with_truth(precise=False, window=title, known=known)
                + self._correction(suspects),
            )
            if fixed.ok:
                result = fixed.result
                text = fixed.text
                suspects = suspect_names(text, known)
        self._last_digest = digest
        self._last_look = time.monotonic()
        self._last_describe = self._last_look
        self._forget_old(shots_dir, keep=shot)
        return {
            "ok": True,
            "text": text,
            "window": title,
            "image": str(shot),
            "ocr": ocr_text,
            "suspects": suspects,
            "vague": result.vague,
            "model": result.alias,
            # Попытки зрения: кто отвечал, сколько раз и сколько это заняло.
            "attempts": list(result.attempts),
        }

    # --- детали -------------------------------------------------------------

    def _capture(self, shots_dir: Path, region: tuple[int, int, int, int]) -> tuple[str, Path | None]:
        """Уменьшенный кадр активного окна и его отпечаток."""
        width = int(self._setting("watch_max_width", 1280) or 0)
        path = shot_path(shots_dir, "watch")
        shot = capture_screen(path, max_width=width, region=region)
        if shot is None:
            return "", None
        return hashlib.sha256(shot.read_bytes()).hexdigest(), shot

    def _capture_precise(
        self, shots_dir: Path, region: tuple[int, int, int, int]
    ) -> Path | None:
        """Тот же кадр в натуральную величину: когда мелкий текст не читается."""
        path = shot_path(shots_dir, "watch", "-full")
        return capture_screen(path, region=region)

    def _ocr_text(self, shots_dir: Path, region: tuple[int, int, int, int]) -> str:
        """Буквы с экрана — только в натуральную величину.

        Кадр для модели уменьшен (быстрее отвечает), но OCR на уменьшенном
        не находит ничего: подписи в интерфейсах после уменьшения падают
        ниже порога распознавания, и список слов выходил пустым. Поэтому
        для букв снимаем отдельный кадр без уменьшения и читаем уже его.
        """
        shot = self._capture_precise(shots_dir, region)
        if shot is None:
            return ""
        return read_text_in_image(shot)

    async def _describe_result(
        self,
        shot: Path,
        *,
        role: str,
        precise: bool,
        ask: str | None = None,
        max_attempts: int | None = None,
    ) -> LookOutcome:
        """Спросить модель про кадр. Зависшая модель не должна висеть тик.

        Возвращает итог именно этого взгляда: что ответили, чем закончилось и
        был ли отказ именно на откровенный кадр. Общие поля watcher'а — только
        для диагностики.
        """
        # Наружный предел ожидания — не меньше, чем весь бюджет роли: цепочка
        # успевает попробовать основную модель и запасную, а внешний таймаут
        # не обрывает запасную на полуслове.
        epoch = self._backoff_epoch_now()
        timeout = float(self._setting("look_timeout_seconds", 25) or 25)
        timeout = max(timeout, self._role_budget_seconds(role) + 5.0)
        try:
            data = await asyncio.to_thread(shot.read_bytes)
            prompt = ask if ask is not None else self._ask(precise=precise)
            if hasattr(self.router, "describe_image_result"):
                result = await asyncio.wait_for(
                    self.router.describe_image_result(
                        role, data, prompt, max_attempts=max_attempts
                    ),
                    timeout=timeout,
                )
            else:
                # Тесты и внешние роутеры могут уметь только простой вызов.
                text = await asyncio.wait_for(
                    self.router.describe_image(role, data, prompt), timeout=timeout
                )
                result = VisionResult(text=str(text or "").strip())
        except TimeoutError:
            log.info("Взгляд на экран: модель не ответила за %s с", timeout)
            outcome = LookOutcome(error="модель не ответила вовремя", timed_out=True)
            self._publish_state(outcome)
            return outcome
        except VisionRefused as exc:
            # Отказ — не пустота и не ошибка сети: о нём надо сказать честно.
            detail = str(exc) or "все модели зрения отказались"
            log.info("Взгляд на экран: %s", detail)
            outcome = LookOutcome(error=detail, refused_adult=bool(exc.adult))
            self._publish_state(outcome)
            return outcome
        except Exception as exc:  # noqa: BLE001 - взгляд не обязан получаться
            # У некоторых ошибок сообщение пустое, и в логе оставалось «не
            # удался: » — по такой строке не понять, что стряслось.
            detail = str(exc) or type(exc).__name__
            log.info("Взгляд на экран не удался: %s", detail)
            self._note_failure(exc)
            outcome = LookOutcome(error=detail)
            self._publish_state(outcome)
            return outcome
        if not isinstance(result, VisionResult):
            result = VisionResult(text=str(result or "").strip())
        if not result.text:
            outcome = LookOutcome(error="модель не описала кадр")
            self._publish_state(outcome)
            return outcome
        self._note_success(epoch)
        outcome = LookOutcome(result=result)
        self._publish_state(outcome)
        return outcome

    async def _describe(
        self, shot: Path, *, role: str, precise: bool, ask: str | None = None
    ) -> str:
        """Текст описания — для перечитывания кадра с подсказкой."""
        outcome = await self._describe_result(shot, role=role, precise=precise, ask=ask)
        return outcome.text

    def _unclear(self, text: str) -> bool:
        """Призналась ли модель, что не разобрала кадр."""
        lowered = text.lower()
        return any(marker in lowered for marker in UNCLEAR_MARKERS)

    def _forget_old(self, shots_dir: Path, keep: Path) -> None:
        """Оставить только последний кадр наблюдения: диск не должен расти.

        Свежие кадры не трогаем: рядом может идти второй взгляд (автономия и
        инструмент смотрят одновременно), и он ещё читает свой снимок. Раньше
        здесь удалялось всё, кроме своего, — и чужой кадр исчезал прямо под
        чтением: «No such file or directory».
        """
        cutoff = time.time() - FRESH_SECONDS
        try:
            for old in shots_dir.glob("watch-*.png"):
                if old == keep:
                    continue
                try:
                    if old.stat().st_mtime >= cutoff:
                        continue
                    old.unlink(missing_ok=True)
                except OSError:
                    continue
        except OSError as exc:  # noqa: BLE001 - чистка не критична
            log.debug("Старые кадры наблюдения не убраны: %s", exc)


__all__ = ["LookOutcome", "ScreenWatcher", "WATCH_KIND"]
