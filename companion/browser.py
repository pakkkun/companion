"""Чтение страниц через тот браузер, который у неё уже есть.

Отдельный браузер ради новостей не нужен: у неё уже есть окно, в котором она
пишет в Discord. Новая вкладка открывается, страница читается и закрывается —
окно возвращается к Discord, а лишняя память не тратится.

Через браузер читается то, что по RSS не отдаётся: лента X (Twitter) без API,
страницы без RSS и всё, где нужен живой JavaScript.
"""

from __future__ import annotations

import logging
from contextlib import suppress
from dataclasses import dataclass
from typing import Any

log = logging.getLogger(__name__)

# Страховка: только обычные страницы. Никаких file://, data: и прочих схем.
ALLOWED_SCHEMES = ("http://", "https://")
# Сколько ждать, пока страница отдаст содержимое.
PAGE_TIMEOUT_MS = 25000
# Сколько ждать конкретного элемента (лента X рисуется скриптом).
WAIT_TIMEOUT_MS = 20000
# Пауза после загрузки, если нужный элемент не ждём: страница могла ещё дорисовываться.
SETTLE_MS = 1500
# Сколько ждать и пробовать снова, если страница ещё пустая.
# Тяжёлые страницы (лента X) рисуются долго: элемент появляется раньше текста.
RETRY_MS = 3000

# Виртуальные действия в её окне. Клавиши и клики уходят прямо в страницу:
# окно не выходит на передний план, курсор остаётся на месте.
ACT_ACTIONS = (
    "click",
    "double_click",
    "right_click",
    "hover",
    "type",
    "fill",
    "press",
    "scroll",
    "wait",
)
# Как она называет клавиши по-русски и по-английски.
KEY_ALIASES = {
    "enter": "Enter",
    "return": "Enter",
    "esc": "Escape",
    "escape": "Escape",
    "tab": "Tab",
    "space": "Space",
    "backspace": "Backspace",
    "delete": "Delete",
    "up": "ArrowUp",
    "down": "ArrowDown",
    "left": "ArrowLeft",
    "right": "ArrowRight",
    "ctrl": "Control",
    "control": "Control",
    "alt": "Alt",
    "shift": "Shift",
    "pageup": "PageUp",
    "pagedown": "PageDown",
    "home": "Home",
    "end": "End",
}
RETRY_ATTEMPTS = 3


@dataclass
class ActOptions:
    """Параметры виртуального действия: мышь, прокрутка и ожидание.

    Отдельным объектом, а не списком аргументов: у действия их больше
    десятка, и в сигнатуре они превращаются в стену параметров.
    """

    x: float | None = None
    y: float | None = None
    button: str = "left"
    dx: float = 0
    dy: float = 0
    milliseconds: int = 500

# Сколько текста забрать, если разобрать по элементам не вышло.
TEXT_LIMIT = 4000
# Селекторы заголовков — по очереди, пока что-нибудь не найдётся.
HEADLINE_SELECTORS = (
    "[data-testid='tweetText']",  # X (Twitter)
    "article h2",
    "h1",
    "h2",
    "h3",
)

# Общий разбор страницы. Правило не привязано к сайту: внутри «карточки»
# (статья, пост, запись) берём заголовок и самый длинный блок без вложенных
# div'ов — обычно это сам текст, а не кнопки и счётчики.
# Один разбор на все сайты: под каждый новый сайт ничего дописывать не надо.
CARDS_JS = r"""
(sel) => {
  const text = (el) => (el.innerText || el.textContent || '').replace(/\s+/g, ' ').trim();
  const lines = (el) => (el.innerText || el.textContent || '').trim().split('\n')
    .map((s) => s.trim()).filter(Boolean);
  const out = [];
  for (const card of Array.from(document.querySelectorAll(sel || 'article'))) {
    const head = card.querySelector('h1, h2, h3, h4');
    let title = head ? text(head) : '';
    if (!title) {
      // Заголовка нет: берём первую строку карточки — обычно это имя
      // автора или рубрика. Правило общее: строка короткая, а дальше текст.
      const parts = lines(card);
      if (parts.length > 1 && parts[0].length <= 60) title = parts[0];
    }
    let body = '';
    for (const div of card.querySelectorAll('div')) {
      if (div.querySelector('div')) continue;   // не лист — значит, это контейнер
      const value = text(div);
      if (value.length > body.length) body = value;
    }
    if (!body) body = text(card);
    if (!body && !title) continue;
    out.push({title: title, text: body});
  }
  return out;
}
"""


# Рисование: скрипт холста. Штрихи приходят от модели, геометрия — здесь.
CANVAS_DRAW_JS = "(plan) => window.__draw(plan)"

SEARCH_RESULTS_JS = r"""(sel) => {
  const clean = (value) => (value || '').replace(/\s+/g, ' ').trim();
  const out = [];
  // Выдачу DuckDuckGo перерисовали: результат — это article с data-testid='result',
  // заголовок лежит в a[data-testid='result-title-a'], сниппет — в [data-result='snippet'].
  // Старая разметка (без React) — это div.result с a.result__a и .result__snippet.
  let cards = Array.from(document.querySelectorAll(sel || "[data-testid='result']"));
  if (!cards.length) {
    cards = Array.from(document.querySelectorAll('div.result, li[data-layout="organic"]'));
  }
  const seen = new Set();
  for (const card of cards) {
    const link = card.querySelector('a[data-testid="result-title-a"]') || card.querySelector('a.result__a');
    if (!link) continue;
    const url = link.href || '';
    // «Похожие запросы» — подсказки поиска, а не результаты.
    if (!url || url.includes('origin=related')) continue;
    const title = clean(link.innerText || link.textContent);
    if (!title || seen.has(url)) continue;
    seen.add(url);
    const snippetEl = card.querySelector('[data-result="snippet"]') || card.querySelector('.result__snippet');
    const snippet = clean(snippetEl && (snippetEl.innerText || snippetEl.textContent));
    out.push({title: title, url: url, text: snippet});
  }
  return out;
}
"""

POSTS_WITH_IMAGES_JS = r"""(sel) => {
  const text = (el) => (el.innerText || el.textContent || '').replace(/\s+/g, ' ').trim();
  const lines = (el) => (el.innerText || el.textContent || '').trim().split('\n')
    .map((s) => s.trim()).filter(Boolean);
  const out = [];
  for (const card of Array.from(document.querySelectorAll(sel || 'article'))) {
    const head = card.querySelector('h1, h2, h3, h4');
    let title = head ? text(head) : '';
    if (!title) {
      const parts = lines(card);
      if (parts.length > 1 && parts[0].length <= 60) title = parts[0];
    }
    let body = '';
    for (const div of card.querySelectorAll('div')) {
      if (div.querySelector('div')) continue;
      const value = text(div);
      if (value.length > body.length) body = value;
    }
    if (!body) body = text(card);
    // Картинки поста: в pbs.twimg.com/media лежат сами картинки, а в
    // /profile_images — аватарки и иконки, они нам не нужны. У видео-постов
    // превью лежит в /amplify_video_thumb (и /ext_tw_video_thumb у старых
    // постов) — без него картинок не было бы вовсе.
    const images = [];
    for (const img of card.querySelectorAll('img')) {
      const src = img.src || '';
      if (!src.includes('pbs.twimg.com/media')
          && !src.includes('pbs.twimg.com/amplify_video_thumb')
          && !src.includes('pbs.twimg.com/ext_tw_video_thumb')) continue;
      if (images.includes(src)) continue;
      images.push(src);
    }
    if (!body && !title) continue;
    out.push({title: title, text: body, images: images});
  }
  return out;
}
"""


async def page_cards(page: Any, selector: str = "", limit: int = 20) -> list[str]:
    """Карточки страницы как строки «заголовок: текст».

    Пустой список означает «не нашлось», а не «страница пустая»: тогда
    читатель берёт сам текст страницы.
    """
    try:
        found = await page.evaluate(CARDS_JS, selector or "article")
    except Exception as exc:  # noqa: BLE001 - разметка могла поменяться
        log.debug("Не разобрала карточки страницы: %s", exc)
        return []
    out: list[str] = []
    for item in found or []:
        if isinstance(item, dict):
            title = str(item.get("title") or "").strip()
            body = str(item.get("text") or "").strip()
            if title and body.startswith(title):
                body = body[len(title) :].strip(" -—:·|")
            line = f"{title}: {body}" if title and body else (body or title)
        else:
            line = " ".join(str(item).split())
        if line:
            out.append(line)
    return out[: max(1, min(int(limit), 50))]


# Интерактивные элементы страницы: поля, кнопки, ссылки. Нужны, чтобы можно
# было нажать или напечатать, не угадывая разметку. Селектор строится так, чтобы
# он сразу подходил: id, потом имя, потом подпись, потом текст кнопки.
CONTROLS_JS = r"""
/* CONTROLS_JS */
() => {
  const clean = (value) => (value || '').replace(/\s+/g, ' ').trim();
  const quote = (value) => '"' + String(value).replace(/"/g, '\\"') + '"';
  const visible = (el) => {
    if (!el.offsetParent && getComputedStyle(el).position !== 'fixed') return false;
    const style = getComputedStyle(el);
    return style.visibility !== 'hidden' && style.display !== 'none';
  };
  const label = (el) => {
    if (el.getAttribute('aria-label')) return clean(el.getAttribute('aria-label'));
    if (el.id) {
      const lab = document.querySelector('label[for=' + quote(el.id) + ']');
      if (lab) return clean(lab.innerText || lab.textContent);
    }
    const parent = el.closest('label');
    if (parent) return clean(parent.innerText || parent.textContent).slice(0, 60);
    return '';
  };
  const selectorFor = (el, tag) => {
    if (el.id) return '#' + el.id;
    const name = el.getAttribute('name');
    if (name) return tag + '[name=' + quote(name) + ']';
    const aria = el.getAttribute('aria-label');
    if (aria) return tag + '[aria-label=' + quote(aria) + ']';
    const placeholder = el.getAttribute('placeholder');
    if (placeholder) return tag + '[placeholder=' + quote(placeholder) + ']';
    const text = clean(el.innerText || el.textContent || el.value || '');
    if (text && text.length <= 60) return tag + ':has-text(' + quote(text) + ')';
    return '';
  };
  const out = [];
  const nodes = Array.from(document.querySelectorAll(
    'input, textarea, select, button, a[href], [role="button"], [role="link"], [contenteditable="true"]'
  ));
  for (const el of nodes) {
    const tag = el.tagName.toLowerCase();
    if (tag === 'input') {
      const type = (el.getAttribute('type') || 'text').toLowerCase();
      if (type === 'hidden' || type === 'password') continue;
    }
    if (!visible(el)) continue;
    const selector = selectorFor(el, tag);
    if (!selector) continue;
    const kind = tag === 'a' ? 'link'
      : (tag === 'button' || el.getAttribute('role') === 'button') ? 'button'
      : (tag === 'input' || tag === 'textarea' || el.getAttribute('contenteditable') === 'true') ? 'field'
      : 'control';
    out.push({
      selector: selector,
      kind: kind,
      tag: tag,
      type: (el.getAttribute('type') || '').toLowerCase(),
      text: clean(el.innerText || el.textContent || el.value || '').slice(0, 80),
      placeholder: clean(el.getAttribute('placeholder') || ''),
      label: label(el),
      name: clean(el.getAttribute('name') || ''),
    });
  }
  return out;
}
"""


async def page_controls(page: Any, limit: int = 40) -> list[dict[str, Any]]:
    """Поля, кнопки и ссылки страницы с готовыми селекторами.

    Без этого модель угадывает разметку («input[name=q]», «#search_form_input»)
    и ошибается: на DuckDuckGo поле поиска — это ``textarea[name=q]``, а не
    input. Здесь селекторы настоящие, снятые с самой страницы.
    """
    try:
        found = await page.evaluate(CONTROLS_JS)
    except Exception as exc:  # noqa: BLE001 - разметка могла поменяться
        log.debug("Не собрал элементы страницы: %s", exc)
        return []
    out: list[dict[str, Any]] = []
    for item in found or []:
        if not isinstance(item, dict):
            continue
        selector = str(item.get("selector") or "").strip()
        if not selector:
            continue
        out.append({**item, "selector": selector})
    return out[: max(1, min(int(limit), 120))]


async def page_body(page: Any, limit: int = TEXT_LIMIT) -> str:
    """Весь текст страницы — когда структуру разобрать не удалось."""
    try:
        text = await page.inner_text("body")
    except Exception:  # noqa: BLE001 - страница могла быть пустой
        return ""
    return str(text or "")[:limit]


async def page_texts(page: Any, selector: str) -> list[str]:
    """Тексты элементов по селектору."""
    try:
        found = await page.eval_on_selector_all(
            selector,
            "els => els.map(e => (e.innerText || e.textContent || '').trim()).filter(Boolean)",
        )
    except Exception:  # noqa: BLE001 - селектор мог не совпасть
        return []
    return [str(item).strip() for item in (found or []) if str(item).strip()]


async def page_body_text(page: Any) -> str:
    """Весь текст страницы."""
    try:
        return await page.inner_text("body")
    except Exception:  # noqa: BLE001 - страница могла быть пустой
        return ""


async def extract_page(page: Any, extract_js: str, raw: bool = False) -> list[Any]:
    """Разбор страницы своим скриптом: так достаются посты и выдача поиска."""
    try:
        found = await page.evaluate(extract_js)
    except Exception as exc:  # noqa: BLE001 - скрипт мог упасть на разметке
        log.info("Разбор страницы не удался (%s): %s", type(exc).__name__, exc)
        return []
    if raw:
        # Скрипт вернул словари — значит, разборчик знает, что ему нужно.
        return [item for item in (found or []) if isinstance(item, dict)]
    out: list[str] = []
    for item in found or []:
        if isinstance(item, dict):
            title = str(item.get("title") or "").strip()
            body = str(item.get("text") or "").strip()
            text = f"{title}: {body}" if title and body else (body or title)
        else:
            text = " ".join(str(item).split())
        if text:
            out.append(text)
    return out


async def settle_page(page: Any, wait_selector: str) -> None:
    """Дождаться содержимого: страница могла дорисовываться."""
    if wait_selector:
        try:
            await page.wait_for_selector(wait_selector, timeout=WAIT_TIMEOUT_MS)
            return
        except Exception:  # noqa: BLE001 - элемента могло не быть
            log.debug("Не дождались элемента %s", wait_selector)
    await page.wait_for_timeout(SETTLE_MS)


async def scroll_page(page: Any, steps: int = 5, pause_ms: int = 900) -> None:
    """Прокрутить страницу вниз: картинки в ленте подгружаются лениво.

    Без прокрутки в разборе X картинок постов нет вовсе: в разметке стоят
    пустые заглушки, а настоящий адрес появляется, когда картинка попала в
    экран. Немного прокрутить и подождать — и адреса на месте.
    """
    for _ in range(max(1, int(steps))):
        try:
            await page.evaluate(
                "() => { window.scrollBy(0, Math.max(600, window.innerHeight * 0.8)); }"
            )
            await page.wait_for_timeout(pause_ms)
        except Exception as exc:  # noqa: BLE001 - страница могла закрыться
            log.debug("Не прокрутилось: %s", exc)
            return


class PageReader:
    """Читает страницу в уже открытом браузере.

    Работает в одной вкладке: иначе каждое чтение открывало и закрывало
    вкладку, и окно дёргалось на глазах.
    """

    def __init__(self, context: Any = None, scratch_page: Any = None) -> None:
        self._context = context
        # Рабочая вкладка: если её дали заранее (при старте сервиса) — новая
        # вкладка никогда не создаётся, и окно не выводится на экран.
        self._scratch: Any = scratch_page

    @property
    def available(self) -> bool:
        return self._context is not None

    async def read(
        self,
        url: str,
        *,
        selector: str = "",
        limit: int = 20,
        extract_js: str = "",
        wait_selector: str = "",
        raw: bool = False,
        scroll: bool = False,
    ) -> dict[str, Any]:
        """Открыть адрес и вернуть заголовки (или текст, если заголовков нет).

        extract_js — функция на JavaScript, которая возвращает список строк.
        Так вытаскиваются твиты: их разметка меняется, а текст лежит в статье.
        raw=True — вернуть то, что вернул скрипт, словарями: так отдаются
        посты вместе с картинками.
        scroll=True — прокрутить страницу перед разбором: X подгружает картинки
        постов лениво, и без прокрутки в разборе их нет вовсе.
        """
        if not url.startswith(ALLOWED_SCHEMES):
            return {"ok": False, "reason": "только http и https"}
        if self._context is None:
            return {"ok": False, "reason": "браузер не открыт"}
        try:
            return await self._read(
                url,
                selector=selector,
                limit=limit,
                extract_js=extract_js,
                wait_selector=wait_selector,
                raw=raw,
                scroll=scroll,
            )
        except Exception as exc:  # noqa: BLE001 - страница могла не открыться
            log.info("Страница не прочиталась (%s): %s", type(exc).__name__, exc)
            return {"ok": False, "reason": f"не открылось: {exc}"}

    async def _read(
        self,
        url: str,
        *,
        selector: str,
        limit: int,
        extract_js: str,
        wait_selector: str,
        raw: bool = False,
        scroll: bool = False,
    ) -> dict[str, Any]:
        page = await self._scratch_page()
        if page is None:
            return {"ok": False, "reason": "не открылась вкладка"}
        await page.goto(url, wait_until="domcontentloaded", timeout=PAGE_TIMEOUT_MS)
        await settle_page(page, wait_selector)
        if scroll:
            await scroll_page(page)
        title = ""
        try:
            title = (await page.title()) or ""
        except Exception:  # noqa: BLE001 - заголовок не обязателен
            title = ""
        items: list[Any] = []
        # Тяжёлые страницы рисуются долго: элемент появляется раньше
        # текста. Поэтому пустой результат — это «ещё не догрузилось»,
        # а не «ничего нет»: пробуем ещё несколько раз.
        for attempt in range(RETRY_ATTEMPTS):
            if extract_js:
                items = await extract_page(page, extract_js, raw=raw)
            else:
                selectors = [selector] if selector else list(HEADLINE_SELECTORS)
                for sel in selectors:
                    items = await page_texts(page, sel)
                    if items:
                        break
            if items or attempt == RETRY_ATTEMPTS - 1:
                break
            await page.wait_for_timeout(RETRY_MS)
        text = ""
        if not items:
            text = (await page_body_text(page))[:TEXT_LIMIT]
        return {
            "ok": True,
            "url": url,
            "title": title,
            "items": items[: max(1, min(int(limit), 50))],
            "text": text,
        }

    async def _scratch_page(self) -> Any:
        """Рабочая вкладка читателя: одна на всё время.

        Раньше каждое чтение открывало вкладку и сразу закрывало её: окно
        дёргалось на глазах. Теперь вкладка одна и переиспользуется.
        """
        if self._context is None:
            return None
        if self._scratch is None:
            try:
                self._scratch = await self._context.new_page()
            except Exception as exc:  # noqa: BLE001 - окно могли закрыть
                log.info("Не открылась рабочая вкладка: %s", exc)
                return None
        return self._scratch


class TabManager:
    """Живые вкладки браузера: открыть, переключиться, прочитать, закрыть.

    Отдельный инструмент под каждый сайт не нужен: она сама выбирает, что
    открыть, и читает это одним общим способом (см. CARDS_JS).

    Рабочие вкладки — личная переписка и навигация по серверам — закрывать
    нельзя: на них держится её связь с Discord. Поэтому менеджер помнит
    только те вкладки, которые открыл сам.
    """

    def __init__(self, context: Any = None, max_tabs: int = 6) -> None:
        self._context = context
        self._max_tabs = max(1, int(max_tabs))
        # Номера вкладок не переиспользуются: закрытая вкладка не должна
        # вдруг оказаться другой страницей.
        self._numbers: dict[int, int] = {}
        self._mine: dict[int, Any] = {}
        # Рабочая вкладка: одна на всё время. Иначе каждый поиск открывал бы
        # и закрывал вкладку — окно дёргалось на глазах.
        self._scratch: Any = None
        self._counter = 0
        self._current = 0

    @property
    def available(self) -> bool:
        return self._context is not None

    async def scratch(self) -> int | None:
        """Номер рабочей вкладки: открывается один раз и переиспользуется.

        Создавать её лучше при старте, а не по ходу: новая вкладка в Chromium
        становится активной, и окно выводится на экран. Созданная заранее
        вкладка остаётся на заднем плане.
        """
        if self._context is None:
            return None
        if self._scratch is None:
            try:
                self._scratch = await self._context.new_page()
            except Exception as exc:  # noqa: BLE001 - окно могли закрыть
                log.info("Не открылась рабочая вкладка: %s", exc)
                return None
            self._mine[id(self._scratch)] = self._scratch
        return self._number(self._scratch)

    async def open_in_scratch(self, url: str) -> dict[str, Any]:
        """Открыть адрес в рабочей вкладке: новая вкладка не создаётся."""
        tab = await self.scratch()
        if tab is None:
            return {"ok": False, "reason": "не открылась рабочая вкладка"}
        return await self.open(url, tab=tab)

    async def scratch_page(self) -> Any:
        """Сама рабочая вкладка: её можно отдать и читателю страниц."""
        if self._context is None:
            return None
        if self._scratch is None:
            try:
                self._scratch = await self._context.new_page()
            except Exception as exc:  # noqa: BLE001 - окно могли закрыть
                log.info("Не открылась рабочая вкладка: %s", exc)
                return None
            self._mine[id(self._scratch)] = self._scratch
        return self._scratch

    async def list_tabs(self) -> list[dict[str, Any]]:
        """Все вкладки окна: номер, заголовок, адрес."""
        out: list[dict[str, Any]] = []
        for page in self._pages():
            out.append(
                {
                    "tab": self._number(page),
                    "title": await self._title(page),
                    "url": self._url(page),
                    "own": id(page) in self._mine,
                }
            )
        return out

    async def open(self, url: str, tab: int = 0) -> dict[str, Any]:
        """Открыть адрес: в новой вкладке или в уже открытой (если указана)."""
        if not url.startswith(ALLOWED_SCHEMES):
            return {"ok": False, "reason": "только http и https"}
        if self._context is None:
            return {"ok": False, "reason": "браузер не открыт"}
        page = await self._find(tab) if tab else None
        if page is None:
            await self._trim()
            try:
                page = await self._context.new_page()
            except Exception as exc:  # noqa: BLE001 - окно могли закрыть
                return {"ok": False, "reason": f"не открылась вкладка: {exc}"}
            self._mine[id(page)] = page
        try:
            await page.goto(url, wait_until="domcontentloaded", timeout=PAGE_TIMEOUT_MS)
        except Exception as exc:  # noqa: BLE001 - страница могла не открыться
            return {"ok": False, "reason": f"не открылось: {exc}"}
        number = self._number(page)
        self._current = number
        return {"ok": True, "tab": number, "url": self._url(page)}

    async def read(
        self,
        tab: int = 0,
        selector: str = "",
        limit: int = 20,
        extract_js: str = "",
        wait_selector: str = "",
    ) -> dict[str, Any]:
        """Прочитать вкладку: заголовок страницы и её карточки.

        extract_js — свой разбор страницы (как у выдачи поиска); wait_selector —
        чего ждать, прежде чем разбирать.
        """
        page = await self._find(tab)
        if page is None:
            return {"ok": False, "reason": "вкладка не найдена"}
        items: list[Any] = []
        if extract_js:
            if wait_selector:
                await settle_page(page, wait_selector)
            for attempt in range(RETRY_ATTEMPTS):
                items = await extract_page(page, extract_js, raw=True)
                if items or attempt == RETRY_ATTEMPTS - 1:
                    break
                await page.wait_for_timeout(RETRY_MS)
            # Свой разбор отдаёт всё, что нашёл: limit — это сколько показываем.
            items = items[: max(1, min(int(limit), 50))]
        else:
            cards = await page_cards(page, selector, limit)
            if not cards and not selector:
                # Селектор не задали: пробуем общие — заголовки, куски статьи.
                # Раньше этого шага не было, и чтение почти всегда заканчивалось
                # пустотой: на странице без «article» нечего было найти.
                for sel in HEADLINE_SELECTORS:
                    cards = await page_cards(page, sel, limit)
                    if cards:
                        break
            items = cards
        text = "" if items else await page_body(page)
        number = self._number(page)
        self._current = number
        return {
            "ok": True,
            "tab": number,
            "title": await self._title(page),
            "url": self._url(page),
            "cards": items,
            "items": items,
            "text": text,
        }

    async def controls(self, tab: int = 0, limit: int = 40) -> dict[str, Any]:
        """Поля, кнопки и ссылки вкладки с готовыми селекторами.

        Нужны, чтобы нажать или напечатать, не угадывая разметку: селекторы
        сняты с самой страницы, а не придуманы.
        """
        page = await self._find(tab)
        if page is None:
            return {"ok": False, "reason": "вкладка не найдена"}
        found = await page_controls(page, limit)
        number = self._number(page)
        self._current = number
        return {
            "ok": True,
            "tab": number,
            "title": await self._title(page),
            "url": self._url(page),
            "controls": found,
            "items": found,
            "count": len(found),
        }

    async def focus(self, tab: int = 0) -> dict[str, Any]:
        """Переключить окно на вкладку: чтобы человек её увидел."""
        page = await self._find(tab)
        if page is None:
            return {"ok": False, "reason": "вкладка не найдена"}
        try:
            await page.bring_to_front()
        except Exception as exc:  # noqa: BLE001 - окно могло уйти в фон
            log.debug("Не переключилась вкладка: %s", exc)
        number = self._number(page)
        self._current = number
        return {"ok": True, "tab": number, "title": await self._title(page)}

    async def close(self, tab: int = 0) -> dict[str, Any]:
        """Закрыть вкладку. Рабочие вкладки закрывать нельзя."""
        page = await self._find(tab)
        if page is None:
            return {"ok": False, "reason": "вкладка не найдена"}
        if id(page) not in self._mine:
            return {"ok": False, "reason": "рабочие вкладки закрывать нельзя"}
        try:
            await page.close()
        except Exception as exc:  # noqa: BLE001 - вкладка могла закрыться сама
            return {"ok": False, "reason": f"не закрылось: {exc}"}
        number = self._numbers.get(id(page), tab)
        self._mine.pop(id(page), None)
        self._numbers.pop(id(page), None)
        if self._current == number:
            self._current = 0
        return {"ok": True, "tab": number}

    async def act(
        self,
        action: str = "",
        tab: int = 0,
        selector: str = "",
        text: str = "",
        key: str = "",
        options: ActOptions | None = None,
        *,
        timeout_ms: int = 8000,
        no_typing_hosts: list[str] | None = None,
    ) -> dict[str, Any]:
        """Виртуальное действие в её окне: клик, печать, клавиша, прокрутка.

        События уходят прямо в страницу, а не в операционную систему: окно не
        выходит на передний план, курсор остаётся там, где был, и человек
        может спокойно работать. Трогается только её собственный Chrome.

        Печать запрещена на страницах, где пишут люди (``no_typing_hosts``):
        это то же правило, что у discord.write_dm — писать людям можно только
        по прямой просьбе.
        """
        page = await self._find(tab)
        if page is None:
            return {"ok": False, "reason": "вкладка не найдена"}
        kind = str(action or "").strip().lower().replace("-", "_")
        if kind not in ACT_ACTIONS:
            return {
                "ok": False,
                "reason": (
                    f"не знаю действия «{action}». Можно: {', '.join(ACT_ACTIONS)}"
                ),
            }
        url = self._url(page)
        if kind in ("type", "fill", "press") and self._typing_forbidden(url, no_typing_hosts):
            return {
                "ok": False,
                "reason": (
                    "на этой странице я не печатаю: писать людям можно только "
                    "по твоей прямой просьбе"
                ),
            }
        try:
            failed = await self._perform(
                page, kind, selector, text, key, options or ActOptions(), timeout_ms
            )
        except Exception as exc:  # noqa: BLE001 - страница могла уйти из-под ног
            return {"ok": False, "reason": f"не вышло: {exc}{self._act_hint(selector, exc)}"}
        if failed is not None:
            return failed
        number = self._number(page)
        self._current = number
        return {
            "ok": True,
            "action": kind,
            "tab": number,
            "url": self._url(page),
            "title": await self._title(page),
        }

    async def _perform(
        self,
        page: Any,
        kind: str,
        selector: str,
        text: str,
        key: str,
        options: ActOptions,
        timeout_ms: int,
    ) -> dict[str, Any] | None:
        """Само действие. None — всё прошло; словарь — отказ с причиной."""
        if kind in ("click", "double_click", "right_click", "hover"):
            await self._pointer_action(
                page, kind, selector, options.x, options.y, options.button, timeout_ms
            )
        elif kind == "type":
            await self._type_text(page, selector, text, timeout_ms)
        elif kind == "fill":
            if not selector:
                return {"ok": False, "reason": "для fill нужен selector"}
            await page.fill(selector, str(text or ""))
        elif kind == "press":
            await page.keyboard.press(self._key_name(key))
        elif kind == "scroll":
            await page.mouse.wheel(float(options.dx or 0), float(options.dy or 0))
        elif kind == "wait":
            await page.wait_for_timeout(
                max(0, min(int(options.milliseconds or 0), 10000))
            )
        return None

    async def _type_text(
        self, page: Any, selector: str, text: str, timeout_ms: int
    ) -> None:
        """Напечатать в поле: сначала клик, чтобы поле получило фокус."""
        if selector:
            # Клик нужен, чтобы поле получило фокус внутри страницы:
            # без него клавиши уходят в пустоту.
            locator = await self._click_selector(page, selector, timeout_ms)
            await locator.click(timeout=timeout_ms)
            # Фокус ставим явно: окно может быть в фоне, и клик по
            # фоновому окну фокус поля не всегда ставит.
            with suppress(Exception):
                await locator.focus(timeout=timeout_ms)
        await page.keyboard.type(str(text or ""), delay=0)

    def _act_hint(self, selector: str, exc: Exception) -> str:
        """Подсказка, где искать элемент: иначе модель повторит тот же селектор.

        Четыре попытки подряд на «input[name=q]» — это уже не ошибка,
        а привычка.
        """
        if selector and "Timeout" in str(exc):
            return (
                " Позови browser.controls — он покажет настоящие поля и "
                "кнопки этой страницы с готовыми селекторами."
            )
        return ""

    # --- внутреннее ---------------------------------------------------------

    async def _click_selector(self, page: Any, selector: str, timeout_ms: int) -> Any:
        """Элемент по селектору: дождаться, что он виден, и показать его."""
        locator = page.locator(selector).first
        await locator.wait_for(state="visible", timeout=timeout_ms)
        await locator.scroll_into_view_if_needed(timeout=timeout_ms)
        return locator

    async def _pointer_action(
        self,
        page: Any,
        kind: str,
        selector: str,
        x: float | None,
        y: float | None,
        button: str,
        timeout_ms: int,
    ) -> None:
        """Клик или наведение: по элементу или по координатам окна."""
        if selector:
            locator = await self._click_selector(page, selector, timeout_ms)
            if kind == "hover":
                await locator.hover(timeout=timeout_ms)
            elif kind == "double_click":
                await locator.dblclick(timeout=timeout_ms)
            elif kind == "right_click":
                await locator.click(button="right", timeout=timeout_ms)
            else:
                await locator.click(button=button or "left", timeout=timeout_ms)
            return
        if x is None or y is None:
            raise ValueError("без selector нужны координаты x и y")
        await page.mouse.click(
            float(x),
            float(y),
            button="right" if kind == "right_click" else (button or "left"),
            click_count=2 if kind == "double_click" else 1,
        )

    def _key_name(self, key: str) -> str:
        """Имя клавиши: «enter» -> Enter, «ctrl+a» -> Control+A."""
        raw = str(key or "").strip()
        if not raw:
            return "Enter"
        if "+" in raw:
            parts = [
                self._key_name(part) if part.strip() and part.strip() != "+" else "+"
                for part in raw.split("+")
            ]
            return "+".join(parts)
        name = KEY_ALIASES.get(raw.lower(), raw)
        # Буквы-клавиши пишем с заглавной: «ctrl+a» -> «Control+A».
        return name.upper() if len(name) == 1 else name

    def _typing_forbidden(self, url: str, hosts: list[str] | None) -> bool:
        """Печатать там, где пишут люди, нельзя без прямой просьбы."""
        lowered = str(url or "").lower()
        for host in hosts or []:
            needle = str(host or "").strip().lower()
            if needle and needle in lowered:
                return True
        return False

    async def evaluate(self, tab: int = 0, js: str = "", arg: Any = None) -> dict[str, Any]:
        """Выполнить скрипт на вкладке: так рисует холст."""
        page = await self._find(tab)
        if page is None:
            return {"ok": False, "reason": "вкладка не найдена"}
        try:
            value = await page.evaluate(js, arg)
        except Exception as exc:  # noqa: BLE001 - скрипт мог упасть
            return {"ok": False, "reason": f"не выполнилось: {exc}"}
        return {"ok": True, "value": value}

    async def screenshot(self, tab: int = 0) -> dict[str, Any]:
        """Снимок вкладки: чтобы посмотреть на свой холст."""
        page = await self._find(tab)
        if page is None:
            return {"ok": False, "reason": "вкладка не найдена"}
        try:
            data = await page.screenshot(type="png")
        except Exception as exc:  # noqa: BLE001 - снимок мог не выйти
            return {"ok": False, "reason": f"снимок не получился: {exc}"}
        return {"ok": True, "image": data, "tab": self._number(page)}

    def _pages(self) -> list[Any]:
        if self._context is None:
            return []
        try:
            return list(self._context.pages)
        except Exception:  # noqa: BLE001 - контекст мог закрыться
            return []

    def _number(self, page: Any) -> int:
        key = id(page)
        number = self._numbers.get(key)
        if number is None:
            self._counter += 1
            number = self._counter
            self._numbers[key] = number
        return number

    def _url(self, page: Any) -> str:
        try:
            return str(page.url or "")
        except Exception:  # noqa: BLE001 - страница могла закрыться
            return ""

    async def _title(self, page: Any) -> str:
        try:
            return str(await page.title() or "")
        except Exception:  # noqa: BLE001 - вкладка могла закрыться
            return ""

    async def _find(self, tab: int) -> Any:
        """Вкладка по номеру. 0 — та, с которой она работала последней."""
        pages = self._pages()
        if tab:
            for page in pages:
                if self._numbers.get(id(page)) == tab:
                    return page
            return None
        if self._current:
            for page in pages:
                if self._numbers.get(id(page)) == self._current:
                    return page
        for page in reversed(pages):
            if id(page) in self._mine:
                return page
        return pages[-1] if pages else None

    async def _trim(self) -> None:
        """Много своих вкладок — закрываем самую старую.

        Рабочая вкладка не трогается: она заготовка под поиск и чтение, и
        закрыть её — значит сломать и то, и другое.
        """
        own = [page for page in self._mine.values() if page is not self._scratch]
        while len(own) >= self._max_tabs:
            oldest = own.pop(0)
            with suppress(Exception):
                await oldest.close()
            self._mine.pop(id(oldest), None)
            self._numbers.pop(id(oldest), None)


__all__ = [
    "ActOptions",
    "PageReader",
    "TabManager",
    "ALLOWED_SCHEMES",
    "CARDS_JS",
    "CONTROLS_JS",
    "page_cards",
    "page_body",
    "page_controls",
]
