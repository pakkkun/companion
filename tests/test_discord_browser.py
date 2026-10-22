"""Окно браузера: набор текста должен выглядеть как живой.

Discord смотрит на ритм клавиш. Быстрый ровный набор читается как
автоматизация, и за это аккаунту ставят метку спама — поэтому набор медленный,
с паузами между словами, а перенос строки не отправляет сообщение.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from companion.channels.discord_browser import DiscordBrowser


class FakeLocator:
    """Локатор-заглушка: клик по полю ввода."""

    def __init__(self, page: FakePage) -> None:
        self.page = page

    @property
    def last(self) -> FakeLocator:
        return self

    async def click(self, **kwargs: object) -> None:
        self.page.clicked = True


class FakeKeyboard:
    """Клавиатура-заглушка: пишет в поле, видно, что и с какой задержкой набирали."""

    def __init__(
        self,
        page: FakePage,
        spoil: bool = False,
        lose_first: bool = False,
        break_typing: bool = False,
    ) -> None:
        self.page = page
        self.spoil = spoil
        self.lose_first = lose_first
        self.break_typing = break_typing
        self.typed: list[tuple[str, int]] = []
        self.pasted: list[str] = []
        self.pressed: list[str] = []

    async def type(self, text: str, delay: int = 0) -> None:
        self.typed.append((text, delay))
        if self.lose_first:
            # Первая буква набора теряется — так выглядит сбой набора в логе.
            self.lose_first = False
            return
        self.page.field += text
        if self.spoil or self.break_typing:
            # Портим текст на ходу: так выглядит сбой набора.
            self.page.field += "×"

    async def insert_text(self, text: str) -> None:
        """Вставка целиком: буквы не теряются, если только не сломан сам ввод."""
        self.pasted.append(text)
        self.page.field += text
        if self.spoil:
            self.page.field += "×"

    async def press(self, key: str) -> None:
        self.pressed.append(key)
        if key == "Control+A":
            self.page.selected = True
        elif key == "Delete":
            if self.page.selected:
                self.page.field = ""
                self.page.selected = False
        elif key == "Space":
            self.page.field += " "
        elif key == "Backspace":
            self.page.field = self.page.field[:-1]


class FakePage:
    """Страница-заглушка: есть поле ввода и клавиатура."""

    def __init__(
        self,
        field: str = "",
        spoil: bool = False,
        lose_first: bool = False,
        break_typing: bool = False,
    ) -> None:
        self.field = field
        self.selected = False
        self.clicked = False
        self.keyboard = FakeKeyboard(
            self, spoil=spoil, lose_first=lose_first, break_typing=break_typing
        )

    def locator(self, selector: str) -> FakeLocator:
        return FakeLocator(self)

    async def evaluate(self, script: str, arg: str | None = None) -> str:
        return self.field

    async def wait_for_timeout(self, ms: int) -> None:
        return None


class ClosedPage(FakePage):
    """Страница, которой уже нет: окно закрыли посреди набора."""

    url = "https://discord.com/channels/@me/100/1"

    async def wait_for_selector(self, *args: object, **kwargs: object) -> None:
        raise RuntimeError("Target page, context or browser has been closed")


def make_browser(tmp_path: Path, **kwargs) -> DiscordBrowser:
    return DiscordBrowser(profile_dir=tmp_path, **kwargs)


@pytest.mark.asyncio()
async def test_closed_window_is_not_silent(tmp_path):
    """Окно закрыли посреди отправки: это «писать нечем», а не «сообщение ушло»."""
    from companion.channels.discord_browser import DiscordBrowserError

    browser = make_browser(tmp_path, typing_delay_ms=1, word_pause_ms=0)
    browser._page = ClosedPage()
    browser.logged_in = True
    with pytest.raises(DiscordBrowserError):
        await browser.send("100", ["Привет"])
    # Панель должна видеть, что окна нет, а не думать, что всё в порядке.
    assert browser.status()["running"] is False
    assert "закрыто" in browser.status()["error"]


@pytest.mark.asyncio()
async def test_draft_is_cleared_before_typing(tmp_path):
    """В поле лежит черновик от оборванного набора — он не должен попасть в текст."""
    browser = make_browser(tmp_path, typing_delay_ms=1, word_pause_ms=0)
    page = FakePage(field="Оборванный набор")
    await browser._type_and_verify(page, "Новое сообщение")
    assert "Оборванный набор" not in page.field
    assert page.field == "Новое сообщение"


@pytest.mark.asyncio()
async def test_mismatched_text_is_not_sent(tmp_path):
    """Если в поле не то, что задумано, — отправлять нечего."""
    from companion.channels.discord_browser import DiscordBrowserError

    browser = make_browser(tmp_path, typing_delay_ms=1, word_pause_ms=0)
    page = FakePage(spoil=True)
    with pytest.raises(DiscordBrowserError):
        await browser._type_and_verify(page, "Новое сообщение", attempts=1)


@pytest.mark.asyncio()
async def test_lost_letters_are_retyped_on_a_second_attempt(tmp_path):
    """Набор потерял букву — вторая попытка медленнее и без потерь.

    В логе видно, как из реплики пропадают символы, и сообщение не уходит
    вовсе. Один потерянный символ — не повод бросать: попытка медленнее.
    """
    browser = make_browser(tmp_path, typing_delay_ms=1, word_pause_ms=0)
    page = FakePage(lose_first=True)
    await browser._type_and_verify(page, "Привет")
    assert page.field == "Привет"
    # Первая попытка потеряла букву, вторая набрала заново — и без вставки.
    assert len(page.keyboard.typed) == len("Привет") * 2
    assert page.keyboard.pasted == []


@pytest.mark.asyncio()
async def test_last_resort_pastes_when_typing_keeps_breaking(tmp_path):
    """Если набор теряет буквы всегда, текст вставляется целиком, а не теряется."""
    browser = make_browser(tmp_path, typing_delay_ms=1, word_pause_ms=0)
    page = FakePage(break_typing=True)
    await browser._type_and_verify(page, "Привет")
    assert page.field == "Привет"
    assert page.keyboard.pasted == ["Привет"]


def test_comparison_ignores_spaces():
    """Discord вставляет свои невидимые пробелы — из-за них проверка зря ругается."""
    from companion.channels.discord_browser import _same_spacing, _same_text

    assert _same_text("Привет,  как дела?", "Привет, как дела?")
    assert _same_text("Привет\nкак дела?", "Привет как дела?")
    assert not _same_text("Привет, как дела? А ты?", "Привет, как дела?")
    # А вот съехавший пробел виден только в строгом сравнении.
    assert not _same_spacing("Привет, какдела?", "Привет, как дела?")
    assert _same_spacing("Привет, как дела?", "Привет, как дела?")


def test_difference_is_described():
    """В лог должно попасть, где именно разошлись тексты."""
    from companion.channels.discord_browser import _describe_difference

    note = _describe_difference("Привет, ккак дела?", "Привет, как дела?")
    assert "разница" in note
    assert "ккак" in note


@pytest.mark.asyncio()
async def test_typing_is_by_char_with_a_varying_pause(tmp_path):
    """Набор посимвольный, слова — отдельно, между ними пауза."""
    browser = make_browser(tmp_path, typing_delay_ms=70, word_pause_ms=10)
    page = FakePage()
    await browser._type_text(page, "привет мир")
    assert [text for text, _ in page.keyboard.typed] == list("приветмир")
    assert page.keyboard.pressed == ["Space"]


def test_typing_pause_varies_and_average_is_faster(tmp_path):
    """Пауза между буквами всякая разная, но в среднем набор быстрее.

    Ровный ритм — это метка автоматизации. Медленный ровный — тоже плохо:
    человек печатает быстро и неровно.
    """
    browser = make_browser(
        tmp_path, typing_delay_ms=70, typing_speed_factor=1.5, typing_jitter=0.7
    )
    delays = [browser._char_delay_ms() for _ in range(300)]
    assert len(set(delays)) > 50  # пауза не одинаковая
    mean = sum(delays) / len(delays)
    # Средняя пауза — около 70/1.5 = 47 мс: набор в полтора раза быстрее.
    assert 40 < mean < 55
    assert min(delays) < mean < max(delays)


@pytest.mark.asyncio()
async def test_newline_is_shift_enter(tmp_path):
    """Обычный Enter отправляет сообщение, поэтому перенос — только Shift+Enter."""
    browser = make_browser(tmp_path, typing_delay_ms=70, word_pause_ms=10)
    page = FakePage()
    await browser._type_text(page, "раз\nдва")
    assert page.keyboard.pressed == ["Shift+Enter"]
    assert "Enter" not in page.keyboard.pressed


@pytest.mark.asyncio()
async def test_pause_has_jitter(tmp_path):
    """Интервалы не одинаковые: ровный ритм выдаёт автоматизацию."""
    browser = make_browser(tmp_path, word_pause_ms=100)
    import time as _time

    started = _time.monotonic()
    for _ in range(4):
        await browser._pause(100)
    elapsed = _time.monotonic() - started
    # 4 паузы по 100 мс с разбросом 0.5-1.6: ожидаем 0.2-0.64 с.
    assert 0.15 < elapsed < 1.2


# --- где она сейчас смотрит --------------------------------------------------------


class UrlPage:
    """Страница-заглушка: известен только адрес."""

    def __init__(self, url: str) -> None:
        self.url = url


def test_location_of_a_private_chat_has_no_server(tmp_path):
    """Личная переписка: адрес /channels/@me/<id>, сервера в нём нет."""
    browser = make_browser(tmp_path)
    assert browser.current_location(UrlPage("https://discord.com/channels/@me/1561782365972603040")) == (
        "",
        "1561782365972603040",
    )


def test_location_of_a_server_channel(tmp_path):
    """Серверный канал: адрес /channels/<сервер>/<канал>."""
    browser = make_browser(tmp_path)
    assert browser.current_location(UrlPage("https://discord.com/channels/111/222")) == ("111", "222")


def test_location_ignores_the_tail_after_the_channel(tmp_path):
    """Хвост адреса (вкладка, метка) — не часть идентификатора канала."""
    browser = make_browser(tmp_path)
    assert browser.current_location(UrlPage("https://discord.com/channels/111/222?message=333")) == (
        "111",
        "222",
    )


def test_location_of_an_unknown_page_is_empty(tmp_path):
    """Вне Discord адрес ничего не значит: пусто — и она ничего не сделает."""
    browser = make_browser(tmp_path)
    assert browser.current_location(UrlPage("https://example.com/")) == ("", "")
    assert browser.current_location(None) == ("", "")
