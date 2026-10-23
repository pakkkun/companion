"""Сверка прочитанного: названия, которых на самом деле нет."""

from __future__ import annotations

from companion.machine.verify import normalize, suspect_names

KNOWN = ["Сервер Zera", "основной", "Discord", "ELDEN RING™", "notzer0puck"]


def test_a_made_up_server_is_caught():
    """«Your Know» такого сервера нет."""
    text = "Вижу сервер «Your Know» и канал «сверо»"
    assert suspect_names(text, KNOWN) == ["Your Know", "сверо"]


def test_a_made_up_channel_tag_is_caught():
    """Тег канала, которого нет, — тоже выдумка."""
    assert suspect_names("он пишет в #botbot", KNOWN) == ["botbot"]


def test_real_names_are_not_flagged():
    """Настоящие серверы и каналы — не выдумка."""
    text = "В «Сервер Zera», в канале «основной», он пишет #основной"
    assert suspect_names(text, KNOWN) == []


def test_a_made_up_tag_among_real_ones_is_caught():
    """«#нет» из её выдумки — ловится даже рядом с настоящим каналом."""
    text = "В «Сервер Zera», в канале «основной», он пишет #нет"
    assert suspect_names(text, KNOWN) == ["нет"]


def test_ordinary_words_in_quotes_are_not_checked():
    """Клетка из его карточки бинго — не название сервера."""
    text = "Отметила клетку «ЛЮБЛЮ РОМАНТИКУ~» — это не сервер"
    assert suspect_names(text, KNOWN) == []


def test_a_plain_channel_mention_is_checked():
    """«канал основной» — тоже сверяется."""
    assert suspect_names("в канале сверо он пишет", KNOWN) == ["сверо"]


def test_words_after_channel_are_not_names():
    """«в канале он пишет» — «он» не название."""
    assert suspect_names("в канале он пишет", KNOWN) == []


def test_without_a_truth_list_nothing_is_flagged():
    """Сверять не с чем — тогда и не выдумываем обвинения."""
    assert suspect_names("сервер «Your Know»", []) == []


def test_names_are_compared_case_insensitively():
    """«СЕРВЕР ZERA» и «Сервер Zera» — одно и то же."""
    assert suspect_names("сервер «СЕРВЕР ZERA»", KNOWN) == []


def test_normalize_strips_the_noise():
    assert normalize("  «Сервер Zera»  ") == "сервер zera"


def test_a_window_title_gives_up_the_names_inside_it():
    """«#болото | Гоев квчег - Discord» — это сразу канал и сервер."""
    from companion.machine.verify import name_parts

    parts = name_parts("#болото | Гоев квчег - Discord")
    assert parts == ["#болото", "Гоев квчег", "Discord"]
    text = (
        "Открыт Discord: окно канала «#болото» сервера «Гоев квчег», "
        "где видны сообщения"
    )
    assert suspect_names(text, parts) == []


def test_the_word_server_is_not_a_channel_name():
    """«канала «#болото» сервера «Гоев квчег»» — «сервера» не название.

    После вырезания кавычек «канала» и «сервера» встают рядом, и без этой
    проверки «сервера» попадало в подозрения как имя канала.
    """
    text = "окно канала «#болото» сервера «Гоев квчег», где видны сообщения"
    assert suspect_names(text, ["болото", "Гоев квчег"]) == []


def test_known_windows_include_the_parts_of_a_title(monkeypatch):
    """Сверка получает не только заголовок целиком, но и его части."""
    from companion.machine import screen
    from companion.machine.verify import known_windows

    monkeypatch.setattr(
        screen,
        "list_windows",
        lambda limit=20: [{"title": "#болото | Гоев квчег - Discord"}],
    )
    known = known_windows()
    assert "болото" in [normalize(name) for name in known]
    assert "гоев квчег" in [normalize(name) for name in known]
