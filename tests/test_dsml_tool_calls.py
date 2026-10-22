"""Чужой формат вызова инструмента: DSML.

Модель умеет звать инструмент не только нашим JSON, но и разметкой DSML.
Раньше такая разметка уходила в чат как есть — пользователь видел мусор.
"""

from __future__ import annotations

from companion.dialogue import Dialogue

DSML_CALL = (
    "<｜｜DSML｜｜ calls> <｜｜DSML｜｜ invoke name=\"web.read_tweet\"> "
    "<｜｜DSML｜｜ parameter name=\"url\" string=\"true\">https://x.com/foo/status/1 "
    "<｜｜DSML｜｜ parameter> <｜｜DSML｜｜ parameter name=\"describe\" string=\"false\">true "
    "<｜｜DSML｜｜ parameter> </｜｜DSML｜｜ invoke> </｜｜DSML｜｜ calls>"
)


def test_the_dsml_call_is_parsed():
    name, args = Dialogue.parse_tool_call(DSML_CALL)
    assert name == "web.read_tweet"
    assert args["url"] == "https://x.com/foo/status/1"
    assert args["describe"] is True


def test_the_markup_never_reaches_the_chat():
    assert Dialogue.clean_tool_markup(DSML_CALL) == ""
    assert Dialogue.clean_tool_markup("Обычный ответ") == "Обычный ответ"


def test_our_json_still_works():
    name, args = Dialogue.parse_tool_call('{"tool": "clock.now", "args": {}}')
    assert name == "clock.now"
    assert args == {}


def test_a_broken_dsml_leaves_no_mess():
    """Не разобрали — значит, в чат уйдёт пустота, а не разметка."""
    broken = "<｜｜DSML｜｜ calls> <｜｜DSML｜｜ invoke name=\"x\">"
    assert Dialogue.clean_tool_markup(broken) == ""


def test_plain_text_is_not_a_call():
    assert Dialogue.parse_tool_call("просто слова") is None
