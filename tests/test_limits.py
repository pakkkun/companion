"""Пороги показа текста: обрезанный текст читается как поломка.

Раньше заголовок новости обрывался на сорока знаках, а «повод» эмоции — на
ста шестидесяти: в панели это выглядело как ошибка, а не как «там дальше ещё
что-то». Поэтому пороги живут в конфиге, и их размер — тоже проверка.
"""

from __future__ import annotations

from companion.autonomy.activities import summarize_result
from companion.config import load_config, load_limits


def test_limits_come_from_the_config():
    """Пороги читаются из config.yaml, а не из кода."""
    cfg = load_config()
    limits = load_limits()
    assert limits.emotion_reason == cfg.limits.emotion_reason
    assert limits.activity_result == cfg.limits.activity_result
    assert limits.news_item == cfg.limits.news_item


def test_news_headline_is_not_cut_in_the_middle():
    """Заголовок новости должен помещаться целиком."""
    headline = "В лаборатории нашли способ выращивать квантовые точки без лития"
    assert len(headline) <= load_limits().news_item


def test_summary_keeps_long_headlines():
    """Журнал показывает новость целиком, а не обрывок."""
    items = [
        "Учёные из Новосибирска описали новый способ очистки воды от микропластика",
        "В Карелии открыли геологический разрез возрастом в миллиард лет",
    ]
    text = summarize_result({"source": "nplus1", "items": items})
    assert items[0] in text
    assert items[1] in text


def test_summary_keeps_several_items():
    """Не два заголовка по сорок символов, а несколько целых."""
    items = [f"Новость номер {index} про что-то интересное" for index in range(1, 6)]
    text = summarize_result({"source": "habr", "items": items})
    for item in items:
        assert item in text


def test_summary_is_not_a_dump():
    """Но и в одно слово не сливается: словарь должен читаться."""
    text = summarize_result({"source": "habr", "items": ["первая новость"]})
    assert "habr" in text
    assert "первая новость" in text
