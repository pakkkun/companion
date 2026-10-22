"""Аудит памяти: дубли, переоценка важности и «кто».

Факты копятся месяцами, и в них попадает всё: повторы одного и того же,
мелочи и иногда выдумки. Аудит должен разобрать это без вреда: лишнее убрать,
важное оставить, «кто» привести к известным значениям.
"""

from __future__ import annotations

import sqlite3

import pytest

from companion.config import MemoryTiers, load_config
from companion.db.db import connect, init_db
from companion.memory import store
from companion.memory.audit import (
    apply_decisions,
    final_text,
    find_duplicates,
    is_duplicate,
    pick_keeper,
    plan,
    reconcile_duplicates,
    safe_rewrite,
    subject_of,
)
from companion.memory.dream import Dreamer

REPO_ROOT = load_config().root

TIERS = MemoryTiers(forget=0.3, always=0.6, always_items=8)


@pytest.fixture()
def db(tmp_path):
    conn = connect(tmp_path / "audit.db")
    init_db(conn)
    yield conn
    conn.close()


def test_same_meaning_is_a_duplicate():
    """Разные слова про одно и то же — это дубль."""
    assert is_duplicate("он играет в Heroes V", "он играет в Heroes V")
    assert is_duplicate("он любит пиво по вечерам", "по вечерам он любит пиво")
    assert is_duplicate("Он играет в Elden Ring", "Играет в Elden Ring")
    assert not is_duplicate("он играет в Heroes V", "она любит рисовать кошек")


def test_duplicates_are_grouped():
    facts = [
        {"id": 1, "text": "он играет в Heroes V", "importance": 0.5},
        {"id": 2, "text": "он играет в Heroes V", "importance": 0.8},
        {"id": 3, "text": "она любит рисовать кошек", "importance": 0.6},
    ]
    groups = find_duplicates(facts)
    assert groups == [[1, 2]]


def test_the_most_important_duplicate_stays():
    """Из двух одинаковых остаётся тот, что важнее."""
    facts = [
        {"id": 1, "text": "он играет в Heroes V", "importance": 0.5},
        {"id": 2, "text": "он играет в Heroes V", "importance": 0.8},
    ]
    assert pick_keeper(facts, [1, 2]) == 2


def test_plan_marks_the_other_duplicate_for_removal():
    facts = [
        {"id": 1, "text": "он играет в Heroes V", "importance": 0.5},
        {"id": 2, "text": "он играет в Heroes V", "importance": 0.8},
    ]
    dupe_plan = plan(facts)
    assert dupe_plan["duplicate_ids"] == {1}
    assert dupe_plan["keepers"] == [2]


def test_a_negation_makes_a_different_fact():
    """«Не пьёт пиво» и «пьёт пиво» — это разные факты.

    Раньше «не» выпадало из слов, и ночной проход мог удалить одно из двух
    утверждений, оставив противоположное.
    """
    assert not is_duplicate("он не пьёт пиво", "он пьёт пиво")
    assert not is_duplicate("он никогда не играет в Elden Ring", "он играет в Elden Ring")
    assert is_duplicate("он не пьёт пиво", "пиво он не пьёт")


def test_the_more_detailed_duplicate_stays():
    """Из «играет в Elden Ring» и «играет в Elden Ring в три ночи» остаётся второе.

    Короткая запись теряла деталь, ради которой всё и затевалось.
    """
    facts = [
        {"id": 1, "text": "Играет в Elden Ring", "importance": 0.9},
        {"id": 2, "text": "Играет в Elden Ring в три ночи с другом", "importance": 0.5},
    ]
    assert pick_keeper(facts, [1, 2]) == 2


def test_subject_is_always_one_of_the_known_ones():
    """Мусор в «кто» не остаётся: модель ставит известное значение."""
    assert subject_of("user") == "user"
    assert subject_of("другой ИИ-агент") == "user"
    assert subject_of("correction") == "user"
    assert subject_of("про отношения") == "relationship"
    assert subject_of("проект") == "project"
    assert subject_of("она сама про себя") == "her"


def test_dropped_fact_is_deleted_and_kept_is_rescored(db: sqlite3.Connection):
    """Решения применяются: лишнее удаляется, остальное переоценивается."""
    store.add_fact(db, "он открыл Discord", subject="другой ИИ-агент", importance=0.5)
    store.add_fact(db, "он обещал прислать гайд", subject="user", importance=0.7)
    facts = store.list_facts(db, limit=50)
    by_text = {fact["text"]: fact for fact in facts}

    decisions = {
        int(by_text["он открыл Discord"]["id"]): {
            "action": "drop",
            "importance": 0.0,
            "subject": "user",
            "reason": "состояние экрана",
        },
        int(by_text["он обещал прислать гайд"]["id"]): {
            "action": "keep",
            "importance": 0.85,
            "subject": "relationship",
            "reason": "обещание",
        },
    }
    report = apply_decisions(db, facts, decisions, tiers=TIERS)

    assert report["dropped"] == 1
    assert report["kept"] == 1
    assert report["rescaled"] == 1
    left = db.execute("SELECT text, importance, subject FROM facts").fetchall()
    assert [row["text"] for row in left] == ["он обещал прислать гайд"]
    assert left[0]["importance"] == 0.85
    assert left[0]["subject"] == "relationship"


def test_fact_below_the_forget_threshold_is_removed(db: sqlite3.Connection):
    """Ниже порога забывания память мусор не хранит."""
    store.add_fact(db, "он мельком упомянул погоду", subject="user", importance=0.7)
    facts = store.list_facts(db, limit=50)
    decisions = {
        int(facts[0]["id"]): {
            "action": "keep",
            "importance": 0.2,
            "subject": "user",
            "reason": "мелочь",
        }
    }
    apply_decisions(db, facts, decisions, tiers=TIERS)
    assert db.execute("SELECT COUNT(*) FROM facts").fetchone()[0] == 0


def test_retracted_fact_leaves_memory_but_stays_in_base(db: sqlite3.Connection):
    """Перекрытый факт живёт в базе, но в памяти его нет."""
    store.add_fact(db, "он любит пиво", subject="user", importance=0.8)
    fact_id = db.execute("SELECT id FROM facts").fetchone()["id"]

    assert store.retract_fact(db, fact_id) is True

    assert db.execute("SELECT COUNT(*) FROM facts").fetchone()[0] == 1
    assert db.execute("SELECT retracted FROM facts WHERE id = ?", (fact_id,)).fetchone()[
        "retracted"
    ] == 1
    assert store.list_facts(db, limit=10) == []


def test_purge_deletes_the_fact_forever(db: sqlite3.Connection):
    """Кнопка «удалить насовсем» стирает факт из базы."""
    store.add_fact(db, "он любит пиво", subject="user", importance=0.8)
    fact_id = db.execute("SELECT id FROM facts").fetchone()["id"]

    assert store.purge_fact(db, fact_id) is True

    assert db.execute("SELECT COUNT(*) FROM facts").fetchone()[0] == 0


def test_old_correction_notes_are_purged(db: sqlite3.Connection):
    """Старые пометки «перекрыт по запросу» убираются, факт остаётся перекрытым."""
    config = load_config(REPO_ROOT)
    store.add_fact(db, "он любит пиво", subject="user", importance=0.8)
    fact_id = db.execute("SELECT id FROM facts").fetchone()["id"]
    correction = store.add_fact(
        db, "факт «он любит пиво» перекрыт по запросу", subject="correction"
    )
    db.execute("UPDATE facts SET superseded_by = ? WHERE id = ?", (correction, fact_id))

    dreamer = Dreamer(config, db, router=None)
    removed = dreamer._purge_corrections()

    assert removed == 1
    assert db.execute("SELECT COUNT(*) FROM facts WHERE subject = 'correction'").fetchone()[
        0
    ] == 0
    row = db.execute("SELECT retracted FROM facts WHERE id = ?", (fact_id,)).fetchone()
    assert row["retracted"] == 1, "факт должен остаться перекрытым, а не вернуться в память"


# --- правка текста факта ----------------------------------------------------


def test_rewrite_may_drop_an_unsupported_part():
    """Правка без новых слов — можно: выдуманную деталь убрать."""
    original = "Рисует в Clip Studio Paint, открыл шесть PaintTool-ов с референсами"
    assert safe_rewrite(original, "Рисует в Clip Studio Paint") == "Рисует в Clip Studio Paint"


def test_rewrite_may_not_add_new_claims():
    """Новых слов в правке быть не должно: иначе модель допишет fact."""
    original = "Он любит пиво"
    assert safe_rewrite(original, "Он любит пиво и водку") == original


def test_rewrite_may_not_flip_negation():
    """«не» переворачивает смысл факта, его трогать нельзя."""
    original = "Он не любит пиво"
    assert safe_rewrite(original, "Он любит пиво") == original


def test_rewrite_may_not_add_numbers_or_names():
    """Числа и имена — часть утверждения, их нельзя вписать заново."""
    original = "Он играет в Tribes of the East"
    assert safe_rewrite(original, "Он играет в шесть Tribes of the East") == original
    assert safe_rewrite(original, "Он играет в Guild Wars") == original


def test_manual_rewrite_is_applied_as_is():
    """Ручная правка — решение человека, её не проверяем."""
    original = "Предложил завести ей твиттер-аккаунт на отдельную почту"
    decision = {"manual": True, "text": "Предложил завести ей твиттер-аккаунт"}
    assert final_text(original, decision) == "Предложил завести ей твиттер-аккаунт"


# --- дубли ------------------------------------------------------------------


def test_duplicate_group_keeps_the_more_important_fact():
    """Из группы остаётся самый важный, а не тот, кого выбрала модель."""
    facts = [
        {"id": 1, "text": "любит пиво", "importance": 0.4},
        {"id": 2, "text": "любит пиво и рыбу", "importance": 0.8},
    ]
    groups = reconcile_duplicates(facts, {}, [(1, [2])])
    assert groups == [(2, [1])]


def test_duplicate_group_does_not_lose_both_facts(db: sqlite3.Connection):
    """Если хранителя собираются удалить, второй факт остаётся: знание не теряется."""
    store.add_fact(db, "любит пиво", subject="user", importance=0.8)
    store.add_fact(db, "любит пиво и рыбу", subject="user", importance=0.4)
    facts = store.list_facts(db, limit=10)
    by_text = {fact["text"]: fact for fact in facts}
    decisions = {
        int(by_text["любит пиво"]["id"]): {"action": "drop", "reason": "выдумано"}
    }
    groups = reconcile_duplicates(facts, decisions, [(int(by_text["любит пиво"]["id"]), [int(by_text["любит пиво и рыбу"]["id"])])])
    assert groups == [], "второй факт не должен уходить в дубль"

    apply_decisions(db, facts, decisions, duplicates=groups, tiers=TIERS)
    left = [row["text"] for row in db.execute("SELECT text FROM facts").fetchall()]
    assert left == ["любит пиво и рыбу"]


def test_human_keeper_is_not_overruled_by_importance():
    """Если хранителя задал человек, его выбор не обсуждается."""
    facts = [
        {"id": 1, "text": "любит пиво", "importance": 0.8},
        {"id": 2, "text": "любит пиво и рыбу", "importance": 0.4},
    ]
    groups = reconcile_duplicates(facts, {}, [(2, [1])], strict=True)
    assert groups == [(2, [1])]
