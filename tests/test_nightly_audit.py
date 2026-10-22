"""Ночная уборка памяти: дубли и факты без свидетельств."""

from __future__ import annotations

from pathlib import Path

from companion.db.db import connect, init_db
from companion.memory.audit import nightly_pass
from companion.memory.store import add_fact, list_facts, retract_fact


def _user_message(conn, text: str) -> None:
    conn.execute(
        "INSERT INTO messages(ts, role, channel, chat_id, text) "
        "VALUES (datetime('now'), 'user', 'web', 'local', ?)",
        (text,),
    )
    conn.commit()


def test_a_grounded_fact_survives_the_night(tmp_path: Path):
    """Подтверждённый его словами факт остаётся в памяти."""
    conn = connect(tmp_path / "n.db")
    init_db(conn)
    _user_message(conn, "Я играю в Heroes of Might and Magic V")
    fact_id = add_fact(conn, "Играет в Heroes of Might and Magic V", subject="user")
    report = nightly_pass(conn, list_facts(conn, limit=50))
    assert report["ungrounded"] == 0
    row = conn.execute("SELECT retracted FROM facts WHERE id = ?", (fact_id,)).fetchone()
    assert row["retracted"] == 0
    conn.close()


def test_a_fact_only_from_her_words_leaves_the_memory(tmp_path: Path):
    """Её собственное слово — не свидетельство: такой факт уходит из памяти."""
    conn = connect(tmp_path / "n.db")
    init_db(conn)
    conn.execute(
        "INSERT INTO messages(ts, role, channel, chat_id, text) "
        "VALUES (datetime('now'), 'her', 'web', 'local', 'Он наверняка играет в Heroes')"
    )
    conn.commit()
    fact_id = add_fact(conn, "Играет в Heroes of Might and Magic V", subject="user")
    report = nightly_pass(conn, list_facts(conn, limit=50))
    assert report["ungrounded"] == 1
    assert fact_id in report["ungrounded_ids"]
    row = conn.execute("SELECT retracted FROM facts WHERE id = ?", (fact_id,)).fetchone()
    assert row["retracted"] == 1
    conn.close()


def test_duplicates_are_merged_at_night(tmp_path: Path):
    """Одно и то же, сказанное разными словами, сливается в один факт."""
    conn = connect(tmp_path / "n.db")
    init_db(conn)
    _user_message(conn, "Он рисует в Clip Studio Paint")
    add_fact(conn, "Рисует в Clip Studio Paint", subject="user")
    add_fact(conn, "Он рисует в Clip Studio Paint", subject="user")
    report = nightly_pass(conn, list_facts(conn, limit=50))
    assert report["duplicates"] >= 1
    left = conn.execute("SELECT COUNT(*) AS c FROM facts WHERE retracted = 0").fetchone()["c"]
    assert left == 1
    conn.close()


def test_a_fact_retracted_by_a_person_stays_retracted(tmp_path: Path):
    """Перекрыто человеком — не возвращается ночной уборкой.

    Человек решил, что факт неправда: даже если слова нашлись, спорить с ним
    за его память нельзя. Раньше возврат был общий, и его решение отменялось
    само собой.
    """
    conn = connect(tmp_path / "n.db")
    init_db(conn)
    fact_id = add_fact(conn, "Играет в Heroes of Might and Magic V", subject="user")
    retract_fact(conn, fact_id)
    _user_message(conn, "Я играю в Heroes of Might and Magic V")
    report = nightly_pass(conn, list_facts(conn, limit=50))
    assert report["restored"] == 0
    row = conn.execute("SELECT retracted FROM facts WHERE id = ?", (fact_id,)).fetchone()
    assert row["retracted"] == 1
    conn.close()


def test_a_retracted_fact_comes_back_when_it_is_confirmed(tmp_path: Path):
    """Перекрытие обратимо: подтвердился факт — вернулся в память.

    Раньше факт проверялся один раз и навсегда оставался в тени: он больше не
    попадал ни в промпт, ни в проверку, и правда о нём терялась навсегда.
    """
    conn = connect(tmp_path / "n.db")
    init_db(conn)
    fact_id = add_fact(conn, "Играет в Heroes of Might and Magic V", subject="user")
    nightly_pass(conn, list_facts(conn, limit=50))
    row = conn.execute("SELECT retracted FROM facts WHERE id = ?", (fact_id,)).fetchone()
    assert row["retracted"] == 1

    # Он это сказал — и факт вернулся.
    _user_message(conn, "Я играю в Heroes of Might and Magic V")
    report = nightly_pass(conn, list_facts(conn, limit=50))
    assert report["restored"] >= 1
    row = conn.execute("SELECT retracted FROM facts WHERE id = ?", (fact_id,)).fetchone()
    assert row["retracted"] == 0
    conn.close()


def test_a_pinned_fact_is_not_retracted_at_night(tmp_path: Path):
    """Закреплённое человеком не перекрывается ночной уборкой."""
    conn = connect(tmp_path / "n.db")
    init_db(conn)
    fact_id = add_fact(conn, "Факт без свидетельств", subject="user", pinned=True)
    report = nightly_pass(conn, list_facts(conn, limit=50))
    assert fact_id not in report["ungrounded_ids"]
    row = conn.execute("SELECT retracted FROM facts WHERE id = ?", (fact_id,)).fetchone()
    assert row["retracted"] == 0
    conn.close()


def test_a_fact_of_common_words_can_still_be_confirmed(tmp_path: Path):
    """Факт из обычных слов — тоже факт: он не обязан набирать редкие слова.

    Порог свидетельства был один для всех, и «любит романтику» не набирал
    его никогда: оба слова частые, и правдивый факт уходил из памяти.
    """
    conn = connect(tmp_path / "n.db")
    init_db(conn)
    _user_message(conn, "Я люблю романтику")
    fact_id = add_fact(conn, "Любит романтику", subject="user")
    report = nightly_pass(conn, list_facts(conn, limit=50))
    assert fact_id not in report["ungrounded_ids"]
    conn.close()


def test_the_subject_of_a_fact_is_always_known(tmp_path: Path):
    """«Кто» у факта — из известных значений: никаких «другой ИИ-агент»."""
    conn = connect(tmp_path / "n.db")
    init_db(conn)
    fact_id = add_fact(conn, "У него играет другой агент", subject="другой ИИ-агент")
    row = conn.execute("SELECT subject FROM facts WHERE id = ?", (fact_id,)).fetchone()
    assert row["subject"] == "user"
    conn.close()
