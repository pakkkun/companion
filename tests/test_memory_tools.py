"""Проверки памяти, инструментов и разбора вызовов."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest

from companion.config import load_config
from companion.core.persona import load_persona, persona_summary
from companion.core.prompt_builder import ContextBundle
from companion.db.db import connect, init_db
from companion.dialogue import MAX_TOOL_ROUNDS, Dialogue
from companion.emotions.core import EmotionState
from companion.emotions.expression import anti_repeat, compute_delay, limit_length
from companion.memory import store
from companion.memory.retrieve import retrieve
from companion.tools.builtin import register_all
from companion.tools.gateway import ToolGateway
from companion.tools.registry import Registry, Tool, validate_args

REPO_ROOT = load_config().root


@pytest.fixture()
def db(tmp_path):
    conn = connect(tmp_path / "t.db")
    init_db(conn)
    yield conn
    conn.close()


# --- память ----------------------------------------------------------------


def test_save_and_retrieve_recent(db: sqlite3.Connection):
    store.save_message(
        db, channel="web", chat_id="local", role="user", text="я люблю крестики-нолики"
    )
    store.save_message(db, channel="web", chat_id="local", role="her", text="я тоже")
    rows = store.recent_messages(db, "web", "local", limit=10)
    assert len(rows) == 2
    assert rows[-1]["role"] == "her"


def test_fts_search_finds_message(db: sqlite3.Connection):
    store.save_message(db, channel="web", chat_id="local", role="user", text="завтра иду в шахматы")
    found = retrieve(db, "шахматы", limit=5)
    assert any("шахматы" in fragment.text for fragment in found)


def test_pinned_facts_always_present(db: sqlite3.Connection):
    store.add_fact(db, "его зовут Саша", subject="user", pinned=True)
    found = retrieve(db, "что он любит", limit=5)
    assert any("Саша" in fragment.text for fragment in found)


def test_importance_is_higher_for_significant(db: sqlite3.Connection):
    low = store.estimate_importance("ок", "user")
    high = store.estimate_importance("я боюсь темноты, помни это всегда", "user")
    assert high > low


def test_facts_are_channel_safe(db: sqlite3.Connection):
    """Личные переписки не подмешиваются в другие каналы."""
    store.save_message(db, channel="telegram", chat_id="42", role="user", text="мой пароль 12345")
    found = retrieve(db, "пароль", limit=5, channel="web", chat_id="local")
    assert all("12345" not in fragment.text for fragment in found)


def test_absence_counts_all_channels(db: sqlite3.Connection):
    """Он пишет в панели — значит, он не «отсутствует» и в беседе Discord.

    Иначе она верит, что его нет рядом, хотя человек только что писал.
    """
    from datetime import datetime, timedelta

    old = (datetime.now() - timedelta(hours=3)).isoformat(timespec="seconds")
    store.save_message(db, channel="discord", chat_id="100", role="user", text="давно")
    db.execute("UPDATE messages SET ts = ? WHERE channel = 'discord'", (old,))
    store.save_message(db, channel="web", chat_id="local", role="user", text="я тут")

    dialogue = Dialogue(load_config(REPO_ROOT), db, _ToolObsessedRouter())
    assert dialogue._absence_seconds("discord", "100") < 120

    state = EmotionState(label="спокойно")
    bundle = dialogue.build_context("discord", "100", state, "привет")
    assert bundle.absence == ""


# --- инструменты -----------------------------------------------------------


def make_gateway(conn: sqlite3.Connection) -> ToolGateway:
    cfg = load_config(REPO_ROOT)
    registry = register_all(Registry())
    return ToolGateway(registry, cfg.tool_policy, conn)


async def test_builtin_tool_runs(db: sqlite3.Connection):
    gateway = make_gateway(db)
    result = await gateway.execute("clock.now", {})
    assert result.ok is True
    assert "time" in result.value


async def test_remember_and_recall(db: sqlite3.Connection):
    gateway = make_gateway(db)
    await gateway.execute("memory.remember", {"text": "он любит тишину по утрам"}, channel="web")
    result = await gateway.execute("memory.recall", {"query": "тишина"}, channel="web")
    assert result.ok is True
    assert any("тишину" in item["text"] for item in result.value)


async def test_destructive_tool_requires_approval(db: sqlite3.Connection):
    gateway = make_gateway(db)
    registry = gateway.registry
    registry.register(
        Tool(
            name="fs.delete",
            description="удалить файл",
            schema={
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
            handler=lambda **_: None,
            policy="destructive",
        )
    )
    result = await gateway.execute(
        "fs.delete", {"path": "C:/Windows/System32/x.dll"}, channel="web"
    )
    assert result.ok is False
    assert result.needs_approval is True or "запрещён" in result.reason


async def test_empty_sandbox_blocks_file_access(db: sqlite3.Connection):
    gateway = make_gateway(db)
    allowed, reason = gateway.check_path("C:/Users/zer0puck/notes.txt")
    assert allowed is False
    assert reason


def test_validate_args_reports_missing():
    tool = Tool(
        name="x",
        description="",
        schema={"type": "object", "properties": {"a": {"type": "string"}}, "required": ["a"]},
        handler=None,
    )
    assert "обязательных" in validate_args(tool, {})
    assert validate_args(tool, {"a": "ok"}) == ""


def test_tool_audit_is_empty_before_any_call(db: sqlite3.Connection):
    """Проверяем, что аудит не пишется сам собой: только реальные вызовы."""
    rows = db.execute("SELECT COUNT(*) AS c FROM tool_audit").fetchone()
    assert rows["c"] == 0


# --- разбор вызовов --------------------------------------------------------


def test_parse_tool_call_from_json():
    call = Dialogue.parse_tool_call('{"tool": "clock.now", "args": {}}')
    assert call == ("clock.now", {})


def test_parse_tool_call_ignores_plain_text():
    assert Dialogue.parse_tool_call("просто ответ, без json") is None
    assert Dialogue.parse_tool_call('{"не": "инструмент"}') is None


def test_parse_tool_call_in_a_foreign_format():
    """Модель иногда отвечает в чужом формате — вызов всё равно должен найтись."""
    call = Dialogue.parse_tool_call(
        'мусор {"name": "discord.send_file", "arguments": {"path": "a.png"}} конец'
    )
    assert call == ("discord.send_file", {"path": "a.png"})


def test_parse_tool_call_takes_the_first_real_call():
    """Чужой JSON в ответе не должен съедать наш вызов инструмента."""
    call = Dialogue.parse_tool_call('{"note": "просто слова"} {"tool": "clock.now", "args": {}}')
    assert call == ("clock.now", {})


# --- выражение -------------------------------------------------------------


def test_delay_grows_with_input():
    cfg = load_config(REPO_ROOT)
    state = EmotionState(label="спокойно", arousal=0.0)
    short = compute_delay(state, "привет", cfg.latency)
    long = compute_delay(state, "очень длинное сообщение " * 40, cfg.latency)
    assert long > short


def test_grudge_answers_slower():
    cfg = load_config(REPO_ROOT)
    fast = compute_delay(EmotionState(label="радость", arousal=0.5), "ок", cfg.latency)
    slow = compute_delay(EmotionState(label="обида", arousal=0.1), "ок", cfg.latency)
    assert slow > fast


def test_anti_repeat_trims_overused_tail():
    recent = ["ну ладно, я поняла"] * 8
    cleaned = anti_repeat("ну ладно, я поняла", recent)
    assert len(cleaned) < len("ну ладно, я поняла")


def test_empty_diary_forbids_inventing_a_day():
    """Пустой дневник должен читаться как запрет, а не как приглашение придумать."""
    bundle = ContextBundle(diary=[], episodes=[])
    text = bundle.as_text()
    assert "дневник пока пуст" in text
    assert "ничем" in text


def test_diary_and_episodes_reach_the_prompt():
    """Она обязана помнить, чем занималась сама, иначе биография — выдумка."""
    bundle = ContextBundle(
        diary=["2026-10: - проиграла партию"],
        episodes=["2026-10-18: День: 12 реплик, 4 моих дел."],
    )
    text = bundle.as_text()
    assert "проиграла партию" in text
    assert "2026-10-18" in text
    assert bundle.to_dict()["diary"] == ["2026-10: - проиграла партию"]


def test_recent_notes_reads_the_diary_files(tmp_path, monkeypatch):
    import companion.config as config_mod
    from companion.autonomy import activities

    monkeypatch.setattr(config_mod, "load_config", lambda *a, **k: _Cfg(tmp_path))
    assert activities.recent_notes() == []

    notes = tmp_path / "notes"
    notes.mkdir()
    (notes / "2026-10.md").write_text(
        "## 19.10 12:00\n- сыграла партию\n- прочитала новости\n", encoding="utf-8"
    )
    found = activities.recent_notes(lines=2)
    assert found == ["2026-10: прочитала новости", "2026-10: сыграла партию"]


class _Cfg:
    """Минимальный конфиг для чтения дневника: нужен только путь к данным."""

    def __init__(self, root: Path) -> None:
        self.paths = SimpleNamespace(data_dir=root, root=root)


def test_limit_length_caps_sentences():
    text = "раз. два. три. четыре. пять. шесть. семь."
    assert len(limit_length(text, EmotionState(label="раздражение"))) < len(text)


def test_unavailable_model_is_reported_honestly():
    """Правда вместо выдумки: без модели она не сочиняет реплику."""
    from companion.llm.client import LLMUnavailable

    quota = Dialogue._unavailable_text(LLMUnavailable("minimax-m3.1-flash-free: provider.quota: Rate limit"))
    assert "лимит" in quota
    assert Dialogue._unavailable_text(TimeoutError("timed out")) != quota


class _StubRouter:
    """Общее для заглушек роутера: диалог спрашивает, как быстро отвечала модель."""

    def last_call(self, role: str) -> tuple[float, bool] | None:
        return None


class _ToolObsessedRouter(_StubRouter):
    """Модель, которая вместо ответа только и делает, что просит инструменты."""

    def __init__(self) -> None:
        self.calls = 0
        # Круги, на которых она просила инструмент: их должно быть конечное число.
        self.tool_calls = 0
        # Размышление — отдельный вызов модели, к кругам инструментов он не относится.
        self.thinking_calls = 0

    def chain(self, *args, **kwargs):
        return []

    def in_slow_lane(self, threshold_ms: int) -> bool:
        return False

    async def stream(self, *args, **kwargs):
        self.calls += 1
        self.tool_calls += 1
        yield '{"tool": "clock.now", "args": {}}'

    async def structured(self, role: str, *args, **kwargs):
        if role == "thinking":
            self.thinking_calls += 1
            return {"thought": "опять инструменты", "verdict": "answer", "place": ""}
        self.calls += 1
        return {"label": "спокойно", "deltas": [0, 0, 0], "significance": 0.2, "reason": ""}


async def test_tool_call_never_reaches_the_user(db: sqlite3.Connection):
    """Служебный JSON — это не реплика. Пользователь его видеть не должен."""
    router = _ToolObsessedRouter()
    dialogue = Dialogue(load_config(REPO_ROOT), db, router)
    dialogue.gateway = make_gateway(db)

    await dialogue.handle("web", "local", "скажи который час")

    said = [row["text"] for row in store.recent_messages(db, "web", "local", limit=10) if row["role"] == "her"]
    assert said
    assert all("{" not in text for text in said), f"в реплику попал служебный JSON: {said}"
    assert router.tool_calls <= MAX_TOOL_ROUNDS + 1, "она не должна бесконечно просить инструменты"
    assert router.thinking_calls <= 1, "мысль перед ответом — одна, а не по кругу"


class _LateTalkerRouter(_StubRouter):
    """Модель, которая просит инструменты до последнего, но слова сказать может."""

    def __init__(self) -> None:
        self.calls = 0
        self.thinking_calls = 0

    def chain(self, *args, **kwargs):
        return []

    def in_slow_lane(self, threshold_ms: int) -> bool:
        return False

    async def stream(self, *args, **kwargs):
        self.calls += 1
        if self.calls <= MAX_TOOL_ROUNDS:
            yield '{"tool": "clock.now", "args": {}}'
        else:
            yield "Посмотрела, вот что там было."

    async def structured(self, role: str, *args, **kwargs):
        if role == "thinking":
            self.thinking_calls += 1
            return {"thought": "посмотрю", "verdict": "answer", "place": ""}
        self.calls += 1
        return {"label": "спокойно", "deltas": [0, 0, 0], "significance": 0.2, "reason": ""}


async def test_she_speaks_after_the_last_tool(db: sqlite3.Connection):
    """Круги кончились на инструментах — она всё равно отвечает словами.

    Раньше в этом случае человек получал «я так и не смогла это сказать
    словами»: она сделала всё, что просили, и промолчала.
    """
    router = _LateTalkerRouter()
    dialogue = Dialogue(load_config(REPO_ROOT), db, router)
    dialogue.gateway = make_gateway(db)

    await dialogue.handle("web", "local", "проверь твиттер")

    said = [row["text"] for row in store.recent_messages(db, "web", "local", limit=10) if row["role"] == "her"]
    assert said
    assert "не смогла это сказать словами" not in said[-1]
    assert "Посмотрела" in said[-1]


async def test_game_move_is_not_applied_twice(db: sqlite3.Connection):
    """Ход считает код. Если модель ещё раз попросит games.play — второй крестик
    на доске был бы подменой, а партия поехала бы не туда."""
    from companion.tools import games

    class MoveRouter(_StubRouter):
        def chain(self, *args, **kwargs):
            return []

        def in_slow_lane(self, threshold_ms: int) -> bool:
            return False

        async def stream(self, *args, **kwargs):
            yield '{"tool": "games.play", "args": {"game": "tic_tac_toe", "move": 5}}'

        async def structured(self, *args, **kwargs):
            return {"label": "интерес", "deltas": [0.1, 0.2, 0.0], "significance": 0.3, "reason": "игра"}

    games.start(db, "local")
    dialogue = Dialogue(load_config(REPO_ROOT), db, MoveRouter())
    dialogue.gateway = make_gateway(db)

    await dialogue.handle("web", "local", "ставлю 5")

    state = games.load(db, "local")
    assert state.board.count(games.HE) == 1, "его ход должен быть ровно один"
    assert state.board.count(games.SHE) == 1, "она отвечает один раз"


async def test_honest_refusal_stays_in_history(db: sqlite3.Connection):
    """Сказала «молчу» — значит, это тоже её реплика и она её помнит.

    Иначе на следующем ходе она снова «впервые» сообщает, что модели нет.
    """
    from companion.llm.client import LLMUnavailable

    class DeadRouter(_StubRouter):
        def chain(self, *args, **kwargs):
            return []

        def in_slow_lane(self, threshold_ms: int) -> bool:
            return False

        async def stream(self, *args, **kwargs):
            raise LLMUnavailable("zen-minimax: provider.quota: limit reached")
            yield  # pragma: no cover - генератор ради сигнатуры

        async def structured(self, *args, **kwargs):
            raise LLMUnavailable("zen-minimax: provider.quota: limit reached")

    dialogue = Dialogue(load_config(REPO_ROOT), db, DeadRouter())
    await dialogue.handle("web", "local", "привет")

    rows = store.recent_messages(db, "web", "local", limit=10)
    said = [row["text"] for row in rows if row["role"] == "her"]
    assert said, "честный отказ должен остаться в истории"
    assert any("молч" in text or "лимит" in text for text in said)


# --- личность --------------------------------------------------------------


def test_persona_loads_from_files():
    cfg = load_config(REPO_ROOT)
    persona = load_persona(cfg)
    assert persona.instructions  # инструкции прочитались
    assert persona.examples  # банк реплик не пуст
    summary = persona_summary(persona)
    assert summary["character_filled"] is True  # характер заполнен, а не заготовка
    assert "______" not in persona.character


def test_character_requires_feminine_self_reference():
    """Женский род о себе — не просьба, а часть личности: проверяем файлами."""
    cfg = load_config(REPO_ROOT)
    persona = load_persona(cfg)
    text = f"{persona.instructions}\n{persona.character}".lower()
    assert "женском роде" in text


def test_examples_block_is_rendered():
    cfg = load_config(REPO_ROOT)
    block = load_persona(cfg).examples_block(limit=3)
    assert "Примеры" in block
    assert block.count("—") == 3


def test_persona_reloads_when_prompt_file_changes(tmp_path, db: sqlite3.Connection):
    """Правка промпта вступает в силу сама, без перезапуска сервиса.

    Иначе «подправил характер, а она всё та же» — правка вслепую.
    """
    from dataclasses import replace

    prompts = tmp_path / "prompts"
    (prompts / "characters").mkdir(parents=True)
    character = prompts / "characters" / "main.md"
    character.write_text("### Кто ты\nТы — Зера.\n", encoding="utf-8")

    cfg = load_config(REPO_ROOT)
    cfg = replace(cfg, paths=replace(cfg.paths, prompts_dir=prompts))
    dialogue = Dialogue(cfg, db, _ToolObsessedRouter())
    assert "Ты — Зера." in dialogue.system_prompt

    character.write_text("### Кто ты\nТы — Зера, и теперь она другая.\n", encoding="utf-8")
    dialogue.build_context("web", "local", EmotionState(label="спокойно"), "привет")
    assert "теперь она другая" in dialogue.system_prompt


_ = json  # используется в тестах памяти выше


# --- правка памяти ----------------------------------------------------------


@pytest.mark.asyncio()
async def test_memory_retract_supersedes_without_deleting(db: sqlite3.Connection):
    """Перекрытый факт исчезает из памяти, но строка остаётся — правка, а не удаление."""
    gateway = make_gateway(db)
    await gateway.execute("memory.remember", {"text": "у него была кошка"}, channel="web")
    fact_id = db.execute("SELECT id FROM facts WHERE text LIKE '%кошка%'").fetchone()["id"]

    result = await gateway.execute(
        "memory.retract", {"fact_id": fact_id, "reason": "тестовые данные"}, channel="web"
    )

    assert result.value["ok"] is True
    row = db.execute(
        "SELECT superseded_by, retracted FROM facts WHERE id = ?", (fact_id,)
    ).fetchone()
    assert row["retracted"] == 1, "факт должен быть помечен перекрытым"
    assert db.execute("SELECT COUNT(*) AS c FROM facts WHERE id = ?", (fact_id,)).fetchone()["c"] == 1
    facts_found = [f for f in retrieve(db, "кошка", limit=5) if f.kind == "fact"]
    assert not facts_found, "перекрытый факт не должен попадать в память"
    assert db.execute(
        "SELECT COUNT(*) AS c FROM facts WHERE subject = 'correction'"
    ).fetchone()["c"] == 0, "пометки о перекрытии больше не копятся"


@pytest.mark.asyncio()
async def test_memory_retract_refuses_pinned(db: sqlite3.Connection):
    """Закреплённый факт — опора личности, её самодеятельность тут опасна."""
    store.add_fact(db, "он мой человек", subject="user", pinned=True)
    fact_id = db.execute("SELECT id FROM facts WHERE text LIKE '%человек%'").fetchone()["id"]
    gateway = make_gateway(db)

    result = await gateway.execute("memory.retract", {"fact_id": fact_id}, channel="web")

    assert result.value["ok"] is False
    assert "закрепл" in result.value["error"]
    row = db.execute(
        "SELECT superseded_by, retracted FROM facts WHERE id = ?", (fact_id,)
    ).fetchone()
    assert row["superseded_by"] is None
    assert row["retracted"] == 0


@pytest.mark.asyncio()
async def test_retract_is_an_emotional_event(db: sqlite3.Connection):
    """Узнать, что её память держалась за ложное, — событие: стыд и облегчение."""
    from companion.emotions.core import EmotionCore

    store.add_fact(db, "он работает в офисе", subject="user")
    fact_id = db.execute("SELECT id FROM facts WHERE text LIKE '%офис%'").fetchone()["id"]

    class RetractRouter(_StubRouter):
        def __init__(self) -> None:
            self.calls = 0

        def chain(self, *args, **kwargs):
            return []

        def in_slow_lane(self, threshold_ms: int) -> bool:
            return False

        async def stream(self, *args, **kwargs):
            self.calls += 1
            if self.calls == 1:
                yield json.dumps(
                    {
                        "tool": "memory.retract",
                        "args": {"fact_id": fact_id, "reason": "это были тестовые данные"},
                    },
                    ensure_ascii=False,
                )
            else:
                yield "перекрыла. немного стыдно, что помнила неправду"

        async def structured(self, *args, **kwargs):
            return {"label": "спокойно", "deltas": [0, 0, 0], "significance": 0.2, "reason": ""}

    dialogue = Dialogue(load_config(REPO_ROOT), db, RetractRouter())
    dialogue.gateway = make_gateway(db)
    await dialogue.handle("web", "local", "этот факт был ложным, перекрой его")

    state = EmotionCore(load_config(REPO_ROOT).emotions).load(db)
    assert state.label == "стыд", "перекрытие ложного должно её задеть"
    assert "ложный" in state.reason or "неправд" in state.reason
    row = db.execute(
        "SELECT superseded_by, retracted FROM facts WHERE id = ?", (fact_id,)
    ).fetchone()
    assert row["retracted"] == 1, "факт перекрыт настоящим инструментом"
