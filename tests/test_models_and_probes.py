"""Живые модели, пробы дважды в сутки и «чья модель это сказала».

Здесь проверяется то, что нельзя увидеть глазами: что в ролях нет мёртвых
моделей, что отстранённая модель возвращается после следующей проверки и что
реплика помнит, чьим голосом она сказана.
"""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from companion.config import load_config
from companion.db.db import connect, init_db
from companion.dialogue import Dialogue
from companion.llm.client import LLMError
from companion.llm.router import ProbeResult, Router

REPO_ROOT = Path(__file__).resolve().parents[1]

# Модели, которые ушли из апстрима или недоступны: в цепочках их быть не должно.
# Последние три описаны в models.yaml, но на шлюзе выключены (400
# model_not_enabled): роль, которая на них рассчитывает, кончается фразой
# «модель недоступна». Когда владелец шлюза их включит, их убирают отсюда.
DEAD_ALIASES = {
    "zen-minimax",
    "zen-glm",
    "zen-deepseek",
    "minimax-m3.1-flash",
    "deepseek-v4.1-flash",
    "glm-5.3-flash",
    "gemini-flash",
    "groq-fast",
    "llm-ultra",
    "llm-bolt",
    "llm-vl-fast",
}


@pytest.fixture()
def cfg():
    return load_config(REPO_ROOT)


@pytest.fixture()
def db(tmp_path):
    conn = connect(tmp_path / "models.db")
    init_db(conn)
    yield conn
    conn.close()


@pytest.fixture()
def dialogue(cfg, db):
    return Dialogue(cfg, db, Router(cfg))


# --- роли -------------------------------------------------------------------


def test_roles_reference_only_described_models(cfg):
    """Каждое имя в роли описано: иначе модель молча выпадает из каскада."""
    router = Router(cfg)
    for role, spec in cfg.role_models().items():
        for alias in [spec.get("primary"), *(spec.get("fallbacks") or [])]:
            if not alias:
                continue
            assert router.spec_for(alias), f"Роль '{role}': модель '{alias}' не описана"


def test_roles_do_not_name_dead_models(cfg):
    """Мёртвая модель в цепочке — это лишняя попытка и задержка на каждом ходу."""
    for role, spec in cfg.role_models().items():
        chain = [spec.get("primary"), *(spec.get("fallbacks") or [])]
        dead = DEAD_ALIASES.intersection(a for a in chain if a)
        assert not dead, f"Роль '{role}' зовёт мёртвые модели: {sorted(dead)}"


async def test_complete_uses_the_timeout_of_the_actual_fallback_model(cfg, monkeypatch):
    """Общий поводок роли не должен обрезать холодный локальный старт."""
    captured = {}

    class LocalClient:
        requests = 0

        async def complete(self, messages, params=None):
            return "готово"

    def factory(spec, key, timeout):
        if spec.alias != "local-dialog":
            raise LLMError("внешний ключ отсутствует")
        captured["alias"] = spec.alias
        captured["timeout"] = timeout
        return LocalClient()

    monkeypatch.setattr("companion.llm.router.build_client", factory)
    result = await Router(cfg).complete("dialog", [{"role": "user", "content": "привет"}])
    assert result == "готово"
    assert captured["alias"] == "local-dialog"
    assert captured["timeout"] == cfg.role_models()["dialog"]["timeouts_ms"]["local-dialog"]


def test_the_probe_leash_fits_a_thinking_model(cfg):
    """Проба не должна рубить живую модель на коротком поводке.

    На 20 с reasoning-модель не успевала вернуть JSON и попадала в
    «отстранённые»: в логах каждый ход начинался с «все модели отстранены
    пробами», хотя модель отвечала.
    """
    probe = cfg.models.get("probe") or {}
    assert int(probe.get("timeout_ms", 0)) >= 30000


def test_dialog_goes_straight_to_the_gateway(cfg):
    """Диалог идёт по HTTP в шлюз, а не через локальный CLI-агент.

    Раньше CLI отвечал своим голосом, а не её: «у меня нет screen.capture»
    и рабочий стол вместо ответа. Лучше честно промолчать, чем сказать это
    её голосом.
    """
    dialog = cfg.role_models()["dialog"]
    assert dialog["primary"] == "llm-minimax"
    # Запас — модель, которую шлюз реально отдаёт: выключенный llm-ultra
    # превращал любой сбой minimax в «модель недоступна».
    assert dialog["fallbacks"][0] == "llm-vl"
    router = Router(cfg)
    for alias in [dialog["primary"], *dialog["fallbacks"]]:
        assert router.spec_for(alias).transport == "http"


def test_dialog_does_not_wait_a_minute_for_the_first_word(cfg):
    """Пауза до первого слова — это пауза, которую человек видит своими глазами.

    23.10 модель молчала все 90 секунд, и ответ пришёл только от третьей.
    """
    dialog = cfg.role_models()["dialog"]
    assert dialog["first_chunk_timeout_ms"] <= 25000
    assert dialog["first_chunk_timeout_ms"] < dialog["timeout_ms"]


def test_dialog_wait_for_a_thinking_model_is_longer_but_bounded(cfg):
    """Размышления в потоке — не молчание, но и ждать их вечно нельзя.

    На откровенной реплике minimax отдаёт первый текст через 68–74 с. На
    поводке в 25 с такой ход уходил к запасной модели: ответ слабее и
    приходит позже. Размышления считаются жизнью, значит поводок для них
    свой — и он короче общего таймаута хода.
    """
    dialog = cfg.role_models()["dialog"]
    thinking = int(dialog["first_chunk_thinking_ms"])
    assert thinking >= 60000
    assert thinking < int(dialog["timeout_ms"])
    assert thinking > int(dialog["first_chunk_timeout_ms"])


def test_free_roles_do_not_use_paid_models(cfg):
    """Бюджет «$0» держится конфигом: платная модель только там, где разрешена."""
    router = Router(cfg)
    for role, spec in cfg.role_models().items():
        if spec.get("allow_cost"):
            continue
        for alias in [spec.get("primary"), *(spec.get("fallbacks") or [])]:
            if alias:
                assert not router.spec_for(alias).cost_hint, (
                    f"Роль '{role}' без allow_cost зовёт платную '{alias}'"
                )


# --- пробы ------------------------------------------------------------------


def test_failed_probe_benches_model_until_next_check(cfg):
    """Провал отстраняет модель, но не навсегда: через 12 часов она снова в строю."""
    router = Router(cfg)
    now = datetime.now(UTC)

    # Час назад модель не ответила — вердикт ещё свежий, из цепочки её убираем.
    router.probes["llm-minimax"] = ProbeResult(
        ok=False, probed_at=(now - timedelta(hours=1)).isoformat(timespec="seconds")
    )
    aliases = [spec.alias for spec in router.chain("dialog", personal=True)]
    assert "llm-minimax" not in aliases

    # Тринадцать часов назад — вердикт устарел, модель снова пробуют первой.
    router.probes["llm-minimax"] = ProbeResult(
        ok=False, probed_at=(now - timedelta(hours=13)).isoformat(timespec="seconds")
    )
    aliases = [spec.alias for spec in router.chain("dialog", personal=True)]
    assert aliases[0] == "llm-minimax"


def test_a_json_only_failure_does_not_silence_the_voice(cfg):
    """Модель, провалившая JSON, остаётся в диалоге: говорить она умеет.

    minmax провалила только JSON — и отстранение от диалога из-за этого
    оставило бы её без запасного голоса.
    """
    router = Router(cfg)
    now = datetime.now(UTC).isoformat(timespec="seconds")
    router.probes["llm-minimax"] = ProbeResult(
        ok=False,
        probed_at=now,
        details={
            "model_id": router.spec_for("llm-minimax").id,
            "stream": {"ok": True},
            "tool_plan": {"ok": True},
            "json_schema": {"ok": False},
        },
    )
    assert "llm-minimax" in [s.alias for s in router.chain("dialog", personal=True)]
    # А на оценку эмоций, где нужен JSON, она не годится.
    assert "llm-minimax" not in [s.alias for s in router.chain("appraisal", personal=True)]


def test_a_dead_stream_benches_the_model_everywhere(cfg):
    """Если модель не говорит, никакая роль её не спасёт."""
    router = Router(cfg)
    now = datetime.now(UTC).isoformat(timespec="seconds")
    router.probes["llm-minimax"] = ProbeResult(
        ok=False,
        probed_at=now,
        details={
            "model_id": router.spec_for("llm-minimax").id,
            "stream": {"ok": False},
            "tool_plan": {"ok": False},
            "json_schema": {"ok": False},
        },
    )
    for role in ("dialog", "appraisal", "thinking", "vision", "vision_watch"):
        assert "llm-minimax" not in [
            s.alias for s in router.chain(role, personal=True)
        ], role


def test_good_probe_does_not_drop_model(cfg):
    """Прошедшая пробу модель остаётся на своём месте, сколько бы времени ни прошло."""
    router = Router(cfg)
    router.probes["llm-minimax"] = ProbeResult(ok=True, probed_at="2020-01-01T00:00:00+00:00")
    assert router.chain("dialog", personal=True)[0].alias == "llm-minimax"


def test_probe_stops_early_when_stream_is_dead(cfg, monkeypatch):
    """Если модель не говорит, JSON- и инструментные проверки уже не нужны.

    Без этого одна мёртвая модель держала ночную проверку минутами, и живые
    ждали своей очереди.
    """
    from companion.llm import probe

    async def reachable(client):
        return True, 120.0

    async def stream_dead(client, max_tokens=600):
        return {"ok": False, "note": "поток без текста"}

    called: list[str] = []

    async def json_check(*args, **kwargs):
        called.append("json")
        return {"ok": True}

    monkeypatch.setattr(probe, "_check_reachable", reachable)
    monkeypatch.setattr(probe, "_check_stream", stream_dead)
    monkeypatch.setattr(probe, "_check_json_schema", json_check)
    monkeypatch.setattr(probe, "build_client", lambda *a, **k: object())
    monkeypatch.setattr(probe, "_key", lambda spec=None: "test-key")

    details = asyncio.run(probe.probe_model(cfg, "llm-minimax"))
    assert details["ok"] is False
    assert not called, "JSON-проверки не должны запускаться после мёртвого потока"
    assert details["json_schema"]["ok"] is False


def test_probe_key_uses_provider_env(monkeypatch):
    """Проба берёт ключ тем же правилом, что роутер: имя переменной — у провайдера."""
    from companion.llm import probe

    monkeypatch.setenv("LLMFLARE_API_KEY", "ключ-пробы")
    spec = Router(load_config(REPO_ROOT)).spec_for("llm-minimax")
    assert probe._key(spec) == "ключ-пробы"


def test_probe_key_reports_a_missing_key(monkeypatch):
    """А если ключа правда нет и значения по умолчанию нет — это честная ошибка."""
    from companion.llm import probe
    from companion.llm.client import LLMAuthError, ModelSpec

    monkeypatch.delenv("SOME_UNSET_KEY", raising=False)
    spec = ModelSpec(
        alias="x",
        id="x",
        protocol="openai_chat",
        privacy="standard",
        base_url="https://example.invalid",
        params={},
        api_key_env="SOME_UNSET_KEY",
    )
    with pytest.raises(LLMAuthError):
        probe._key(spec)


# --- кто ответил ------------------------------------------------------------


def test_recent_calls_remember_the_model(cfg):
    """Журнал вызовов знает, кто ответил и кто провалился."""
    router = Router(cfg)
    router.record_call("dialog", 1200.0, True, "llm-minimax")
    router.record_call("dialog", 900.0, False, "llm-ultra")

    assert router.alias_for("dialog") == "llm-minimax"
    recent = router.recent_calls(2)
    # Свежие сверху: последним был провал ultra.
    assert recent[0]["alias"] == "llm-ultra"
    assert recent[0]["ok"] is False
    assert recent[1]["alias"] == "llm-minimax"


def test_failed_call_does_not_claim_the_reply(cfg):
    """Провалившаяся модель ничего не сказала — приписывать ей реплику нельзя."""
    router = Router(cfg)
    router.record_call("dialog", 500.0, True, "llm-minimax")
    router.record_call("dialog", 900.0, False, "llm-ultra")
    assert router.alias_for("dialog") == "llm-minimax"


def test_reply_remembers_which_model_said_it(dialogue, db):
    """Метка сообщения: панель показывает модель рядом с репликой."""
    dialogue._turn_model = "llm-minimax"
    dialogue._remember_reply("web", "local", "я тут", dialogue.emotions.load(db))

    row = db.execute("SELECT meta FROM messages ORDER BY id DESC LIMIT 1").fetchone()
    assert json.loads(row["meta"] or "{}")["model"] == "llm-minimax"


def test_system_fallback_does_not_enter_history(dialogue, db):
    """Провал модели — не её реплика: в истории ему нечего делать."""
    dialogue._turn_model = "llm-minimax"  # модель пыталась, но ответ не дошёл
    before = db.execute("SELECT COUNT(*) AS c FROM messages").fetchone()["c"]
    dialogue._remember_reply(
        "web", "local", "у меня внутри что-то сломалось", dialogue.emotions.load(db), fallback=True
    )

    after = db.execute("SELECT COUNT(*) AS c FROM messages").fetchone()["c"]
    assert after == before


class _NamedRouter:
    """Роутер, который сразу говорит, чья модель отвечает."""

    def __init__(self, alias: str) -> None:
        self.alias = alias
        self.seen: list[str] = []

    async def stream(self, role, messages, params=None, *, personal=True, require_vision=False,
                     on_model=None, first_chunk_timeout_ms=None):
        if on_model is not None:
            on_model(self.alias)
        yield "привет"


def test_stream_tells_the_dialogue_who_answered(cfg, db):
    """Имя модели доходит до диалога через колбэк, а не угадывается потом."""
    router = _NamedRouter("llm-ultra")
    dialogue = Dialogue(cfg, db, router)
    text = asyncio.run(dialogue._stream_text([], "web"))
    assert text == "привет"
    assert dialogue._turn_model == "llm-ultra"


# --- промпт без инструментов -------------------------------------------------


def test_prompt_warns_when_she_has_no_hands(dialogue):
    """Без шлюза правила обещают руки, которых нет: модель должна знать правду."""
    dialogue.gateway = None
    prompt = dialogue._system_prompt_now()
    assert "Сейчас без рук" in prompt
    assert "Не говори, что" in prompt


def test_prompt_keeps_silent_when_tools_are_available(dialogue):
    """Когда руки есть, оговорка не нужна: она только сбивает с толку."""
    dialogue.gateway = object()
    assert "Сейчас без рук" not in dialogue._system_prompt_now()


def test_all_models_benched_still_tried(cfg):
    """Если пробы отстранили всех, она всё равно пробует: шлюз мог лежать.

    Иначе часовое падение шлюза превращается в полдня молчания даже после
    того, как всё вернулось.
    """
    router = Router(cfg)
    now = datetime.now(UTC).isoformat(timespec="seconds")
    for alias in ["llm-minimax", "llm-ultra", "llm-vl", "llm-bolt", "local-dialog"]:
        router.probes[alias] = ProbeResult(ok=False, probed_at=now)

    aliases = [spec.alias for spec in router.chain("dialog", personal=True)]
    assert aliases[0] == "llm-minimax"
    assert len(aliases) >= 2
