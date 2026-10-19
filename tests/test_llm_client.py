"""Проверки LLM-слоя без обращения к сети."""

from __future__ import annotations

from pathlib import Path

import pytest

from companion.config import load_config
from companion.llm.client import LLMBadOutput, ModelSpec, validate_json
from companion.llm.router import Router

REPO_ROOT = Path(__file__).resolve().parent.parent

SCHEMA = {
    "type": "object",
    "properties": {"mood": {"type": "string"}, "intensity": {"type": "number"}},
    "required": ["mood", "intensity"],
}


def test_validate_json_plain():
    assert validate_json('{"mood": "спокойно", "intensity": 0.2}', SCHEMA)["mood"] == "спокойно"


def test_validate_json_from_markdown_fence():
    raw = '```json\n{"mood": "радость", "intensity": 0.8}\n```'
    assert validate_json(raw, SCHEMA)["intensity"] == 0.8


def test_validate_json_rejects_missing_field():
    with pytest.raises(LLMBadOutput):
        validate_json('{"mood": "скука"}', SCHEMA)


def test_validate_json_rejects_garbage():
    with pytest.raises(LLMBadOutput):
        validate_json("просто текст без json", SCHEMA)


def test_spec_safety_flags():
    safe = ModelSpec("a", "id-a", "openai_chat", "zero_retention", "https://x", {})
    unsafe = ModelSpec("b", "id-b", "openai_chat", "standard", "https://x", {})
    assert safe.is_personal_safe is True
    assert unsafe.is_personal_safe is False


def test_router_skips_non_zero_retention_for_personal_channels():
    cfg = load_config(REPO_ROOT)
    chain = Router(cfg).chain("dialog", personal=True)
    assert all(spec.is_personal_safe for spec in chain)
    assert chain[0].alias == "space-bunny"


def test_router_chain_includes_fallbacks():
    cfg = load_config(REPO_ROOT)
    chain = Router(cfg).chain("dialog", personal=True)
    assert len(chain) >= 2, "нужен каскад: одна модель не должна быть точкой отказа"


def test_router_skips_failed_probe():
    cfg = load_config(REPO_ROOT)
    from companion.llm.router import ProbeResult

    router = Router(cfg, probes={"space-bunny": ProbeResult(ok=False)})
    chain = router.chain("dialog", personal=True)
    assert "space-bunny" not in [s.alias for s in chain]
    assert chain  # остальные модели остались
