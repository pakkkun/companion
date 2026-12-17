"""Проверки загрузки конфигурации."""

from __future__ import annotations

from pathlib import Path

from companion.config import load_config

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_config_loads_and_resolves_paths():
    cfg = load_config(REPO_ROOT)
    assert cfg.service.port == 8770
    assert cfg.paths.db_file.is_absolute()
    # БД обязана лежать внутри репозитория и вне git (.gitignore на data/)
    assert cfg.paths.db_file.parent == cfg.paths.data_dir
    assert cfg.paths.data_dir.parent == REPO_ROOT
    assert cfg.paths.db_file.suffix == ".db"
    assert cfg.channel("web").enabled is True
    assert cfg.channel("telegram").enabled is False


def test_roles_have_chain():
    cfg = load_config(REPO_ROOT)
    roles = cfg.role_models()
    assert set(roles) >= {"dialog", "appraisal", "autonomy", "summary"}
    assert roles["dialog"]["primary"] == "llm-minimax"
    assert roles["dialog"]["fallbacks"]


def test_every_role_alias_exists_in_models():
    """Опечатка в models.yaml должна ломать тест, а не работу в проде."""
    cfg = load_config(REPO_ROOT)
    for role, spec in cfg.role_models().items():
        for alias in [spec["primary"], *(spec.get("fallbacks") or [])]:
            model = cfg.model_alias(alias)
            assert model["id"], f"{role}/{alias}: пустой id"


def test_inner_speech_has_a_local_fallback_without_an_external_key():
    cfg = load_config(REPO_ROOT)
    thinking = cfg.role_models()["thinking"]
    assert thinking["fallbacks"][-1] == "local-thinker"
    model = cfg.model_alias("local-thinker")
    provider = cfg.models["providers"][model["provider"]]
    assert provider["base_url"].startswith("http://127.0.0.1:")
    assert provider["api_key_default"] == "local"
    assert thinking["timeouts_ms"]["local-thinker"] > thinking["timeout_ms"]
    dialog = cfg.role_models()["dialog"]
    assert dialog["fallbacks"][-1] == "local-dialog"
    assert dialog["timeouts_ms"]["local-dialog"] > dialog["timeout_ms"]
    autonomy = cfg.role_models()["autonomy"]
    assert autonomy["fallbacks"][-1] == "local-dialog"
    assert cfg.model_alias("local-dialog")["caps"]["json_schema"] is True
    assert cfg.role_models()["summary"]["fallbacks"][-1] == "local-dialog"
    assert cfg.role_models()["appraisal"]["fallbacks"][-1] == "local-dialog"


def test_distillation_teacher_is_separate_from_dialogue():
    cfg = load_config(REPO_ROOT)
    teacher = cfg.role_models()["distill_teacher"]
    assert teacher["primary"] == "llm-qwen4"
    assert teacher["fallbacks"] == ["llm-minimax", "llm-vl"]
    assert cfg.model_alias("llm-qwen4")["caps"]["vision"] is True
    assert "llm-qwen4" not in cfg.role_models()["dialog"]["fallbacks"]


def test_privacy_switch_allows_recorded_trial_models():
    """Личные каналы пускают free_tier осознанно.

    NVIDIA записывает вход и выход trial-запросов, и сейчас это единственный
    живой путь: без allow_non_zero_retention в личных каналах не остаётся ни
    одной модели. Переключатель всё равно остаётся — им это можно запретить.
    """
    cfg = load_config(REPO_ROOT)
    privacy = cfg.models["privacy"]
    assert privacy["allow_non_zero_retention"] is True
    assert set(privacy["personal_channels"]) >= {"telegram", "discord", "web"}
    # Все модели ходят через один шлюз, и у него явно указана приватность.
    providers = cfg.models["providers"]
    assert providers["llmflare"]["privacy"] == "free_tier"
    assert providers["llmflare"]["base_url"].startswith("http")


def test_filesystem_sandbox_is_only_her_folder():
    """Песочница — ровно её папка: больше ей писать некуда."""
    cfg = load_config(REPO_ROOT)
    fs = cfg.tool_policy["filesystem"]
    assert fs["sandbox_roots"] == ["data/her"]
    assert fs["allow_delete"] is False
    assert any("C:/Windows" in p for p in fs["forbidden"])
