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
    assert roles["dialog"]["primary"] == "space-bunny"
    assert roles["dialog"]["fallbacks"]


def test_every_role_alias_exists_in_models():
    """Опечатка в models.yaml должна ломать тест, а не работу в проде."""
    cfg = load_config(REPO_ROOT)
    for role, spec in cfg.role_models().items():
        for alias in [spec["primary"], *(spec.get("fallbacks") or [])]:
            model = cfg.model_alias(alias)
            assert model["id"], f"{role}/{alias}: пустой id"


def test_personal_channels_require_zero_retention_models():
    """Личные каналы не должны попадать на модели без zero-retention."""
    cfg = load_config(REPO_ROOT)
    if not cfg.llm.privacy_require_zero_retention:
        return
    for role in ("dialog", "appraisal", "autonomy", "summary"):
        spec = cfg.role_models()[role]
        for alias in [spec["primary"], *(spec.get("fallbacks") or [])]:
            model = cfg.model_alias(alias)
            assert model.get("privacy") == "zero_retention", f"{role}/{alias} не zero_retention"


def test_filesystem_sandbox_is_closed_by_default():
    """Песочница файлов по умолчанию пуста: доступ к файлам выключен до явной настройки."""
    cfg = load_config(REPO_ROOT)
    fs = cfg.tool_policy["filesystem"]
    assert fs["sandbox_roots"] == []
    assert fs["allow_delete"] is False
    assert any("C:/Windows" in p for p in fs["forbidden"])
