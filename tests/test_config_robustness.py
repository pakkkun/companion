"""Конфиг и честный отказ: лишний ключ не должен ронять сервис.

Реальный случай: в config.yaml добавили поле, а сервис работал на старом коде.
Конфиг перечитывается на ходу, и неизвестный ключ выключал и диалог, и
автономию до перезапуска. А запасная реплика про «сломанный ключ» путалась с
любой ошибкой, в тексте которой встречалось слово «key».
"""

from __future__ import annotations

from pathlib import Path

from companion.config import ServiceConfig, load_config
from companion.dialogue import Dialogue

REPO_ROOT = load_config().root


def _config_with(tmp_path: Path, extra: str) -> Path:
    root = tmp_path / "root"
    root.mkdir()
    (root / "config.yaml").write_text(
        (REPO_ROOT / "config.yaml").read_text(encoding="utf-8") + extra,
        encoding="utf-8",
    )
    (root / "models.yaml").write_text(
        (REPO_ROOT / "models.yaml").read_text(encoding="utf-8"), encoding="utf-8"
    )
    (root / "tools_policy.yaml").write_text(
        (REPO_ROOT / "tools_policy.yaml").read_text(encoding="utf-8"), encoding="utf-8"
    )
    return root


def test_an_unknown_key_does_not_break_the_config(tmp_path: Path):
    """Лишний ключ в конфиге — это замечание в логе, а не падение."""
    root = _config_with(tmp_path, "\nunknown_section:\n  whatever: 1\n")
    config = load_config(root)
    assert config.service.port == 8770


def test_an_unknown_field_in_a_known_section_is_ignored(tmp_path: Path):
    root = _config_with(tmp_path, "\nservice:\n  some_new_knob: 5\n")
    config = load_config(root)
    assert config.service.log_max_chars > 0


def test_the_known_fields_still_work(tmp_path: Path):
    root = _config_with(tmp_path, "\nservice:\n  log_max_chars: 123\n")
    assert load_config(root).service.log_max_chars == 123


# --- запасные реплики ---------------------------------------------------------


def test_a_broken_key_is_reported_as_such():
    text = Dialogue._unavailable_text(RuntimeError("401 Unauthorized"))
    assert "ключ" in text


def test_a_quota_problem_says_so():
    text = Dialogue._unavailable_text(RuntimeError("rate limit exceeded"))
    assert "лимит" in text


def test_a_free_usage_limit_is_reported_as_quota():
    """Провайдер пишет "Free usage limit", а не "quota" — это тот же лимит."""
    text = Dialogue._unavailable_text(
        RuntimeError(
            "deepseek-v4.1-flash-free: provider.free-limit: "
            "Free usage limit reached. Connect a provider or subscribe to OpenCode Go"
        )
    )
    assert "лимит" in text
    assert "не смогла ответить" not in text


def test_a_timeout_says_so():
    text = Dialogue._unavailable_text(RuntimeError("request timed out"))
    assert "не успела" in text


def test_an_internal_error_is_not_a_broken_key():
    """Ошибка с словом «keyword» — не про ключ доступа."""
    text = Dialogue._unavailable_text(
        TypeError("ServiceConfig.__init__() got an unexpected keyword argument 'x'")
    )
    assert "ключ" not in text
    assert "недоступна" in text


def test_an_unknown_error_is_generic():
    text = Dialogue._unavailable_text(RuntimeError("что-то непонятное"))
    assert "не смогла ответить" in text


def test_the_service_config_has_the_field():
    assert ServiceConfig().log_max_chars > 0
