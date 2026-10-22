"""Сколько места она занимает и когда об этом стоит сказать."""

from __future__ import annotations

from pathlib import Path

from companion.memory.disk import directory_size, disk_usage, warn_if_heavy


def make_tree(root: Path, files: dict[str, int]) -> Path:
    for name, size in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x" * size)
    return root


def test_folder_size_is_the_sum_of_its_files(tmp_path: Path):
    make_tree(tmp_path, {"a.bin": 10, "nested/b.bin": 20})
    assert directory_size(tmp_path) == 30


def test_a_missing_folder_does_not_break_the_count(tmp_path: Path):
    assert directory_size(tmp_path / "нету") == 0


def test_the_size_is_reported_in_gigabytes(tmp_path: Path):
    make_tree(tmp_path, {"a.bin": 1024 * 1024})
    usage = disk_usage(tmp_path, limit_gb=10)
    assert usage["total_bytes"] == 1024 * 1024
    assert usage["total_gb"] == 0.0
    assert usage["limit_gb"] == 10.0
    assert usage["over_limit"] is False


def test_a_heavy_folder_is_over_the_limit(tmp_path: Path):
    """Порог — про диск, а не про код: он приходит из конфига."""
    make_tree(tmp_path, {"a.bin": 2048})
    usage = disk_usage(tmp_path, limit_gb=0.000001)
    assert usage["over_limit"] is True


def test_only_the_folders_worth_showing_are_listed(tmp_path: Path):
    make_tree(tmp_path, {"screenshots/a.bin": 100, "notes/b.bin": 100})
    parts = {item["name"] for item in disk_usage(tmp_path)["parts"]}
    assert "screenshots" in parts
    # notes — её записи, они маленькие и не растут сами по себе.
    assert "notes" not in parts


def test_the_warning_is_said_only_when_over(tmp_path: Path, caplog):
    make_tree(tmp_path, {"a.bin": 4096})
    import logging

    with caplog.at_level(logging.WARNING, logger="companion.memory.disk"):
        warn_if_heavy(tmp_path, limit_gb=10)
    assert not [r for r in caplog.records if "пора чистить" in r.getMessage()]

    # Порог меньше файла: 0.000001 ГБ — это около килобайта.
    with caplog.at_level(logging.WARNING, logger="companion.memory.disk"):
        warn_if_heavy(tmp_path, limit_gb=0.000001)
    assert [r for r in caplog.records if "пора чистить" in r.getMessage()]


def test_the_outer_wait_covers_the_role_timeout():
    """Наружное ожидание не короче таймаута роли.

    Иначе роль с длинным ответом (точное чтение кадра — 90 с) недостижима:
    внешний таймер срабатывает раньше, чем модель успевает ответить.
    """
    from companion.config import load_config
    from companion.llm.router import Router

    root = Path(__file__).resolve().parents[1]
    cfg = load_config(root)
    router = Router(cfg)
    for role, spec in cfg.role_models().items():
        declared = float(spec.get("timeout_ms", 0) or 0) / 1000.0
        if declared <= 0:
            continue
        assert router.role_timeout_seconds(role) >= declared, role
