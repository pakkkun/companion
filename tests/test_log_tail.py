"""Хвост лога: панель читает последние строки, а не весь файл.

Лог сервиса весит мегабайты. Раньше `/api/logs` читал его целиком на каждый
запрос — панель грузила в память весь файл, чтобы показать сорок строк.
Теперь читается только конец файла, а сколько строк отдавать — решает конфиг.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from fastapi.testclient import TestClient

from companion.config import load_config
from companion.logging_setup import tail_lines
from companion.web.server import create_app

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_tail_returns_the_last_lines(tmp_path: Path):
    """Хвост — это последние строки файла, а не первые."""
    path = tmp_path / "companion.log"
    path.write_text("\n".join(f"строка {i}" for i in range(100)), encoding="utf-8")

    assert tail_lines(path, 5) == [
        "строка 95",
        "строка 96",
        "строка 97",
        "строка 98",
        "строка 99",
    ]


def test_tail_of_a_short_file_is_the_whole_file(tmp_path: Path):
    """Файл короче запроса — отдаём его целиком."""
    path = tmp_path / "companion.log"
    path.write_text("одна\nдве\n", encoding="utf-8")

    assert tail_lines(path, 50) == ["одна", "две"]


def test_tail_of_a_missing_file_is_empty(tmp_path: Path):
    """Нет файла — нет строк: панель не должна падать."""
    assert tail_lines(tmp_path / "нет-такого.log", 10) == []


def test_tail_survives_a_multibyte_character_on_the_block_border(tmp_path: Path):
    """Кириллица на границе блока не ломается: файл режется по байтам."""
    path = tmp_path / "companion.log"
    path.write_text("\n".join(f"строка номер {i}" for i in range(50)), encoding="utf-8")

    lines = tail_lines(path, 3, chunk_size=7)

    assert lines == ["строка номер 47", "строка номер 48", "строка номер 49"]


def test_the_endpoint_returns_only_the_tail(tmp_path: Path):
    """Панель получает хвост лога, а не весь файл."""
    cfg = load_config(REPO_ROOT)
    logs_dir = tmp_path / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    (logs_dir / "companion.log").write_text(
        "\n".join(f"строка {i}" for i in range(200)), encoding="utf-8"
    )
    cfg = replace(cfg, paths=replace(cfg.paths, logs_dir=logs_dir))

    client = TestClient(create_app(cfg))
    payload = client.get("/api/logs?lines=10").json()

    assert len(payload["lines"]) == 10
    assert payload["lines"][-1] == "строка 199"


def test_the_endpoint_respects_the_limit_from_the_config(tmp_path: Path):
    """Сколько строк отдавать — решает конфиг, а не вызывающий."""
    cfg = load_config(REPO_ROOT)
    logs_dir = tmp_path / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    (logs_dir / "companion.log").write_text(
        "\n".join(f"строка {i}" for i in range(200)), encoding="utf-8"
    )
    cfg = replace(
        cfg,
        paths=replace(cfg.paths, logs_dir=logs_dir),
        service=replace(cfg.service, log_tail_max_lines=7),
    )

    client = TestClient(create_app(cfg))
    payload = client.get("/api/logs?lines=100").json()

    assert len(payload["lines"]) == 7


def test_the_endpoint_without_a_log_file(tmp_path: Path):
    """Лога ещё нет — панель получает пустой список, а не ошибку."""
    cfg = load_config(REPO_ROOT)
    logs_dir = tmp_path / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    cfg = replace(cfg, paths=replace(cfg.paths, logs_dir=logs_dir))

    client = TestClient(create_app(cfg))

    assert client.get("/api/logs").json() == {"lines": []}
