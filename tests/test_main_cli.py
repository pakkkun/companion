"""CLI компаньона: команды, которые человек запускает руками.

Проверяется не «весь сервис», а разбор аргументов и те команды, которые
без сети и без живой базы должны работать честно: `info`, `profile add`,
`profile list`, `profile check`, `backup --list`.

Живая база и настоящие папки не трогаются: конфиг подменяется на временный.
"""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import pytest

from companion import __main__ as cli
from companion.config import load_config
from companion.memory import clip

PNG = b"\x89PNG\r\n\x1a\n" + b"0" * 64


@pytest.fixture()
def cfg(tmp_path, monkeypatch):
    """Конфиг, у которого база, логи и вложения живут во временной папке."""
    real = load_config()
    temp = replace(
        real,
        root=tmp_path,
        paths=replace(
            real.paths,
            data_dir=tmp_path,
            db_file=tmp_path / "companion.db",
            logs_dir=tmp_path / "logs",
        ),
    )
    monkeypatch.setattr(cli, "load_config", lambda *args, **kwargs: temp)
    monkeypatch.setattr(
        "companion.channels.attachments.ATTACHMENT_DIR", str(tmp_path / "attachments")
    )
    return temp


@pytest.fixture()
def fake_clip(monkeypatch):
    """CLIP, который на любую картинку отвечает одним и тем же отпечатком."""
    vector = [1.0, 0.0, 0.0, 0.0]
    monkeypatch.setattr(clip, "model_key", lambda: "fake/model")
    monkeypatch.setattr(clip, "available", lambda: True)
    monkeypatch.setattr(clip, "embed_image", lambda data: vector)


@pytest.fixture()
def art(tmp_path):
    """Файл-картинка на диске."""
    path = tmp_path / "art.png"
    path.write_bytes(PNG)
    return path


# --- разбор аргументов -------------------------------------------------------


def test_without_a_command_the_help_is_shown(capsys):
    """Без команды человек должен увидеть, что вообще бывает."""
    assert cli.main([]) == 1
    assert "ИИ-компаньон" in capsys.readouterr().out


def test_the_version_is_printed(capsys):
    """Версия видна сразу: `--version` — первое, что спросят."""
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["--version"])
    assert exit_info.value.code == 0
    assert capsys.readouterr().out.strip()


def test_an_unknown_command_is_refused():
    """Опечатка в команде — это ошибка, а не молчание."""
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["несуществующая"])
    assert exit_info.value.code != 0


# --- info --------------------------------------------------------------------


def test_info_shows_the_loaded_configuration(cfg, capsys):
    """`info` отвечает на вопрос «а что у меня вообще настроено»."""
    assert cli.main(["info"]) == 0
    out = capsys.readouterr().out
    assert "Конфигурация загружена" in out
    assert str(cfg.root) in out
    assert "роли моделей" in out


# --- profile add --------------------------------------------------------------


def test_a_profile_is_created_from_a_file(cfg, fake_clip, art, capsys):
    """Картинка с диска становится опорой нового образа."""
    assert cli.main(["profile", "add", "--name", "2B", "--file", str(art)]) == 0
    out = capsys.readouterr().out
    assert "Опор добавлено: 1" in out

    from companion.db.db import connect, init_db
    from companion.memory.profiles import list_profiles

    conn = connect(cfg.paths.db_file)
    init_db(conn)
    try:
        items = list_profiles(conn)
    finally:
        conn.close()
    assert [item["name"] for item in items] == ["2B"]
    assert len(items[0]["references"]) == 1


def test_an_existing_profile_is_completed_not_duplicated(cfg, fake_clip, art, capsys):
    """Образ с таким именем уже есть — дополняем его, а не плодим копии."""
    assert cli.main(["profile", "add", "--name", "2B", "--file", str(art)]) == 0
    capsys.readouterr()
    assert cli.main(["profile", "add", "--name", "2B", "--file", str(art)]) == 0
    assert "уже есть" in capsys.readouterr().out

    from companion.db.db import connect, init_db
    from companion.memory.profiles import list_profiles

    conn = connect(cfg.paths.db_file)
    init_db(conn)
    try:
        assert len(list_profiles(conn)) == 1
    finally:
        conn.close()


def test_a_missing_folder_is_reported(cfg, tmp_path, capsys):
    """Нет папки — это «Папки нет», а не пустой образ."""
    code = cli.main(["profile", "add", "--name", "2B", "--dir", str(tmp_path / "нет")])
    assert code == 1
    assert "Папки нет" in capsys.readouterr().out


def test_a_missing_file_is_reported(cfg, tmp_path, capsys):
    """Нет файла — это «Файла нет», а не тишина."""
    code = cli.main(["profile", "add", "--name", "2B", "--file", str(tmp_path / "нет.png")])
    assert code == 1
    assert "Файла нет" in capsys.readouterr().out


def test_nothing_to_add_is_reported(cfg, capsys):
    """Без картинок образ не заводится: пустой образ бесполезен."""
    code = cli.main(["profile", "add", "--name", "2B"])
    assert code == 1
    assert "Нечего добавлять" in capsys.readouterr().out


def test_a_folder_is_read_for_pictures(cfg, fake_clip, tmp_path, capsys):
    """Папка с картинками — тоже источник опор."""
    folder = tmp_path / "arts"
    folder.mkdir()
    (folder / "one.png").write_bytes(PNG)
    (folder / "notes.txt").write_text("не картинка", encoding="utf-8")

    assert cli.main(["profile", "add", "--name", "2B", "--dir", str(folder)]) == 0
    assert "Опор добавлено: 1" in capsys.readouterr().out


# --- profile list -------------------------------------------------------------


def test_the_list_of_profiles_is_shown(cfg, fake_clip, art, capsys):
    """`profile list` отвечает на вопрос «какие образы у меня есть»."""
    cli.main(["profile", "add", "--name", "2B", "--file", str(art)])
    capsys.readouterr()

    assert cli.main(["profile", "list"]) == 0
    out = capsys.readouterr().out
    assert "2B" in out
    assert "персонаж" in out


def test_an_empty_list_says_so(cfg, capsys):
    """Когда образов нет, это говорится прямо."""
    assert cli.main(["profile", "list"]) == 0
    assert "Образов нет" in capsys.readouterr().out


# --- profile check ------------------------------------------------------------


def test_a_file_is_checked_against_the_profiles(cfg, fake_clip, art, capsys):
    """`profile check` отвечает на вопрос «чью это картинку»."""
    cli.main(["profile", "add", "--name", "2B", "--file", str(art)])
    capsys.readouterr()

    assert cli.main(["profile", "check", "--file", str(art)]) == 0
    out = capsys.readouterr().out
    assert "2B" in out
    assert "СОВПАЛО" in out


def test_an_unreadable_file_is_reported(cfg, tmp_path, capsys):
    """Нет файла — проверять нечего, и это говорится прямо."""
    code = cli.main(["profile", "check", "--file", str(tmp_path / "нет.png")])
    assert code == 1
    assert "Проверить не вышло" in capsys.readouterr().out


# --- backup -------------------------------------------------------------------


def test_the_list_of_backups_can_be_empty(cfg, capsys):
    """Копий может не быть — это не ошибка."""
    assert cli.main(["backup", "--list"]) == 0
    assert "Копий нет" in capsys.readouterr().out


# --- прочее -------------------------------------------------------------------


def test_the_module_can_be_run_as_a_script():
    """`python -m companion` должен работать: точка входа на месте."""
    assert Path(cli.__file__).name == "__main__.py"
    assert callable(cli.main)
    assert sys.modules["companion.__main__"] is cli
