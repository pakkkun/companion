"""Автономный HTML replay показывает только выбранный simulation episode."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from companion.cognition.core import CognitiveCore
from companion.config import load_config
from companion.db.db import connect, init_db
from companion.embodiment import SimpleWorld
from companion.embodiment.policy import HomeostaticPolicy
from companion.embodiment.presentation import write_replay
from companion.embodiment.runtime import SimulationRuntime


def _runtime(conn, episode: str) -> SimulationRuntime:
    world = SimpleWorld()
    world.reset(seed=7, episode_id=episode)
    return SimulationRuntime(
        conn,
        world,
        HomeostaticPolicy(),
        CognitiveCore(load_config().cognition),
    )


def _payload(html: str) -> list[dict]:
    encoded = html.split("const EPISODES=", 1)[1].split(";let index=", 1)[0]
    return json.loads(encoded.replace("<\\/", "</"))


def test_replay_is_standalone_and_filters_episode(tmp_path: Path):
    conn = connect(tmp_path / "simulation.db")
    init_db(conn)
    try:
        first = _runtime(conn, "alpha")
        first.step()
        first.step()
        _runtime(conn, "beta").step()
        output = tmp_path / "nested" / "replay.html"
        assert write_replay(conn, output, episode_id="alpha") == 2
        html = output.read_text(encoding="utf-8")
        episodes = _payload(html)
        assert len(episodes) == 2
        assert {item["raw"]["after"]["episode_id"] for item in episodes} == {"alpha"}
        assert "beta" not in html
        assert 'name="viewport"' in html
        assert 'id="play"' in html and 'id="next"' in html
        assert "<script src=" not in html and "<link " not in html
        assert "edible" not in episodes[0]["raw"]["before"]
        assert not output.with_suffix(".html.tmp").exists()
    finally:
        conn.close()


def test_replay_escapes_episode_id_inside_script(tmp_path: Path):
    conn = connect(tmp_path / "simulation.db")
    init_db(conn)
    try:
        episode = "demo</script><script>globalThis.injected=true</script>"
        _runtime(conn, episode).step()
        output = tmp_path / "replay.html"
        write_replay(conn, output, episode_id=episode)
        html = output.read_text(encoding="utf-8")
        assert episode not in html
        assert _payload(html)[0]["raw"]["after"]["episode_id"] == episode
    finally:
        conn.close()


def test_replay_refuses_empty_instead_of_rendering_fake_episode(tmp_path: Path):
    conn = connect(tmp_path / "empty.db")
    init_db(conn)
    try:
        with pytest.raises(ValueError, match="нет подходящих эпизодов"):
            write_replay(conn, tmp_path / "empty.html")
        assert not (tmp_path / "empty.html").exists()
    finally:
        conn.close()


async def test_cli_exports_replay_from_its_explicit_simulation_db(
    tmp_path: Path, capsys
):
    from companion.embodiment.__main__ import main

    database = tmp_path / "cli.db"
    output = tmp_path / "cli.html"
    result = await main(
        [
            "--steps",
            "2",
            "--hz",
            "1000",
            "--db",
            str(database),
            "--vault",
            str(tmp_path / "vault"),
            "--episode",
            "visible-demo",
            "--replay",
            str(output),
        ]
    )
    assert result == 0
    report = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert report == {"replay": str(output), "steps": 2}
    assert len(_payload(output.read_text(encoding="utf-8"))) == 2
