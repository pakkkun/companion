"""Colab notebook остаётся валидным и безопасным при Run all по умолчанию."""

from __future__ import annotations

import ast
import json
from pathlib import Path


def test_notebook_is_valid_and_all_training_actions_default_to_false():
    root = Path(__file__).resolve().parent.parent
    notebook = json.loads(
        (root / "notebooks" / "companion_colab.ipynb").read_text(encoding="utf-8")
    )
    assert notebook["nbformat"] == 4
    code = []
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            source = "".join(cell["source"])
            ast.parse(source)
            code.append(source)
            assert cell["outputs"] == []
    joined = "\n".join(code)
    assert "USE_GOOGLE_DRIVE = False" in joined
    assert "create_smoke_dataset" in joined
    assert "RUN_MEMORY_PROBE = False" in joined
    assert "RUN_TINY_SMOKE = False" in joined
    assert "RUN_PILOT = False" in joined
    assert "RUN_EVALUATION = False" in joined
    assert "LLMFLARE_API_KEY" not in joined
    assert "transformers==5.22.1" in joined
    assert "env['PYTHONPATH'] = str(REPO_DIR)" in joined
    assert "cwd=REPO_DIR, env=env" in joined
    assert "'--optimizer-probe'" in joined
    assert "'--resume'" in joined


def test_phone_smoke_notebook_runs_without_manual_flags_or_drive():
    root = Path(__file__).resolve().parent.parent
    notebook = json.loads(
        (root / "notebooks" / "companion_phone_smoke.ipynb").read_text(encoding="utf-8")
    )
    code = []
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            source = "".join(cell["source"])
            ast.parse(source)
            code.append(source)
            assert cell["outputs"] == []
    joined = "\n".join(code)
    assert "env['PYTHONPATH'] = str(REPO_DIR)" in joined
    assert "'--optimizer-probe'" in joined
    assert "'weights_restored'" in joined
    assert "'--smoke-test', '--execute'" in joined
    assert "RUN_PILOT" not in joined
    assert "drive.mount" not in joined
    assert "BUNDLE" not in joined
    assert "LLMFLARE_API_KEY" not in joined
    assert "'pilot_started': False" in joined
    assert "'quality_claimed': False" in joined
