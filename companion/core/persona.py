"""Личность: инструкции, характер, сцена и банк реплик-эталонов.

Всё живёт в обычных текстовых файлах в prompts/. Так характер можно править руками
и версионировать в git: видно, как она менялась.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from ..config import AppConfig, PersonaConfig


@dataclass
class Persona:
    name: str
    instructions: str = ""
    character: str = ""
    scene: str = ""
    examples: list[dict[str, str]] = field(default_factory=list)

    def examples_block(self, limit: int = 8) -> str:
        """Банк реплик: короткие примеры «ситуация -> как она отвечает»."""
        if not self.examples:
            return ""
        lines = ["Примеры того, как ты обычно отвечаешь:"]
        for item in self.examples[:limit]:
            lines.append(f"— {item.get('situation', '')}: «{item.get('her', '')}»")
        return "\n".join(lines)


def _read(prompts_dir: Path, relative: str, default: str = "") -> str:
    path = prompts_dir / relative
    if not path.exists():
        return default
    return path.read_text(encoding="utf-8").strip()


def _read_examples(prompts_dir: Path, relative: str) -> list[dict[str, str]]:
    path = prompts_dir / relative
    if not path.exists():
        return []
    out: list[dict[str, str]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(item, dict) and item.get("her"):
            out.append({"situation": str(item.get("situation", "")), "her": str(item["her"])})
    return out


def load_persona(config: AppConfig) -> Persona:
    cfg: PersonaConfig = config.persona
    prompts_dir: Path = config.paths.prompts_dir
    return Persona(
        name=cfg.name,
        instructions=_read(prompts_dir, cfg.instructions_file),
        character=_read(prompts_dir, cfg.character_file),
        scene=_read(prompts_dir, cfg.scene_file),
        examples=_read_examples(prompts_dir, cfg.examples_file),
    )


def persona_stamps(config: AppConfig) -> tuple[tuple[str, float, int], ...]:
    """Отпечатки файлов личности: изменились — пора перечитать.

    Правка промпта должна вступать в силу сразу, без перезапуска сервиса:
    иначе «подправил, а не поменялось» — худший сорт поломки.
    """
    cfg: PersonaConfig = config.persona
    prompts_dir: Path = config.paths.prompts_dir
    stamps: list[tuple[str, float, int]] = []
    for relative in (
        cfg.instructions_file,
        cfg.character_file,
        cfg.scene_file,
        cfg.examples_file,
    ):
        path = prompts_dir / relative
        try:
            stat = path.stat()
        except OSError:
            stamps.append((relative, 0.0, 0))
            continue
        stamps.append((relative, stat.st_mtime, stat.st_size))
    return tuple(stamps)


def persona_summary(persona: Persona) -> dict[str, object]:
    """Короткая сводка для панели: что за личность и насколько она заполнена."""
    return {
        "name": persona.name,
        "instructions_chars": len(persona.instructions),
        "character_chars": len(persona.character),
        "scene_chars": len(persona.scene),
        "examples": len(persona.examples),
        "character_filled": len(persona.character) > 200 and "______" not in persona.character,
    }
