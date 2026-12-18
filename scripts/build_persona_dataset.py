"""Собрать persona-датасет из stores и пройти структурный data gate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from companion.config import load_config
from companion.core.persona import load_persona
from companion.persona.corpus import (
    PersonaResultStore,
    build_persona_dataset,
    load_persona_corpus_settings,
    load_scenarios,
    write_persona_dataset,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Build persona dialogue dataset")
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    config = load_config()
    settings = load_persona_corpus_settings(config.root)
    persona = load_persona(config)
    catalog = load_scenarios(config.root / settings.scenarios_file)
    stores = {
        "train": PersonaResultStore(args.train),
        "validation": PersonaResultStore(args.validation),
        "test": PersonaResultStore(args.test),
    }
    dataset = build_persona_dataset(
        stores=stores, persona=persona, catalog=catalog, settings=settings
    )
    manifest = write_persona_dataset(dataset, args.out)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
