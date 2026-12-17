"""Перестраиваемая Obsidian-like проекция; SQLite остаётся источником истины."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def _document(meta: dict[str, Any], title: str, body: str) -> str:
    frontmatter = "\n".join(f"{key}: {json.dumps(value, ensure_ascii=False)}" for key, value in meta.items())
    return f"---\n{frontmatter}\n---\n\n# {title}\n\n{body}\n"


def _json_block(payload: dict[str, Any]) -> str:
    return "```json\n" + json.dumps(payload, ensure_ascii=False, indent=2) + "\n```"


class VaultRenderer:
    """Записи только проецируются по ID; ручное редактирование не меняет опыт."""

    def __init__(self, root: Path) -> None:
        self.root = root

    def project_episode(self, chain: dict[str, Any]) -> None:
        raw_id = int(chain["raw_outcome_id"])
        decision_id = int(chain["decision_id"])
        sensor_id = int(chain["sensor_id"])
        appraisal_id = int(chain["appraisal_id"])
        names = {
            "episode": self.root / "episodes" / f"{raw_id:08d}.md",
            "decision": self.root / "decisions" / f"{decision_id:08d}.md",
            "sensor": self.root / "sensors" / f"{sensor_id:08d}.md",
            "raw": self.root / "raw" / f"{raw_id:08d}.md",
            "appraisal": self.root / "appraisals" / f"{appraisal_id:08d}.md",
        }
        links = {
            "decision": f"[[decisions/{decision_id:08d}]]",
            "sensor": f"[[sensors/{sensor_id:08d}]]",
            "raw": f"[[raw/{raw_id:08d}]]",
            "appraisal": f"[[appraisals/{appraisal_id:08d}]]",
        }
        _write(
            names["episode"],
            _document(
                {"raw_outcome_id": raw_id, "source": "simulation"},
                f"Episode {raw_id}",
                f"- Sensor: {links['sensor']}\n- Decision: {links['decision']}\n"
                f"- Raw outcome: {links['raw']}\n- Interpretation: {links['appraisal']}",
            ),
        )
        _write(
            names["decision"],
            _document(
                {"decision_id": decision_id, "source": "simulation"},
                f"Decision {decision_id}",
                f"Sensor: {links['sensor']}\n\nRaw outcome: {links['raw']}\n\n"
                + _json_block(chain["decision"]),
            ),
        )
        _write(
            names["sensor"],
            _document(
                {"sensor_id": sensor_id, "source": "simulation"},
                f"Sensor {sensor_id}",
                _json_block(chain["sensor"]),
            ),
        )
        _write(
            names["raw"],
            _document(
                {"raw_outcome_id": raw_id, "source": "simulation"},
                f"Raw outcome {raw_id}",
                f"Decision: {links['decision']}\n\nInterpretation: {links['appraisal']}\n\n"
                + _json_block(chain["raw"]),
            ),
        )
        _write(
            names["appraisal"],
            _document(
                {"appraisal_id": appraisal_id, "source": "interpretation"},
                f"Appraisal {appraisal_id}",
                f"Raw outcome: {links['raw']}\n\n" + _json_block(chain["appraisal"]),
            ),
        )

    def rebuild(self, journal: Any) -> dict[str, int]:
        """Полностью восстановить проекцию после удаления или повреждения vault."""
        episodes = 0
        rows = journal.conn.execute(
            "SELECT id FROM machine_observations WHERE kind = 'sim.outcome.raw' ORDER BY id"
        ).fetchall()
        for row in rows:
            self.project_episode(journal.chain(int(row["id"])))
            episodes += 1
        schemas = 0
        rows = journal.conn.execute(
            "SELECT payload FROM machine_observations WHERE kind = 'sim.learning.shadow' "
            "ORDER BY id"
        ).fetchall()
        for row in rows:
            report = json.loads(row["payload"])
            self.project_shadow(report)
            schemas += len(report.get("accepted") or [])
        return {"episodes": episodes, "schemas": schemas}

    def project_shadow(self, report: dict[str, Any]) -> None:
        shadow_id = int(report["shadow_id"])
        for index, schema in enumerate(report.get("accepted") or []):
            evidence = "\n".join(
                f"- [[decisions/{int(decision_id):08d}]]"
                for decision_id in schema.get("evidence") or []
            )
            body = (
                f"Action: `{schema.get('action')}`\n\n"
                f"Observed signature: `{schema.get('label')}`\n\n"
                f"Expected homeostatic delta: {schema.get('expected')}\n\n"
                f"Validation MAE: {schema.get('val_mae')}; baseline: "
                f"{schema.get('baseline_mae')}\n\n## Evidence\n{evidence}\n\n"
                "Status is shadow: this note does not change the active policy."
            )
            _write(
                self.root / "schemas" / f"{shadow_id:08d}-{index:03d}.md",
                _document(
                    {
                        "shadow_id": shadow_id,
                        "status": "shadow",
                        "promotion_allowed": False,
                        "support": schema.get("support"),
                    },
                    f"Shadow schema {shadow_id}.{index}",
                    body,
                ),
            )


__all__ = ["VaultRenderer"]
