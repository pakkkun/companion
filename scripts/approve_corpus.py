"""Явно одобрить проверенный датасет; без --confirm обучение не разблокируется."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from companion.embodiment.data_audit import approve_dataset


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Approve audited dataset")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--reviewer", required=True)
    parser.add_argument(
        "--confirm",
        action="store_true",
        help="подтвердить, что sample из аудита просмотрен вручную",
    )
    return parser


def main() -> int:
    args = _parser().parse_args()
    manifest = approve_dataset(
        args.dataset,
        audit_report_path=args.audit,
        reviewer=args.reviewer,
        confirm=args.confirm,
    )
    print(
        json.dumps(
            {
                "dataset": str(args.dataset),
                "training_start_allowed": manifest["training_start_allowed"],
                "approval": manifest["approval"],
                "remaining_gates": manifest.get("remaining_gates", []),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
