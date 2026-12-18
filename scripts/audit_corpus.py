"""Проверить verified-corpus и собрать стратифицированную выборку для ручного аудита."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from companion.embodiment.data_audit import (
    DEFAULT_AUDIT_SEED,
    audit_dataset,
    write_audit_report,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Audit verified curriculum dataset")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--sample-per-stratum", type=int, default=1)
    parser.add_argument("--seed", type=int, default=DEFAULT_AUDIT_SEED)
    parser.add_argument("--out", type=Path, required=True)
    return parser


def main() -> int:
    args = _parser().parse_args()
    report = audit_dataset(
        args.dataset,
        sample_per_stratum=args.sample_per_stratum,
        audit_seed=args.seed,
    )
    written = write_audit_report(report, args.out)
    summary = {
        "ok": report["ok"],
        "dataset_sha256": report["dataset_sha256"],
        "counts": report["counts"],
        "failed_checks": [
            item["name"] for item in report["checks"] if not item["ok"]
        ],
        "approval_status": report["approval_status"],
        **written,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
