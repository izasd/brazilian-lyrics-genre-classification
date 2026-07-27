from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

from .config import (
    KAGGLE_BALANCED_DATA,
    KAGGLE_EXPANDED_DATA,
    KAGGLE_EXPANDED_REPORT,
    KAGGLE_FULL_DATA,
    ensure_project_dirs,
)
from .io_utils import write_json


REQUIRED_FIELDS = ("lyrics", "genre", "split", "group_id")


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        missing = set(REQUIRED_FIELDS).difference(reader.fieldnames or [])
        if missing:
            raise SystemExit(f"Colunas ausentes em {path}: {sorted(missing)}")
        return [
            {field: (row.get(field) or "").strip() for field in REQUIRED_FIELDS}
            for row in reader
        ]


def row_key(row: dict[str, str]) -> tuple[str, str, str]:
    return row["lyrics"], row["genre"], row["group_id"]


def build_expanded_rows(
    full_rows: list[dict[str, str]],
    balanced_rows: list[dict[str, str]],
) -> list[dict[str, str]]:
    group_splits: dict[str, set[str]] = defaultdict(set)
    full_keys = set()
    for row in full_rows:
        group_splits[row["group_id"]].add(row["split"])
        full_keys.add(row_key(row))
    leaking = [group_id for group_id, splits in group_splits.items() if len(splits) > 1]
    if leaking:
        raise RuntimeError(f"Ha {len(leaking)} grupos em mais de uma divisao.")

    balanced_test = [row for row in balanced_rows if row["split"] == "test"]
    missing_test_rows = [row for row in balanced_test if row_key(row) not in full_keys]
    if missing_test_rows:
        raise RuntimeError("O teste balanceado nao e subconjunto do dataset completo.")

    expanded = [
        dict(row) for row in full_rows if row["split"] in {"train", "valid"}
    ]
    expanded.extend(dict(row) for row in balanced_test)
    expanded.sort(key=lambda row: (row["genre"], row["split"], row["group_id"], row["lyrics"]))
    return expanded


def distribution(rows: list[dict[str, str]]) -> dict[str, dict[str, int]]:
    counts: dict[str, Counter] = defaultdict(Counter)
    for row in rows:
        counts[row["split"]][row["genre"]] += 1
    return {
        split: dict(sorted(split_counts.items()))
        for split, split_counts in sorted(counts.items())
    }


def write_rows(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(REQUIRED_FIELDS))
        writer.writeheader()
        writer.writerows(rows)


def prepare_expanded_protocol(
    full_path: Path,
    balanced_path: Path,
    output_path: Path,
    report_path: Path,
) -> dict[str, object]:
    ensure_project_dirs()
    full_rows = read_rows(full_path)
    balanced_rows = read_rows(balanced_path)
    expanded_rows = build_expanded_rows(full_rows, balanced_rows)
    write_rows(output_path, expanded_rows)

    balanced_test = [row for row in balanced_rows if row["split"] == "test"]
    expanded_test = [row for row in expanded_rows if row["split"] == "test"]
    report = {
        "full_source": str(full_path),
        "balanced_source": str(balanced_path),
        "output": str(output_path),
        "full_rows": len(full_rows),
        "balanced_rows": len(balanced_rows),
        "expanded_rows": len(expanded_rows),
        "expanded_distribution": distribution(expanded_rows),
        "test_rows": len(expanded_test),
        "test_matches_balanced_exactly": {
            row_key(row) for row in balanced_test
        }
        == {row_key(row) for row in expanded_test},
    }
    write_json(report_path, report)
    report["report_path"] = str(report_path)
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Usa todo o treino disponivel e preserva o teste balanceado."
    )
    parser.add_argument("--full", type=Path, default=KAGGLE_FULL_DATA)
    parser.add_argument("--balanced", type=Path, default=KAGGLE_BALANCED_DATA)
    parser.add_argument("--output", type=Path, default=KAGGLE_EXPANDED_DATA)
    parser.add_argument("--report", type=Path, default=KAGGLE_EXPANDED_REPORT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = prepare_expanded_protocol(
        args.full,
        args.balanced,
        args.output,
        args.report,
    )
    print(f"Dataset expandido: {report['output']}")
    print(f"Linhas: {report['expanded_rows']}")
    print(f"Teste identico ao balanceado: {report['test_matches_balanced_exactly']}")
    print(f"Relatorio: {report['report_path']}")


if __name__ == "__main__":
    main()
