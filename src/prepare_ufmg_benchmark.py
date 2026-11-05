"""Build the fixed UFMG benchmark used by all model families."""

from __future__ import annotations

import argparse
import csv
import hashlib
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from src.config import (
    DEFAULT_RANDOM_STATE,
    UFMG_BENCHMARK_DATA,
    UFMG_BENCHMARK_MANIFEST,
    UFMG_BENCHMARK_REPORT,
    UFMG_SOURCE_DATA,
    ensure_project_dirs,
)
from src.io_utils import write_json
from src.prepare_kaggle_vagalume import stable_hash
from src.prepare_ufmg import collect_candidates


DATASET_FIELDS = (
    "lyrics",
    "genre",
    "group_id",
    "lyric_id",
    "split",
    "artist_fold",
    "song_fold",
)
MANIFEST_FIELDS = (
    "lyric_id",
    "group_id",
    "genre",
    "split",
    "artist_fold",
    "song_fold",
)


def file_md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def deterministic_key(value: str, random_state: int, scope: str) -> str:
    return stable_hash(f"{random_state}:{scope}:{value}")


def sorted_deterministically(
    rows: Iterable[dict[str, object]], random_state: int, scope: str
) -> list[dict[str, object]]:
    return sorted(
        rows,
        key=lambda row: (
            deterministic_key(str(row["lyric_id"]), random_state, scope),
            str(row["lyric_id"]),
        ),
    )


def cap_rows_per_group(
    rows: list[dict[str, object]], max_per_group: int, random_state: int
) -> list[dict[str, object]]:
    if max_per_group < 1:
        raise ValueError("max_per_group must be at least 1")

    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["group_id"])].append(row)

    selected: list[dict[str, object]] = []
    for group_id, group_rows in sorted(grouped.items()):
        ordered = sorted_deterministically(
            group_rows, random_state, f"group:{group_id}"
        )
        selected.extend(ordered[:max_per_group])
    return selected


def cap_rows_per_genre_preserving_groups(
    rows: list[dict[str, object]], max_per_genre: int, random_state: int
) -> list[dict[str, object]]:
    """Cap classes while retaining at least one song from every artist."""
    if max_per_genre < 1:
        raise ValueError("max_per_genre must be at least 1")

    by_genre: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        by_genre[str(row["genre"])].append(row)

    selected: list[dict[str, object]] = []
    for genre, genre_rows in sorted(by_genre.items()):
        by_group: dict[str, list[dict[str, object]]] = defaultdict(list)
        for row in genre_rows:
            by_group[str(row["group_id"])].append(row)

        if len(by_group) > max_per_genre:
            raise ValueError(
                f"Genre {genre!r} has {len(by_group)} groups, more than the "
                f"max_per_genre={max_per_genre} cap"
            )

        chosen_ids: set[str] = set()
        genre_selected: list[dict[str, object]] = []
        for group_id, group_rows in sorted(by_group.items()):
            first = sorted_deterministically(
                group_rows, random_state, f"genre:{genre}:group:{group_id}"
            )[0]
            genre_selected.append(first)
            chosen_ids.add(str(first["lyric_id"]))

        remaining = [
            row for row in genre_rows if str(row["lyric_id"]) not in chosen_ids
        ]
        remaining = sorted_deterministically(
            remaining, random_state, f"genre:{genre}:remaining"
        )
        available_slots = max_per_genre - len(genre_selected)
        genre_selected.extend(remaining[:available_slots])
        selected.extend(genre_selected)

    return selected


def validate_source_rows(rows: list[dict[str, object]]) -> None:
    if not rows:
        raise ValueError("No valid rows were found in the UFMG source")

    lyric_ids = [str(row["lyric_id"]) for row in rows]
    if len(lyric_ids) != len(set(lyric_ids)):
        raise ValueError("Duplicate lyric_id values found")

    genres_by_group: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        genres_by_group[str(row["group_id"])].add(str(row["genre"]))
    conflicts = {
        group_id: genres
        for group_id, genres in genres_by_group.items()
        if len(genres) != 1
    }
    if conflicts:
        raise ValueError(
            f"Found {len(conflicts)} artist groups associated with multiple genres"
        )


def assign_grouped_test_split(
    rows: list[dict[str, object]],
    test_size: float,
    min_test_groups: int,
    n_splits: int,
    random_state: int,
) -> list[dict[str, object]]:
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1")
    if min_test_groups < 1:
        raise ValueError("min_test_groups must be at least 1")

    groups_by_genre: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        groups_by_genre[str(row["genre"])].add(str(row["group_id"]))

    test_groups: set[str] = set()
    for genre, groups in sorted(groups_by_genre.items()):
        ordered = sorted(
            groups,
            key=lambda group_id: (
                deterministic_key(group_id, random_state, f"test:{genre}"),
                group_id,
            ),
        )
        requested = max(min_test_groups, round(len(ordered) * test_size))
        max_allowed = len(ordered) - n_splits
        if max_allowed < min_test_groups:
            raise ValueError(
                f"Genre {genre!r} needs at least {min_test_groups + n_splits} "
                "artist groups for the requested test and folds"
            )
        test_groups.update(ordered[: min(requested, max_allowed)])

    assigned: list[dict[str, object]] = []
    for row in rows:
        item = dict(row)
        item["split"] = (
            "test" if str(item["group_id"]) in test_groups else "development"
        )
        assigned.append(item)
    return assigned


def assign_fixed_folds(
    rows: list[dict[str, object]], n_splits: int, random_state: int
) -> list[dict[str, object]]:
    assigned = [dict(row) for row in rows]
    development_indices = [
        index for index, row in enumerate(assigned) if row["split"] == "development"
    ]
    labels = [str(assigned[index]["genre"]) for index in development_indices]
    groups = [str(assigned[index]["group_id"]) for index in development_indices]
    dummy_x = [[0] for _ in development_indices]

    artist_folds = [-1] * len(development_indices)
    artist_splitter = StratifiedGroupKFold(
        n_splits=n_splits, shuffle=True, random_state=random_state
    )
    for fold, (_, validation_indices) in enumerate(
        artist_splitter.split(dummy_x, labels, groups)
    ):
        for index in validation_indices:
            artist_folds[index] = fold

    song_folds = [-1] * len(development_indices)
    song_splitter = StratifiedKFold(
        n_splits=n_splits, shuffle=True, random_state=random_state
    )
    for fold, (_, validation_indices) in enumerate(song_splitter.split(dummy_x, labels)):
        for index in validation_indices:
            song_folds[index] = fold

    if -1 in artist_folds or -1 in song_folds:
        raise RuntimeError("At least one development row did not receive a fold")

    for local_index, row_index in enumerate(development_indices):
        assigned[row_index]["artist_fold"] = artist_folds[local_index]
        assigned[row_index]["song_fold"] = song_folds[local_index]

    for row in assigned:
        if row["split"] == "test":
            row["artist_fold"] = -1
            row["song_fold"] = -1

    return assigned


def distribution(
    rows: Iterable[dict[str, object]], key: str
) -> dict[str, int]:
    return dict(sorted(Counter(str(row[key]) for row in rows).items()))


def group_distribution(rows: Iterable[dict[str, object]]) -> dict[str, int]:
    groups: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        groups[str(row["genre"])].add(str(row["group_id"]))
    return {genre: len(group_ids) for genre, group_ids in sorted(groups.items())}


def stage_summary(rows: list[dict[str, object]]) -> dict[str, object]:
    return {
        "rows": len(rows),
        "groups": len({str(row["group_id"]) for row in rows}),
        "rows_by_genre": distribution(rows, "genre"),
        "groups_by_genre": group_distribution(rows),
    }


def validate_benchmark(
    rows: list[dict[str, object]], n_splits: int
) -> dict[str, object]:
    development = [row for row in rows if row["split"] == "development"]
    test = [row for row in rows if row["split"] == "test"]
    development_groups = {str(row["group_id"]) for row in development}
    test_groups = {str(row["group_id"]) for row in test}
    overlap = development_groups & test_groups
    if overlap:
        raise ValueError(f"Found {len(overlap)} artist groups across development/test")

    artist_folds_by_group: dict[str, set[int]] = defaultdict(set)
    for row in development:
        artist_folds_by_group[str(row["group_id"])].add(int(row["artist_fold"]))
    artist_fold_conflicts = {
        group_id: folds
        for group_id, folds in artist_folds_by_group.items()
        if len(folds) != 1
    }
    if artist_fold_conflicts:
        raise ValueError(
            f"Found {len(artist_fold_conflicts)} groups split across artist folds"
        )

    expected_genres = {str(row["genre"]) for row in rows}
    fold_summaries: dict[str, dict[str, object]] = {}
    for fold_column in ("artist_fold", "song_fold"):
        summaries: dict[str, object] = {}
        for fold in range(n_splits):
            fold_rows = [row for row in development if int(row[fold_column]) == fold]
            fold_genres = {str(row["genre"]) for row in fold_rows}
            if fold_genres != expected_genres:
                missing = sorted(expected_genres - fold_genres)
                raise ValueError(f"{fold_column} {fold} is missing genres: {missing}")
            summaries[str(fold)] = stage_summary(fold_rows)
        fold_summaries[fold_column] = summaries

    song_folds_by_group: dict[str, set[int]] = defaultdict(set)
    for row in development:
        song_folds_by_group[str(row["group_id"])].add(int(row["song_fold"]))
    leaking_song_groups = sum(
        1 for folds in song_folds_by_group.values() if len(folds) > 1
    )

    return {
        "development_test_group_overlap": 0,
        "artist_fold_group_conflicts": 0,
        "song_fold_groups_spanning_multiple_folds": leaking_song_groups,
        "folds": fold_summaries,
    }


def build_benchmark(
    source_rows: list[dict[str, object]],
    max_per_group: int,
    max_per_genre: int,
    test_size: float,
    min_test_groups: int,
    n_splits: int,
    random_state: int,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    validate_source_rows(source_rows)
    group_capped = cap_rows_per_group(source_rows, max_per_group, random_state)
    genre_capped = cap_rows_per_genre_preserving_groups(
        group_capped, max_per_genre, random_state
    )
    split_rows = assign_grouped_test_split(
        genre_capped,
        test_size=test_size,
        min_test_groups=min_test_groups,
        n_splits=n_splits,
        random_state=random_state,
    )
    benchmark = assign_fixed_folds(split_rows, n_splits, random_state)
    benchmark.sort(key=lambda row: (str(row["genre"]), str(row["lyric_id"])))
    validation = validate_benchmark(benchmark, n_splits)

    development = [row for row in benchmark if row["split"] == "development"]
    test = [row for row in benchmark if row["split"] == "test"]
    report = {
        "parameters": {
            "max_per_group": max_per_group,
            "max_per_genre": max_per_genre,
            "test_size": test_size,
            "min_test_groups": min_test_groups,
            "n_splits": n_splits,
            "random_state": random_state,
        },
        "stages": {
            "source": stage_summary(source_rows),
            "after_group_cap": stage_summary(group_capped),
            "after_genre_cap": stage_summary(genre_capped),
            "development": stage_summary(development),
            "test": stage_summary(test),
        },
        "validation": validation,
    }
    return benchmark, report


def write_csv(
    rows: list[dict[str, object]], path: Path, fields: tuple[str, ...]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=UFMG_SOURCE_DATA)
    parser.add_argument("--output", type=Path, default=UFMG_BENCHMARK_DATA)
    parser.add_argument("--manifest", type=Path, default=UFMG_BENCHMARK_MANIFEST)
    parser.add_argument("--report", type=Path, default=UFMG_BENCHMARK_REPORT)
    parser.add_argument("--max-per-artist", type=int, default=20)
    parser.add_argument("--max-per-genre", type=int, default=800)
    parser.add_argument("--test-size", type=float, default=0.20)
    parser.add_argument("--min-test-artists", type=int, default=5)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--min-words", type=int, default=5)
    parser.add_argument("--random-state", type=int, default=DEFAULT_RANDOM_STATE)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_project_dirs()
    source_rows, source_audit = collect_candidates(
        args.source, min_words=args.min_words
    )
    benchmark, report = build_benchmark(
        source_rows,
        max_per_group=args.max_per_artist,
        max_per_genre=args.max_per_genre,
        test_size=args.test_size,
        min_test_groups=args.min_test_artists,
        n_splits=args.folds,
        random_state=args.random_state,
    )
    report["source"] = {
        "path": str(args.source),
        "md5": file_md5(args.source),
        "minimum_words": args.min_words,
        "audit": source_audit,
    }
    write_csv(benchmark, args.output, DATASET_FIELDS)
    write_csv(benchmark, args.manifest, MANIFEST_FIELDS)
    report["outputs"] = {
        "dataset": {
            "path": str(args.output),
            "sha256": file_sha256(args.output),
        },
        "manifest": {
            "path": str(args.manifest),
            "sha256": file_sha256(args.manifest),
        },
        "report": str(args.report),
    }
    write_json(args.report, report)

    print(f"Benchmark: {args.output} ({len(benchmark)} rows)")
    print(f"Manifest: {args.manifest}")
    print(f"Report: {args.report}")


if __name__ == "__main__":
    main()
