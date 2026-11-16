from __future__ import annotations

import argparse
import csv
import random
from collections import Counter, defaultdict
from pathlib import Path

from .config import (
    DEFAULT_RANDOM_STATE,
    UFMG_BALANCED_GROUP_DATA,
    UFMG_FULL_DATA,
    UFMG_PREPARATION_REPORT,
    UFMG_SOURCE_DATA,
    UFMG_SPLIT_MANIFEST,
    ensure_project_dirs,
)
from .io_utils import write_json
from .prepare_kaggle_vagalume import (
    SPLIT_NAMES,
    TARGET_GENRE_ALIASES,
    apply_splits,
    nested_distribution,
    normalize_lyrics_for_deduplication,
    stable_hash,
    write_dataset,
    write_split_manifest,
)
from .preprocessing import clean_lyrics, normalize_label, word_count


REQUIRED_COLUMNS = {
    "artist": "id do artista",
    "lyrics": "letra tratada",
    "genre": "genero",
}


def resolve_columns(fieldnames: list[str] | None) -> dict[str, str]:
    normalized = {normalize_label(name): name for name in (fieldnames or []) if name}
    missing = [name for name in REQUIRED_COLUMNS.values() if name not in normalized]
    if missing:
        raise SystemExit(f"Colunas ausentes na fonte UFMG: {missing}")
    return {key: normalized[name] for key, name in REQUIRED_COLUMNS.items()}


def collect_candidates(
    source_path: Path,
    *,
    min_words: int,
) -> tuple[list[dict[str, str]], dict[str, object]]:
    rows_by_hash: dict[str, dict[str, str]] = {}
    conflicting_hashes: set[str] = set()
    stats = Counter()
    source_genres_by_group: dict[str, set[str]] = defaultdict(set)
    source_rows_by_group = Counter()

    with source_path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        columns = resolve_columns(reader.fieldnames)
        for source_row in reader:
            stats["rows_read"] += 1
            genre_key = normalize_label(source_row.get(columns["genre"]) or "")
            genre = TARGET_GENRE_ALIASES.get(genre_key)
            if genre is None:
                stats["excluded_genre"] += 1
                continue

            artist = (source_row.get(columns["artist"]) or "").strip()
            if not artist:
                stats["missing_artist"] += 1
                continue
            lyrics = clean_lyrics(source_row.get(columns["lyrics"]) or "")
            if not lyrics:
                stats["missing_lyrics"] += 1
                continue
            if word_count(lyrics) < min_words:
                stats["too_short"] += 1
                continue

            group_id = stable_hash(artist.casefold(), length=16)
            source_genres_by_group[group_id].add(genre)
            source_rows_by_group[group_id] += 1
            normalized_lyrics = normalize_lyrics_for_deduplication(lyrics)
            lyric_hash = stable_hash(normalized_lyrics)
            if lyric_hash in conflicting_hashes:
                stats["duplicate_conflict_extra"] += 1
                continue
            existing = rows_by_hash.get(lyric_hash)
            if existing:
                if existing["genre"] == genre:
                    stats["duplicates_same_genre"] += 1
                    continue
                del rows_by_hash[lyric_hash]
                conflicting_hashes.add(lyric_hash)
                stats["duplicates_conflicting_genres"] += 1
                continue

            rows_by_hash[lyric_hash] = {
                "lyrics": lyrics,
                "genre": genre,
                "group_id": group_id,
                "lyric_id": lyric_hash[:20],
            }

    rows = list(rows_by_hash.values())
    genres_by_group: dict[str, set[str]] = defaultdict(set)
    rows_by_group = Counter()
    for row in rows:
        genres_by_group[row["group_id"]].add(row["genre"])
        rows_by_group[row["group_id"]] += 1
    ambiguous_groups = {
        group_id for group_id, genres in genres_by_group.items() if len(genres) > 1
    }
    ambiguous_source_groups = {
        group_id
        for group_id, genres in source_genres_by_group.items()
        if len(genres) > 1
    }
    report = {
        **{
            key: stats[key]
            for key in (
                "rows_read",
                "excluded_genre",
                "missing_artist",
                "missing_lyrics",
                "too_short",
                "duplicates_same_genre",
                "duplicates_conflicting_genres",
                "duplicate_conflict_extra",
            )
        },
        "rows_after_cleaning": len(rows),
        "class_distribution_after_cleaning": dict(
            sorted(Counter(row["genre"] for row in rows).items())
        ),
        "source_artists": len(source_genres_by_group),
        "source_artists_with_multiple_target_genres": len(ambiguous_source_groups),
        "source_rows_from_artists_with_multiple_target_genres": sum(
            source_rows_by_group[group_id] for group_id in ambiguous_source_groups
        ),
        "artists_after_cleaning": len(genres_by_group),
        "artists_with_multiple_target_genres": len(ambiguous_groups),
        "rows_from_artists_with_multiple_target_genres": sum(
            rows_by_group[group_id] for group_id in ambiguous_groups
        ),
    }
    return rows, report


def assign_mixed_group_splits(
    rows: list[dict[str, str]],
    *,
    valid_size: float,
    test_size: float,
    random_state: int,
) -> dict[str, str]:
    ratios = {
        "train": 1.0 - valid_size - test_size,
        "valid": valid_size,
        "test": test_size,
    }
    groups: dict[str, Counter] = defaultdict(Counter)
    totals = Counter()
    for row in rows:
        groups[row["group_id"]][row["genre"]] += 1
        totals[row["genre"]] += 1

    targets = {
        split: {genre: totals[genre] * ratios[split] for genre in totals}
        for split in SPLIT_NAMES
    }
    current = {split: Counter() for split in SPLIT_NAMES}
    current_totals = Counter()
    target_totals = {
        split: len(rows) * ratios[split] for split in SPLIT_NAMES
    }

    ordered_groups = list(groups.items())
    rng = random.Random(random_state)
    rng.shuffle(ordered_groups)
    ordered_groups.sort(key=lambda item: sum(item[1].values()), reverse=True)

    assignments: dict[str, str] = {}
    for group_id, genre_counts in ordered_groups:
        group_size = sum(genre_counts.values())
        candidate_scores: list[tuple[float, str]] = []
        for candidate in SPLIT_NAMES:
            score = 0.0
            for split in SPLIT_NAMES:
                for genre in totals:
                    value = current[split][genre]
                    if split == candidate:
                        value += genre_counts[genre]
                    target = targets[split][genre]
                    score += ((value - target) / max(target, 1.0)) ** 2
                total_value = current_totals[split]
                if split == candidate:
                    total_value += group_size
                score += 0.25 * (
                    (total_value - target_totals[split])
                    / max(target_totals[split], 1.0)
                ) ** 2
            candidate_scores.append((score, candidate))

        _, selected = min(
            candidate_scores,
            key=lambda item: (item[0], SPLIT_NAMES.index(item[1])),
        )
        assignments[group_id] = selected
        current[selected].update(genre_counts)
        current_totals[selected] += group_size

    return assignments


def balance_each_split(
    rows: list[dict[str, str]],
    *,
    random_state: int,
) -> tuple[list[dict[str, str]], dict[str, int]]:
    genres = sorted({row["genre"] for row in rows})
    by_split_genre: dict[str, dict[str, list[dict[str, str]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for row in rows:
        by_split_genre[row["split"]][row["genre"]].append(row)

    targets: dict[str, int] = {}
    balanced: list[dict[str, str]] = []
    for split in SPLIT_NAMES:
        available = by_split_genre[split]
        if any(not available.get(genre) for genre in genres):
            raise RuntimeError(f"A divisao {split} nao contem todos os generos.")
        target = min(len(available[genre]) for genre in genres)
        targets[split] = target
        for genre in genres:
            candidates = available[genre]
            rng = random.Random(f"{random_state}:{split}:{genre}")
            balanced.extend(dict(row) for row in rng.sample(candidates, target))

    balanced.sort(
        key=lambda row: (row["genre"], row["split"], row["group_id"], row["lyric_id"])
    )
    return balanced, targets


def prepare_ufmg_dataset(
    source_path: Path,
    full_output_path: Path,
    balanced_output_path: Path,
    manifest_path: Path,
    report_path: Path,
    *,
    min_words: int = 5,
    valid_size: float = 0.15,
    test_size: float = 0.15,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> dict[str, object]:
    if valid_size < 0 or test_size < 0 or valid_size + test_size >= 1:
        raise SystemExit("valid-size e test-size devem somar menos que 1.")
    ensure_project_dirs()
    rows, source_report = collect_candidates(source_path, min_words=min_words)
    if not rows:
        raise SystemExit("Nenhuma letra permaneceu depois dos filtros da UFMG.")

    assignments = assign_mixed_group_splits(
        rows,
        valid_size=valid_size,
        test_size=test_size,
        random_state=random_state,
    )
    apply_splits(rows, assignments)
    rows.sort(key=lambda row: (row["genre"], row["split"], row["group_id"], row["lyric_id"]))
    balanced_rows, per_split_target = balance_each_split(
        rows,
        random_state=random_state,
    )

    write_dataset(full_output_path, rows)
    write_dataset(balanced_output_path, balanced_rows)
    write_split_manifest(manifest_path, rows)

    group_splits: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        group_splits[row["group_id"]].add(row["split"])
    report = {
        "source": str(source_path),
        "parameters": {
            "min_words": min_words,
            "valid_size": valid_size,
            "test_size": test_size,
            "random_state": random_state,
        },
        "source_audit": source_report,
        "full_dataset": {
            "rows": len(rows),
            "class_distribution": dict(sorted(Counter(row["genre"] for row in rows).items())),
            "split_distribution": nested_distribution(rows),
            "groups": len(group_splits),
            "groups_in_multiple_splits": sum(
                len(splits) > 1 for splits in group_splits.values()
            ),
            "output": str(full_output_path),
        },
        "balanced_dataset": {
            "rows": len(balanced_rows),
            "rows_per_genre_by_split": per_split_target,
            "class_distribution": dict(
                sorted(Counter(row["genre"] for row in balanced_rows).items())
            ),
            "split_distribution": nested_distribution(balanced_rows),
            "output": str(balanced_output_path),
        },
        "manifest": str(manifest_path),
        "model_input_columns": ["lyrics"],
        "target_column": "genre",
        "control_columns_not_used_as_features": ["split", "group_id"],
    }
    write_json(report_path, report)
    report["report_path"] = str(report_path)
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepara a fonte UFMG com divisao por artista e teste balanceado."
    )
    parser.add_argument("--source", type=Path, default=UFMG_SOURCE_DATA)
    parser.add_argument("--full-output", type=Path, default=UFMG_FULL_DATA)
    parser.add_argument("--balanced-output", type=Path, default=UFMG_BALANCED_GROUP_DATA)
    parser.add_argument("--manifest-output", type=Path, default=UFMG_SPLIT_MANIFEST)
    parser.add_argument("--report-output", type=Path, default=UFMG_PREPARATION_REPORT)
    parser.add_argument("--min-words", type=int, default=5)
    parser.add_argument("--valid-size", type=float, default=0.15)
    parser.add_argument("--test-size", type=float, default=0.15)
    parser.add_argument("--random-state", type=int, default=DEFAULT_RANDOM_STATE)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = prepare_ufmg_dataset(
        args.source,
        args.full_output,
        args.balanced_output,
        args.manifest_output,
        args.report_output,
        min_words=args.min_words,
        valid_size=args.valid_size,
        test_size=args.test_size,
        random_state=args.random_state,
    )
    print(f"Dataset completo: {report['full_dataset']['output']}")
    print(f"Dataset balanceado por divisao: {report['balanced_dataset']['output']}")
    print(f"Total completo: {report['full_dataset']['rows']}")
    print(f"Total balanceado: {report['balanced_dataset']['rows']}")
    print(f"Relatorio: {report['report_path']}")


if __name__ == "__main__":
    main()
