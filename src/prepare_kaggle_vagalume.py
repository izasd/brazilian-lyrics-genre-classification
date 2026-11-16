from __future__ import annotations

import argparse
import csv
import hashlib
import random
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from .config import (
    DEFAULT_RANDOM_STATE,
    DEFAULT_RAW_DATA,
    KAGGLE_ARTISTS_DATA,
    KAGGLE_BALANCED_DATA,
    KAGGLE_FULL_DATA,
    KAGGLE_LYRICS_DATA,
    KAGGLE_PREPARATION_REPORT,
    KAGGLE_SPLIT_MANIFEST,
    ensure_project_dirs,
)
from .io_utils import write_json
from .preprocessing import clean_lyrics, normalize_label, word_count


TARGET_GENRE_ALIASES = {
    normalize_label("Forró"): "forró",
    normalize_label("Gospel/Religioso"): "gospel/religioso",
    normalize_label("MPB"): "mpb",
    normalize_label("Pop"): "pop",
    normalize_label("Rap"): "rap",
    normalize_label("Hip Hop"): "rap",
    normalize_label("Rock"): "rock",
    normalize_label("Romântico"): "romântico",
    normalize_label("Samba"): "samba",
    normalize_label("Sertanejo"): "sertanejo",
}
SPLIT_NAMES = ("train", "valid", "test")


@dataclass(frozen=True)
class ArtistProfile:
    genre: str | None
    group_id: str
    status: str


def classify_artist_genres(raw_genres: str) -> tuple[str | None, str]:
    target_genres = {
        TARGET_GENRE_ALIASES[token]
        for item in (raw_genres or "").split(";")
        if (token := normalize_label(item)) in TARGET_GENRE_ALIASES
    }
    if len(target_genres) == 1:
        return next(iter(target_genres)), "eligible"
    if len(target_genres) > 1:
        return None, "ambiguous_target_genres"
    return None, "no_target_genre"


def stable_hash(value: str, *, length: int | None = None) -> str:
    digest = hashlib.sha256(value.encode("utf-8")).hexdigest()
    return digest[:length] if length else digest


def normalize_lyrics_for_deduplication(text: str) -> str:
    text = clean_lyrics(text, lowercase=True)
    text = unicodedata.normalize("NFKC", text)
    text = "".join(char if char.isalnum() else " " for char in text)
    return " ".join(text.split())


def load_artist_profiles(path: Path) -> tuple[dict[str, ArtistProfile], dict[str, object]]:
    profiles: dict[str, ArtistProfile] = {}
    status_counts = Counter()
    target_counts = Counter()

    with path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        required = {"Genres", "Link"}
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise SystemExit(f"Colunas ausentes em {path}: {sorted(missing)}")

        for row in reader:
            link = (row.get("Link") or "").strip()
            if not link:
                status_counts["missing_link"] += 1
                continue
            genre, status = classify_artist_genres(row.get("Genres") or "")
            profile = ArtistProfile(
                genre=genre,
                group_id=stable_hash(link.casefold(), length=16),
                status=status,
            )
            profiles[link] = profile
            status_counts[status] += 1
            if genre:
                target_counts[genre] += 1

    report = {
        "rows_loaded": len(profiles),
        "status_counts": dict(sorted(status_counts.items())),
        "eligible_artists_by_genre": dict(sorted(target_counts.items())),
    }
    return profiles, report


def load_existing_lyrics_hashes(path: Path | None) -> set[str]:
    if path is None or not path.exists():
        return set()

    hashes: set[str] = set()
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if "lyrics" not in (reader.fieldnames or []):
            raise SystemExit(f"Coluna 'lyrics' ausente em {path}.")
        for row in reader:
            normalized = normalize_lyrics_for_deduplication(row.get("lyrics") or "")
            if normalized:
                hashes.add(stable_hash(normalized))
    return hashes


def collect_candidates(
    lyrics_path: Path,
    profiles: dict[str, ArtistProfile],
    *,
    language: str,
    min_words: int,
    existing_hashes: set[str],
    exclude_existing_overlap: bool,
) -> tuple[list[dict[str, str]], dict[str, object]]:
    rows_by_hash: dict[str, dict[str, str]] = {}
    conflicting_hashes: set[str] = set()
    stats = Counter()
    languages = Counter()

    with lyrics_path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        required = {"ALink", "Lyric", "language"}
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise SystemExit(f"Colunas ausentes em {lyrics_path}: {sorted(missing)}")

        for source_row in reader:
            stats["rows_read"] += 1
            row_language = (source_row.get("language") or "").strip().lower()
            languages[row_language or "<missing>"] += 1
            if row_language != language:
                stats["other_language"] += 1
                continue

            link = (source_row.get("ALink") or "").strip()
            profile = profiles.get(link)
            if profile is None:
                stats["artist_not_found"] += 1
                continue
            if profile.genre is None:
                stats[profile.status] += 1
                continue

            lyrics = clean_lyrics(source_row.get("Lyric") or "")
            if not lyrics:
                stats["missing_lyrics"] += 1
                continue
            if word_count(lyrics) < min_words:
                stats["too_short"] += 1
                continue

            normalized = normalize_lyrics_for_deduplication(lyrics)
            lyric_hash = stable_hash(normalized)
            if lyric_hash in existing_hashes:
                stats["overlap_with_existing_dataset"] += 1
                if exclude_existing_overlap:
                    continue
            if lyric_hash in conflicting_hashes:
                stats["duplicate_conflict_extra"] += 1
                continue

            existing = rows_by_hash.get(lyric_hash)
            if existing:
                if existing["genre"] == profile.genre:
                    stats["duplicates_same_genre"] += 1
                    continue
                del rows_by_hash[lyric_hash]
                conflicting_hashes.add(lyric_hash)
                stats["duplicates_conflicting_genres"] += 1
                continue

            rows_by_hash[lyric_hash] = {
                "lyrics": lyrics,
                "genre": profile.genre,
                "group_id": profile.group_id,
                "lyric_id": lyric_hash[:20],
            }

    rows = list(rows_by_hash.values())
    report = {
        **{
            key: stats[key]
            for key in (
                "rows_read",
                "other_language",
                "artist_not_found",
                "ambiguous_target_genres",
                "no_target_genre",
                "missing_lyrics",
                "too_short",
                "overlap_with_existing_dataset",
                "duplicates_same_genre",
                "duplicates_conflicting_genres",
                "duplicate_conflict_extra",
            )
        },
        "language_distribution": dict(languages.most_common()),
        "rows_after_cleaning": len(rows),
        "class_distribution_after_cleaning": dict(
            sorted(Counter(row["genre"] for row in rows).items())
        ),
    }
    return rows, report


def compute_split_targets(total: int, valid_size: float, test_size: float) -> dict[str, int]:
    valid = round(total * valid_size)
    test = round(total * test_size)
    return {"train": total - valid - test, "valid": valid, "test": test}


def assign_group_splits(
    rows: list[dict[str, str]],
    *,
    valid_size: float,
    test_size: float,
    random_state: int,
) -> dict[str, str]:
    groups_by_genre: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for row in rows:
        groups_by_genre[row["genre"]][row["group_id"]] += 1

    assignments: dict[str, str] = {}
    for genre in sorted(groups_by_genre):
        groups = list(groups_by_genre[genre].items())
        rng = random.Random(f"{random_state}:{genre}")
        rng.shuffle(groups)
        groups.sort(key=lambda item: item[1], reverse=True)

        targets = compute_split_targets(sum(size for _, size in groups), valid_size, test_size)
        current = Counter()
        for group_id, size in groups:
            split = max(
                SPLIT_NAMES,
                key=lambda name: (
                    targets[name] - current[name],
                    targets[name],
                    -SPLIT_NAMES.index(name),
                ),
            )
            assignments[group_id] = split
            current[split] += size

    return assignments


def apply_splits(rows: list[dict[str, str]], assignments: dict[str, str]) -> None:
    for row in rows:
        row["split"] = assignments[row["group_id"]]


def balance_rows(
    rows: list[dict[str, str]],
    *,
    max_per_genre: int | None,
    valid_size: float,
    test_size: float,
    random_state: int,
) -> tuple[list[dict[str, str]], int]:
    rows_by_genre_split: dict[str, dict[str, list[dict[str, str]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for row in rows:
        rows_by_genre_split[row["genre"]][row["split"]].append(row)

    class_counts = Counter(row["genre"] for row in rows)
    target = min(class_counts.values())
    if max_per_genre is not None:
        target = min(target, max_per_genre)

    balanced: list[dict[str, str]] = []
    desired = compute_split_targets(target, valid_size, test_size)
    for genre in sorted(rows_by_genre_split):
        available = {
            split: len(rows_by_genre_split[genre].get(split, [])) for split in SPLIT_NAMES
        }
        allocation = {split: min(desired[split], available[split]) for split in SPLIT_NAMES}
        remaining = target - sum(allocation.values())
        while remaining:
            candidates = [
                split for split in SPLIT_NAMES if allocation[split] < available[split]
            ]
            if not candidates:
                raise RuntimeError(f"Nao foi possivel balancear o genero {genre}.")
            split = max(candidates, key=lambda name: available[name] - allocation[name])
            allocation[split] += 1
            remaining -= 1

        for split in SPLIT_NAMES:
            candidates = rows_by_genre_split[genre].get(split, [])
            rng = random.Random(f"{random_state}:{genre}:{split}")
            selected = rng.sample(candidates, allocation[split])
            balanced.extend(dict(row) for row in selected)

    balanced.sort(key=lambda row: (row["genre"], row["split"], row["group_id"], row["lyric_id"]))
    return balanced, target


def write_dataset(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["lyrics", "genre", "split", "group_id"]
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows({field: row[field] for field in fields} for row in rows)


def write_split_manifest(path: Path, rows: list[dict[str, str]]) -> None:
    groups: dict[tuple[str, str, str], int] = Counter(
        (row["group_id"], row["genre"], row["split"]) for row in rows
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        fields = ["group_id", "genre", "split", "songs"]
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for (group_id, genre, split), songs in sorted(groups.items()):
            writer.writerow(
                {"group_id": group_id, "genre": genre, "split": split, "songs": songs}
            )


def nested_distribution(rows: list[dict[str, str]]) -> dict[str, dict[str, int]]:
    distribution: dict[str, Counter] = defaultdict(Counter)
    for row in rows:
        distribution[row["split"]][row["genre"]] += 1
    return {
        split: dict(sorted(distribution[split].items()))
        for split in SPLIT_NAMES
    }


def prepare_kaggle_dataset(
    artists_path: Path,
    lyrics_path: Path,
    full_output_path: Path,
    balanced_output_path: Path,
    manifest_path: Path,
    report_path: Path,
    *,
    existing_data_path: Path | None,
    language: str = "pt",
    min_words: int = 5,
    max_per_genre: int | None = None,
    valid_size: float = 0.15,
    test_size: float = 0.15,
    random_state: int = DEFAULT_RANDOM_STATE,
    exclude_existing_overlap: bool = True,
) -> dict[str, object]:
    if valid_size < 0 or test_size < 0 or valid_size + test_size >= 1:
        raise SystemExit("valid-size e test-size devem ser positivos e somar menos que 1.")
    if max_per_genre is not None and max_per_genre < 1:
        raise SystemExit("max-per-genre deve ser maior que zero.")

    ensure_project_dirs()
    profiles, artist_report = load_artist_profiles(artists_path)
    existing_hashes = load_existing_lyrics_hashes(existing_data_path)
    rows, lyric_report = collect_candidates(
        lyrics_path,
        profiles,
        language=language.lower(),
        min_words=min_words,
        existing_hashes=existing_hashes,
        exclude_existing_overlap=exclude_existing_overlap,
    )
    if not rows:
        raise SystemExit("Nenhuma letra permaneceu depois dos filtros.")

    assignments = assign_group_splits(
        rows,
        valid_size=valid_size,
        test_size=test_size,
        random_state=random_state,
    )
    apply_splits(rows, assignments)
    rows.sort(key=lambda row: (row["genre"], row["split"], row["group_id"], row["lyric_id"]))
    balanced_rows, target = balance_rows(
        rows,
        max_per_genre=max_per_genre,
        valid_size=valid_size,
        test_size=test_size,
        random_state=random_state,
    )

    write_dataset(full_output_path, rows)
    write_dataset(balanced_output_path, balanced_rows)
    write_split_manifest(manifest_path, rows)

    group_splits: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        group_splits[row["group_id"]].add(row["split"])
    leaking_groups = sum(len(splits) > 1 for splits in group_splits.values())

    report = {
        "source": {
            "artists": str(artists_path),
            "lyrics": str(lyrics_path),
            "language": language.lower(),
        },
        "parameters": {
            "min_words": min_words,
            "max_per_genre": max_per_genre,
            "valid_size": valid_size,
            "test_size": test_size,
            "random_state": random_state,
            "exclude_existing_overlap": exclude_existing_overlap,
            "existing_data": str(existing_data_path) if existing_data_path else None,
        },
        "genre_mapping": dict(sorted(TARGET_GENRE_ALIASES.items())),
        "artists": artist_report,
        "lyrics": lyric_report,
        "full_dataset": {
            "rows": len(rows),
            "class_distribution": dict(sorted(Counter(row["genre"] for row in rows).items())),
            "split_distribution": nested_distribution(rows),
            "groups": len(group_splits),
            "groups_in_multiple_splits": leaking_groups,
            "output": str(full_output_path),
        },
        "balanced_dataset": {
            "rows": len(balanced_rows),
            "rows_per_genre": target,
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
        description="Prepara as letras em portugues do dataset Kaggle/Vagalume."
    )
    parser.add_argument("--artists", type=Path, default=KAGGLE_ARTISTS_DATA)
    parser.add_argument("--lyrics", type=Path, default=KAGGLE_LYRICS_DATA)
    parser.add_argument("--full-output", type=Path, default=KAGGLE_FULL_DATA)
    parser.add_argument("--balanced-output", type=Path, default=KAGGLE_BALANCED_DATA)
    parser.add_argument("--manifest-output", type=Path, default=KAGGLE_SPLIT_MANIFEST)
    parser.add_argument("--report-output", type=Path, default=KAGGLE_PREPARATION_REPORT)
    parser.add_argument("--existing-data", type=Path, default=DEFAULT_RAW_DATA)
    parser.add_argument("--language", default="pt")
    parser.add_argument("--min-words", type=int, default=5)
    parser.add_argument(
        "--max-per-genre",
        type=int,
        help="Limite por genero. Sem valor, usa o tamanho da menor classe.",
    )
    parser.add_argument("--valid-size", type=float, default=0.15)
    parser.add_argument("--test-size", type=float, default=0.15)
    parser.add_argument("--random-state", type=int, default=DEFAULT_RANDOM_STATE)
    parser.add_argument(
        "--keep-existing-overlap",
        action="store_true",
        help="Mantem letras que tambem aparecem na base principal.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = prepare_kaggle_dataset(
        args.artists,
        args.lyrics,
        args.full_output,
        args.balanced_output,
        args.manifest_output,
        args.report_output,
        existing_data_path=args.existing_data,
        language=args.language,
        min_words=args.min_words,
        max_per_genre=args.max_per_genre,
        valid_size=args.valid_size,
        test_size=args.test_size,
        random_state=args.random_state,
        exclude_existing_overlap=not args.keep_existing_overlap,
    )
    balanced = report["balanced_dataset"]
    print(f"Dataset completo: {report['full_dataset']['output']}")
    print(f"Dataset balanceado: {balanced['output']}")
    print(f"Linhas por genero: {balanced['rows_per_genre']}")
    print(f"Total balanceado: {balanced['rows']}")
    print(f"Relatorio: {report['report_path']}")


if __name__ == "__main__":
    main()
