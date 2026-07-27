from __future__ import annotations

import argparse
import csv
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

from .config import (
    DEFAULT_RANDOM_STATE,
    FIGURES_DIR,
    KAGGLE_BALANCED_DATA,
    KAGGLE_EXPANDED_DATA,
    KAGGLE_POP_TUNING_REPORT,
    KAGGLE_POP_TUNING_RESULTS,
    METRICS_DIR,
    MODELS_DIR,
    ensure_project_dirs,
)
from .evaluate import compute_metrics, save_confusion_matrix, update_model_comparison
from .io_utils import read_json, require_package, write_json


MODEL_NAME = "baseline_tfidf_logreg_kaggle_vagalume_pt_pop_tuned"
BALANCED_METRICS = (
    METRICS_DIR / "baseline_tfidf_logreg_kaggle_vagalume_pt_volume_balanced_metrics.json"
)
EXPANDED_METRICS = (
    METRICS_DIR / "baseline_tfidf_logreg_kaggle_vagalume_pt_expanded_train_metrics.json"
)


@dataclass(frozen=True)
class CandidateSpec:
    name: str
    source: str
    cap_per_genre: int | None
    pop_multiplier: float


def build_candidate_specs(
    caps: Iterable[int], pop_multipliers: Iterable[float]
) -> list[CandidateSpec]:
    unique_caps = sorted(set(caps))
    unique_multipliers = sorted({1.0, *pop_multipliers})
    specs = [CandidateSpec("balanced_reference", "balanced", None, 1.0)]
    for cap in unique_caps:
        for multiplier in unique_multipliers:
            specs.append(
                CandidateSpec(
                    name=f"cap_{cap}_pop_{multiplier:g}",
                    source="expanded",
                    cap_per_genre=cap,
                    pop_multiplier=multiplier,
                )
            )
    for multiplier in unique_multipliers:
        specs.append(
            CandidateSpec(
                name=f"full_pop_{multiplier:g}",
                source="expanded",
                cap_per_genre=None,
                pop_multiplier=multiplier,
            )
        )
    return specs


def balanced_class_weights(
    labels: Iterable[str], *, pop_multiplier: float, pop_label: str = "pop"
) -> dict[str, float]:
    counts = Counter(labels)
    if not counts:
        raise ValueError("Nao e possivel calcular pesos sem rotulos.")
    if pop_label not in counts:
        raise ValueError(f"Classe {pop_label!r} ausente dos rotulos.")
    if pop_multiplier <= 0:
        raise ValueError("O multiplicador de pop deve ser positivo.")

    total = sum(counts.values())
    class_count = len(counts)
    weights = {
        label: total / (class_count * count)
        for label, count in sorted(counts.items())
    }
    weights[pop_label] *= pop_multiplier
    return weights


def sample_per_genre(dataframe, cap_per_genre: int | None, random_state: int):
    if cap_per_genre is None:
        return dataframe.copy()
    if cap_per_genre < 1:
        raise ValueError("O limite por genero deve ser positivo.")

    sampled = []
    for _, subset in dataframe.groupby("genre", sort=True):
        if len(subset) > cap_per_genre:
            subset = subset.sample(n=cap_per_genre, random_state=random_state)
        sampled.append(subset)
    pd = require_package("pandas")
    return pd.concat(sampled).sort_index().copy()


def select_candidate(rows: list[dict[str, Any]]) -> tuple[dict[str, Any], str]:
    by_name = {str(row["name"]): row for row in rows}
    reference = by_name["balanced_reference"]
    expanded_default = by_name["full_pop_1"]
    candidates = [row for row in rows if row["source"] == "expanded"]

    strict = [
        row
        for row in candidates
        if row["pop_f1"] >= reference["pop_f1"]
        and row["f1_macro"] >= expanded_default["f1_macro"] - 0.01
    ]
    if strict:
        return max(strict, key=lambda row: (row["f1_macro"], row["pop_f1"])), (
            "recupera o F1 de pop da referencia balanceada e preserva o F1 macro"
        )

    partial = [
        row
        for row in candidates
        if row["pop_f1"] > expanded_default["pop_f1"]
        and row["f1_macro"] >= expanded_default["f1_macro"] - 0.01
    ]
    if partial:
        return max(partial, key=lambda row: (row["f1_macro"], row["pop_f1"])), (
            "melhora pop sem reduzir o F1 macro em mais de 0.01"
        )

    return expanded_default, "nenhum ajuste apresentou ganho de pop aceitavel"


def dataframe_keys(dataframe) -> set[tuple[str, str, str]]:
    return {
        (str(row.lyrics), str(row.genre), str(row.group_id))
        for row in dataframe.itertuples(index=False)
    }


def validate_protocol(expanded, balanced) -> dict[str, Any]:
    required = {"lyrics", "genre", "split", "group_id"}
    for name, dataframe in (("expanded", expanded), ("balanced", balanced)):
        missing = required.difference(dataframe.columns)
        if missing:
            raise RuntimeError(f"Colunas ausentes no protocolo {name}: {sorted(missing)}")

    balanced_test = balanced[balanced["split"] == "test"]
    expanded_test = expanded[expanded["split"] == "test"]
    exact_test = dataframe_keys(balanced_test) == dataframe_keys(expanded_test)
    if not exact_test:
        raise RuntimeError("O teste expandido difere do teste balanceado.")

    train_groups = set(expanded.loc[expanded["split"].isin(["train", "valid"]), "group_id"])
    test_groups = set(balanced_test["group_id"])
    overlapping_groups = train_groups.intersection(test_groups)
    if overlapping_groups:
        raise RuntimeError(f"Ha {len(overlapping_groups)} artistas compartilhados com o teste.")

    return {
        "test_matches_balanced_exactly": exact_test,
        "test_rows": int(len(balanced_test)),
        "overlapping_test_groups": len(overlapping_groups),
    }


def build_vectorizer():
    require_package("sklearn", "scikit-learn")
    from sklearn.feature_extraction.text import TfidfVectorizer

    return TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95,
        max_features=50000,
        sublinear_tf=True,
    )


def fit_classifier(features, labels, *, pop_multiplier: float, random_state: int):
    require_package("sklearn", "scikit-learn")
    from sklearn.linear_model import LogisticRegression

    weights = balanced_class_weights(labels, pop_multiplier=pop_multiplier)
    classifier = LogisticRegression(
        max_iter=1000,
        class_weight=weights,
        random_state=random_state,
    )
    classifier.fit(features, labels)
    return classifier, weights


def evaluate_candidates(
    expanded_train,
    balanced_train,
    balanced_valid,
    specs: list[CandidateSpec],
    *,
    random_state: int,
) -> list[dict[str, Any]]:
    vectorizer = build_vectorizer()
    vectorizer.fit(expanded_train["lyrics"])
    valid_features = vectorizer.transform(balanced_valid["lyrics"])
    valid_labels = list(balanced_valid["genre"])

    results = []
    for spec in specs:
        source = balanced_train if spec.source == "balanced" else expanded_train
        candidate_train = sample_per_genre(source, spec.cap_per_genre, random_state)
        train_features = vectorizer.transform(candidate_train["lyrics"])
        train_labels = list(candidate_train["genre"])
        started_at = time.perf_counter()
        classifier, _ = fit_classifier(
            train_features,
            train_labels,
            pop_multiplier=spec.pop_multiplier,
            random_state=random_state,
        )
        elapsed = time.perf_counter() - started_at
        metrics = compute_metrics(valid_labels, list(classifier.predict(valid_features)))
        pop_metrics = metrics["classification_report"]["pop"]
        results.append(
            {
                **asdict(spec),
                "train_size": int(len(candidate_train)),
                "accuracy": metrics["accuracy"],
                "f1_macro": metrics["f1_macro"],
                "pop_precision": pop_metrics["precision"],
                "pop_recall": pop_metrics["recall"],
                "pop_f1": pop_metrics["f1-score"],
                "training_seconds": elapsed,
            }
        )
    return results


def write_candidate_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def scaled_final_cap(spec: CandidateSpec, expanded_train, expanded_train_valid) -> int | None:
    if spec.cap_per_genre is None:
        return None
    train_min = int(expanded_train["genre"].value_counts().min())
    final_min = int(expanded_train_valid["genre"].value_counts().min())
    return round(spec.cap_per_genre * final_min / train_min)


def train_final_model(
    selected: CandidateSpec,
    expanded,
    balanced,
    *,
    random_state: int,
) -> tuple[dict[str, Any], dict[str, float]]:
    joblib = require_package("joblib")
    require_package("sklearn", "scikit-learn")
    from sklearn.pipeline import Pipeline

    expanded_train = expanded[expanded["split"] == "train"]
    if selected.source == "balanced":
        final_source = balanced[balanced["split"].isin(["train", "valid"])]
        final_cap = None
    else:
        final_source = expanded[expanded["split"].isin(["train", "valid"])]
        final_cap = scaled_final_cap(selected, expanded_train, final_source)
    final_train = sample_per_genre(final_source, final_cap, random_state)
    test = balanced[balanced["split"] == "test"]

    vectorizer = build_vectorizer()
    weights = balanced_class_weights(
        final_train["genre"], pop_multiplier=selected.pop_multiplier
    )
    require_package("sklearn", "scikit-learn")
    from sklearn.linear_model import LogisticRegression

    pipeline = Pipeline(
        [
            ("tfidf", vectorizer),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    class_weight=weights,
                    random_state=random_state,
                ),
            ),
        ]
    )
    started_at = time.perf_counter()
    pipeline.fit(final_train["lyrics"], final_train["genre"])
    training_seconds = time.perf_counter() - started_at
    predictions = list(pipeline.predict(test["lyrics"]))
    metrics = compute_metrics(list(test["genre"]), predictions)
    metrics.update(
        {
            "model": MODEL_NAME,
            "train_size": int(len(final_train)),
            "test_size": int(len(test)),
            "split_strategy": "validation_selected_fixed_group_test",
            "selected_candidate": asdict(selected),
            "final_cap_per_genre": final_cap,
            "class_weights": weights,
            "training_seconds": training_seconds,
            "vectorizer_config": {
                "analyzer": "word",
                "ngram_range": [1, 2],
                "min_df": 2,
                "max_df": 0.95,
                "max_features": 50000,
                "sublinear_tf": True,
            },
            "class_distribution": {
                str(label): int(count)
                for label, count in final_train["genre"].value_counts().sort_index().items()
            },
        }
    )

    model_path = MODELS_DIR / f"{MODEL_NAME}.joblib"
    joblib.dump(pipeline, model_path)
    metrics["model_path"] = str(model_path)
    metrics["model_size_bytes"] = model_path.stat().st_size
    metrics_path = METRICS_DIR / f"{MODEL_NAME}_metrics.json"
    write_json(metrics_path, metrics)
    save_confusion_matrix(
        list(test["genre"]),
        predictions,
        sorted(test["genre"].unique()),
        FIGURES_DIR / f"confusion_matrix_{MODEL_NAME}.png",
        title=f"Matriz de confusao - {MODEL_NAME}",
    )
    update_model_comparison(MODEL_NAME, metrics)
    return metrics, weights


def metric_summary(metrics: dict[str, Any]) -> dict[str, float]:
    pop_metrics = metrics["classification_report"]["pop"]
    return {
        "accuracy": metrics["accuracy"],
        "f1_macro": metrics["f1_macro"],
        "pop_precision": pop_metrics["precision"],
        "pop_recall": pop_metrics["recall"],
        "pop_f1": pop_metrics["f1-score"],
    }


def run_experiment(
    expanded_path: Path,
    balanced_path: Path,
    *,
    caps: list[int],
    pop_multipliers: list[float],
    random_state: int,
    results_path: Path,
    report_path: Path,
) -> dict[str, Any]:
    pd = require_package("pandas")
    ensure_project_dirs()
    expanded = pd.read_csv(expanded_path)
    balanced = pd.read_csv(balanced_path)
    protocol = validate_protocol(expanded, balanced)

    expanded_train = expanded[expanded["split"] == "train"].copy()
    balanced_train = balanced[balanced["split"] == "train"].copy()
    balanced_valid = balanced[balanced["split"] == "valid"].copy()
    specs = build_candidate_specs(caps, pop_multipliers)
    candidate_rows = evaluate_candidates(
        expanded_train,
        balanced_train,
        balanced_valid,
        specs,
        random_state=random_state,
    )
    write_candidate_csv(results_path, candidate_rows)
    selected_row, selection_reason = select_candidate(candidate_rows)
    selected_spec = next(spec for spec in specs if spec.name == selected_row["name"])
    final_metrics, weights = train_final_model(
        selected_spec,
        expanded,
        balanced,
        random_state=random_state,
    )

    historical = {}
    for name, path in (("balanced", BALANCED_METRICS), ("expanded", EXPANDED_METRICS)):
        if path.exists():
            historical[name] = metric_summary(read_json(path))
    final_summary = metric_summary(final_metrics)
    comparisons = {
        name: {
            "f1_macro_delta": final_summary["f1_macro"] - values["f1_macro"],
            "pop_f1_delta": final_summary["pop_f1"] - values["pop_f1"],
        }
        for name, values in historical.items()
    }
    report = {
        "expanded_source": str(expanded_path),
        "balanced_source": str(balanced_path),
        "protocol": protocol,
        "candidate_count": len(candidate_rows),
        "selection_dataset": "balanced validation split",
        "selected_candidate": selected_row,
        "selection_reason": selection_reason,
        "final_class_weights": weights,
        "historical_test_metrics": historical,
        "final_test_metrics": final_summary,
        "test_comparisons": comparisons,
        "candidate_results": str(results_path),
        "final_metrics": str(METRICS_DIR / f"{MODEL_NAME}_metrics.json"),
        "model": str(MODELS_DIR / f"{MODEL_NAME}.joblib"),
    }
    write_json(report_path, report)
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Investiga limites de volume e peso de pop no Kaggle/Vagalume."
    )
    parser.add_argument("--expanded", type=Path, default=KAGGLE_EXPANDED_DATA)
    parser.add_argument("--balanced", type=Path, default=KAGGLE_BALANCED_DATA)
    parser.add_argument("--caps", type=int, nargs="+", default=[3000, 5000, 7000])
    parser.add_argument(
        "--pop-multipliers", type=float, nargs="+", default=[1.0, 1.25, 1.5]
    )
    parser.add_argument("--random-state", type=int, default=DEFAULT_RANDOM_STATE)
    parser.add_argument("--results", type=Path, default=KAGGLE_POP_TUNING_RESULTS)
    parser.add_argument("--report", type=Path, default=KAGGLE_POP_TUNING_REPORT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = run_experiment(
        args.expanded,
        args.balanced,
        caps=args.caps,
        pop_multipliers=args.pop_multipliers,
        random_state=args.random_state,
        results_path=args.results,
        report_path=args.report,
    )
    selected = report["selected_candidate"]
    final = report["final_test_metrics"]
    print(f"Candidato selecionado: {selected['name']}")
    print(f"Motivo: {report['selection_reason']}")
    print(f"F1 macro no teste: {final['f1_macro']:.4f}")
    print(f"F1 de pop no teste: {final['pop_f1']:.4f}")
    print(f"Relatorio: {args.report}")


if __name__ == "__main__":
    main()
