from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

from .config import (
    ANALYSIS_DIR,
    DEFAULT_PROCESSED_DATA,
    DEFAULT_RANDOM_STATE,
    DEFAULT_RAW_DATA,
    DEFAULT_TEST_SIZE,
    METRICS_DIR,
    MODELS_DIR,
    PROJECT_ROOT,
    ensure_project_dirs,
)
from .data import prepare_dataset
from .error_analysis import analyze_errors
from .io_utils import require_package, write_json
from .preprocessing import clean_lyrics
from .train_baseline import train_baseline


FINALISTS = (
    {
        "model": "baseline_tfidf_logreg_word_1_2_final",
        "label": "TF-IDF palavras 1-2",
        "experiment_name": "word_1_2_final",
        "feature_set": "single",
        "recorded_cv_f1_macro": 0.2668,
    },
    {
        "model": "baseline_tfidf_logreg_word_char_final",
        "label": "TF-IDF palavras + caracteres",
        "experiment_name": "word_char_final",
        "feature_set": "word-char",
        "recorded_cv_f1_macro": 0.2637,
    },
)

DEFAULT_SMOKE_TEXT = "Eu canto o amor e a saudade no meu coracao"


def project_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(path)


def train_finalists(data_path: Path) -> dict[str, dict[str, Any]]:
    metrics_by_model: dict[str, dict[str, Any]] = {}
    for finalist in FINALISTS:
        metrics = train_baseline(
            data_path,
            classifier="logreg",
            experiment_name=str(finalist["experiment_name"]),
            feature_set=str(finalist["feature_set"]),
            analyzer="word",
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.95,
            max_features=50000,
            test_size=DEFAULT_TEST_SIZE,
            folds=5,
            no_cv=True,
            random_state=DEFAULT_RANDOM_STATE,
        )
        metrics_by_model[str(finalist["model"])] = metrics
    return metrics_by_model


def build_comparison_rows(
    metrics_by_model: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for finalist in FINALISTS:
        model_name = str(finalist["model"])
        metrics = metrics_by_model[model_name]
        rows.append(
            {
                "model": model_name,
                "label": finalist["label"],
                "accuracy": float(metrics["accuracy"]),
                "precision_macro": float(metrics["precision_macro"]),
                "recall_macro": float(metrics["recall_macro"]),
                "f1_macro": float(metrics["f1_macro"]),
                "f1_weighted": float(metrics["f1_weighted"]),
                "recorded_cv_f1_macro": finalist["recorded_cv_f1_macro"],
                "training_seconds": float(metrics["training_seconds"]),
                "model_size_bytes": int(metrics["model_size_bytes"]),
            }
        )
    return sorted(rows, key=lambda row: row["f1_macro"], reverse=True)


def build_recommendation(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_name = {row["model"]: row for row in rows}
    primary = by_name["baseline_tfidf_logreg_word_1_2_final"]
    best_test = max(rows, key=lambda row: row["f1_macro"])
    return {
        "recommended_primary_model": primary["model"],
        "recommended_primary_label": primary["label"],
        "reason": (
            "Modelo principal escolhido na consolidacao experimental: melhor F1 macro "
            "medio em validacao cruzada entre os finalistas, baixo custo e artefato pequeno."
        ),
        "best_external_test_model": best_test["model"],
        "best_external_test_label": best_test["label"],
        "best_external_test_f1_macro": best_test["f1_macro"],
        "primary_test_f1_macro": primary["f1_macro"],
        "primary_test_accuracy": primary["accuracy"],
        "primary_cv_f1_macro": primary["recorded_cv_f1_macro"],
        "methodological_note": (
            "A comparacao usa as metricas de teste reproduzidas nesta execucao e os "
            "resultados de validacao cruzada registrados na etapa experimental."
        ),
    }


def save_classic_comparison(
    metrics_by_model: dict[str, dict[str, Any]],
) -> tuple[Path, dict[str, Any]]:
    rows = build_comparison_rows(metrics_by_model)
    output_path = METRICS_DIR / "comparacao_final_classicos.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    recommendation = build_recommendation(rows)
    write_json(ANALYSIS_DIR / "recomendacao_modelo_final.json", recommendation)
    return output_path, recommendation


def save_smoke_prediction(model_path: Path, text: str) -> tuple[Path, dict[str, Any]]:
    joblib = require_package("joblib")
    model = joblib.load(model_path)
    cleaned_text = clean_lyrics(text, lowercase=False)
    predicted_genre = str(model.predict([cleaned_text])[0])
    report: dict[str, Any] = {
        "model": model_path.stem,
        "input_text": cleaned_text,
        "predicted_genre": predicted_genre,
    }
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba([cleaned_text])[0]
        report["probabilities"] = {
            str(label): float(probability)
            for label, probability in sorted(
                zip(model.classes_, probabilities),
                key=lambda item: item[1],
                reverse=True,
            )
        }

    output_path = ANALYSIS_DIR / "smoke_prediction_best.json"
    write_json(output_path, report)
    return output_path, report


def run_pipeline(
    *,
    raw_data: Path,
    processed_data: Path,
    skip_data: bool,
    smoke_text: str,
) -> dict[str, Any]:
    ensure_project_dirs()
    if skip_data:
        if not processed_data.exists():
            raise SystemExit(
                f"Dataset processado nao encontrado: {processed_data}. "
                "Execute sem --skip-data para gera-lo."
            )
    else:
        if not raw_data.exists():
            raise SystemExit(f"Dataset bruto nao encontrado: {raw_data}")
        prepare_dataset(raw_data, processed_data)

    metrics_by_model = train_finalists(processed_data)
    comparison_path, recommendation = save_classic_comparison(metrics_by_model)

    primary_model_path = MODELS_DIR / f"{recommendation['recommended_primary_model']}.joblib"
    error_report = analyze_errors(
        processed_data,
        primary_model_path,
        test_size=DEFAULT_TEST_SIZE,
        random_state=DEFAULT_RANDOM_STATE,
    )
    smoke_path, smoke_report = save_smoke_prediction(primary_model_path, smoke_text)

    return {
        "processed_data": project_path(processed_data),
        "primary_model": project_path(primary_model_path),
        "comparison": project_path(comparison_path),
        "error_report": project_path(Path(error_report["outputs"]["report"])),
        "smoke_prediction": project_path(smoke_path),
        "predicted_genre": smoke_report["predicted_genre"],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reproduz o pipeline leve de entrega do modelo principal."
    )
    parser.add_argument("--raw-data", type=Path, default=DEFAULT_RAW_DATA)
    parser.add_argument("--data", type=Path, default=DEFAULT_PROCESSED_DATA)
    parser.add_argument(
        "--skip-data",
        action="store_true",
        help="Reutiliza o CSV processado existente.",
    )
    parser.add_argument("--smoke-text", default=DEFAULT_SMOKE_TEXT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = run_pipeline(
        raw_data=args.raw_data,
        processed_data=args.data,
        skip_data=args.skip_data,
        smoke_text=args.smoke_text,
    )
    print("Pipeline final concluido.")
    for name, value in summary.items():
        print(f"  {name}: {value}")


if __name__ == "__main__":
    main()
