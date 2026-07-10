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
    ensure_project_dirs,
)
from .data import prepare_dataset
from .error_analysis import analyze_errors
from .io_utils import require_package, write_json
from .preprocessing import clean_lyrics
from .train_baseline import train_baseline


PRIMARY_MODEL = "baseline_tfidf_logreg_word_1_2_final"
WORD_CHAR_MODEL = "baseline_tfidf_logreg_word_char_final"


def train_primary_model(data_path: Path) -> dict[str, Any]:
    return train_baseline(
        data_path,
        classifier="logreg",
        experiment_name="word_1_2_final",
        feature_set="single",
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


def train_word_char_model(data_path: Path) -> dict[str, Any]:
    return train_baseline(
        data_path,
        classifier="logreg",
        experiment_name="word_char_final",
        feature_set="word-char",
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


def save_lightweight_recommendation(
    primary_metrics: dict[str, Any],
    word_char_metrics: dict[str, Any] | None,
) -> dict[str, Any]:
    candidates = [primary_metrics]
    if word_char_metrics is not None:
        candidates.append(word_char_metrics)
    best_test = max(candidates, key=lambda item: float(item["f1_macro"]))
    recommendation = {
        "recommended_primary_model": PRIMARY_MODEL,
        "recommended_primary_label": "TF-IDF palavras 1-2",
        "reason": (
            "Modelo principal escolhido na consolidacao experimental: melhor F1 macro "
            "medio em validacao cruzada entre os finalistas, baixo custo e artefato pequeno."
        ),
        "best_external_test_model": best_test["model"],
        "best_external_test_label": (
            "TF-IDF palavras + caracteres"
            if best_test["model"] == WORD_CHAR_MODEL
            else "TF-IDF palavras 1-2"
        ),
        "best_external_test_f1_macro": best_test["f1_macro"],
        "primary_test_f1_macro": primary_metrics["f1_macro"],
        "primary_test_accuracy": primary_metrics["accuracy"],
        "methodological_note": (
            "Esta recomendacao reproduz a entrega operacional leve. A comparacao completa "
            "com CNN, LSTM e BERTimbau fica registrada em docs/registro_treinamento.md."
        ),
    }
    write_json(ANALYSIS_DIR / "recomendacao_modelo_final.json", recommendation)
    return recommendation


def save_lightweight_comparison(
    primary_metrics: dict[str, Any],
    word_char_metrics: dict[str, Any] | None,
) -> Path:
    rows = [primary_metrics]
    if word_char_metrics is not None:
        rows.append(word_char_metrics)

    output_path = METRICS_DIR / "comparacao_final_classicos.csv"
    fieldnames = [
        "model",
        "accuracy",
        "precision_macro",
        "recall_macro",
        "f1_macro",
        "f1_weighted",
        "training_seconds",
        "model_size_bytes",
    ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in fieldnames})
    return output_path


def run_smoke_prediction(model_path: str, text: str) -> dict[str, Any]:
    joblib = require_package("joblib")

    model = joblib.load(model_path)
    cleaned = clean_lyrics(text, lowercase=False)
    prediction = model.predict([cleaned])[0]
    result: dict[str, Any] = {
        "model_path": model_path,
        "text": text,
        "prediction": prediction,
    }
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba([cleaned])[0]
        result["probabilities"] = {
            str(label): float(probability)
            for label, probability in zip(model.classes_, probabilities)
        }
    write_json(ANALYSIS_DIR / "smoke_prediction_best.json", result)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Executa a entrega reprodutivel leve do sistema final."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_RAW_DATA)
    parser.add_argument("--processed", type=Path, default=DEFAULT_PROCESSED_DATA)
    parser.add_argument("--skip-data", action="store_true")
    parser.add_argument(
        "--skip-word-char",
        action="store_true",
        help="Treina apenas o modelo principal recomendado.",
    )
    parser.add_argument("--skip-error-analysis", action="store_true")
    parser.add_argument(
        "--smoke-text",
        default="Eu canto o amor e a saudade no meu coracao",
        help="Texto curto usado para validar a predicao final.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_project_dirs()

    if not args.skip_data:
        data_report = prepare_dataset(args.input, args.processed)
        print(f"Dados processados: {data_report['rows_written']} linhas")
    elif not args.processed.exists():
        raise SystemExit(f"Arquivo processado nao encontrado: {args.processed}")

    primary_metrics = train_primary_model(args.processed)
    print(
        "Modelo principal: "
        f"accuracy={primary_metrics['accuracy']:.4f}, "
        f"f1_macro={primary_metrics['f1_macro']:.4f}"
    )

    word_char_metrics = None
    if not args.skip_word_char:
        word_char_metrics = train_word_char_model(args.processed)
        print(
            "Modelo combinado: "
            f"accuracy={word_char_metrics['accuracy']:.4f}, "
            f"f1_macro={word_char_metrics['f1_macro']:.4f}"
        )

    comparison_path = save_lightweight_comparison(primary_metrics, word_char_metrics)
    recommendation = save_lightweight_recommendation(primary_metrics, word_char_metrics)
    print(f"Comparacao classica salva em: {comparison_path}")
    print(f"Modelo recomendado: {recommendation['recommended_primary_model']}")

    if not args.skip_error_analysis:
        report = analyze_errors(
            args.processed,
            Path(primary_metrics["model_path"]),
            test_size=DEFAULT_TEST_SIZE,
            random_state=DEFAULT_RANDOM_STATE,
        )
        print(
            "Analise de erros: "
            f"{report['total_errors']} erros em {report['total_samples']} exemplos"
        )

    smoke = run_smoke_prediction(primary_metrics["model_path"], args.smoke_text)
    print(f"Predicao de fumaca: {smoke['prediction']}")


if __name__ == "__main__":
    main()
