"""Analise de erros do ensemble final da Regressao Logistica.

Le os coeficientes dos cinco modelos ja treinados nos folds e as predicoes
salvas da avaliacao unica do teste (`ufmg_final_test_ensemble_v1`). Nao treina,
nao reavalia e nao seleciona modelos. Gera:

- os termos de maior coeficiente por genero (media dos cinco folds);
- a matriz de confusao normalizada por genero verdadeiro e sua figura.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from .config import (
    ANALYSIS_DIR,
    FIGURES_DIR,
    METRICS_DIR,
    MODELS_DIR,
    PREDICTIONS_DIR,
    PROJECT_ROOT,
    ensure_project_dirs,
)
from .io_utils import require_package, write_json


EXPERIMENT_NAME = "ufmg_final_test_error_analysis_v1"
SOURCE_EXPERIMENT = "ufmg_final_test_ensemble_v1"
FOLDS = (0, 1, 2, 3, 4)
FOLD_PATTERN = (
    "fixed_cv_baselines/ufmg_benchmark_cv5_baselines_v1/logreg/artist/fold_{fold}.joblib"
)
PREDICTIONS_PATH = (
    PREDICTIONS_DIR / "fixed_test" / SOURCE_EXPERIMENT / "logreg_tfidf" / "ensemble.csv"
)
REPORT_PATH = ANALYSIS_DIR / f"{EXPERIMENT_NAME}.json"
TERMS_TABLE_PATH = METRICS_DIR / "fixed_test" / f"{EXPERIMENT_NAME}_terms.csv"
FIGURE_PATH = (
    FIGURES_DIR
    / "fixed_test"
    / SOURCE_EXPERIMENT
    / "logreg_tfidf"
    / "confusion_matrix_normalized_v2.png"
)
DEFAULT_TOP_N = 10
DISPLAY_NAMES = {
    "forró": "Forró",
    "gospel/religioso": "Gospel/religioso",
    "mpb": "MPB",
    "pop": "Pop",
    "rap": "Rap",
    "rock": "Rock",
    "romântico": "Romântico",
    "samba": "Samba",
    "sertanejo": "Sertanejo",
}


# --------------------------------------------------------------------------
# Termos de maior coeficiente
# --------------------------------------------------------------------------


def mean_coefficients(
    folds: Sequence[tuple[Sequence[str], np.ndarray, Sequence[str]]],
) -> tuple[pd.DataFrame, pd.Series]:
    """Media dos coeficientes por termo e genero entre os folds.

    Cada item de `folds` traz (termos do vocabulario, coeficientes [classes x
    termos], classes). Um termo ausente do vocabulario de um fold tem peso zero
    naquele modelo, por isso a media divide sempre pelo numero de folds.
    Retorna a tabela termo x genero e, por termo, em quantos folds ele existe.
    """
    if not folds:
        raise ValueError("Nenhum fold informado.")
    classes = list(folds[0][2])
    frames = []
    presence = []
    for names, coefficients, fold_classes in folds:
        if list(fold_classes) != classes:
            raise ValueError("Os folds tem classes em ordens diferentes.")
        if coefficients.shape != (len(classes), len(names)):
            raise ValueError("Coeficientes com formato incompativel com o vocabulario.")
        frames.append(pd.DataFrame(coefficients.T, index=list(names), columns=classes))
        presence.append(pd.Series(1, index=list(names)))
    total = pd.concat(frames).groupby(level=0).sum()
    mean = total / len(folds)
    counts = pd.concat(presence).groupby(level=0).sum().astype(int)
    return mean, counts


def top_terms(
    mean: pd.DataFrame, counts: pd.Series, top_n: int
) -> dict[str, list[dict[str, Any]]]:
    """Os `top_n` termos de maior coeficiente medio em cada genero.

    Empates sao resolvidos pela ordem alfabetica do termo, para que o resultado
    seja deterministico.
    """
    result: dict[str, list[dict[str, Any]]] = {}
    for label in mean.columns:
        column = mean[label]
        ordered = sorted(column.items(), key=lambda item: (-item[1], item[0]))[:top_n]
        result[label] = [
            {"term": term, "mean_coefficient": float(weight), "folds_present": int(counts[term])}
            for term, weight in ordered
        ]
    return result


# --------------------------------------------------------------------------
# Matriz de confusao
# --------------------------------------------------------------------------


def normalized_confusion(
    y_true: Sequence[str], y_pred: Sequence[str], labels: Sequence[str]
) -> tuple[np.ndarray, np.ndarray]:
    """Contagens e proporcoes por genero verdadeiro (linhas somam 1)."""
    index = {label: position for position, label in enumerate(labels)}
    counts = np.zeros((len(labels), len(labels)), dtype=int)
    for true_label, predicted_label in zip(y_true, y_pred):
        counts[index[true_label], index[predicted_label]] += 1
    totals = counts.sum(axis=1, keepdims=True)
    proportions = np.divide(
        counts, totals, out=np.zeros(counts.shape, dtype=float), where=totals > 0
    )
    return counts, proportions


def largest_confusions(
    counts: np.ndarray, proportions: np.ndarray, labels: Sequence[str], limit: int
) -> list[dict[str, Any]]:
    cells = []
    for row, true_label in enumerate(labels):
        for column, predicted_label in enumerate(labels):
            if row == column:
                continue
            cells.append(
                {
                    "true": true_label,
                    "predicted": predicted_label,
                    "count": int(counts[row, column]),
                    "share_of_true": float(proportions[row, column]),
                }
            )
    cells.sort(key=lambda cell: (-cell["share_of_true"], cell["true"], cell["predicted"]))
    return cells[:limit]


def format_percent(value: float) -> str:
    return f"{int(round(value * 100))}%"


def plot_confusion(proportions: np.ndarray, labels: Sequence[str], path: Path) -> None:
    """Desenha a matriz com fonte legivel quando reduzida a largura do texto."""
    require_package("matplotlib")
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    names = [DISPLAY_NAMES.get(label, label) for label in labels]
    size = len(names)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 8.4))
    image = ax.imshow(proportions, cmap="Blues", vmin=0.0, vmax=1.0)
    ax.set_xticks(range(size))
    ax.set_xticklabels(names, rotation=40, ha="right", fontsize=14)
    ax.set_yticks(range(size))
    ax.set_yticklabels(names, fontsize=14)
    ax.set_xlabel("Gênero previsto", fontsize=15, labelpad=8)
    ax.set_ylabel("Gênero verdadeiro", fontsize=15, labelpad=8)
    for row in range(size):
        for column in range(size):
            value = float(proportions[row, column])
            ax.text(
                column,
                row,
                format_percent(value),
                ha="center",
                va="center",
                fontsize=15,
                fontweight="bold" if row == column else "normal",
                color="white" if value >= 0.5 else "#0b2545",
            )
    bar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.03)
    ticks = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    bar.set_ticks(ticks)
    bar.set_ticklabels([format_percent(tick) for tick in ticks])
    bar.ax.tick_params(labelsize=12)
    bar.set_label("Proporção das letras do gênero verdadeiro", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


# --------------------------------------------------------------------------
# Execucao
# --------------------------------------------------------------------------


def load_fold_coefficients(
    models_root: Path, folds: Sequence[int]
) -> list[tuple[list[str], np.ndarray, list[str]]]:
    require_package("joblib")
    import joblib

    loaded = []
    for fold in folds:
        path = models_root / FOLD_PATTERN.format(fold=fold)
        if not path.exists():
            raise SystemExit(f"Modelo ausente: {path}")
        pipeline = joblib.load(path)
        vectorizer = pipeline.named_steps["tfidf"]
        classifier = pipeline.named_steps["classifier"]
        loaded.append(
            (
                list(vectorizer.get_feature_names_out()),
                np.asarray(classifier.coef_, dtype=float),
                [str(label) for label in classifier.classes_],
            )
        )
    return loaded


def save_terms_csv(path: Path, terms: dict[str, list[dict[str, Any]]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["genre", "rank", "term", "mean_coefficient", "folds_present"])
        for label, items in terms.items():
            for rank, item in enumerate(items, start=1):
                writer.writerow(
                    [label, rank, item["term"], item["mean_coefficient"], item["folds_present"]]
                )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--top-n", type=int, default=DEFAULT_TOP_N)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    ensure_project_dirs()

    folds = load_fold_coefficients(MODELS_DIR, FOLDS)
    mean, counts = mean_coefficients(folds)
    terms = top_terms(mean, counts, args.top_n)
    labels = list(mean.columns)

    if not PREDICTIONS_PATH.exists():
        raise SystemExit(f"Predicoes ausentes: {PREDICTIONS_PATH}")
    predictions = pd.read_csv(PREDICTIONS_PATH, usecols=["genre", "prediction"], encoding="utf-8")
    counts_matrix, proportions = normalized_confusion(
        predictions["genre"].tolist(), predictions["prediction"].tolist(), labels
    )
    plot_confusion(proportions, labels, FIGURE_PATH)

    report = {
        "schema_version": 1,
        "experiment": EXPERIMENT_NAME,
        "source_experiment": SOURCE_EXPERIMENT,
        "retraining": False,
        "test_used_for_selection": False,
        "models": [
            (MODELS_DIR / FOLD_PATTERN.format(fold=fold)).relative_to(PROJECT_ROOT).as_posix()
            for fold in FOLDS
        ],
        "aggregation": (
            "media dos coeficientes da Regressao Logistica nos cinco folds; termo ausente do "
            "vocabulario de um fold conta como peso zero"
        ),
        "vocabulary_sizes": [len(names) for names, _, _ in folds],
        "top_n": args.top_n,
        "top_terms": terms,
        "labels": labels,
        "confusion_counts": counts_matrix.tolist(),
        "confusion_row_normalized": proportions.tolist(),
        "largest_confusions": largest_confusions(counts_matrix, proportions, labels, 12),
        "figure": FIGURE_PATH.relative_to(PROJECT_ROOT).as_posix(),
    }
    write_json(REPORT_PATH, report)
    save_terms_csv(TERMS_TABLE_PATH, terms)

    for label, items in terms.items():
        print(f"{label}: " + ", ".join(item["term"] for item in items))
    print(f"Relatorio: {REPORT_PATH}")
    print(f"Termos: {TERMS_TABLE_PATH}")
    print(f"Figura: {FIGURE_PATH}")


if __name__ == "__main__":
    main()
