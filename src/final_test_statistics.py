"""Comparacao estatistica dos ensembles no teste final congelado.

Le somente os CSVs de predicao ja salvos pela avaliacao unica do teste
(`ufmg_final_test_ensemble_v1`). Nao treina, nao recalibra e nao usa o
resultado para selecionar modelos: as estatisticas descrevem a incerteza
amostral do teste e a diferenca entre a Regressao Logistica e as demais
configuracoes.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import f1_score

from .config import (
    ANALYSIS_DIR,
    DEFAULT_RANDOM_STATE,
    MANIFESTS_DIR,
    METRICS_DIR,
    PREDICTIONS_DIR,
    PROJECT_ROOT,
    UFMG_BENCHMARK_DATA,
    ensure_project_dirs,
)
from .io_utils import read_json, write_json


EXPERIMENT_NAME = "ufmg_final_test_statistics_v1"
SOURCE_EXPERIMENT = "ufmg_final_test_ensemble_v1"
SOURCE_MANIFEST = MANIFESTS_DIR / "ufmg_final_test_outputs_v1.json"
PREDICTIONS_ROOT = PREDICTIONS_DIR / "fixed_test" / SOURCE_EXPERIMENT
REPORT_PATH = ANALYSIS_DIR / f"{EXPERIMENT_NAME}.json"
TABLE_PATH = METRICS_DIR / "fixed_test" / f"{EXPERIMENT_NAME}.csv"

REFERENCE = "logreg_tfidf"
CONFIGURATIONS: dict[str, str] = {
    "logreg_tfidf": "Regressão Logística TF-IDF",
    "svm_linear_tfidf": "SVM linear TF-IDF",
    "bertimbau_full_finetuning": "BERTimbau completo",
    "bertimbau_partial_one_layer": "BERTimbau parcial",
    "bilstm_glove": "BiLSTM GloVe",
    "bilstm_random": "BiLSTM aleatória",
    "bertimbau_frozen": "BERTimbau congelado",
    "cnn": "CNN",
}
SCORE_PREFIXES = ("probability_", "score_")
EXPECTED_TEST_ROWS = 1099
DEFAULT_RESAMPLES = 1000
DEFAULT_CHANCE_SIMULATIONS = 10000
DEFAULT_TOP_K = 3
CONFIDENCE = 0.95


# --------------------------------------------------------------------------
# Metricas
# --------------------------------------------------------------------------


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> float:
    """F1 macro sobre todas as classes, com F1 zero quando a classe nao aparece.

    Equivale a `f1_score(average="macro", labels=range(n_classes), zero_division=0)`.
    """
    true_counts = np.bincount(y_true, minlength=n_classes)
    pred_counts = np.bincount(y_pred, minlength=n_classes)
    hits = np.bincount(y_true[y_true == y_pred], minlength=n_classes)
    denominator = (true_counts + pred_counts).astype(float)
    per_class = np.divide(
        2.0 * hits, denominator, out=np.zeros(n_classes), where=denominator > 0
    )
    return float(per_class.mean())


def per_class_summary(
    y_true: np.ndarray, y_pred: np.ndarray, labels: Sequence[str]
) -> list[dict[str, Any]]:
    n_classes = len(labels)
    support = np.bincount(y_true, minlength=n_classes)
    predicted = np.bincount(y_pred, minlength=n_classes)
    hits = np.bincount(y_true[y_true == y_pred], minlength=n_classes)
    rows = []
    for index, label in enumerate(labels):
        denominator = support[index] + predicted[index]
        rows.append(
            {
                "genre": label,
                "support": int(support[index]),
                "predicted": int(predicted[index]),
                "correct": int(hits[index]),
                "precision": float(hits[index] / predicted[index]) if predicted[index] else 0.0,
                "recall": float(hits[index] / support[index]) if support[index] else 0.0,
                "f1": float(2 * hits[index] / denominator) if denominator else 0.0,
            }
        )
    return rows


def top_k_hits(y_true: np.ndarray, scores: np.ndarray, k: int) -> np.ndarray:
    """Indica, por letra, se o genero verdadeiro esta entre os k maiores escores."""
    if not 1 <= k <= scores.shape[1]:
        raise ValueError(f"k={k} fora do intervalo de 1 a {scores.shape[1]} classes.")
    top = np.argsort(-scores, axis=1, kind="stable")[:, :k]
    return np.any(top == y_true[:, None], axis=1)


def percentile_interval(
    values: np.ndarray, confidence: float = CONFIDENCE
) -> tuple[float, float]:
    tail = (1.0 - confidence) / 2.0 * 100.0
    low, high = np.percentile(values, [tail, 100.0 - tail])
    return float(low), float(high)


# --------------------------------------------------------------------------
# Testes
# --------------------------------------------------------------------------


def paired_bootstrap(
    y_true: np.ndarray,
    predictions: dict[str, np.ndarray],
    top_hits: dict[str, np.ndarray],
    n_classes: int,
    n_resamples: int,
    seed: int,
    groups: np.ndarray | None = None,
) -> dict[str, dict[str, np.ndarray]]:
    """Reamostra as mesmas letras para todos os modelos em cada repeticao.

    Sem `groups`, sorteia letras com reposicao. Com `groups`, sorteia grupos
    (artistas) com reposicao e inclui todas as letras de cada grupo sorteado.
    """
    if n_resamples < 1:
        raise ValueError("O bootstrap exige ao menos uma reamostragem.")
    rng = np.random.default_rng(seed)
    n_rows = len(y_true)
    members: list[np.ndarray] = []
    if groups is not None:
        if len(groups) != n_rows:
            raise ValueError("Os grupos devem ter uma entrada por letra.")
        _, inverse = np.unique(groups, return_inverse=True)
        members = [np.flatnonzero(inverse == group) for group in range(inverse.max() + 1)]
    samples = {
        name: {
            "f1_macro": np.empty(n_resamples),
            "accuracy": np.empty(n_resamples),
            "top_k_accuracy": np.empty(n_resamples),
        }
        for name in predictions
    }
    for repetition in range(n_resamples):
        if groups is None:
            index = rng.integers(0, n_rows, size=n_rows)
        else:
            picked = rng.integers(0, len(members), size=len(members))
            index = np.concatenate([members[group] for group in picked])
        sample_true = y_true[index]
        for name, prediction in predictions.items():
            sample_prediction = prediction[index]
            samples[name]["f1_macro"][repetition] = macro_f1(
                sample_true, sample_prediction, n_classes
            )
            samples[name]["accuracy"][repetition] = float(
                np.mean(sample_true == sample_prediction)
            )
            samples[name]["top_k_accuracy"][repetition] = float(
                np.mean(top_hits[name][index])
            )
    return samples


def mcnemar_exact(
    reference_correct: np.ndarray, other_correct: np.ndarray
) -> dict[str, Any]:
    """Teste de McNemar exato (binomial) sobre os pares discordantes."""
    reference_only = int(np.sum(reference_correct & ~other_correct))
    other_only = int(np.sum(~reference_correct & other_correct))
    discordant = reference_only + other_only
    if discordant == 0:
        p_value = 1.0
    else:
        p_value = float(
            binomtest(min(reference_only, other_only), discordant, 0.5).pvalue
        )
    return {
        "reference_only_correct": reference_only,
        "other_only_correct": other_only,
        "discordant": discordant,
        "p_value": min(p_value, 1.0),
    }


def holm_adjust(p_values: Sequence[float]) -> list[float]:
    """Ajuste de Holm-Bonferroni, preservando a ordem de entrada."""
    count = len(p_values)
    order = sorted(range(count), key=lambda index: p_values[index])
    adjusted = [0.0] * count
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (count - rank) * float(p_values[index])))
        adjusted[index] = running
    return adjusted


def expected_chance_f1(
    true_proportions: Sequence[float], guess_proportions: Sequence[float]
) -> float:
    """F1 macro esperado ao sortear generos com as proporcoes informadas.

    Para cada classe, precisao esperada = proporcao real e revocacao esperada =
    proporcao sorteada; o F1 da classe e a media harmonica das duas.
    """
    true_values = np.asarray(true_proportions, dtype=float)
    guess_values = np.asarray(guess_proportions, dtype=float)
    denominator = true_values + guess_values
    per_class = np.divide(
        2.0 * true_values * guess_values,
        denominator,
        out=np.zeros_like(true_values),
        where=denominator > 0,
    )
    return float(per_class.mean())


def simulate_chance_f1(
    y_true: np.ndarray,
    guess_proportions: Sequence[float],
    n_classes: int,
    n_simulations: int,
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    probabilities = np.asarray(guess_proportions, dtype=float)
    values = np.empty(n_simulations)
    for simulation in range(n_simulations):
        guesses = rng.choice(n_classes, size=len(y_true), p=probabilities)
        values[simulation] = macro_f1(y_true, guesses, n_classes)
    return values


# --------------------------------------------------------------------------
# Leitura e validacao
# --------------------------------------------------------------------------


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def score_matrix(frame: pd.DataFrame, labels: Sequence[str]) -> tuple[str, np.ndarray]:
    for prefix in SCORE_PREFIXES:
        columns = [f"{prefix}{label.replace('/', '_')}" for label in labels]
        if all(column in frame.columns for column in columns):
            return prefix.rstrip("_"), frame[columns].to_numpy(dtype=float)
    raise ValueError("Colunas de probabilidade ou escore ausentes para os generos esperados.")


def load_predictions(root: Path, configurations: Sequence[str]) -> dict[str, dict[str, Any]]:
    loaded: dict[str, dict[str, Any]] = {}
    for configuration in configurations:
        path = root / configuration / "ensemble.csv"
        if not path.exists():
            raise SystemExit(f"Predicoes ausentes: {path}")
        frame = pd.read_csv(path, encoding="utf-8")
        if "lyrics" in frame.columns:
            raise SystemExit(f"O arquivo nao deveria conter letras: {path}")
        frame = frame.sort_values("lyric_id", kind="stable").reset_index(drop=True)
        loaded[configuration] = {"path": path, "frame": frame}
    return loaded


def validate_alignment(loaded: dict[str, dict[str, Any]]) -> list[str]:
    reference_frame = loaded[REFERENCE]["frame"]
    if len(reference_frame) != EXPECTED_TEST_ROWS:
        raise RuntimeError(
            f"Teste com {len(reference_frame)} linhas; eram esperadas {EXPECTED_TEST_ROWS}."
        )
    if reference_frame["lyric_id"].duplicated().any():
        raise RuntimeError("Ha identificadores de letra repetidos no teste.")
    for configuration, item in loaded.items():
        frame = item["frame"]
        if not frame["lyric_id"].equals(reference_frame["lyric_id"]):
            raise RuntimeError(f"Letras diferentes em {configuration}.")
        if not frame["genre"].equals(reference_frame["genre"]):
            raise RuntimeError(f"Rotulos verdadeiros diferentes em {configuration}.")
        if set(frame["fold"].astype(str)) != {"ensemble"}:
            raise RuntimeError(f"O arquivo de {configuration} nao e do ensemble.")
    return sorted(reference_frame["genre"].unique())


# --------------------------------------------------------------------------
# Analise
# --------------------------------------------------------------------------


def analyze(
    loaded: dict[str, dict[str, Any]],
    *,
    guess_proportions: Sequence[float],
    manifest_results: dict[str, dict[str, Any]],
    n_resamples: int,
    seed: int,
    chance_simulations: int,
    top_k: int,
) -> dict[str, Any]:
    labels = validate_alignment(loaded)
    n_classes = len(labels)
    code = {label: index for index, label in enumerate(labels)}
    reference_frame = loaded[REFERENCE]["frame"]
    y_true = reference_frame["genre"].map(code).to_numpy(dtype=int)

    predictions: dict[str, np.ndarray] = {}
    top_hits: dict[str, np.ndarray] = {}
    inputs = []
    verification: dict[str, Any] = {}
    for configuration, item in loaded.items():
        frame = item["frame"]
        score_type, scores = score_matrix(frame, labels)
        predicted = frame["prediction"].map(code)
        if predicted.isna().any():
            raise RuntimeError(f"Previsao com genero desconhecido em {configuration}.")
        prediction = predicted.to_numpy(dtype=int)
        argmax_matches = bool(np.array_equal(prediction, np.argmax(scores, axis=1)))
        if not argmax_matches:
            raise RuntimeError(f"A previsao de {configuration} difere do maior escore.")
        f1_value = macro_f1(y_true, prediction, n_classes)
        sklearn_f1 = float(
            f1_score(
                y_true,
                prediction,
                labels=list(range(n_classes)),
                average="macro",
                zero_division=0,
            )
        )
        accuracy = float(np.mean(y_true == prediction))
        expected = manifest_results[configuration]
        f1_error = abs(f1_value - float(expected["ensemble_f1_macro"]))
        accuracy_error = abs(accuracy - float(expected["ensemble_accuracy"]))
        if max(f1_error, accuracy_error, abs(f1_value - sklearn_f1)) > 1e-12:
            raise RuntimeError(f"Metricas de {configuration} divergem do manifesto final.")
        predictions[configuration] = prediction
        top_hits[configuration] = top_k_hits(y_true, scores, top_k)
        inputs.append(
            {
                "configuration": configuration,
                "path": item["path"].relative_to(PROJECT_ROOT).as_posix(),
                "sha256": sha256_file(item["path"]),
                "rows": int(len(frame)),
                "score_type": score_type,
            }
        )
        verification[configuration] = {
            "prediction_equals_argmax": argmax_matches,
            "f1_macro_abs_error_vs_manifest": f1_error,
            "accuracy_abs_error_vs_manifest": accuracy_error,
            "f1_macro_abs_error_vs_sklearn": abs(f1_value - sklearn_f1),
        }

    samples = paired_bootstrap(
        y_true, predictions, top_hits, n_classes, n_resamples, seed
    )
    artist_samples = paired_bootstrap(
        y_true,
        predictions,
        top_hits,
        n_classes,
        n_resamples,
        seed,
        groups=reference_frame["group_id"].to_numpy(),
    )
    reference_correct = predictions[REFERENCE] == y_true
    reference_f1 = macro_f1(y_true, predictions[REFERENCE], n_classes)

    comparisons = [name for name in predictions if name != REFERENCE]
    mcnemar = {
        name: mcnemar_exact(reference_correct, predictions[name] == y_true)
        for name in comparisons
    }
    adjusted = holm_adjust([mcnemar[name]["p_value"] for name in comparisons])
    for name, value in zip(comparisons, adjusted):
        mcnemar[name]["p_value_holm"] = value

    models = []
    for configuration, prediction in predictions.items():
        per_class = per_class_summary(y_true, prediction, labels)
        f1_value = macro_f1(y_true, prediction, n_classes)
        row: dict[str, Any] = {
            "configuration": configuration,
            "display_name": CONFIGURATIONS[configuration],
            "f1_macro": f1_value,
            "f1_macro_ci95": percentile_interval(samples[configuration]["f1_macro"]),
            "accuracy": float(np.mean(prediction == y_true)),
            "accuracy_ci95": percentile_interval(samples[configuration]["accuracy"]),
            "precision_macro": float(np.mean([item["precision"] for item in per_class])),
            "recall_macro": float(np.mean([item["recall"] for item in per_class])),
            "correct": int(np.sum(prediction == y_true)),
            "top_k_accuracy": float(np.mean(top_hits[configuration])),
            "top_k_accuracy_ci95": percentile_interval(
                samples[configuration]["top_k_accuracy"]
            ),
            "genres_with_f1_below_0_10": int(
                sum(item["f1"] < 0.10 for item in per_class)
            ),
            "artist_bootstrap": {
                "f1_macro_ci95": percentile_interval(
                    artist_samples[configuration]["f1_macro"]
                ),
                "accuracy_ci95": percentile_interval(
                    artist_samples[configuration]["accuracy"]
                ),
                "top_k_accuracy_ci95": percentile_interval(
                    artist_samples[configuration]["top_k_accuracy"]
                ),
            },
        }
        if configuration != REFERENCE:
            differences = (
                samples[REFERENCE]["f1_macro"] - samples[configuration]["f1_macro"]
            )
            low, high = percentile_interval(differences)
            row["f1_macro_difference_reference_minus_model"] = reference_f1 - f1_value
            row["f1_macro_difference_ci95"] = (low, high)
            row["difference_ci_excludes_zero"] = bool(low > 0 or high < 0)
            row["bootstrap_share_reference_not_better"] = float(np.mean(differences <= 0))
            top_differences = (
                samples[REFERENCE]["top_k_accuracy"]
                - samples[configuration]["top_k_accuracy"]
            )
            row["top_k_difference_reference_minus_model"] = float(
                np.mean(top_hits[REFERENCE]) - np.mean(top_hits[configuration])
            )
            row["top_k_difference_ci95"] = percentile_interval(top_differences)
            artist_differences = (
                artist_samples[REFERENCE]["f1_macro"]
                - artist_samples[configuration]["f1_macro"]
            )
            artist_top_differences = (
                artist_samples[REFERENCE]["top_k_accuracy"]
                - artist_samples[configuration]["top_k_accuracy"]
            )
            row["artist_bootstrap"]["f1_macro_difference_ci95"] = percentile_interval(
                artist_differences
            )
            row["artist_bootstrap"]["top_k_difference_ci95"] = percentile_interval(
                artist_top_differences
            )
            row["mcnemar"] = mcnemar[configuration]
        models.append(row)

    test_proportions = np.bincount(y_true, minlength=n_classes) / len(y_true)
    guess = np.asarray(guess_proportions, dtype=float)
    simulated = simulate_chance_f1(y_true, guess, n_classes, chance_simulations, seed)
    uniform = np.full(n_classes, 1.0 / n_classes)
    chance = {
        "strategy": "sorteio do genero na proporcao das classes do desenvolvimento",
        "guess_proportions": dict(zip(labels, map(float, guess))),
        "expected_f1_macro": expected_chance_f1(test_proportions, guess),
        "expected_f1_macro_with_test_proportions": expected_chance_f1(
            test_proportions, test_proportions
        ),
        "expected_f1_macro_uniform_guess": expected_chance_f1(test_proportions, uniform),
        "simulated_f1_macro_mean": float(simulated.mean()),
        "simulated_f1_macro_ci95": percentile_interval(simulated),
        "simulations": chance_simulations,
        "reference_f1_over_simulated_chance": reference_f1 / float(simulated.mean()),
        "top_k_accuracy_random_ranking": top_k / n_classes,
    }

    return {
        "schema_version": 1,
        "experiment": EXPERIMENT_NAME,
        "source_experiment": SOURCE_EXPERIMENT,
        "test_used_for_selection": False,
        "retraining": False,
        "reference": REFERENCE,
        "settings": {
            "seed": seed,
            "bootstrap_resamples": n_resamples,
            "bootstrap": "pareado por letra, com reposicao, mesmo sorteio para todos os modelos",
            "sensitivity_bootstrap": (
                "pareado por artista (group_id): sorteia artistas com reposicao e inclui "
                "todas as suas letras; mesma semente e numero de reamostragens"
            ),
            "confidence": CONFIDENCE,
            "interval": "percentis 2,5 e 97,5",
            "mcnemar": "exato (binomial bilateral) sobre os pares discordantes",
            "multiple_comparisons": "Holm sobre as 7 comparacoes com a referencia",
            "top_k": top_k,
            "chance_simulations": chance_simulations,
        },
        "test": {
            "rows": int(len(y_true)),
            "groups": int(reference_frame["group_id"].nunique()),
            "support": dict(zip(labels, map(int, np.bincount(y_true, minlength=n_classes)))),
        },
        "inputs": inputs,
        "verification": verification,
        "models": models,
        "chance": chance,
        "per_genre": {
            configuration: per_class_summary(y_true, predictions[configuration], labels)
            for configuration in (REFERENCE, "bertimbau_full_finetuning")
        },
    }


def development_proportions(labels_path: Path, labels: Sequence[str]) -> list[float]:
    frame = pd.read_csv(labels_path, usecols=["genre", "split"], encoding="utf-8")
    development = frame[frame["split"] == "development"]["genre"]
    counts = development.value_counts()
    missing = [label for label in labels if label not in counts]
    if missing:
        raise RuntimeError(f"Generos ausentes no desenvolvimento: {missing}")
    total = int(counts.sum())
    return [float(counts[label]) / total for label in labels]


def table_rows(report: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for model in report["models"]:
        mcnemar = model.get("mcnemar", {})
        difference_ci = model.get("f1_macro_difference_ci95", (None, None))
        top_difference_ci = model.get("top_k_difference_ci95", (None, None))
        artist = model["artist_bootstrap"]
        artist_difference_ci = artist.get("f1_macro_difference_ci95", ("", ""))
        artist_top_difference_ci = artist.get("top_k_difference_ci95", ("", ""))
        rows.append(
            {
                "configuration": model["configuration"],
                "display_name": model["display_name"],
                "f1_macro": model["f1_macro"],
                "f1_ci95_low": model["f1_macro_ci95"][0],
                "f1_ci95_high": model["f1_macro_ci95"][1],
                "accuracy": model["accuracy"],
                "accuracy_ci95_low": model["accuracy_ci95"][0],
                "accuracy_ci95_high": model["accuracy_ci95"][1],
                "precision_macro": model["precision_macro"],
                "recall_macro": model["recall_macro"],
                "correct": model["correct"],
                "top3_accuracy": model["top_k_accuracy"],
                "top3_ci95_low": model["top_k_accuracy_ci95"][0],
                "top3_ci95_high": model["top_k_accuracy_ci95"][1],
                "f1_difference_reference_minus_model": model.get(
                    "f1_macro_difference_reference_minus_model", ""
                ),
                "difference_ci95_low": difference_ci[0] if difference_ci[0] is not None else "",
                "difference_ci95_high": difference_ci[1] if difference_ci[1] is not None else "",
                "top3_difference_reference_minus_model": model.get(
                    "top_k_difference_reference_minus_model", ""
                ),
                "top3_difference_ci95_low": (
                    top_difference_ci[0] if top_difference_ci[0] is not None else ""
                ),
                "top3_difference_ci95_high": (
                    top_difference_ci[1] if top_difference_ci[1] is not None else ""
                ),
                "artist_f1_ci95_low": artist["f1_macro_ci95"][0],
                "artist_f1_ci95_high": artist["f1_macro_ci95"][1],
                "artist_difference_ci95_low": artist_difference_ci[0],
                "artist_difference_ci95_high": artist_difference_ci[1],
                "artist_top3_difference_ci95_low": artist_top_difference_ci[0],
                "artist_top3_difference_ci95_high": artist_top_difference_ci[1],
                "mcnemar_reference_only_correct": mcnemar.get("reference_only_correct", ""),
                "mcnemar_model_only_correct": mcnemar.get("other_only_correct", ""),
                "mcnemar_p_value": mcnemar.get("p_value", ""),
                "mcnemar_p_value_holm": mcnemar.get("p_value_holm", ""),
            }
        )
    return rows


def save_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resamples", type=int, default=DEFAULT_RESAMPLES)
    parser.add_argument("--seed", type=int, default=DEFAULT_RANDOM_STATE)
    parser.add_argument("--chance-simulations", type=int, default=DEFAULT_CHANCE_SIMULATIONS)
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    ensure_project_dirs()
    manifest = read_json(SOURCE_MANIFEST)
    manifest_results = {item["configuration"]: item for item in manifest["results"]}
    loaded = load_predictions(PREDICTIONS_ROOT, list(CONFIGURATIONS))
    labels = validate_alignment(loaded)
    report = analyze(
        loaded,
        guess_proportions=development_proportions(UFMG_BENCHMARK_DATA, labels),
        manifest_results=manifest_results,
        n_resamples=args.resamples,
        seed=args.seed,
        chance_simulations=args.chance_simulations,
        top_k=args.top_k,
    )
    write_json(REPORT_PATH, report)
    save_csv(TABLE_PATH, table_rows(report))

    for model in report["models"]:
        low, high = model["f1_macro_ci95"]
        line = (
            f"{model['display_name']}: F1 {model['f1_macro']:.4f} [{low:.4f}; {high:.4f}]"
            f" | top-{args.top_k} {model['top_k_accuracy']:.4f}"
        )
        if "mcnemar" in model:
            d_low, d_high = model["f1_macro_difference_ci95"]
            line += (
                f" | dif. {model['f1_macro_difference_reference_minus_model']:+.4f}"
                f" [{d_low:+.4f}; {d_high:+.4f}]"
                f" | McNemar p={model['mcnemar']['p_value']:.4g}"
                f" (Holm {model['mcnemar']['p_value_holm']:.4g})"
            )
        print(line)
    chance = report["chance"]
    print(
        f"Acaso: F1 {chance['simulated_f1_macro_mean']:.4f}"
        f" (razao {chance['reference_f1_over_simulated_chance']:.2f})"
    )
    print(f"Relatorio: {REPORT_PATH}")
    print(f"Tabela: {TABLE_PATH}")


if __name__ == "__main__":
    main()
