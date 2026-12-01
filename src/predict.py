from __future__ import annotations

import argparse
import time
from pathlib import Path
from statistics import mean, pstdev

from .config import ANALYSIS_DIR, MANIFESTS_DIR, MODELS_DIR, PROJECT_ROOT
from .io_utils import read_json, require_package, write_json
from .neural_models import build_torch_model, encode_text
from .preprocessing import clean_lyrics


FALLBACK_MODEL_NAMES = (
    "baseline_tfidf_logreg_word_1_2_final",
    "baseline_tfidf_logreg_word_1_2_cv5",
    "baseline_tfidf_logreg_word_1_2",
    "baseline_tfidf_logreg",
)
FINAL_ENSEMBLE_MANIFEST = MANIFESTS_DIR / "ufmg_logreg_ensemble_v1.json"
FINAL_ENSEMBLE_ALIASES = {
    "final-ensemble",
    "ufmg_logreg_ensemble_v1",
}


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("o valor deve ser maior ou igual a 1")
    return parsed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prediz genero para uma nova letra.")
    parser.add_argument(
        "--model",
        default="best",
        help="Nome do modelo, caminho do artefato ou 'best' para usar a recomendacao final.",
    )
    parser.add_argument("--text", help="Texto da letra.")
    parser.add_argument("--file", type=Path, help="Arquivo com a letra.")
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Mostra caminho completo do modelo e detalhes de resolucao.",
    )
    parser.add_argument(
        "--benchmark-runs",
        type=positive_int,
        default=1,
        help="Repete a inferencia do ensemble para medir a latencia apos o carregamento.",
    )
    parser.add_argument(
        "--benchmark-output",
        type=Path,
        help="Salva as metricas de latencia do ensemble em JSON, sem armazenar a letra.",
    )
    return parser.parse_args()


def project_artifact_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def read_ensemble_manifest(path: Path) -> dict[str, object]:
    manifest = read_json(path)
    if manifest.get("artifact_type") != "sklearn_probability_ensemble":
        raise ValueError(f"Manifesto de ensemble invalido: {path}")
    labels = manifest.get("labels")
    folds = manifest.get("folds")
    pattern = manifest.get("fold_artifact_pattern")
    if not isinstance(labels, list) or len(labels) < 2 or len(set(labels)) != len(labels):
        raise ValueError("O manifesto deve conter rotulos unicos.")
    if not isinstance(folds, list) or len(folds) < 2:
        raise ValueError("O manifesto deve conter ao menos dois folds.")
    if not isinstance(pattern, str) or "{fold}" not in pattern:
        raise ValueError("O manifesto deve definir fold_artifact_pattern com {fold}.")
    return manifest


def ensemble_artifact_paths(manifest: dict[str, object]) -> list[Path]:
    pattern = str(manifest["fold_artifact_pattern"])
    return [
        project_artifact_path(pattern.format(fold=int(fold)))
        for fold in manifest["folds"]
    ]


def ensemble_is_available(path: Path | None = None) -> bool:
    # O padrao e lido na chamada, e nao na definicao, para refletir o manifesto configurado.
    path = FINAL_ENSEMBLE_MANIFEST if path is None else path
    if not path.exists():
        return False
    try:
        return all(artifact.exists() for artifact in ensemble_artifact_paths(read_ensemble_manifest(path)))
    except (KeyError, TypeError, ValueError):
        return False


def find_model_artifact(model: str) -> Path | None:
    if model in FINAL_ENSEMBLE_ALIASES:
        return FINAL_ENSEMBLE_MANIFEST if FINAL_ENSEMBLE_MANIFEST.exists() else None
    path = Path(model)
    if path.exists():
        return path
    if path.suffix:
        candidate = MODELS_DIR / model
        if candidate.exists():
            return candidate
        return None

    candidate = MODELS_DIR / model
    if candidate.is_dir():
        return candidate
    for extension in (".joblib", ".pt"):
        candidate = MODELS_DIR / f"{model}{extension}"
        if candidate.exists():
            return candidate
    return None


def resolve_model_path(model: str, *, verbose: bool = False) -> Path:
    if model != "best":
        path = find_model_artifact(model)
        if path:
            return path
        raise SystemExit(f"Modelo nao encontrado: {model}")

    if ensemble_is_available():
        return FINAL_ENSEMBLE_MANIFEST
    ensemble_manifest_exists = FINAL_ENSEMBLE_MANIFEST.exists()

    recommendation_path = ANALYSIS_DIR / "recomendacao_modelo_final.json"
    candidates: list[str] = []
    if recommendation_path.exists():
        recommended = read_json(recommendation_path).get("recommended_primary_model")
        if recommended:
            candidates.append(str(recommended))
    candidates.extend(name for name in FALLBACK_MODEL_NAMES if name not in candidates)

    for candidate_name in candidates:
        path = find_model_artifact(candidate_name)
        if path:
            if verbose and ensemble_manifest_exists:
                print(
                    "Aviso: os cinco artefatos do ensemble final nao estao disponiveis; "
                    f"usando o modelo local {path.stem}."
                )
            elif verbose and (
                not recommendation_path.exists() or candidate_name != candidates[0]
            ):
                print(
                    "Aviso: recomendacao final indisponivel; "
                    f"usando o modelo local {path.stem}."
                )
            return path

    raise SystemExit(
        "Nenhum modelo compativel foi encontrado em models/. "
        "Treine o baseline com `python -m src.train_baseline --no-cv`."
    )


def average_probability_outputs(fold_outputs):
    np = require_package("numpy")
    scores = np.asarray(fold_outputs, dtype=float)
    if scores.ndim != 3 or scores.shape[0] < 2:
        raise ValueError("As probabilidades devem ter dimensoes [fold, amostra, classe].")
    if not np.isfinite(scores).all():
        raise ValueError("As probabilidades contem valores nao finitos.")
    if (scores < -1e-7).any() or (scores > 1.0 + 1e-7).any():
        raise ValueError("As probabilidades devem ficar entre zero e um.")
    if not np.allclose(scores.sum(axis=2), 1.0, atol=1e-4):
        raise ValueError("As probabilidades de cada fold devem somar um.")
    return scores.mean(axis=0)


def predict_sklearn_ensemble(
    manifest_path: Path,
    text: str,
    *,
    verbose: bool,
    benchmark_runs: int,
    benchmark_output: Path | None,
) -> dict[str, object]:
    joblib = require_package("joblib")
    np = require_package("numpy")
    manifest = read_ensemble_manifest(manifest_path)
    labels = [str(label) for label in manifest["labels"]]
    artifact_paths = ensemble_artifact_paths(manifest)
    missing = [path for path in artifact_paths if not path.exists()]
    if missing:
        raise SystemExit(
            "Artefatos do ensemble nao encontrados: "
            + ", ".join(str(path) for path in missing)
        )

    load_started = time.perf_counter()
    models = [joblib.load(path) for path in artifact_paths]
    load_seconds = time.perf_counter() - load_started

    class_indices: list[list[int]] = []
    for model in models:
        if not hasattr(model, "predict_proba") or not hasattr(model, "classes_"):
            raise ValueError("Todos os membros do ensemble devem produzir probabilidades.")
        classes = [str(value) for value in model.classes_]
        if set(classes) != set(labels):
            raise ValueError("As classes de um membro nao correspondem ao manifesto.")
        class_indices.append([classes.index(label) for label in labels])

    durations: list[float] = []
    probabilities = None
    for _ in range(benchmark_runs):
        inference_started = time.perf_counter()
        fold_outputs = []
        for model, indices in zip(models, class_indices):
            raw = np.asarray(model.predict_proba([text]), dtype=float)
            if raw.shape != (1, len(labels)):
                raise ValueError("Saida de probabilidade inesperada em um membro do ensemble.")
            fold_outputs.append(raw[:, indices])
        probabilities = average_probability_outputs(fold_outputs)[0]
        durations.append(time.perf_counter() - inference_started)

    predicted_id = int(np.argmax(probabilities))
    probability_map = {
        label: float(probability) for label, probability in zip(labels, probabilities)
    }
    report: dict[str, object] = {
        "model": str(manifest["name"]),
        "artifact_type": str(manifest["artifact_type"]),
        "ensemble_method": str(manifest["ensemble_method"]),
        "members": len(models),
        "predicted_genre": labels[predicted_id],
        "probabilities": probability_map,
        "benchmark_runs": benchmark_runs,
        "load_seconds": load_seconds,
        "inference_total_seconds": sum(durations),
        "inference_mean_seconds": mean(durations),
        "inference_std_seconds": pstdev(durations) if len(durations) > 1 else 0.0,
        "artifact_size_bytes": sum(path.stat().st_size for path in artifact_paths),
        "input_characters": len(text),
        "input_text_stored": False,
    }

    display_model(manifest_path, verbose=verbose)
    print(f"Membros do ensemble: {len(models)}")
    print(f"Genero previsto: {labels[predicted_id]}")
    print("Probabilidades:")
    for label, probability in sorted(
        probability_map.items(), key=lambda item: item[1], reverse=True
    ):
        print(f"  {label}: {probability:.4f}")
    if verbose or benchmark_runs > 1:
        print(f"Carregamento: {load_seconds:.6f} s")
        print(
            f"Inferencia: {mean(durations):.6f} s por execucao "
            f"({benchmark_runs} repeticoes)"
        )
    if benchmark_output:
        write_json(benchmark_output, report)
        print(f"Metricas de latencia: {benchmark_output}")
    return report


def display_model(model_path: Path, *, verbose: bool) -> None:
    print(f"Modelo: {model_path if verbose else model_path.stem}")


def predict_pytorch(model_path: Path, text: str, *, verbose: bool) -> None:
    torch = require_package("torch")
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
    vocabulary_path = MODELS_DIR / f"{model_path.stem}_vocabulary.json"
    labels_path = MODELS_DIR / f"{model_path.stem}_labels.json"
    if not vocabulary_path.exists() or not labels_path.exists():
        raise SystemExit("Arquivos de vocabulario ou rotulos do modelo neural nao encontrados.")

    vocabulary = read_json(vocabulary_path)["vocabulary"]
    labels = read_json(labels_path)["labels"]
    model = build_torch_model(
        checkpoint["model_kind"],
        vocab_size=checkpoint["vocab_size"],
        num_classes=checkpoint["num_classes"],
        embedding_dim=checkpoint["embedding_dim"],
        hidden_dim=checkpoint["hidden_dim"],
        dropout=checkpoint["dropout"],
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    encoded = encode_text(text, vocabulary, checkpoint["max_len"])
    inputs = torch.tensor([encoded], dtype=torch.long)
    with torch.no_grad():
        probabilities = torch.softmax(model(inputs), dim=1)[0].tolist()
    predicted_id = max(range(len(probabilities)), key=probabilities.__getitem__)

    display_model(model_path, verbose=verbose)
    print(f"Genero previsto: {labels[predicted_id]}")
    print("Probabilidades:")
    for label, probability in sorted(
        zip(labels, probabilities),
        key=lambda item: item[1],
        reverse=True,
    ):
        print(f"  {label}: {probability:.4f}")


def predict_transformer(model_path: Path, text: str, *, verbose: bool) -> None:
    torch = require_package("torch")
    transformers = require_package("transformers")
    config_path = model_path / "training_config.json"
    if not config_path.exists():
        raise SystemExit("Configuracao de treinamento do Transformer nao encontrada.")

    training_config = read_json(config_path)
    labels = training_config["labels"]
    tokenizer = transformers.AutoTokenizer.from_pretrained(model_path)
    model = transformers.AutoModelForSequenceClassification.from_pretrained(model_path)
    model.eval()
    encoded = tokenizer(
        text,
        truncation=True,
        max_length=training_config["max_len"],
        return_tensors="pt",
    )
    with torch.no_grad():
        probabilities = torch.softmax(model(**encoded).logits, dim=1)[0].tolist()
    predicted_id = max(range(len(probabilities)), key=probabilities.__getitem__)

    display_model(model_path, verbose=verbose)
    print(f"Genero previsto: {labels[predicted_id]}")
    print("Probabilidades:")
    for label, probability in sorted(
        zip(labels, probabilities),
        key=lambda item: item[1],
        reverse=True,
    ):
        print(f"  {label}: {probability:.4f}")


def main() -> None:
    args = parse_args()
    if not args.text and not args.file:
        raise SystemExit("Informe --text ou --file.")
    text = args.text if args.text else args.file.read_text(encoding="utf-8")
    text = clean_lyrics(text, lowercase=False)
    model_path = resolve_model_path(args.model, verbose=args.verbose)
    if model_path.suffix == ".json":
        predict_sklearn_ensemble(
            model_path,
            text,
            verbose=args.verbose,
            benchmark_runs=args.benchmark_runs,
            benchmark_output=args.benchmark_output,
        )
        return
    if args.benchmark_runs != 1 or args.benchmark_output:
        raise SystemExit("As opcoes de benchmark estao disponiveis apenas para o ensemble.")
    if model_path.is_dir():
        predict_transformer(model_path, text, verbose=args.verbose)
        return
    if model_path.suffix == ".pt":
        predict_pytorch(model_path, text, verbose=args.verbose)
        return

    joblib = require_package("joblib")
    model = joblib.load(model_path)
    predicted = model.predict([text])[0]
    display_model(model_path, verbose=args.verbose)
    print(f"Genero previsto: {predicted}")
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba([text])[0]
        classes = list(model.classes_)
        print("Probabilidades:")
        for label, prob in sorted(zip(classes, probabilities), key=lambda item: item[1], reverse=True):
            print(f"  {label}: {prob:.4f}")


if __name__ == "__main__":
    main()
