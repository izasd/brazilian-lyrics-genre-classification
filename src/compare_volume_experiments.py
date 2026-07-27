from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from .config import (
    ANALYSIS_DIR,
    KAGGLE_EXPANDED_REPORT,
    METRICS_DIR,
    UFMG_EXPANDED_REPORT,
    ensure_project_dirs,
)
from .io_utils import read_json, write_json


SOURCE_SPECS = {
    "ufmg": {
        "balanced_model": "baseline_tfidf_logreg_ufmg_group_balanced",
        "expanded_model": "baseline_tfidf_logreg_ufmg_group_expanded",
        "protocol_report": UFMG_EXPANDED_REPORT,
    },
    "kaggle_vagalume": {
        "balanced_model": "baseline_tfidf_logreg_kaggle_vagalume_pt_volume_balanced",
        "expanded_model": "baseline_tfidf_logreg_kaggle_vagalume_pt_expanded_train",
        "protocol_report": KAGGLE_EXPANDED_REPORT,
    },
}


def load_metrics(model_name: str) -> dict[str, Any]:
    path = METRICS_DIR / f"{model_name}_metrics.json"
    if not path.exists():
        raise SystemExit(f"Metricas ausentes: {path}")
    return read_json(path)


def class_f1(metrics: dict[str, Any]) -> dict[str, float]:
    return {
        label: float(values["f1-score"])
        for label, values in metrics["classification_report"].items()
        if isinstance(values, dict)
        and "f1-score" in values
        and label not in {"macro avg", "weighted avg"}
    }


def build_source_summary(
    source: str,
    balanced: dict[str, Any],
    expanded: dict[str, Any],
    *,
    test_matches_balanced_exactly: bool,
) -> dict[str, Any]:
    if int(balanced["test_size"]) != int(expanded["test_size"]):
        raise RuntimeError(f"Testes com tamanhos diferentes para {source}.")
    if not test_matches_balanced_exactly:
        raise RuntimeError(f"O teste expandido de {source} nao coincide com o balanceado.")

    balanced_f1 = class_f1(balanced)
    expanded_f1 = class_f1(expanded)
    labels = sorted(set(balanced_f1) | set(expanded_f1))
    return {
        "source": source,
        "test_matches_balanced_exactly": True,
        "balanced": {
            "model": balanced["model"],
            "train_size": int(balanced["train_size"]),
            "test_size": int(balanced["test_size"]),
            "accuracy": float(balanced["accuracy"]),
            "f1_macro": float(balanced["f1_macro"]),
            "training_seconds": float(balanced["training_seconds"]),
            "model_size_bytes": int(balanced["model_size_bytes"]),
        },
        "expanded": {
            "model": expanded["model"],
            "train_size": int(expanded["train_size"]),
            "test_size": int(expanded["test_size"]),
            "accuracy": float(expanded["accuracy"]),
            "f1_macro": float(expanded["f1_macro"]),
            "training_seconds": float(expanded["training_seconds"]),
            "model_size_bytes": int(expanded["model_size_bytes"]),
        },
        "training_size_multiplier": int(expanded["train_size"])
        / int(balanced["train_size"]),
        "accuracy_delta": float(expanded["accuracy"]) - float(balanced["accuracy"]),
        "f1_macro_delta": float(expanded["f1_macro"]) - float(balanced["f1_macro"]),
        "class_f1_delta": {
            label: expanded_f1.get(label, 0.0) - balanced_f1.get(label, 0.0)
            for label in labels
        },
    }


def comparison_rows(summaries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for summary in summaries:
        for regime in ("balanced", "expanded"):
            metrics = summary[regime]
            rows.append(
                {
                    "source": summary["source"],
                    "regime": regime,
                    "model": metrics["model"],
                    "train_size": metrics["train_size"],
                    "test_size": metrics["test_size"],
                    "accuracy": metrics["accuracy"],
                    "f1_macro": metrics["f1_macro"],
                    "training_seconds": metrics["training_seconds"],
                    "model_size_bytes": metrics["model_size_bytes"],
                    "f1_macro_delta_vs_balanced": (
                        summary["f1_macro_delta"] if regime == "expanded" else 0.0
                    ),
                }
            )
    return rows


def save_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    ensure_project_dirs()
    summaries = []
    for source, spec in SOURCE_SPECS.items():
        protocol = read_json(Path(spec["protocol_report"]))
        summaries.append(
            build_source_summary(
                source,
                load_metrics(str(spec["balanced_model"])),
                load_metrics(str(spec["expanded_model"])),
                test_matches_balanced_exactly=bool(
                    protocol["test_matches_balanced_exactly"]
                ),
            )
        )

    csv_path = METRICS_DIR / "comparacao_volume_treino.csv"
    report_path = ANALYSIS_DIR / "resumo_experimento_volume.json"
    save_csv(csv_path, comparison_rows(summaries))
    write_json(report_path, {"sources": summaries})

    for summary in summaries:
        print(
            f"{summary['source']}: F1 macro "
            f"{summary['balanced']['f1_macro']:.4f} -> "
            f"{summary['expanded']['f1_macro']:.4f} "
            f"(delta {summary['f1_macro_delta']:+.4f})"
        )
    print(f"Tabela: {csv_path}")
    print(f"Relatorio: {report_path}")


if __name__ == "__main__":
    main()
