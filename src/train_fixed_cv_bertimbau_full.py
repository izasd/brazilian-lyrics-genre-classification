"""Full BERTimbau fine-tuning on frozen artist-group folds."""

from __future__ import annotations

import argparse
from pathlib import Path

from .config import (
    DEFAULT_RANDOM_STATE,
    FIGURES_DIR,
    METRICS_DIR,
    MODELS_DIR,
    PREDICTIONS_DIR,
    UFMG_BENCHMARK_DATA,
    UFMG_BENCHMARK_MANIFEST,
)
from .train_fixed_cv_bertimbau import DEFAULT_MODEL_NAME
from .train_fixed_cv_bertimbau_partial import run_experiment as run_trainable_experiment


CONFIGURATION_NAME = "bertimbau_full_finetuning"
DEFAULT_MODEL_REVISION = "94d69c95f98f7d5b2a8700c420230ae10def0baa"


def run_experiment(
    data_path: Path,
    manifest_path: Path,
    *,
    gradient_checkpointing: bool = True,
    optimizer_foreach: bool = False,
    **kwargs,
) -> dict[str, object]:
    return run_trainable_experiment(
        data_path,
        manifest_path,
        configuration_name=CONFIGURATION_NAME,
        trainable_encoder_layers=-1,
        gradient_checkpointing=gradient_checkpointing,
        optimizer_foreach=optimizer_foreach,
        **kwargs,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=UFMG_BENCHMARK_DATA)
    parser.add_argument("--manifest", type=Path, default=UFMG_BENCHMARK_MANIFEST)
    parser.add_argument(
        "--experiment-name",
        default="ufmg_benchmark_cv5_bertimbau_full_balanced_v1",
    )
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--model-revision", default=DEFAULT_MODEL_REVISION)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument(
        "--fold-indices",
        nargs="+",
        type=int,
        help="Fold IDs to run; omit to run all folds.",
    )
    parser.add_argument("--random-state", type=int, default=DEFAULT_RANDOM_STATE)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--mixed-precision", choices=["none", "fp16"], default="fp16")
    parser.add_argument("--max-len", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--gradient-clip", type=float, default=1.0)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument(
        "--class-weighting", choices=["none", "balanced"], default="balanced"
    )
    parser.add_argument(
        "--no-gradient-checkpointing",
        action="store_false",
        dest="gradient_checkpointing",
    )
    parser.set_defaults(gradient_checkpointing=True)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = run_experiment(
        args.data,
        args.manifest,
        experiment_name=args.experiment_name,
        fold_indices=args.fold_indices or list(range(args.folds)),
        n_splits=args.folds,
        random_state=args.random_state,
        device_name=args.device,
        model_name=args.model_name,
        model_revision=args.model_revision,
        mixed_precision=args.mixed_precision,
        max_len=args.max_len,
        batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        gradient_clip=args.gradient_clip,
        patience=args.patience,
        class_weighting=args.class_weighting,
        gradient_checkpointing=args.gradient_checkpointing,
        resume=args.resume,
        models_base=MODELS_DIR,
        metrics_base=METRICS_DIR,
        predictions_base=PREDICTIONS_DIR,
        figures_base=FIGURES_DIR,
    )
    row = report["comparison"][0]
    if row["full_cross_validation"]:
        print(
            f"{CONFIGURATION_NAME}: F1={float(row['f1_macro_mean']):.4f} "
            f"+/- {float(row['f1_macro_std']):.4f}"
        )
    else:
        print(
            f"{CONFIGURATION_NAME}: F1={float(row['f1_macro_mean']):.4f} "
            f"on {int(row['folds_completed'])} pilot fold(s)"
        )
    print(f"Test evaluated: {report['methodology']['test_evaluated']}")


if __name__ == "__main__":
    main()
