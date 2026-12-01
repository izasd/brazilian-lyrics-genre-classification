"""Fail when private, generated, or credential files are tracked by Git."""

from __future__ import annotations

import subprocess
from pathlib import Path, PurePosixPath


PROJECT_ROOT = Path(__file__).resolve().parents[1]

FORBIDDEN_EXACT_PATHS = {
    "docs/plano_acao_finalizacao.md",
    "docs/projetopesquisa-lyricpulseai.pdf",
    "docs/registro_treinamento_interno.md",
}
FORBIDDEN_PREFIXES = (
    "data/external/",
    "data/processed/",
    "models/",
    "results/",
)
FORBIDDEN_FILENAMES = {
    ".env",
    "credentials.json",
    "kaggle.json",
    "token.txt",
}
FORBIDDEN_ARTIFACT_SUFFIXES = {
    ".bin",
    ".joblib",
    ".onnx",
    ".pt",
    ".pth",
    ".safetensors",
}


def normalize_path(path: str) -> str:
    normalized = path.replace("\\", "/")
    while normalized.startswith("./"):
        normalized = normalized[2:]
    return normalized.casefold()


def violation_reason(path: str) -> str | None:
    normalized = normalize_path(path)
    pure_path = PurePosixPath(normalized)
    if normalized in FORBIDDEN_EXACT_PATHS:
        return "private document"
    if normalized.startswith(FORBIDDEN_PREFIXES):
        return "generated data, model, or result"
    if normalized.startswith("data/raw/") and pure_path.name != ".gitkeep":
        return "raw dataset"
    if pure_path.name in FORBIDDEN_FILENAMES or pure_path.name.startswith(".env."):
        return "credential file"
    if pure_path.suffix in FORBIDDEN_ARTIFACT_SUFFIXES:
        return "binary model artifact"
    if any(part.startswith(".venv") for part in pure_path.parts):
        return "virtual environment"
    if "__pycache__" in pure_path.parts or pure_path.suffix == ".pyc":
        return "Python cache"
    if pure_path.name.startswith("treino_avaliacao") and pure_path.suffix == ".csv":
        return "dataset export"
    return None


def tracked_files() -> list[str]:
    result = subprocess.run(
        ["git", "ls-files", "-z"],
        cwd=PROJECT_ROOT,
        check=True,
        capture_output=True,
    )
    return [
        value.decode("utf-8")
        for value in result.stdout.split(b"\0")
        if value
    ]


def main() -> None:
    violations = [
        (path, reason)
        for path in tracked_files()
        if (reason := violation_reason(path)) is not None
    ]
    if violations:
        details = "\n".join(f"  {path}: {reason}" for path, reason in violations)
        raise SystemExit(f"Forbidden tracked files found:\n{details}")
    print("Repository hygiene check passed.")


if __name__ == "__main__":
    main()
