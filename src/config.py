from __future__ import annotations

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
EXTERNAL_DATA_DIR = DATA_DIR / "external"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
ANALYSIS_DIR = RESULTS_DIR / "analysis"
FIGURES_DIR = RESULTS_DIR / "figures"
METRICS_DIR = RESULTS_DIR / "metrics"
PREDICTIONS_DIR = RESULTS_DIR / "predictions"
DOCS_DIR = PROJECT_ROOT / "docs"
MANIFESTS_DIR = DOCS_DIR / "manifests"

DEFAULT_RAW_DATA = RAW_DATA_DIR / "letras_generos_balanceado_sem_funk.csv"
DEFAULT_PROCESSED_DATA = PROCESSED_DATA_DIR / "letras_processadas_balanceado_sem_funk.csv"
KAGGLE_VAGALUME_DIR = EXTERNAL_DATA_DIR / "kaggle_vagalume"
KAGGLE_ARTISTS_DATA = KAGGLE_VAGALUME_DIR / "artists-data.csv"
KAGGLE_LYRICS_DATA = KAGGLE_VAGALUME_DIR / "lyrics-data.csv"
KAGGLE_FULL_DATA = PROCESSED_DATA_DIR / "kaggle_vagalume_pt_completo.csv"
KAGGLE_BALANCED_DATA = PROCESSED_DATA_DIR / "kaggle_vagalume_pt_balanceado.csv"
KAGGLE_EXPANDED_DATA = PROCESSED_DATA_DIR / "kaggle_vagalume_pt_treino_expandido.csv"
KAGGLE_SPLIT_MANIFEST = PROCESSED_DATA_DIR / "kaggle_vagalume_split_manifest.csv"
KAGGLE_PREPARATION_REPORT = ANALYSIS_DIR / "kaggle_vagalume_preparation_report.json"
KAGGLE_EXPANDED_REPORT = ANALYSIS_DIR / "kaggle_vagalume_expanded_report.json"
KAGGLE_POP_TUNING_REPORT = ANALYSIS_DIR / "kaggle_pop_tuning_report.json"
KAGGLE_POP_TUNING_RESULTS = METRICS_DIR / "kaggle_pop_tuning_validation.csv"
UFMG_SOURCE_DATA = EXTERNAL_DATA_DIR / "ufmg" / "treino_avaliacao.csv"
UFMG_FULL_DATA = PROCESSED_DATA_DIR / "ufmg_generos_completo.csv"
UFMG_BALANCED_GROUP_DATA = PROCESSED_DATA_DIR / "ufmg_generos_balanceado_grupo.csv"
UFMG_EXPANDED_DATA = PROCESSED_DATA_DIR / "ufmg_generos_treino_expandido.csv"
UFMG_SPLIT_MANIFEST = PROCESSED_DATA_DIR / "ufmg_split_manifest.csv"
UFMG_PREPARATION_REPORT = ANALYSIS_DIR / "ufmg_preparation_report.json"
UFMG_EXPANDED_REPORT = ANALYSIS_DIR / "ufmg_expanded_report.json"
UFMG_BENCHMARK_DATA = PROCESSED_DATA_DIR / "ufmg_benchmark_cv5.csv"
UFMG_BENCHMARK_MANIFEST = MANIFESTS_DIR / "ufmg_benchmark_cv5.csv"
UFMG_BENCHMARK_REPORT = ANALYSIS_DIR / "ufmg_benchmark_cv5_report.json"
DEFAULT_RANDOM_STATE = 42
DEFAULT_TEST_SIZE = 0.2


def ensure_project_dirs() -> None:
    for path in [
        EXTERNAL_DATA_DIR,
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        MODELS_DIR,
        ANALYSIS_DIR,
        FIGURES_DIR,
        METRICS_DIR,
        PREDICTIONS_DIR,
        MANIFESTS_DIR,
    ]:
        path.mkdir(parents=True, exist_ok=True)
