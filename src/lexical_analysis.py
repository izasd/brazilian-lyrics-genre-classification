from __future__ import annotations

import argparse
from pathlib import Path

from .config import DEFAULT_PROCESSED_DATA, FIGURES_DIR, ANALYSIS_DIR, ensure_project_dirs
from .io_utils import require_package, safe_slug


def load_dataframe(path: Path):
    pd = require_package("pandas")

    df = pd.read_csv(path)
    missing = {"lyrics", "genre"}.difference(df.columns)
    if missing:
        raise SystemExit(f"CSV precisa conter colunas lyrics e genre. Faltando: {sorted(missing)}")
    df = df.dropna(subset=["lyrics", "genre"]).copy()
    df["lyrics"] = df["lyrics"].astype(str)
    df["genre"] = df["genre"].astype(str)
    return df


def with_suffix(base_name: str, suffix: str | None, extension: str) -> str:
    if not suffix:
        return f"{base_name}.{extension}"
    return f"{base_name}_{safe_slug(suffix)}.{extension}"


def save_class_distribution(df, output_suffix: str | None) -> Path:
    require_package("matplotlib")
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    counts = df["genre"].value_counts().sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(9, 6))
    counts.plot(kind="barh", ax=ax, color="#4472c4")
    ax.set_title("Distribuicao de classes")
    ax.set_xlabel("Quantidade de letras")
    ax.set_ylabel("Genero")
    fig.tight_layout()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    output_path = FIGURES_DIR / with_suffix("class_distribution", output_suffix, "png")
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
    return output_path


def generate_top_terms(df, top_n: int, output_suffix: str | None) -> dict[str, Path]:
    pd = require_package("pandas")
    require_package("sklearn", "scikit-learn")
    from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

    rows = []
    freq_rows = []
    for genre, group in df.groupby("genre"):
        texts = group["lyrics"].tolist()

        count_vectorizer = CountVectorizer(max_features=10000, min_df=2)
        counts = count_vectorizer.fit_transform(texts).sum(axis=0).A1
        count_terms = count_vectorizer.get_feature_names_out()
        for term, score in sorted(zip(count_terms, counts), key=lambda item: item[1], reverse=True)[:top_n]:
            freq_rows.append({"genre": genre, "term": term, "score": int(score), "metric": "frequency"})

        tfidf_vectorizer = TfidfVectorizer(max_features=10000, min_df=2, sublinear_tf=True)
        scores = tfidf_vectorizer.fit_transform(texts).sum(axis=0).A1
        tfidf_terms = tfidf_vectorizer.get_feature_names_out()
        top_terms = sorted(zip(tfidf_terms, scores), key=lambda item: item[1], reverse=True)[:top_n]
        for term, score in top_terms:
            rows.append({"genre": genre, "term": term, "score": float(score), "metric": "tfidf"})

        save_top_terms_chart(genre, top_terms, output_suffix)

    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    tfidf_path = ANALYSIS_DIR / with_suffix("top_tfidf_terms_by_genre", output_suffix, "csv")
    frequency_path = ANALYSIS_DIR / with_suffix("top_frequency_terms_by_genre", output_suffix, "csv")
    pd.DataFrame(rows).to_csv(tfidf_path, index=False)
    pd.DataFrame(freq_rows).to_csv(frequency_path, index=False)
    return {"tfidf_terms": tfidf_path, "frequency_terms": frequency_path}


def generate_discriminative_terms(df, top_n: int, output_suffix: str | None) -> Path:
    np = require_package("numpy")
    pd = require_package("pandas")
    require_package("sklearn", "scikit-learn")
    from sklearn.feature_extraction.text import TfidfVectorizer

    vectorizer = TfidfVectorizer(
        max_features=30000,
        min_df=2,
        max_df=0.85,
        ngram_range=(1, 2),
        sublinear_tf=True,
    )
    matrix = vectorizer.fit_transform(df["lyrics"].tolist())
    terms = vectorizer.get_feature_names_out()

    rows = []
    for genre in sorted(df["genre"].unique()):
        genre_mask = (df["genre"] == genre).to_numpy()
        genre_mean = np.asarray(matrix[genre_mask].mean(axis=0)).ravel()
        other_mean = np.asarray(matrix[~genre_mask].mean(axis=0)).ravel()
        scores = genre_mean - other_mean
        for rank, index in enumerate(scores.argsort()[::-1][:top_n], start=1):
            rows.append(
                {
                    "genre": genre,
                    "rank": rank,
                    "term": terms[index],
                    "discriminative_score": float(scores[index]),
                    "genre_mean_tfidf": float(genre_mean[index]),
                    "other_mean_tfidf": float(other_mean[index]),
                    "metric": "mean_tfidf_difference",
                }
            )

    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    output_path = ANALYSIS_DIR / with_suffix(
        "discriminative_terms_by_genre",
        output_suffix,
        "csv",
    )
    pd.DataFrame(rows).to_csv(output_path, index=False)
    return output_path


def save_top_terms_chart(
    genre: str,
    terms: list[tuple[str, float]],
    output_suffix: str | None,
) -> Path | None:
    require_package("matplotlib")
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    if not terms:
        return None
    terms = list(reversed(terms))
    labels = [term for term, _ in terms]
    scores = [score for _, score in terms]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(labels, scores, color="#70ad47")
    ax.set_title(f"Top termos TF-IDF - {genre}")
    ax.set_xlabel("Soma TF-IDF")
    fig.tight_layout()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    prefix = f"top_terms_{safe_slug(output_suffix)}" if output_suffix else "top_terms"
    output_path = FIGURES_DIR / f"{prefix}_{safe_slug(genre)}.png"
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
    return output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Gera analise lexical por genero.")
    parser.add_argument("--data", type=Path, default=DEFAULT_PROCESSED_DATA)
    parser.add_argument("--top-n", type=int, default=20)
    parser.add_argument(
        "--experiment-name",
        help="Sufixo para salvar artefatos sem sobrescrever analises anteriores.",
    )
    return parser.parse_args()


def main() -> None:
    ensure_project_dirs()
    args = parse_args()
    df = load_dataframe(args.data)
    class_distribution_path = save_class_distribution(df, args.experiment_name)
    term_outputs = generate_top_terms(df, args.top_n, args.experiment_name)
    discriminative_terms_path = generate_discriminative_terms(
        df,
        args.top_n,
        args.experiment_name,
    )
    print(f"Analises salvas em: {ANALYSIS_DIR}")
    print(f"Figuras salvas em: {FIGURES_DIR}")
    print(f"Distribuicao de classes: {class_distribution_path}")
    for name, path in term_outputs.items():
        print(f"{name}: {path}")
    print(f"discriminative_terms: {discriminative_terms_path}")


if __name__ == "__main__":
    main()
