"""
Script de test pour le préprocessing SciTweets (HAI817).

Usage (depuis la racine du projet MachineLearning) :

    .\\.venv\\Scripts\\python.exe test_preprocessing.py

Avec un CSV ou TSV (ex. export Moodle) :

    .\\.venv\\Scripts\\python.exe test_preprocessing.py --csv \"scitweets_export (1).tsv\"

    .\\.venv\\Scripts\\python.exe test_preprocessing.py --csv data/tweets.csv --text-col text

Options : --n (lignes affichées), --sep, --stop-lang, --lemma-backend
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from scitweets.tweet_preprocessing import (
    Backend,
    apply_cleaning_configs,
    clean_emoji_to_text,
    clean_social,
    clean_standard,
)


def _configure_stdout_utf8() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def _infer_sep(path: Path) -> str:
    return "\t" if path.suffix.lower() == ".tsv" else ","


def read_table(path: Path, sep: str | None) -> pd.DataFrame:
    delimiter = sep if sep is not None else _infer_sep(path)
    if sep is not None and sep.lower() in ("\\t", "tab"):
        delimiter = "\t"
    last_err: Exception | None = None
    for enc in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            return pd.read_csv(path, encoding=enc, sep=delimiter)
        except UnicodeDecodeError as e:
            last_err = e
    raise last_err if last_err else OSError(f"Impossible de lire {path}")


def sample_dataframe() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "text": [
                "Check this out! https://t.co/abc 🔬 @science_user amazing #DNA results!!!",
                "RT @lab: www.example.org/paper — new CRISPR data 🙂",
                "The #machinelearning model achieves 99% accuracy 🎉 http://bit.ly/x",
            ],
            "label": [1, 0, 1],
        }
    )


def main() -> int:
    _configure_stdout_utf8()

    parser = argparse.ArgumentParser(description="Test du préprocessing des tweets SciTweets")
    parser.add_argument(
        "--csv",
        type=Path,
        default=None,
        help="Chemin vers un fichier .csv ou .tsv (sinon données d'exemple)",
    )
    parser.add_argument(
        "--sep",
        default=None,
        help="Séparateur forcé (ex. \\t). Par défaut : tab pour .tsv, virgule pour .csv",
    )
    parser.add_argument(
        "--text-col",
        default="text",
        help="Nom de la colonne texte (défaut: text)",
    )
    parser.add_argument(
        "--n",
        type=int,
        default=15,
        help="Nombre de lignes à afficher (défaut: 15)",
    )
    parser.add_argument(
        "--stop-lang",
        default="english",
        help="Langue des stop words NLTK (ex: english, french)",
    )
    parser.add_argument(
        "--lemma-backend",
        choices=("nltk", "spacy"),
        default="nltk",
        help="Backend lemmatisation (défaut: nltk)",
    )
    args = parser.parse_args()

    if args.csv is not None:
        if not args.csv.is_file():
            print(f"Fichier introuvable : {args.csv.resolve()}", file=sys.stderr)
            return 1
        df = read_table(args.csv, args.sep)
    else:
        df = sample_dataframe()
        print("(Mode démo : pas de --csv, utilisation de données fictives)\n")

    if args.text_col not in df.columns:
        print(
            f"Colonne '{args.text_col}' absente. Colonnes : {list(df.columns)}",
            file=sys.stderr,
        )
        return 1

    configs = {
        "text_clean_social": ["social"],
        "text_clean_standard": ["standard"],
        "text_clean_advanced": ["standard", "lemma_stop"],
        "text_clean_with_emojis": ["emoji", "standard"],
    }

    print("--- Fonctions unitaires (1ère ligne) ---")
    raw = df[args.text_col].iloc[0]
    print("raw:", repr(raw))
    print("clean_social (cours):", clean_social(raw))
    print("clean_standard (projet):", clean_standard(raw))
    try:
        print("clean_emoji_to_text:", clean_emoji_to_text(str(raw)))
    except ImportError as e:
        print("clean_emoji_to_text:", e)

    print("\n--- DataFrame après apply_cleaning_configs ---")
    lemma_backend: Backend = args.lemma_backend  # type: ignore[assignment]
    out = apply_cleaning_configs(
        df,
        text_col=args.text_col,
        configs=configs,
        lemma_backend=lemma_backend,
        stop_lang=args.stop_lang,
        keep_stopwords=("not", "no", "how"),
    )

    show_cols = [args.text_col] + list(configs.keys())
    for meta in ("science_related", "label"):
        if meta in out.columns and meta not in show_cols:
            show_cols.insert(0, meta)
    show_cols = [c for c in show_cols if c in out.columns]

    n = max(1, min(args.n, len(out)))
    pd.set_option("display.max_colwidth", 80)
    print(out[show_cols].head(n).to_string(index=True))
    print(f"\n({len(out)} lignes au total, affichage des {n} premières)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
