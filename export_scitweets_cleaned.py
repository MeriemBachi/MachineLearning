"""
Export SciTweets (Moodle) -> scitweets_cleaned_v1.csv avec les colonnes de livraison HAI817.

Colonnes produites :
    text_original, text_clean_social, text_clean_standard, text_clean_advanced,
    text_clean_with_emojis
    (+ colonne label si elle existe dans le CSV source et --with-label, activé par défaut)

Usage :

    .\\.venv\\Scripts\\python.exe export_scitweets_cleaned.py --input SciTweets.csv
    .\\.venv\\Scripts\\python.exe export_scitweets_cleaned.py --input \"scitweets_export (1).tsv\"

Les fichiers .tsv sont lus avec séparateur tabulation. Option --sep pour forcer.

Options : --output, --text-col, --sep, --stop-lang, --lemma-backend, --no-with-label
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from scitweets.tweet_preprocessing import Backend, apply_cleaning_configs

TEXT_CANDIDATES = ("text", "tweet", "full_text", "content", "Text", "Tweet", "message")

LABEL_CANDIDATES = (
    "science_related",
    "label",
    "Label",
    "y",
    "gold",
    "class",
    "target",
    "annotation",
)


def _configure_stdout_utf8() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def _infer_sep(path: Path) -> str:
    suf = path.suffix.lower()
    if suf == ".tsv":
        return "\t"
    return ","


def read_table_flexible(path: Path, sep: str | None) -> pd.DataFrame:
    delimiter = sep if sep is not None else _infer_sep(path)
    last_err: Exception | None = None
    for enc in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            return pd.read_csv(path, encoding=enc, sep=delimiter)
        except UnicodeDecodeError as e:
            last_err = e
    raise last_err if last_err else OSError(f"Impossible de lire {path}")


def detect_text_column(df: pd.DataFrame, override: str | None) -> str:
    if override:
        if override not in df.columns:
            raise KeyError(
                f"Colonne texte '{override}' absente. Colonnes : {list(df.columns)}"
            )
        return override
    for name in TEXT_CANDIDATES:
        if name in df.columns:
            return name
    raise KeyError(
        "Aucune colonne texte reconnue. Précise --text-col. "
        f"Colonnes : {list(df.columns)}"
    )


def detect_label_column(df: pd.DataFrame) -> str | None:
    for name in LABEL_CANDIDATES:
        if name in df.columns:
            return name
    return None


def main() -> int:
    _configure_stdout_utf8()

    parser = argparse.ArgumentParser(
        description="Nettoie tout le corpus SciTweets et exporte scitweets_cleaned_v1.csv"
    )
    parser.add_argument(
        "--input",
        "-i",
        type=Path,
        required=True,
        help="Chemin vers le fichier Moodle (.csv ou .tsv)",
    )
    parser.add_argument(
        "--sep",
        default=None,
        help="Séparateur (ex. \\t pour TSV). Par défaut : tab pour .tsv, virgule pour .csv",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        default=Path("scitweets_cleaned_v1.csv"),
        help="Fichier CSV de sortie (défaut: scitweets_cleaned_v1.csv)",
    )
    parser.add_argument(
        "--text-col",
        default=None,
        help="Colonne texte brute (sinon détection auto: text, tweet, full_text, …)",
    )
    parser.add_argument(
        "--stop-lang",
        default="english",
        help="Stop words NLTK (ex: english, french)",
    )
    parser.add_argument(
        "--lemma-backend",
        choices=("nltk", "spacy"),
        default="nltk",
        help="Backend lemmatisation",
    )
    parser.add_argument(
        "--with-label",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Ajouter la colonne label si elle existe (défaut: oui)",
    )
    args = parser.parse_args()

    if not args.input.is_file():
        print(f"Fichier introuvable : {args.input.resolve()}", file=sys.stderr)
        return 1

    sep = args.sep
    if sep is not None and sep.lower() in ("\\t", "tab"):
        sep = "\t"
    df = read_table_flexible(args.input, sep)
    text_col = detect_text_column(df, args.text_col)

    work = pd.DataFrame()
    work["text_original"] = df[text_col].apply(
        lambda x: "" if pd.isna(x) else str(x)
    )

    configs = {
        "text_clean_social": ["social"],
        "text_clean_standard": ["standard"],
        "text_clean_advanced": ["standard", "lemma_stop"],
        "text_clean_with_emojis": ["emoji", "standard"],
    }

    lemma_backend: Backend = args.lemma_backend  # type: ignore[assignment]
    out = apply_cleaning_configs(
        work,
        text_col="text_original",
        configs=configs,
        lemma_backend=lemma_backend,
        stop_lang=args.stop_lang,
        keep_stopwords=("not", "no", "how"),
    )

    export_cols = [
        "text_original",
        "text_clean_social",
        "text_clean_standard",
        "text_clean_advanced",
        "text_clean_with_emojis",
    ]
    export = out[export_cols].copy()

    if args.with_label:
        lab = detect_label_column(df)
        if lab is not None:
            export["label"] = df[lab].values
            print(f"Colonne '{lab}' copiée vers 'label' dans l'export.")
        else:
            print(
                "Avertissement : aucune colonne label détectée (label, y, gold, …). "
                "Les camarades peuvent joindre le label depuis le CSV Moodle si besoin.",
                file=sys.stderr,
            )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    export.to_csv(args.output, index=False, encoding="utf-8-sig")

    print(f"OK : {len(export)} lignes écrites dans {args.output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
