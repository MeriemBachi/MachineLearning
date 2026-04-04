"""
Préprocessing modulaire pour SciTweets (HAI817) — classification de tweets scientifiques.

Dépendances:
    pip install pandas nltk emoji

    # Option spaCy (lemmatisation alternative, meilleure pour le multilingue):
    pip install spacy && python -m spacy download en_core_web_sm

Usage typique pour comparer des niveaux de nettoyage sur un DataFrame:

    from scitweets.tweet_preprocessing import apply_cleaning_configs

    configs = {
        "text_clean_basic": ["basic"],
        "text_clean_advanced": ["basic", "lemma_stop"],
        "text_clean_with_emojis": ["emoji", "basic"],
    }
    df = apply_cleaning_configs(df, text_col="text", configs=configs)
"""

from __future__ import annotations

import re
from typing import Callable, Iterable, Literal

import pandas as pd

# --- Optional: emoji ---
try:
    import emoji as emoji_lib
except ImportError:  # pragma: no cover
    emoji_lib = None

# --- NLTK (default lemmatizer path) ---
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

# --- Optional: spaCy ---
try:
    import spacy
except ImportError:  # pragma: no cover
    spacy = None

StepName = Literal["basic", "emoji", "lemma_stop"]
Backend = Literal["nltk", "spacy"]


def _ensure_nltk_resources() -> None:
    tokenizers = ("punkt", "punkt_tab")
    corpora = ("stopwords", "wordnet", "omw-1.4")
    for name in tokenizers:
        try:
            nltk.data.find(f"tokenizers/{name}")
        except LookupError:
            try:
                nltk.download(name, quiet=True)
            except Exception:
                pass
    for name in corpora:
        try:
            nltk.data.find(f"corpora/{name}")
        except LookupError:
            nltk.download(name, quiet=True)


# Compiled patterns (URLs: http(s) comme demandé + www. fréquent sur Twitter)
_RE_URL_HTTP = re.compile(r"http\S+", re.IGNORECASE)
_RE_URL_WWW = re.compile(r"www\.\S+", re.IGNORECASE)
_RE_MENTION = re.compile(r"@\w+")
_RE_NON_ALNUM = re.compile(r"[^a-z0-9\s]+")
_RE_WHITESPACE = re.compile(r"\s+")


def clean_basic(text: str) -> str:
    """
    Nettoyage de base : minuscules, suppression URLs (http\\S+ et www...),
    mentions @user, puis caractères non alphanumériques (espaces conservés).
    """
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""
    s = str(text).lower()
    s = _RE_URL_HTTP.sub(" ", s)
    s = _RE_URL_WWW.sub(" ", s)
    s = _RE_MENTION.sub(" ", s)
    s = _RE_NON_ALNUM.sub(" ", s)
    s = _RE_WHITESPACE.sub(" ", s).strip()
    return s


def clean_emoji_to_text(text: str, language: str = "en") -> str:
    """
    Remplace les émojis par du texte (alias style ':smiling_face:') via la librairie emoji.
    À appeler en général avant clean_basic si vous voulez garder l'info sémantique,
    ou après basic si le texte est déjà normalisé (les émojis restent souvent intacts).
    """
    if emoji_lib is None:
        raise ImportError(
            "Installez la librairie emoji: pip install emoji"
        )
    if not text:
        return ""
    return emoji_lib.demojize(str(text), language=language)


def _lemma_stop_nltk(text: str, stop_lang: str) -> str:
    _ensure_nltk_resources()
    if not text:
        return ""
    words = word_tokenize(text)
    stops = set(stopwords.words(stop_lang))
    lem = WordNetLemmatizer()
    out = [lem.lemmatize(w) for w in words if w.lower() not in stops and len(w) > 1]
    return " ".join(out)


def _load_spacy_model(model_name: str):
    if spacy is None:
        raise ImportError("Installez spaCy et un modèle, ex: python -m spacy download en_core_web_sm")
    return spacy.load(model_name)


def _lemma_stop_spacy(text: str, nlp, stop_words: set[str]) -> str:
    if not text:
        return ""
    doc = nlp(text)
    tokens = [t.lemma_.lower() for t in doc if not t.is_stop and not t.is_punct and t.lemma_.strip()]
    tokens = [t for t in tokens if t not in stop_words and len(t) > 1]
    return " ".join(tokens)


def build_lemma_stop_fn(
    backend: Backend = "nltk",
    stop_lang: str = "english",
    spacy_model: str = "en_core_web_sm",
) -> Callable[[str], str]:
    """
    Fabrique une fonction text -> text pour lemmatisation + suppression des stop words.
    """
    if backend == "nltk":
        _ensure_nltk_resources()

        def _fn(t: str) -> str:
            return _lemma_stop_nltk(t, stop_lang=stop_lang)

        return _fn

    nlp = _load_spacy_model(spacy_model)
    # Stop words spaCy du modèle + option langue NLTK si besoin de cohérence
    sw = nlp.Defaults.stop_words
    if isinstance(sw, frozenset):
        stop_set = set(sw)
    else:
        stop_set = set(sw)

    def _fn_spacy(t: str) -> str:
        return _lemma_stop_spacy(t, nlp, stop_set)

    return _fn_spacy


def apply_step_pipeline(text: str, steps: Iterable[StepName], lemma_stop_fn: Callable[[str], str]) -> str:
    """
    Enchaîne les étapes dans l'ordre donné.
    Ordre recommandé: emoji -> basic -> lemma_stop (émojis d'abord pour ne pas les perdre).
    """
    s = "" if text is None or (isinstance(text, float) and pd.isna(text)) else str(text)
    for step in steps:
        if step == "emoji":
            s = clean_emoji_to_text(s)
        elif step == "basic":
            s = clean_basic(s)
        elif step == "lemma_stop":
            s = lemma_stop_fn(s)
        else:
            raise ValueError(f"Étape inconnue: {step}")
    return s


def apply_cleaning_configs(
    df: pd.DataFrame,
    text_col: str = "text",
    configs: dict[str, list[StepName]] | None = None,
    lemma_backend: Backend = "nltk",
    stop_lang: str = "english",
    spacy_model: str = "en_core_web_sm",
) -> pd.DataFrame:
    """
    Ajoute au DataFrame une colonne par configuration.

    Parameters
    ----------
    configs :
        Dictionnaire nom_colonne -> liste d'étapes parmi 'basic', 'emoji', 'lemma_stop'.
        Par défaut (livraison SciTweets / HAI817) :
        - text_clean_basic : nettoyage simple
        - text_clean_advanced : basic + lemmatisation + stop words (sans conversion emoji)
        - text_clean_with_emojis : emoji -> texte puis basic
    """
    if text_col not in df.columns:
        raise KeyError(f"Colonne '{text_col}' absente du DataFrame")

    if configs is None:
        configs = {
            "text_clean_basic": ["basic"],
            "text_clean_advanced": ["basic", "lemma_stop"],
            "text_clean_with_emojis": ["emoji", "basic"],
        }

    lemma_stop_fn = build_lemma_stop_fn(
        backend=lemma_backend,
        stop_lang=stop_lang,
        spacy_model=spacy_model,
    )

    out = df.copy()
    for col_name, steps in configs.items():
        out[col_name] = out[text_col].apply(
            lambda t: apply_step_pipeline(t, steps, lemma_stop_fn)
        )
    return out


# --- Exemple minimal d'exécution directe ---
if __name__ == "__main__":
    import sys

    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    sample = pd.DataFrame(
        {
            "text": [
                "Check this out! https://t.co/abc 🔬 @science_user amazing #DNA results!!!",
                "RT @lab: www.example.org/paper — new CRISPR data 🙂",
            ],
            "label": [1, 0],
        }
    )

    custom = {
        "text_clean_basic": ["basic"],
        "text_clean_advanced": ["basic", "lemma_stop"],
        "text_clean_with_emojis": ["emoji", "basic"],
    }
    result = apply_cleaning_configs(sample, text_col="text", configs=custom)
    print(result.to_string())
