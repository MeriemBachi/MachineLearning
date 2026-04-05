"""
Préprocessing modulaire pour SciTweets (HAI817) — classification de tweets scientifiques.

Dépendances:
    pip install pandas nltk emoji

    # Option spaCy (lemmatisation alternative, meilleure pour le multilingue):
    pip install spacy && python -m spacy download en_core_web_sm

Usage typique pour comparer des niveaux de nettoyage sur un DataFrame:

    from scitweets.tweet_preprocessing import apply_cleaning_configs

    configs = {
        "text_clean_social": ["social"],
        "text_clean_standard": ["standard"],
        "text_clean_advanced": ["standard", "lemma_stop"],
        "text_clean_with_emojis": ["emoji", "standard"],
    }
    df = apply_cleaning_configs(
        df,
        text_col="text",
        configs=configs,
        keep_stopwords=("not", "no", "how"),
    )
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Sequence
from typing import Literal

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

# --- Optional: spaCy ---
try:
    import spacy
except ImportError:  # pragma: no cover
    spacy = None

StepName = Literal["social", "standard", "basic", "emoji", "lemma_stop"]
Backend = Literal["nltk", "spacy"]

# ---------------------------------------------------------------------------
# Tokenisation par regex (cours : intégrité #, @, émojis — pas word_tokenize)
# ---------------------------------------------------------------------------
# Ordre des alternatives : mentions, hashtags, clusters d'émojis Unicode courants,
# puis mots (apostrophe interne pour "don't", "it's").
_RE_TOKEN = re.compile(
    r"(?:"
    r"@\w+|"  # mention entière
    r"#[\w]+|"  # hashtag (\\w Unicode : lettres, chiffres, _)
    r"[\U0001F600-\U0001F64F\U0001F300-\U0001F5FF\U0001F680-\U0001F6FF"
    r"\U0001F1E0-\U0001F1FF\U00002702-\U000027B0\U000024C2-\U0001F251"
    r"\U0001F900-\U0001F9FF\U0001FA70-\U0001FAFF\U0000200D\U0000FE0F]+|"  # ZWJ / VS16
    r"[a-z]+(?:'[a-z]+)?"  # mot ou contraction après .lower()
    r")",
    re.IGNORECASE,
)

_RE_EMOJI_ONLY = re.compile(
    r"^[\U0001F600-\U0001F64F\U0001F300-\U0001F5FF\U0001F680-\U0001F6FF"
    r"\U0001F1E0-\U0001F1FF\U00002702-\U000027B0\U000024C2-\U0001F251"
    r"\U0001F900-\U0001F9FF\U0001FA70-\U0001FAFF\U0000200D\U0000FE0F]+$",
    re.UNICODE,
)

_RE_URL_HTTP = re.compile(r"http\S+", re.IGNORECASE)
_RE_URL_WWW = re.compile(r"www\.\S+", re.IGNORECASE)
_RE_MENTION = re.compile(r"@\w+")
_RE_NON_ALNUM = re.compile(r"[^a-z0-9\s]+")
_RE_WHITESPACE = re.compile(r"\s+")


def regex_tokenize(text: str) -> list[str]:
    """
    Tokenisation alignée cours (pages 19–20) : une regex extrait des unités
    préservant mentions (@user), hashtags (#tag) et émojis, au lieu de Punkt
    qui peut fragmenter @ et #.
    """
    if not text or (isinstance(text, float) and pd.isna(text)):
        return []
    s = str(text).lower()
    s = _RE_WHITESPACE.sub(" ", s).strip()
    return _RE_TOKEN.findall(s)


def _is_protected_token(token: str) -> bool:
    """Mention, hashtag ou cluster émoji : pas de lemmatisation destructive."""
    if not token:
        return True
    if token[0] in "@#":
        return True
    return bool(_RE_EMOJI_ONLY.match(token))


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


def clean_social(text: str) -> str:
    """
    Version « Cours » (p. 19–20) : minuscules, suppression des URLs, puis
    tokenisation regex qui préserve #hashtags, @mentions et émojis.
    """
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""
    s = str(text).lower()
    s = _RE_URL_HTTP.sub(" ", s)
    s = _RE_URL_WWW.sub(" ", s)
    s = _RE_WHITESPACE.sub(" ", s).strip()
    toks = regex_tokenize(s)
    return " ".join(toks)


def clean_standard(text: str) -> str:
    """
    Version « Projet » (p. 2) : texte « pur » pour ML — minuscules, retrait des
    liens (http/https, www), des mentions @user, des # et des caractères spéciaux
    (émojis inclus), ne gardant que lettres, chiffres et espaces.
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


def clean_basic(text: str) -> str:
    """Alias de :func:`clean_social` (rétrocompatibilité)."""
    return clean_social(text)


def clean_emoji_to_text(text: str, language: str = "en") -> str:
    """
    Remplace les émojis par du texte (alias style ':smiling_face:') via la librairie emoji.
    À appeler en général avant clean_social / clean_standard si vous voulez garder l'info sémantique,
    ou après nettoyage si le texte est déjà normalisé (les émojis restent souvent intacts).
    """
    if emoji_lib is None:
        raise ImportError(
            "Installez la librairie emoji: pip install emoji"
        )
    if not text:
        return ""
    return emoji_lib.demojize(str(text), language=language)


def _lemma_stop_nltk(
    text: str,
    stop_lang: str,
    keep_stopwords: frozenset[str],
) -> str:
    _ensure_nltk_resources()
    # Lemmatisation (WordNet) plutôt que stemming :
    # - Le stemming (Porter, etc.) tronque mécaniquement (science/scientist → des
    #   racines ambiguës) ; pour des tweets à visée scientifique, on préfère des lemmes
    #   du dictionnaire WordNet, plus interprétables et stables pour la classification.
    # - Coût CPU plus élevé que le stemming ; le corpus SciTweets reste modéré, donc
    #   le gain en précision lexicale prime sur la rapidité.
    lem = WordNetLemmatizer()
    words = regex_tokenize(text)
    stops = set(stopwords.words(stop_lang))
    stops -= keep_stopwords  # mots à ne pas filtrer (ex. négation, questions)

    out: list[str] = []
    for w in words:
        wl = w.lower()
        if _is_protected_token(wl):
            if wl:
                out.append(wl)
            continue
        if len(wl) <= 1:
            continue
        if wl not in stops:
            out.append(lem.lemmatize(wl))
    return " ".join(out)


def _load_spacy_model(model_name: str):
    if spacy is None:
        raise ImportError("Installez spaCy et un modèle, ex: python -m spacy download en_core_web_sm")
    return spacy.load(model_name)


def _lemma_stop_spacy(
    text: str,
    nlp,
    keep_stopwords: frozenset[str],
) -> str:
    if not text:
        return ""
    doc = nlp(text)
    out: list[str] = []
    for t in doc:
        low = t.text.lower()
        if len(low) <= 1 or t.is_punct:
            continue
        if low.startswith("@") or low.startswith("#"):
            out.append(low)
            continue
        if low in keep_stopwords:
            lemma = t.lemma_.lower().strip()
            out.append(lemma if lemma else low)
            continue
        if t.is_stop:
            continue
        lemma = t.lemma_.lower().strip()
        if lemma:
            out.append(lemma)
    return " ".join(out)


def build_lemma_stop_fn(
    backend: Backend = "nltk",
    stop_lang: str = "english",
    spacy_model: str = "en_core_web_sm",
    keep_stopwords: Iterable[str] | None = None,
) -> Callable[[str], str]:
    """
    Fabrique une fonction text -> text pour lemmatisation + suppression des stop words.

    keep_stopwords : tokens à retirer de la liste NLTK/spaCy des stop words
    (ex. 'not', 'no', 'how' pour la négation / les questions).
    """
    keep = frozenset(w.lower() for w in (keep_stopwords or ()))

    if backend == "nltk":
        _ensure_nltk_resources()

        def _fn(t: str) -> str:
            return _lemma_stop_nltk(t, stop_lang=stop_lang, keep_stopwords=keep)

        return _fn

    nlp = _load_spacy_model(spacy_model)

    def _fn_spacy(t: str) -> str:
        return _lemma_stop_spacy(t, nlp, keep)

    return _fn_spacy


def apply_step_pipeline(text: str, steps: Iterable[StepName], lemma_stop_fn: Callable[[str], str]) -> str:
    """
    Enchaîne les étapes dans l'ordre donné.
    Ordre recommandé: emoji -> social|standard -> lemma_stop (émojis d'abord si besoin).
    """
    s = "" if text is None or (isinstance(text, float) and pd.isna(text)) else str(text)
    for step in steps:
        if step == "emoji":
            s = clean_emoji_to_text(s)
        elif step == "social":
            s = clean_social(s)
        elif step == "standard":
            s = clean_standard(s)
        elif step == "basic":
            s = clean_social(s)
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
    keep_stopwords: Iterable[str] | None = None,
) -> pd.DataFrame:
    """
    Ajoute au DataFrame une colonne par configuration.

    Étapes possibles dans ``configs`` : ``social`` (cours, regex # @ émojis),
    ``standard`` (projet, texte pur), ``basic`` (alias de ``social``), ``emoji``,
    ``lemma_stop``.

    Parameters
    ----------
    keep_stopwords :
        Mots à exclure de la suppression stop-word (resteront si présents après tokenisation).
    """
    if text_col not in df.columns:
        raise KeyError(f"Colonne '{text_col}' absente du DataFrame")

    if configs is None:
        configs = {
            "text_clean_social": ["social"],
            "text_clean_standard": ["standard"],
            "text_clean_advanced": ["standard", "lemma_stop"],
            "text_clean_with_emojis": ["emoji", "standard"],
        }

    lemma_stop_fn = build_lemma_stop_fn(
        backend=lemma_backend,
        stop_lang=stop_lang,
        spacy_model=spacy_model,
        keep_stopwords=keep_stopwords,
    )

    out = df.copy()
    for col_name, steps in configs.items():
        out[col_name] = out[text_col].apply(
            lambda t: apply_step_pipeline(t, steps, lemma_stop_fn)
        )
    return out


def unique_vocabulary_size(
    series: pd.Series,
    tokenizer: Callable[[str], list[str]] | None = None,
) -> int:
    """Nombre de types (tokens uniques) sur une série de textes."""
    tok = tokenizer or regex_tokenize
    vocab: set[str] = set()
    for raw in series.dropna().astype(str):
        if not raw.strip():
            continue
        for t in tok(raw):
            if t:
                vocab.add(t)
    return len(vocab)


def vocabulary_report(
    df: pd.DataFrame,
    strategy_columns: dict[str, str],
    tokenizer: Callable[[str], list[str]] | None = None,
) -> pd.DataFrame:
    """
    Analyse de corpus pour rapport : taille du vocabulaire unique par stratégie
    (colonne déjà produite ou brute).

    Parameters
    ----------
    strategy_columns :
        Libellé affiché -> nom de colonne dans ``df`` (ex. ``{"brut": "text",
        "standard": "text_clean_standard"}``).

    Returns
    -------
    DataFrame avec colonnes ``strategie``, ``taille_vocabulaire_unique``.
    """
    tok = tokenizer or regex_tokenize
    rows: list[dict[str, object]] = []
    for label, col in strategy_columns.items():
        if col not in df.columns:
            raise KeyError(f"Colonne '{col}' absente. Colonnes : {list(df.columns)}")
        n = unique_vocabulary_size(df[col], tokenizer=tok)
        rows.append(
            {
                "strategie": label,
                "colonne": col,
                "taille_vocabulaire_unique": n,
            }
        )
    return pd.DataFrame(rows)


def vocabulary_report_from_pipeline(
    df: pd.DataFrame,
    text_col: str = "text",
    configs: dict[str, list[StepName]] | None = None,
    lemma_backend: Backend = "nltk",
    stop_lang: str = "english",
    spacy_model: str = "en_core_web_sm",
    keep_stopwords: Sequence[str] | None = None,
) -> pd.DataFrame:
    """
    Calcule le vocabulaire unique **avant** (texte source) et **après** chaque
    configuration de nettoyage, sans exiger que les colonnes existent déjà.
    """
    if configs is None:
        configs = {
            "text_clean_social": ["social"],
            "text_clean_standard": ["standard"],
            "text_clean_advanced": ["standard", "lemma_stop"],
            "text_clean_with_emojis": ["emoji", "standard"],
        }

    labels = {"brut (tokenisation regex)": text_col}
    for col_name in configs:
        labels[col_name] = col_name

    tmp = apply_cleaning_configs(
        df,
        text_col=text_col,
        configs=configs,
        lemma_backend=lemma_backend,
        stop_lang=stop_lang,
        spacy_model=spacy_model,
        keep_stopwords=keep_stopwords,
    )
    return vocabulary_report(
        tmp,
        strategy_columns=labels,
        tokenizer=regex_tokenize,
    )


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
        "text_clean_social": ["social"],
        "text_clean_standard": ["standard"],
        "text_clean_advanced": ["standard", "lemma_stop"],
        "text_clean_with_emojis": ["emoji", "standard"],
    }
    result = apply_cleaning_configs(
        sample,
        text_col="text",
        configs=custom,
        keep_stopwords=("not", "no", "how"),
    )
    print(result.to_string())
    print()
    print(vocabulary_report_from_pipeline(sample, text_col="text", configs=custom))
