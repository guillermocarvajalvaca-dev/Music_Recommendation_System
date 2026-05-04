# ============================================================
# MODULE: content_based
# PURPOSE: Content-based recommendation via NLTK tokenization,
#          TF-IDF vectorization, and cosine similarity over
#          concatenated song metadata. Primary defence against
#          item cold-start. Anchored to instructor spec.
# NORMATIVE BASIS: Instructor notebook specification —
#                  Music RecSys, UCB MSc DS&AI 2026
# AUTHOR: Guillermo Carvajal Vaca — UCB MSc Data Science & AI
# VERSION: 1.0.0
# ============================================================
from __future__ import annotations

# --- stdlib ---
import logging
import string
from functools import wraps
from typing import Any, Callable, TypeVar

# --- third-party ---
import nltk
import numpy as np
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# --- local ---

logger = logging.getLogger(__name__)

F = TypeVar("F", bound=Callable[..., Any])

# Download required NLTK assets idempotently at import time
for _asset in ("punkt", "punkt_tab", "stopwords", "wordnet"):
    nltk.download(_asset, quiet=True)

_STOP_WORDS: set[str] = set(stopwords.words("english"))
_LEMMATIZER: WordNetLemmatizer = WordNetLemmatizer()


def with_error_context(func: F) -> F:
    """
    Decorator: capture full error context without exposing internals.

    Args:
        func: The function to wrap with structured error logging.

    Returns:
        Wrapped function with error logging on ValueError and Exception.
    """

    @wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        try:
            return func(*args, **kwargs)
        except ValueError as e:
            logger.error("[VALIDATION_ERROR] %s: %s", func.__name__, e)
            raise
        except Exception as e:
            logger.critical(
                "[CRITICAL] %s -> %s: %s", func.__name__, type(e).__name__, e
            )
            raise RuntimeError(f"Unexpected failure in {func.__name__}") from e

    return wrapper  # type: ignore[return-value]


def tokenize(text: str) -> list[str]:
    """
    Normalise and tokenize a raw metadata string for TF-IDF ingestion.

    Pipeline: lowercase -> strip punctuation -> word_tokenize ->
    drop stopwords -> lemmatize. Matches instructor template exactly.

    Args:
        text: Raw concatenated metadata string (title + release + artist_name).

    Returns:
        List of lemmatized, stopword-free tokens.
    """
    text = text.lower().translate(str.maketrans("", "", string.punctuation))
    tokens = word_tokenize(text)
    # Lemmatize after stopword removal to reduce vocabulary noise
    return [
        _LEMMATIZER.lemmatize(token)
        for token in tokens
        if token not in _STOP_WORDS and token.isalpha()
    ]


@with_error_context
def build_content_corpus(df: pd.DataFrame) -> pd.DataFrame:
    """
    Construct the deduplicated song corpus with concatenated metadata text.

    Args:
        df: Filtered interaction DataFrame containing title, release,
            artist_name columns.

    Returns:
        DataFrame deduplicated by title, indexed by title, with an additional
        text column = title + release + artist_name for TF-IDF ingestion.

    Raises:
        ValueError: If required metadata columns are absent from df.
    """
    required = {"title", "release", "artist_name"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing metadata columns for content corpus: {missing}")

    corpus = df[
        ["user_id", "song_id", "play_count", "title", "release", "artist_name"]
    ].copy()
    # Concatenate metadata fields to build the document representation per song
    corpus["text"] = (
        corpus["title"] + " " + corpus["release"] + " " + corpus["artist_name"]
    )
    corpus = corpus.drop_duplicates(subset=["title"]).set_index("title")
    logger.info("[CONTENT] Corpus built — %d unique songs.", len(corpus))
    return corpus


@with_error_context
def build_tfidf_matrix(corpus: pd.DataFrame) -> np.ndarray:
    """
    Fit and transform the corpus text column into a TF-IDF matrix.

    Args:
        corpus: DataFrame produced by build_content_corpus with a text column
                and title as index.

    Returns:
        TF-IDF matrix as a NumPy ndarray of shape (n_songs, n_features).

    Raises:
        ValueError: If corpus is empty or text column is absent.
    """
    if corpus.empty:
        raise ValueError("Corpus is empty — cannot build TF-IDF matrix.")
    if "text" not in corpus.columns:
        raise ValueError("Corpus is missing the 'text' column.")

    vectorizer = TfidfVectorizer(tokenizer=tokenize)
    matrix: np.ndarray = vectorizer.fit_transform(corpus["text"]).toarray()

    logger.info("[CONTENT] TF-IDF matrix shape: %s", matrix.shape)
    return matrix


@with_error_context
def compute_similarity(tfidf_matrix: np.ndarray) -> np.ndarray:
    """
    Compute pairwise cosine similarity over the TF-IDF matrix.

    Args:
        tfidf_matrix: TF-IDF matrix of shape (n_songs, n_features) produced
                      by build_tfidf_matrix.

    Returns:
        Square similarity matrix of shape (n_songs, n_songs) with values in [0, 1].

    Raises:
        ValueError: If tfidf_matrix has fewer than 2 rows.
    """
    min_tfidf_rows = 2
    if tfidf_matrix.shape[0] < min_tfidf_rows:
        raise ValueError(
            "TF-IDF matrix must have at least 2 rows to compute similarity."
        )

    sim: np.ndarray = cosine_similarity(tfidf_matrix)
    logger.info("[CONTENT] Similarity matrix shape: %s", sim.shape)
    return sim


@with_error_context
def recommendations(
    title: str,
    similar_songs: np.ndarray,
    df_small: pd.DataFrame,
    top_k: int = 10,
) -> pd.DataFrame:
    """
    Return the top_k most similar songs to the query title.

    Args:
        title:         Query song title; must exist in df_small index.
        similar_songs: Pairwise cosine similarity matrix produced by
                       compute_similarity.
        df_small:      Corpus DataFrame indexed by title, produced by
                       build_content_corpus.
        top_k:         Number of recommendations to return. Defaults to 10
                       per instructor spec.

    Returns:
        DataFrame of top_k rows with columns [title, similarity_score],
        sorted descending by similarity_score. The query title is excluded.

    Raises:
        ValueError: If title is not found in df_small index.
    """
    if title not in df_small.index:
        raise ValueError(f"Title '{title}' not found in content corpus index.")

    idx = df_small.index.get_loc(title)
    scores = list(enumerate(similar_songs[idx]))
    # Sort descending by similarity, excluding the query song itself
    scores = sorted(
        [(i, s) for i, s in scores if i != idx],
        key=lambda x: x[1],
        reverse=True,
    )[:top_k]

    result = pd.DataFrame(
        {"title": df_small.index[i], "similarity_score": s} for i, s in scores
    )
    logger.info("[CONTENT] Top-%d recommendations for '%s' generated.", top_k, title)
    return result
