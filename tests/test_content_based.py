# ============================================================
# MODULE:  tests/test_content_based.py
# PURPOSE: Unit tests for src/content_based.py — tokenize,
#          build_content_corpus, build_tfidf_matrix,
#          compute_similarity, recommendations
# AUTHOR:  Guillermo Carvajal Vaca — UCB MSc Data Science & AI
# VERSION: 1.0.0
# ============================================================
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import src.content_based as cb


# ---------------------------------------------------------------------------
# Module-scoped fixtures — NLTK tokenizer is slow; build pipeline once
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def raw_df() -> pd.DataFrame:
    """
    Synthetic DataFrame with three distinct songs and one duplicate title.
    Duplicate 'Rock Legend' row tests that build_content_corpus deduplicates by title.
    Text is rich enough for NLTK tokenization to produce non-empty token lists.
    """
    return pd.DataFrame({
        "user_id":    [0,               1,              2,               0            ],
        "song_id":    [0,               1,              2,               0            ],
        "play_count": [3,               2,              1,               3            ],
        "title":      ["Rock Legend",   "Jazz Evening", "Blues Classic", "Rock Legend"],
        "release":    ["Greatest Hits", "Blue Album",   "Delta Album",   "Greatest Hits"],
        "artist_name":["Led Zeppelin",  "Miles Davis",  "Robert Johnson","Led Zeppelin"],
    })


@pytest.fixture(scope="module")
def corpus(raw_df: pd.DataFrame) -> pd.DataFrame:
    return cb.build_content_corpus(raw_df)


@pytest.fixture(scope="module")
def tfidf_matrix(corpus: pd.DataFrame) -> np.ndarray:
    return cb.build_tfidf_matrix(corpus)


@pytest.fixture(scope="module")
def similarity_matrix(tfidf_matrix: np.ndarray) -> np.ndarray:
    return cb.compute_similarity(tfidf_matrix)


# ---------------------------------------------------------------------------
# TestTokenize — pure function, no error context decorator
# ---------------------------------------------------------------------------

class TestTokenize:
    def test_returns_list_of_strings(self) -> None:
        result = cb.tokenize("Rock Guitar Hero")
        assert isinstance(result, list)
        assert all(isinstance(t, str) for t in result)

    def test_lowercases_input(self) -> None:
        result = cb.tokenize("ROCK GUITAR")
        # All tokens must be lowercase after normalisation
        assert all(t == t.lower() for t in result)

    def test_removes_stopwords(self) -> None:
        # 'the', 'and', 'is' are English stopwords — must not appear in output
        result = cb.tokenize("the rock and the guitar is great")
        assert "the" not in result
        assert "and" not in result
        assert "is"  not in result

    def test_removes_punctuation(self) -> None:
        # Punctuation characters must not survive into token output
        result = cb.tokenize("rock, guitar! hero.")
        assert all(t.isalpha() for t in result)

    def test_empty_string_returns_empty_list(self) -> None:
        assert cb.tokenize("") == []

    def test_all_stopwords_returns_empty_list(self) -> None:
        # Input composed entirely of stopwords must yield empty list
        assert cb.tokenize("the and is a") == []


# ---------------------------------------------------------------------------
# TestBuildContentCorpus
# ---------------------------------------------------------------------------

class TestBuildContentCorpus:
    def test_returns_dataframe(self, corpus: pd.DataFrame) -> None:
        assert isinstance(corpus, pd.DataFrame)

    def test_index_is_title(self, corpus: pd.DataFrame) -> None:
        # build_content_corpus sets title as index — confirms dedup key and lookup axis
        assert corpus.index.name == "title"

    def test_deduplicates_by_title(self, corpus: pd.DataFrame) -> None:
        # raw_df has two 'Rock Legend' rows — corpus must contain exactly one
        assert corpus.index.duplicated().sum() == 0
        assert len(corpus) == 3  # three unique titles in raw_df fixture

    def test_text_column_exists(self, corpus: pd.DataFrame) -> None:
        assert "text" in corpus.columns

    def test_text_column_is_non_empty(self, corpus: pd.DataFrame) -> None:
        # Every text entry must be a non-empty string
        assert corpus["text"].str.len().gt(0).all()

    def test_raises_on_missing_metadata_columns(self) -> None:
        # DataFrame without 'release' must trigger ValueError schema gate
        bad_df = pd.DataFrame({
            "user_id": [0], "song_id": [0], "play_count": [1],
            "title": ["Song"], "artist_name": ["Artist"],
            # 'release' intentionally absent
        })
        with pytest.raises(ValueError):
            cb.build_content_corpus(bad_df)


# ---------------------------------------------------------------------------
# TestBuildTfidfMatrix
# ---------------------------------------------------------------------------

class TestBuildTfidfMatrix:
    def test_returns_ndarray(self, tfidf_matrix: np.ndarray) -> None:
        assert isinstance(tfidf_matrix, np.ndarray)

    def test_shape_rows_match_corpus(
        self, corpus: pd.DataFrame, tfidf_matrix: np.ndarray
    ) -> None:
        # First dimension must equal number of unique songs in corpus
        assert tfidf_matrix.shape[0] == len(corpus)

    def test_values_non_negative(self, tfidf_matrix: np.ndarray) -> None:
        # TF-IDF weights are always >= 0
        assert (tfidf_matrix >= 0).all()

    def test_raises_on_empty_corpus(self) -> None:
        empty = pd.DataFrame(columns=["text"])
        with pytest.raises(ValueError):
            cb.build_tfidf_matrix(empty)

    def test_raises_on_missing_text_column(self) -> None:
        bad = pd.DataFrame({"other_col": ["some text"]})
        with pytest.raises(ValueError):
            cb.build_tfidf_matrix(bad)


# ---------------------------------------------------------------------------
# TestComputeSimilarity
# ---------------------------------------------------------------------------

class TestComputeSimilarity:
    def test_returns_ndarray(self, similarity_matrix: np.ndarray) -> None:
        assert isinstance(similarity_matrix, np.ndarray)

    def test_is_square(self, similarity_matrix: np.ndarray) -> None:
        # Pairwise cosine similarity must produce an n x n matrix
        assert similarity_matrix.shape[0] == similarity_matrix.shape[1]

    def test_diagonal_is_one(self, similarity_matrix: np.ndarray) -> None:
        # A song is perfectly similar to itself — diagonal must be 1.0
        for i in range(similarity_matrix.shape[0]):
            assert similarity_matrix[i, i] == pytest.approx(1.0)

    def test_values_in_unit_interval(self, similarity_matrix: np.ndarray) -> None:
        # TF-IDF vectors are non-negative — cosine similarity is bounded to [0, 1]
        assert (similarity_matrix >= 0.0).all()
        assert (similarity_matrix <= 1.0 + 1e-9).all()

    def test_raises_if_fewer_than_two_rows(self) -> None:
        single_row = np.array([[0.5, 0.3, 0.8]])
        with pytest.raises(ValueError):
            cb.compute_similarity(single_row)


# ---------------------------------------------------------------------------
# TestRecommendations
# ---------------------------------------------------------------------------

class TestRecommendations:
    def test_returns_dataframe(
        self, similarity_matrix: np.ndarray, corpus: pd.DataFrame
    ) -> None:
        result = cb.recommendations("Rock Legend", similarity_matrix, corpus, top_k=2)
        assert isinstance(result, pd.DataFrame)

    def test_has_required_columns(
        self, similarity_matrix: np.ndarray, corpus: pd.DataFrame
    ) -> None:
        result = cb.recommendations("Rock Legend", similarity_matrix, corpus, top_k=2)
        assert "title" in result.columns
        assert "similarity_score" in result.columns

    def test_excludes_query_title(
        self, similarity_matrix: np.ndarray, corpus: pd.DataFrame
    ) -> None:
        # The query song must never appear in its own recommendation list
        result = cb.recommendations("Rock Legend", similarity_matrix, corpus, top_k=2)
        assert "Rock Legend" not in result["title"].values

    def test_returns_top_k_rows(
        self, similarity_matrix: np.ndarray, corpus: pd.DataFrame
    ) -> None:
        result = cb.recommendations("Rock Legend", similarity_matrix, corpus, top_k=2)
        assert len(result) == 2

    def test_sorted_descending_by_similarity(
        self, similarity_matrix: np.ndarray, corpus: pd.DataFrame
    ) -> None:
        result = cb.recommendations("Jazz Evening", similarity_matrix, corpus, top_k=2)
        scores = result["similarity_score"].tolist()
        assert scores == sorted(scores, reverse=True)

    def test_raises_on_unknown_title(
        self, similarity_matrix: np.ndarray, corpus: pd.DataFrame
    ) -> None:
        with pytest.raises(ValueError):
            cb.recommendations("Nonexistent Song", similarity_matrix, corpus, top_k=2)