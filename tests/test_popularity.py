# ============================================================
# MODULE:  tests/test_popularity.py
# PURPOSE: Unit tests for src/popularity.py — build_popularity_index,
#          get_popular_recommendations
# AUTHOR:  Guillermo Carvajal Vaca — UCB MSc Data Science & AI
# VERSION: 1.0.0
# ============================================================
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import src.popularity as pop


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture()
def interactions() -> pd.DataFrame:
    """
    Synthetic interactions with known aggregation outcomes:
    song 0: total_plays=9, n_users=3 — must rank first
    song 1: total_plays=5, n_users=2 — must rank second
    song 2: total_plays=1, n_users=1 — must rank last
    user 0 has consumed songs {0, 1} only — song 2 is unconsumed for user 0.
    """
    return pd.DataFrame({
        "user_id":    [0, 0, 1, 1, 2, 2, 3],
        "song_id":    [0, 1, 0, 1, 0, 2, 0],
        "play_count": [3, 2, 3, 3, 3, 1, 0],
    })


@pytest.fixture()
def all_consumed_df() -> pd.DataFrame:
    """User 0 has consumed every song — get_popular_recommendations must raise."""
    return pd.DataFrame({
        "user_id":    [0, 0],
        "song_id":    [0, 1],
        "play_count": [3, 2],
    })


# ---------------------------------------------------------------------------
# TestBuildPopularityIndex
# ---------------------------------------------------------------------------

class TestBuildPopularityIndex:
    def test_returns_dataframe(self, interactions: pd.DataFrame) -> None:
        assert isinstance(pop.build_popularity_index(interactions), pd.DataFrame)

    def test_has_required_columns(self, interactions: pd.DataFrame) -> None:
        result = pop.build_popularity_index(interactions)
        for col in ("song_id", "total_plays", "n_users"):
            assert col in result.columns

    def test_sorted_descending_by_total_plays(
        self, interactions: pd.DataFrame
    ) -> None:
        result = pop.build_popularity_index(interactions)
        scores = result["total_plays"].tolist()
        assert scores == sorted(scores, reverse=True)

    def test_aggregation_correctness(self, interactions: pd.DataFrame) -> None:
        result = pop.build_popularity_index(interactions)
        # song 0: sum of play_count = 3+3+3+0 = 9; n_users = 4 distinct users
        song0 = result[result["song_id"] == 0].iloc[0]
        assert song0["total_plays"] == 9
        assert song0["n_users"] == 4

    def test_all_songs_present(self, interactions: pd.DataFrame) -> None:
        result = pop.build_popularity_index(interactions)
        # All unique song_ids from interactions must appear in the index
        assert set(result["song_id"]) == set(interactions["song_id"].unique())

    def test_raises_on_missing_columns(self) -> None:
        # DataFrame without play_count must trigger ValueError schema gate
        bad_df = pd.DataFrame({"song_id": [0], "user_id": [0]})
        with pytest.raises(ValueError):
            pop.build_popularity_index(bad_df)


# ---------------------------------------------------------------------------
# TestGetPopularRecommendations
# ---------------------------------------------------------------------------

class TestGetPopularRecommendations:
    def test_returns_dataframe(self, interactions: pd.DataFrame) -> None:
        result = pop.get_popular_recommendations(interactions, user_id=0, top_n=1)
        assert isinstance(result, pd.DataFrame)

    def test_has_required_columns(self, interactions: pd.DataFrame) -> None:
        result = pop.get_popular_recommendations(interactions, user_id=0, top_n=1)
        for col in ("song_id", "total_plays", "n_users"):
            assert col in result.columns

    def test_excludes_consumed_songs(self, interactions: pd.DataFrame) -> None:
        # user 0 consumed songs {0, 1} — output must not contain either
        result = pop.get_popular_recommendations(interactions, user_id=0, top_n=2)
        assert 0 not in result["song_id"].values
        assert 1 not in result["song_id"].values

    def test_returns_top_n_rows(self, interactions: pd.DataFrame) -> None:
        result = pop.get_popular_recommendations(interactions, user_id=0, top_n=1)
        assert len(result) == 1

    def test_sorted_descending_by_total_plays(
        self, interactions: pd.DataFrame
    ) -> None:
        result = pop.get_popular_recommendations(interactions, user_id=0, top_n=1)
        scores = result["total_plays"].tolist()
        assert scores == sorted(scores, reverse=True)

    def test_raises_when_all_songs_consumed(
        self, all_consumed_df: pd.DataFrame
    ) -> None:
        with pytest.raises(ValueError):
            pop.get_popular_recommendations(all_consumed_df, user_id=0, top_n=1)