# ============================================================
# MODULE:  tests/test_coclustering.py
# PURPOSE: Unit tests for src/coclustering.py — train_base,
#          tune, predict_pair, get_recommendations, ranking_songs
# AUTHOR:  Guillermo Carvajal Vaca — UCB MSc Data Science & AI
# VERSION: 1.0.0
# ============================================================
from __future__ import annotations

import random
import sys
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pandas as pd
import pytest
from surprise import CoClustering, Dataset, Reader
from surprise.model_selection import train_test_split as surprise_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import src.coclustering as cc


# ---------------------------------------------------------------------------
# Module-scoped fixtures — built once per test module (expensive Surprise fits)
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def synthetic_ratings() -> pd.DataFrame:
    """
    50-row synthetic DataFrame with integer user_id and song_id (post-encoding).
    10 users x 5 songs ensures 3-fold CV never runs short of ratings per fold.
    play_count in [1, 5] to match SURPRISE_RATING_SCALE=(0, 5).
    """
    rng = random.Random(42)
    return pd.DataFrame([
        {"user_id": u, "song_id": s, "play_count": rng.randint(1, 5)}
        for u in range(10)
        for s in range(5)
    ])


@pytest.fixture(scope="module")
def surprise_dataset(synthetic_ratings: pd.DataFrame) -> Dataset:
    reader = Reader(rating_scale=(0, 5))
    return Dataset.load_from_df(
        synthetic_ratings[["user_id", "song_id", "play_count"]], reader
    )


@pytest.fixture(scope="module")
def fitted_trainset(surprise_dataset: Dataset) -> Any:
    trainset, _ = surprise_split(surprise_dataset, test_size=0.2, random_state=42)
    return trainset


@pytest.fixture(scope="module")
def fitted_model(fitted_trainset: Any) -> CoClustering:
    """Base model fitted once; reused across TestTrainBase and TestPredictPair."""
    return cc.train_base_coclustering(fitted_trainset)


@pytest.fixture(scope="module")
def tuned_model(surprise_dataset: Dataset) -> CoClustering:
    """
    Tuned model using a minimal 1-combination grid to keep test runtime low.
    1 combination x 3 folds = 3 fits on ~40 rows — completes in < 1 second.
    """
    minimal_grid: dict[str, list[int]] = {
        "n_cltr_u": [2],
        "n_cltr_i": [2],
        "n_epochs": [5],
    }
    return cc.tune_coclustering(surprise_dataset, param_grid=minimal_grid, cv=3)


# ---------------------------------------------------------------------------
# Function-scoped fixtures — lightweight, rebuilt per test
# ---------------------------------------------------------------------------

@pytest.fixture()
def recs_df() -> pd.DataFrame:
    """
    Interaction DataFrame for get_recommendations tests.
    user 0: consumed songs {0, 1} only.
    All songs in pool: {0, 1, 2, 3, 4} — unconsumed for user 0: {2, 3, 4}.
    """
    return pd.DataFrame({
        "user_id":    [0, 0, 1, 1, 1, 2, 2],
        "song_id":    [0, 1, 0, 2, 3, 1, 4],
        "play_count": [3, 2, 1, 4, 2, 3, 1],
    })


@pytest.fixture()
def all_consumed_df() -> pd.DataFrame:
    """User 0 has consumed every song in the pool — get_recommendations must raise."""
    return pd.DataFrame({
        "user_id":    [0, 0, 0],
        "song_id":    [0, 1, 2],
        "play_count": [1, 2, 3],
    })


@pytest.fixture()
def ranking_input() -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Minimal (recommendations, final_rating) pair for ranking_songs tests.
    Song 0 has 3 interactions; song 1 has 1 — shrinkage penalises song 1 more.
    """
    recommendations = pd.DataFrame({
        "song_id":             [0,   1  ],
        "predicted_play_count":[3.0, 3.0],  # same raw score — correction will differ
    })
    final_rating = pd.DataFrame({
        "user_id":    [10, 11, 12, 13],
        "song_id":    [0,  0,  0,  1 ],
        "play_count": [1,  2,  3,  1 ],
    })
    return recommendations, final_rating


# ---------------------------------------------------------------------------
# TestTrainBaseCoclustering
# ---------------------------------------------------------------------------

class TestTrainBaseCoclustering:
    def test_returns_coclustering_instance(self, fitted_model: CoClustering) -> None:
        assert isinstance(fitted_model, CoClustering)

    def test_model_can_predict_after_training(self, fitted_model: CoClustering) -> None:
        # uid=0, iid=0 are guaranteed present in synthetic_ratings
        pred = fitted_model.predict(uid=0, iid=0)
        assert hasattr(pred, "est")
        assert isinstance(pred.est, float)


# ---------------------------------------------------------------------------
# TestTuneCoclustering
# ---------------------------------------------------------------------------

class TestTuneCoclustering:
    def test_returns_coclustering_instance(self, tuned_model: CoClustering) -> None:
        assert isinstance(tuned_model, CoClustering)

    def test_tuned_model_can_predict(self, tuned_model: CoClustering) -> None:
        pred = tuned_model.predict(uid=0, iid=0)
        assert hasattr(pred, "est")


# ---------------------------------------------------------------------------
# TestPredictPair — uses real fitted_model; user_id/song_id are integers
# ---------------------------------------------------------------------------

class TestPredictPair:
    def test_est_within_rating_scale(self, fitted_model: CoClustering) -> None:
        # Surprise clips predictions to rating_scale=(0, 5) by default
        pred = cc.predict_pair(fitted_model, user_id=0, song_id=0, r_ui=3.0)
        assert 0.0 <= pred.est <= 5.0

    def test_r_ui_none_for_unconsumed(self, fitted_model: CoClustering) -> None:
        # r_ui=None signals an unconsumed pair — must not raise
        pred = cc.predict_pair(fitted_model, user_id=0, song_id=1, r_ui=None)
        assert hasattr(pred, "est")

    def test_est_is_float(self, fitted_model: CoClustering) -> None:
        pred = cc.predict_pair(fitted_model, user_id=1, song_id=2)
        assert isinstance(pred.est, float)


# ---------------------------------------------------------------------------
# TestGetRecommendations — mock algo to isolate recommendation logic from model
# ---------------------------------------------------------------------------

class TestGetRecommendations:
    def _mock_algo(self, est_map: dict[int, float]) -> MagicMock:
        """Return algo mock whose .predict(uid, sid).est follows est_map."""
        algo = MagicMock()
        algo.predict.side_effect = lambda uid, sid: MagicMock(
            est=est_map.get(sid, 2.0)
        )
        return algo

    def test_returns_dataframe(self, recs_df: pd.DataFrame) -> None:
        algo = self._mock_algo({2: 3.0, 3: 2.0, 4: 1.0})
        result = cc.get_recommendations(recs_df, user_id=0, top_n=2, algo=algo)
        assert isinstance(result, pd.DataFrame)

    def test_has_required_columns(self, recs_df: pd.DataFrame) -> None:
        algo = self._mock_algo({2: 3.0, 3: 2.0, 4: 1.0})
        result = cc.get_recommendations(recs_df, user_id=0, top_n=2, algo=algo)
        assert "song_id" in result.columns
        assert "predicted_play_count" in result.columns

    def test_excludes_consumed_songs(self, recs_df: pd.DataFrame) -> None:
        algo = self._mock_algo({2: 3.0, 3: 2.0, 4: 1.0})
        result = cc.get_recommendations(recs_df, user_id=0, top_n=3, algo=algo)
        # Songs 0 and 1 were consumed by user 0 — must not appear in output
        assert 0 not in result["song_id"].values
        assert 1 not in result["song_id"].values

    def test_returns_top_n(self, recs_df: pd.DataFrame) -> None:
        algo = self._mock_algo({2: 3.0, 3: 2.0, 4: 1.0})
        result = cc.get_recommendations(recs_df, user_id=0, top_n=2, algo=algo)
        assert len(result) == 2

    def test_sorted_descending_by_predicted_play_count(
        self, recs_df: pd.DataFrame
    ) -> None:
        algo = self._mock_algo({2: 3.0, 3: 2.0, 4: 1.0})
        result = cc.get_recommendations(recs_df, user_id=0, top_n=3, algo=algo)
        scores = result["predicted_play_count"].tolist()
        # Output must be sorted descending — first song has highest predicted score
        assert scores == sorted(scores, reverse=True)

    def test_raises_when_no_unconsumed_songs(
        self, all_consumed_df: pd.DataFrame
    ) -> None:
        algo = self._mock_algo({})
        with pytest.raises(ValueError):
            cc.get_recommendations(all_consumed_df, user_id=0, top_n=1, algo=algo)


# ---------------------------------------------------------------------------
# TestRankingSongs — pure pandas logic, no Surprise dependency
# ---------------------------------------------------------------------------

class TestRankingSongs:
    def test_returns_dataframe(
        self, ranking_input: tuple[pd.DataFrame, pd.DataFrame]
    ) -> None:
        recs, final_rating = ranking_input
        assert isinstance(cc.ranking_songs(recs, final_rating), pd.DataFrame)

    def test_has_corrected_play_count_column(
        self, ranking_input: tuple[pd.DataFrame, pd.DataFrame]
    ) -> None:
        recs, final_rating = ranking_input
        result = cc.ranking_songs(recs, final_rating)
        assert "corrected_play_count" in result.columns

    def test_corrected_score_less_than_predicted(
        self, ranking_input: tuple[pd.DataFrame, pd.DataFrame]
    ) -> None:
        # shrinkage: corrected = predicted - 1/sqrt(n) — always < predicted when n >= 1
        recs, final_rating = ranking_input
        result = cc.ranking_songs(recs, final_rating)
        assert (result["corrected_play_count"] < result["predicted_play_count"]).all()

    def test_sorted_descending_by_corrected_play_count(
        self, ranking_input: tuple[pd.DataFrame, pd.DataFrame]
    ) -> None:
        recs, final_rating = ranking_input
        result = cc.ranking_songs(recs, final_rating)
        scores = result["corrected_play_count"].tolist()
        assert scores == sorted(scores, reverse=True)

    def test_raises_on_empty_recommendations(
        self, ranking_input: tuple[pd.DataFrame, pd.DataFrame]
    ) -> None:
        _, final_rating = ranking_input
        empty = pd.DataFrame(columns=["song_id", "predicted_play_count"])
        with pytest.raises(ValueError):
            cc.ranking_songs(empty, final_rating)