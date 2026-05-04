# ============================================================
# MODULE:  tests/test_preprocess.py
# PURPOSE: Unit tests for src/preprocess.py — filter_interactions,
#          build_surprise_dataset, split_dataset
# AUTHOR:  Guillermo Carvajal Vaca — UCB MSc Data Science & AI
# VERSION: 1.1.0
# ============================================================
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest
from surprise import Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import src.preprocess as pp

# Monkeypatched threshold values — small enough for tiny synthetic fixtures
# Real values from config: USER_PLAYS_THRESHOLD=90, SONG_USERS_THRESHOLD=120, PLAY_COUNT_CAP=5
_U_THRESH: int = 3  # each user needs >= 3 interactions to survive
_S_THRESH: int = 2  # each song needs >= 2 distinct users to survive
_CAP:      int = 5  # real cap value — unchanged


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture()
def interactions() -> pd.DataFrame:
    """
    Synthetic interactions designed for threshold testing.
    u1, u2: 3 rows each (>= _U_THRESH) — both survive user filter.
    u3:     1 row   (<  _U_THRESH) — removed by user filter.
    s1, s2: heard by u1 and u2 (2 distinct users >= _S_THRESH) — survive song filter.
    s3:     heard only by u3 which is itself removed — not present after filter.
    """
    return pd.DataFrame({
        "user_id":    ["u1", "u1", "u1", "u2", "u2", "u2", "u3"],
        "song_id":    ["s1", "s2", "s1", "s1", "s2", "s1", "s3"],
        "play_count": [1,    2,    3,    1,    2,    3,    1   ],
    })


@pytest.fixture()
def interactions_with_cap_violations() -> pd.DataFrame:
    """
    Includes play_count > PLAY_COUNT_CAP rows to test the cap step.
    u1, u2 each have 3 rows so they survive the user filter at _U_THRESH=3.
    """
    return pd.DataFrame({
        "user_id":    ["u1", "u1", "u1", "u2", "u2", "u2"],
        "song_id":    ["s1", "s1", "s2", "s1", "s2", "s1"],
        "play_count": [1,    6,    2,    7,    3,    1   ],  # 6 and 7 exceed cap
    })


# ---------------------------------------------------------------------------
# filter_interactions — reads thresholds from src.preprocess namespace directly
# Monkeypatch targets src.preprocess.* not src.config.* (import-time binding)
# ---------------------------------------------------------------------------

class TestFilterInteractions:
    def test_removes_low_activity_users(
        self, interactions: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr("src.preprocess.USER_PLAYS_THRESHOLD", _U_THRESH)
        monkeypatch.setattr("src.preprocess.SONG_USERS_THRESHOLD", 1)
        monkeypatch.setattr("src.preprocess.PLAY_COUNT_CAP", _CAP)
        filtered = pp.filter_interactions(interactions)
        # u3 has 1 interaction < _U_THRESH=3 — must be absent from output
        assert "u3" not in filtered["user_id"].values

    def test_removes_cold_songs(
        self, interactions: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr("src.preprocess.USER_PLAYS_THRESHOLD", _U_THRESH)
        monkeypatch.setattr("src.preprocess.SONG_USERS_THRESHOLD", _S_THRESH)
        monkeypatch.setattr("src.preprocess.PLAY_COUNT_CAP", _CAP)
        filtered = pp.filter_interactions(interactions)
        # s3 is only heard by u3 which is removed — s3 must not survive
        assert "s3" not in filtered["song_id"].values

    def test_caps_play_count(
        self,
        interactions_with_cap_violations: pd.DataFrame,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr("src.preprocess.USER_PLAYS_THRESHOLD", _U_THRESH)
        monkeypatch.setattr("src.preprocess.SONG_USERS_THRESHOLD", 1)
        monkeypatch.setattr("src.preprocess.PLAY_COUNT_CAP", _CAP)
        filtered = pp.filter_interactions(interactions_with_cap_violations)
        # play_count values of 6 and 7 must be gone after the cap step
        assert (filtered["play_count"] > _CAP).sum() == 0

    def test_returns_dataframe(
        self, interactions: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr("src.preprocess.USER_PLAYS_THRESHOLD", _U_THRESH)
        monkeypatch.setattr("src.preprocess.SONG_USERS_THRESHOLD", 1)
        monkeypatch.setattr("src.preprocess.PLAY_COUNT_CAP", _CAP)
        assert isinstance(pp.filter_interactions(interactions), pd.DataFrame)

    def test_raises_on_empty_result(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Impossibly high thresholds guarantee empty output — ValueError must be raised
        monkeypatch.setattr("src.preprocess.USER_PLAYS_THRESHOLD", 9999)
        monkeypatch.setattr("src.preprocess.SONG_USERS_THRESHOLD", 9999)
        monkeypatch.setattr("src.preprocess.PLAY_COUNT_CAP", _CAP)
        tiny = pd.DataFrame({
            "user_id":    ["u1"],
            "song_id":    ["s1"],
            "play_count": [1   ],
        })
        with pytest.raises(ValueError):
            pp.filter_interactions(tiny)


# ---------------------------------------------------------------------------
# build_surprise_dataset — schema gate only; no threshold dependency
# ---------------------------------------------------------------------------

class TestBuildSurpriseDataset:
    def test_returns_surprise_dataset(self, interactions: pd.DataFrame) -> None:
        # Only requires user_id, song_id, play_count columns — thresholds irrelevant here
        assert isinstance(pp.build_surprise_dataset(interactions), Dataset)

    def test_raises_on_missing_play_count(self) -> None:
        # Missing play_count must raise ValueError per schema gate in build_surprise_dataset
        bad_df = pd.DataFrame({"user_id": ["u1"], "song_id": ["s1"]})
        with pytest.raises(ValueError):
            pp.build_surprise_dataset(bad_df)


# ---------------------------------------------------------------------------
# split_dataset — receives Surprise Dataset; chained from build_surprise_dataset
# ---------------------------------------------------------------------------

class TestSplitDataset:
    def test_returns_tuple_of_two(self, interactions: pd.DataFrame) -> None:
        dataset = pp.build_surprise_dataset(interactions)
        result = pp.split_dataset(dataset)
        assert isinstance(result, tuple) and len(result) == 2

    def test_testset_is_list(self, interactions: pd.DataFrame) -> None:
        dataset = pp.build_surprise_dataset(interactions)
        _, testset = pp.split_dataset(dataset)
        # surprise.model_selection.train_test_split returns testset as list of Prediction
        assert isinstance(testset, list)