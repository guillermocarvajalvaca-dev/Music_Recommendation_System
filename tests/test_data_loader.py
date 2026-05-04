# ============================================================
# MODULE:  tests/test_data_loader.py
# PURPOSE: Unit tests for src/data_loader.py — schema gate, merge, encode_labels
# AUTHOR:  Guillermo Carvajal Vaca — UCB MSc Data Science & AI
# VERSION: 1.1.0
# ============================================================
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import src.data_loader as dl


# ---------------------------------------------------------------------------
# Fixtures — minimal synthetic DataFrames matching EXPECTED_COUNT_COLS and
# EXPECTED_SONG_COLS as defined in data_loader.py
# ---------------------------------------------------------------------------

@pytest.fixture()
def raw_count() -> pd.DataFrame:
    """Minimal count_data rows: user_id, song_id, play_count only."""
    return pd.DataFrame({
        "user_id":    ["u1", "u1", "u2", "u3"],
        "song_id":    ["s1", "s2", "s1", "s3"],
        "play_count": [3,    1,    5,    2   ],
    })


@pytest.fixture()
def raw_song() -> pd.DataFrame:
    """Minimal song_data rows matching EXPECTED_SONG_COLS."""
    return pd.DataFrame({
        "song_id":     ["s1",         "s2",        "s3"       ],
        "title":       ["Song Alpha", "Song Beta", "Song Gamma"],
        "release":     ["Album A",    "Album B",   "Album C"  ],
        "artist_name": ["Artist A",   "Artist B",  "Artist C" ],
        "year":        [2000,          2005,         2010      ],
    })


# ---------------------------------------------------------------------------
# Schema gate — required columns must be present in source DataFrames
# ---------------------------------------------------------------------------

class TestSchemaGate:
    def test_count_has_required_columns(self, raw_count: pd.DataFrame) -> None:
        # EXPECTED_COUNT_COLS defined in data_loader: user_id, song_id, play_count
        for col in ("user_id", "song_id", "play_count"):
            assert col in raw_count.columns

    def test_song_has_required_columns(self, raw_song: pd.DataFrame) -> None:
        # EXPECTED_SONG_COLS: song_id, title, release, artist_name, year
        for col in ("song_id", "title", "release", "artist_name", "year"):
            assert col in raw_song.columns


# ---------------------------------------------------------------------------
# merge_datasets — left merge on song_id; song_id from count_df always present
# ---------------------------------------------------------------------------

class TestMergeDatasets:
    def test_merge_returns_dataframe(
        self, raw_count: pd.DataFrame, raw_song: pd.DataFrame
    ) -> None:
        assert isinstance(dl.merge_datasets(raw_count, raw_song), pd.DataFrame)

    def test_merge_columns_include_both_sources(
        self, raw_count: pd.DataFrame, raw_song: pd.DataFrame
    ) -> None:
        merged = dl.merge_datasets(raw_count, raw_song)
        # All count and song columns must survive the left merge
        for col in ("user_id", "song_id", "play_count", "title", "artist_name"):
            assert col in merged.columns

    def test_merge_song_id_never_null(
        self, raw_count: pd.DataFrame, raw_song: pd.DataFrame
    ) -> None:
        # Left merge preserves all count_df rows — song_id from count_df is always present
        merged = dl.merge_datasets(raw_count, raw_song)
        assert merged["song_id"].isna().sum() == 0

    def test_merge_row_count_equals_count_df(
        self, raw_count: pd.DataFrame, raw_song: pd.DataFrame
    ) -> None:
        # Left merge: output rows == count_df rows (no row is dropped or duplicated)
        merged = dl.merge_datasets(raw_count, raw_song)
        assert len(merged) == len(raw_count)


# ---------------------------------------------------------------------------
# encode_labels — encodes user_id and song_id in-place to contiguous int codes
# Returns tuple[pd.DataFrame, LabelEncoder, LabelEncoder]
# ---------------------------------------------------------------------------

class TestEncodeLabels:
    def test_returns_tuple_of_three(self, raw_count: pd.DataFrame) -> None:
        result = dl.encode_labels(raw_count)
        assert isinstance(result, tuple) and len(result) == 3

    def test_user_id_becomes_integer(self, raw_count: pd.DataFrame) -> None:
        encoded_df, _, _ = dl.encode_labels(raw_count)
        # encode_labels replaces user_id strings with integer codes in-place
        assert pd.api.types.is_integer_dtype(encoded_df["user_id"])

    def test_song_id_becomes_integer(self, raw_count: pd.DataFrame) -> None:
        encoded_df, _, _ = dl.encode_labels(raw_count)
        assert pd.api.types.is_integer_dtype(encoded_df["song_id"])

    def test_user_codes_are_contiguous(self, raw_count: pd.DataFrame) -> None:
        encoded_df, _, _ = dl.encode_labels(raw_count)
        unique_codes = sorted(encoded_df["user_id"].unique())
        assert unique_codes == list(range(len(unique_codes)))

    def test_song_codes_are_contiguous(self, raw_count: pd.DataFrame) -> None:
        encoded_df, _, _ = dl.encode_labels(raw_count)
        unique_codes = sorted(encoded_df["song_id"].unique())
        assert unique_codes == list(range(len(unique_codes)))