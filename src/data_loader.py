# ============================================================
# MODULE: data_loader
# PURPOSE: Defensive load, validation, merge, and label encoding
#          of count_data.csv and song_data.csv. Produces the
#          canonical working DataFrame consumed by all downstream
#          modules.
# NORMATIVE BASIS: Instructor notebook specification —
#                  Music RecSys, UCB MSc DS&AI 2026
# AUTHOR: Guillermo Carvajal Vaca — UCB MSc Data Science & AI
# VERSION: 1.0.0
# ============================================================
from __future__ import annotations

# --- stdlib ---
import logging
from functools import wraps
from pathlib import Path
from typing import Any, Callable, TypeVar

# --- third-party ---
import pandas as pd
from sklearn.preprocessing import LabelEncoder

# --- local ---
from src.config import DATA_DIR

logger = logging.getLogger(__name__)

F = TypeVar("F", bound=Callable[..., Any])

EXPECTED_COUNT_COLS: list[str] = ["user_id", "song_id", "play_count"]
EXPECTED_SONG_COLS: list[str] = ["song_id", "title", "release", "artist_name", "year"]
MERGED_COLS: list[str] = [
    "user_id",
    "song_id",
    "play_count",
    "title",
    "release",
    "artist_name",
    "year",
]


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


@with_error_context
def load_raw(data_dir: Path = DATA_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load count_data.csv and song_data.csv from the dataset directory.

    Args:
        data_dir: Path to the directory containing the raw CSV files.
                  Defaults to config.DATA_DIR.

    Returns:
        Tuple of (count_df, song_df) as raw DataFrames before any transformation.

    Raises:
        FileNotFoundError: If either CSV file is absent from data_dir.
        ValueError: If loaded columns do not match the expected schema.
    """
    count_path = data_dir / "count_data.csv"
    song_path = data_dir / "song_data.csv"

    # Fail fast if either file is missing rather than producing a silent empty frame
    for path in (count_path, song_path):
        if not path.exists():
            raise FileNotFoundError(f"Required file not found: {path}")

    count_df = pd.read_csv(count_path)
    song_df = pd.read_csv(song_path)

    # Drop unnamed index column injected by pandas when the CSV has a leading index
    count_df = count_df.loc[:, ~count_df.columns.str.startswith("Unnamed")]
    song_df = song_df.loc[:, ~song_df.columns.str.startswith("Unnamed")]

    _validate_schema(count_df, EXPECTED_COUNT_COLS, "count_data.csv")
    _validate_schema(song_df, EXPECTED_SONG_COLS, "song_data.csv")

    logger.info(
        "[DATA_LOADER] count_data shape: %s | song_data shape: %s",
        count_df.shape,
        song_df.shape,
    )
    return count_df, song_df


def _validate_schema(df: pd.DataFrame, expected: list[str], name: str) -> None:
    """
    Assert that a DataFrame contains all expected columns.

    Args:
        df:       DataFrame to validate.
        expected: List of column names that must be present.
        name:     Human-readable file name used in the error message.

    Raises:
        ValueError: If any expected column is missing from df.
    """
    missing = set(expected) - set(df.columns)
    if missing:
        raise ValueError(f"[{name}] Missing columns: {missing}")


@with_error_context
def merge_datasets(count_df: pd.DataFrame, song_df: pd.DataFrame) -> pd.DataFrame:
    """
    Left-merge count_data onto song_data on song_id.

    Args:
        count_df: Raw interactions DataFrame with user_id, song_id, play_count.
        song_df:  Raw metadata DataFrame with song_id and song attributes.

    Returns:
        Merged DataFrame with MERGED_COLS columns and ~2M rows pre-filtering.

    Raises:
        ValueError: If the merged result is missing any of the expected columns.
    """
    merged = count_df.merge(song_df, on="song_id", how="left")
    _validate_schema(merged, MERGED_COLS, "merged DataFrame")

    logger.info("[DATA_LOADER] Merged shape: %s", merged.shape)
    return merged


@with_error_context
def encode_labels(df: pd.DataFrame) -> tuple[pd.DataFrame, LabelEncoder, LabelEncoder]:
    """
    Apply LabelEncoder to user_id and song_id columns in-place.

    Args:
        df: Merged DataFrame containing raw string user_id and song_id values.

    Returns:
        Tuple of (encoded_df, user_encoder, song_encoder) where encoded_df
        replaces user_id and song_id with integer codes starting from 0.

    Raises:
        KeyError: If user_id or song_id columns are absent from df.
    """
    user_enc = LabelEncoder()
    song_enc = LabelEncoder()

    df = df.copy()
    df["user_id"] = user_enc.fit_transform(df["user_id"])
    df["song_id"] = song_enc.fit_transform(df["song_id"])

    logger.info(
        "[DATA_LOADER] Encoded %d users, %d songs",
        len(user_enc.classes_),
        len(song_enc.classes_),
    )
    return df, user_enc, song_enc
