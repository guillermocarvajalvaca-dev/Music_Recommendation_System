# ============================================================
# MODULE: preprocess
# PURPOSE: Filter users, songs, and play_count values to remove
#          structurally weak observations before model training.
#          Produces the canonical filtered DataFrame and the
#          surprise train/test split consumed by coclustering.py.
# NORMATIVE BASIS: Instructor notebook specification —
#                  Music RecSys, UCB MSc DS&AI 2026
# AUTHOR: Guillermo Carvajal Vaca — UCB MSc Data Science & AI
# VERSION: 1.0.0
# ============================================================
from __future__ import annotations

# --- stdlib ---
import logging
from functools import wraps
from typing import Any, Callable, TypeVar

# --- third-party ---
import pandas as pd
from surprise import Dataset, Reader
from surprise.model_selection import train_test_split

# --- local ---
from src.config import (
    PLAY_COUNT_CAP,
    SEED,
    SONG_USERS_THRESHOLD,
    SURPRISE_RATING_SCALE,
    TEST_SIZE,
    USER_PLAYS_THRESHOLD,
)

logger = logging.getLogger(__name__)

F = TypeVar("F", bound=Callable[..., Any])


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
def filter_interactions(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply cold-start and noise filters to the merged interaction DataFrame.

    Filtering order matches the instructor template exactly:
    1. Keep users with play_count >= USER_PLAYS_THRESHOLD interactions.
    2. Keep songs heard by >= SONG_USERS_THRESHOLD distinct users.
    3. Cap play_count at PLAY_COUNT_CAP to remove heavy-tail noise.

    Args:
        df: Merged and label-encoded DataFrame from data_loader.merge_datasets.

    Returns:
        Filtered DataFrame retaining only structurally strong observations.

    Raises:
        ValueError: If df is empty after filtering, indicating threshold
            misconfiguration.
    """
    before = len(df)

    # Step 1 — remove users with insufficient behavioral signal
    user_counts = df.groupby("user_id")["play_count"].count()
    active_users = user_counts[user_counts >= USER_PLAYS_THRESHOLD].index
    df = df[df["user_id"].isin(active_users)]

    # Step 2 — remove near-cold items that cannot support reliable similarity estimation
    song_counts = df.groupby("song_id")["user_id"].nunique()
    popular_songs = song_counts[song_counts >= SONG_USERS_THRESHOLD].index
    df = df[df["song_id"].isin(popular_songs)]

    # Step 3 — clip heavy-tail play counts that would bias clustering centroids
    df = df[df["play_count"] <= PLAY_COUNT_CAP].copy()

    if df.empty:
        raise ValueError(
            "DataFrame is empty after filtering — check threshold configuration."
        )

    logger.info(
        "[PREPROCESS] Filtered %d -> %d rows (%.1f%% retained)",
        before,
        len(df),
        100 * len(df) / before,
    )
    return df


@with_error_context
def build_surprise_dataset(df: pd.DataFrame) -> Dataset:
    """
    Wrap the filtered DataFrame in a surprise Dataset with the instructor rating scale.

    Args:
        df: Filtered interaction DataFrame with user_id, song_id, play_count columns.

    Returns:
        surprise.Dataset ready for train/test splitting and model fitting.

    Raises:
        ValueError: If required columns are absent from df.
    """
    required = {"user_id", "song_id", "play_count"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns for surprise Dataset: {missing}")

    reader = Reader(rating_scale=SURPRISE_RATING_SCALE)
    dataset = Dataset.load_from_df(df[["user_id", "song_id", "play_count"]], reader)

    logger.info("[PREPROCESS] surprise Dataset built — %d interactions", len(df))
    return dataset


@with_error_context
def split_dataset(dataset: Dataset) -> tuple[Any, list[Any]]:
    """
    Split the surprise Dataset into train and test sets.

    Args:
        dataset: surprise Dataset produced by build_surprise_dataset.

    Returns:
        Tuple of (trainset, testset) with test_size=TEST_SIZE and random_state=SEED.

    Raises:
        RuntimeError: Propagated from with_error_context on unexpected failure.
    """
    trainset, testset = train_test_split(
        dataset,
        test_size=TEST_SIZE,
        random_state=SEED,
    )
    logger.info(
        "[PREPROCESS] Split complete — train: %d | test: %d",
        trainset.n_ratings,
        len(testset),
    )
    return trainset, testset
