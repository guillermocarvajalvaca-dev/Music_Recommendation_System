# ============================================================
# MODULE: popularity
# PURPOSE: Non-personalised popularity baseline. Ranks songs by
#          aggregate play_count to serve as a cold-user fallback
#          and lower-bound reference in the comparison table.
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
def build_popularity_index(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate total play_count per song across all users.

    Args:
        df: Filtered interaction DataFrame with song_id and play_count columns.

    Returns:
        DataFrame with columns [song_id, total_plays, n_users] sorted
        descending by total_plays. Serves as the global popularity ranking.

    Raises:
        ValueError: If required columns are absent from df.
    """
    required = {"song_id", "play_count", "user_id"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns for popularity index: {missing}")

    index = (
        df.groupby("song_id")
        .agg(
            total_plays=("play_count", "sum"),
            # n_users captures reach breadth — complements raw play volume
            n_users=("user_id", "nunique"),
        )
        .reset_index()
        .sort_values("total_plays", ascending=False)
        .reset_index(drop=True)
    )
    logger.info("[POPULARITY] Index built — %d songs ranked.", len(index))
    return index


@with_error_context
def get_popular_recommendations(
    df: pd.DataFrame,
    user_id: int,
    top_n: int,
) -> pd.DataFrame:
    """
    Return the top_n globally popular songs not yet consumed by user_id.

    Args:
        df:      Filtered interaction DataFrame used to identify consumed songs
                 and to build the popularity index.
        user_id: Encoded integer user identifier whose consumed songs are excluded.
        top_n:   Number of recommendations to return.

    Returns:
        DataFrame of top_n rows with columns [song_id, total_plays, n_users],
        sorted descending by total_plays.

    Raises:
        ValueError: If no unconsumed popular songs remain after filtering.
    """
    consumed = set(df[df["user_id"] == user_id]["song_id"].tolist())
    index = build_popularity_index(df)

    # Exclude already-consumed songs so recommendations are genuinely novel
    recs = index[~index["song_id"].isin(consumed)].head(top_n).reset_index(drop=True)
    if recs.empty:
        raise ValueError(f"No unconsumed popular songs found for user_id={user_id}.")

    logger.info(
        "[POPULARITY] Top-%d popular recommendations generated for user %s.",
        top_n,
        user_id,
    )
    return recs
