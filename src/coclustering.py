# ============================================================
# MODULE: coclustering
# PURPOSE: Surprise Co-Clustering wrapper: base model training,
#          GridSearchCV tuning, top-N recommendations, and
#          ranking_songs shrinkage. Anchored to instructor spec.
# NORMATIVE BASIS: Instructor notebook specification --
#                  Music RecSys, UCB MSc DS&AI 2026
# AUTHOR: Guillermo Carvajal Vaca -- UCB MSc Data Science & AI
# VERSION: 1.0.1
# ============================================================
from __future__ import annotations

# --- stdlib ---
import logging
import math
from functools import wraps
from typing import Any, Callable, TypeVar

# --- third-party ---
import pandas as pd
from surprise import CoClustering, Dataset, Prediction
from surprise.model_selection import GridSearchCV

# --- local ---
from src.config import COCLUSTERING_GRID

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
def train_base_coclustering(trainset: Any) -> CoClustering:
    """
    Fit a base CoClustering model on the training set.

    Args:
        trainset: surprise Trainset produced by preprocess.split_dataset.

    Returns:
        Fitted CoClustering model with random_state=1 per instructor spec.

    Raises:
        RuntimeError: Propagated from with_error_context on unexpected failure.
    """
    model = CoClustering(random_state=1)
    model.fit(trainset)
    logger.info("[COCLUSTERING] Base model fitted.")
    return model


@with_error_context
def tune_coclustering(
    dataset: Dataset,
    param_grid: dict[str, list[int]] = COCLUSTERING_GRID,
    cv: int = 3,
) -> CoClustering:
    """
    Run GridSearchCV over the Co-Clustering hyperparameter space.

    Args:
        dataset:    surprise Dataset produced by preprocess.build_surprise_dataset.
        param_grid: Search grid over n_cltr_u, n_cltr_i, n_epochs.
                    Defaults to config.COCLUSTERING_GRID.
        cv:         Number of cross-validation folds. Defaults to 3 per instructor spec.

    Returns:
        Best CoClustering estimator refitted on the full training set.

    Raises:
        RuntimeError: Propagated from with_error_context on unexpected failure.
    """
    gs = GridSearchCV(CoClustering, param_grid, measures=["rmse"], cv=cv)
    gs.fit(dataset)

    best_params = gs.best_params["rmse"]
    logger.info(
        "[COCLUSTERING] Best params: %s | Best RMSE: %.4f",
        best_params,
        gs.best_score["rmse"],
    )

    # Refit on the full training set -- gs.best_estimator is fitted on a CV
    # fold only and lacks a trainset attribute; build_full_trainset() produces
    # a Trainset from all available interactions, enabling predict() calls.
    best_model = CoClustering(**best_params)
    best_model.fit(dataset.build_full_trainset())
    return best_model


@with_error_context
def predict_pair(
    model: CoClustering,
    user_id: int,
    song_id: int,
    r_ui: float | None = None,
) -> Prediction:
    """
    Generate a single play_count prediction for a user-song pair.

    Args:
        model:   Fitted CoClustering model.
        user_id: Encoded integer user identifier.
        song_id: Encoded integer song identifier.
        r_ui:    True rating if known (consumed pair); None for unconsumed pairs.

    Returns:
        surprise.Prediction namedtuple with est field containing the predicted value.

    Raises:
        RuntimeError: Propagated from with_error_context on unexpected failure.
    """
    prediction = model.predict(uid=user_id, iid=song_id, r_ui=r_ui)
    logger.info(
        "[COCLUSTERING] predict(uid=%s, iid=%s) -> est=%.4f",
        user_id,
        song_id,
        prediction.est,
    )
    return prediction


@with_error_context
def get_recommendations(
    df: pd.DataFrame,
    user_id: int,
    top_n: int,
    algo: CoClustering,
) -> pd.DataFrame:
    """
    Predict play_count for all songs not yet consumed by user_id and return top_n.

    Args:
        df:      Filtered interaction DataFrame used to identify consumed songs.
        user_id: Encoded integer user identifier.
        top_n:   Number of recommendations to return.
        algo:    Fitted CoClustering model used for prediction.

    Returns:
        DataFrame of length top_n with columns [song_id, predicted_play_count],
        sorted descending by predicted_play_count. Consumed songs are excluded.

    Raises:
        ValueError: If no unconsumed songs remain after filtering.
    """
    consumed = set(df[df["user_id"] == user_id]["song_id"].tolist())
    all_songs = set(df["song_id"].unique())
    unconsumed = all_songs - consumed

    if not unconsumed:
        raise ValueError(f"No unconsumed songs found for user_id={user_id}.")

    preds = [
        {"song_id": sid, "predicted_play_count": algo.predict(user_id, sid).est}
        for sid in unconsumed
    ]
    recs = (
        pd.DataFrame(preds)
        .sort_values("predicted_play_count", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )
    logger.info(
        "[COCLUSTERING] Top-%d recommendations generated for user %s.", top_n, user_id
    )
    return recs


@with_error_context
def ranking_songs(
    recommendations: pd.DataFrame,
    final_rating: pd.DataFrame,
) -> pd.DataFrame:
    """
    Apply shrinkage correction: predicted_play_count - 1/sqrt(n_interactions).

    Penalises songs backed by few interactions to prevent systematic over-ranking
    of rare items whose raw predicted score is inflated by sparse co-cluster mass.

    Args:
        recommendations: DataFrame with columns [song_id, predicted_play_count]
                         produced by get_recommendations.
        final_rating:    Full filtered interaction DataFrame used to count
                         how many users have interacted with each song.

    Returns:
        DataFrame with an additional corrected_play_count column, sorted
        descending by corrected_play_count.

    Raises:
        ValueError: If recommendations is empty.
    """
    if recommendations.empty:
        raise ValueError("recommendations DataFrame is empty -- nothing to rank.")

    song_counts = (
        final_rating.groupby("song_id")["user_id"].count().rename("n_interactions")
    )
    recs = recommendations.merge(song_counts, on="song_id", how="left")
    recs["n_interactions"] = recs["n_interactions"].fillna(1)

    recs["corrected_play_count"] = recs["predicted_play_count"] - 1 / recs[
        "n_interactions"
    ].apply(math.sqrt)
    recs = recs.sort_values("corrected_play_count", ascending=False).reset_index(
        drop=True
    )

    logger.info(
        "[COCLUSTERING] Shrinkage applied -- top corrected score: %.4f",
        recs["corrected_play_count"].iloc[0],
    )
    return recs
