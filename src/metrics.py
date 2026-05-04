# ============================================================
# MODULE: metrics
# PURPOSE: Unified ranking evaluation functions consumed by all
#          model modules. Implements precision_recall_at_k,
#          F1@k, and NDCG@k anchored to the instructor spec.
# NORMATIVE BASIS: Instructor notebook specification —
#                  Music RecSys, UCB MSc DS&AI 2026
# AUTHOR: Guillermo Carvajal Vaca — UCB MSc Data Science & AI
# VERSION: 1.0.0
# ============================================================
from __future__ import annotations

# --- stdlib ---
import logging
import math
from collections import defaultdict
from functools import wraps
from typing import Any, Callable, TypeVar

# --- third-party ---
from surprise import AlgoBase

# --- local ---
from src.config import THRESHOLD, TOP_K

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
def precision_recall_at_k(
    model: AlgoBase,
    testset: list[Any],
    k: int = TOP_K,
    threshold: float = THRESHOLD,
) -> tuple[float, float, float, float]:
    """
    Compute RMSE, precision@k, recall@k, and F1@k over the full testset.

    A prediction is considered relevant if its estimated rating >= threshold.
    Aggregation is macro-averaged across users.

    Args:
        model:     Fitted surprise AlgoBase model used to generate predictions.
        testset:   List of (uid, iid, r_ui) tuples from surprise train_test_split.
        k:         Cutoff rank for precision and recall computation.
        threshold: Minimum estimated play_count to classify a prediction as relevant.

    Returns:
        Tuple of (rmse, precision, recall, f1) as floats in [0, 1] except rmse.

    Raises:
        ValueError: If testset is empty.
    """
    if not testset:
        raise ValueError("testset is empty — cannot compute metrics.")

    predictions = model.test(testset)

    # Accumulate per-user predictions for ranking evaluation
    user_predictions: dict[Any, list[tuple[float, float]]] = defaultdict(list)
    se_sum = 0.0

    for pred in predictions:
        user_predictions[pred.uid].append((pred.est, pred.r_ui))
        se_sum += (pred.est - pred.r_ui) ** 2

    rmse = math.sqrt(se_sum / len(predictions))

    precisions: list[float] = []
    recalls: list[float] = []

    for uid, user_preds in user_predictions.items():
        # Sort by estimated rating descending to simulate a ranked list
        user_preds.sort(key=lambda x: x[0], reverse=True)
        top_k = user_preds[:k]

        # Count hits: predictions above threshold that are also truly relevant
        n_relevant = sum(1 for _, r_ui in user_preds if r_ui >= threshold)
        n_relevant_in_top_k = sum(
            1 for est, r_ui in top_k if est >= threshold and r_ui >= threshold
        )

        precisions.append(n_relevant_in_top_k / k if k > 0 else 0.0)
        # Avoid division by zero for users with no truly relevant items
        recalls.append(n_relevant_in_top_k / n_relevant if n_relevant > 0 else 0.0)

    precision = sum(precisions) / len(precisions)
    recall = sum(recalls) / len(recalls)
    # Harmonic mean of precision and recall; avoid zero division
    f1 = (
        (2 * precision * recall / (precision + recall))
        if (precision + recall) > 0
        else 0.0
    )

    logger.info(
        "[METRICS] k=%d | RMSE=%.4f | P@k=%.4f | R@k=%.4f | F1@k=%.4f",
        k,
        rmse,
        precision,
        recall,
        f1,
    )
    return rmse, precision, recall, f1


@with_error_context
def ndcg_at_k(
    model: AlgoBase,
    testset: list[Any],
    k: int = TOP_K,
) -> float:
    """
    Compute NDCG@k (Normalised Discounted Cumulative Gain) over the full testset.

    NDCG penalises relevant items ranked lower in the list, making it more
    sensitive to ranking quality than precision@k or recall@k alone.

    Args:
        model:   Fitted surprise AlgoBase model.
        testset: List of (uid, iid, r_ui) tuples.
        k:       Cutoff rank for NDCG computation.

    Returns:
        Macro-averaged NDCG@k as a float in [0, 1].

    Raises:
        ValueError: If testset is empty.
    """
    if not testset:
        raise ValueError("testset is empty — cannot compute NDCG.")

    predictions = model.test(testset)

    user_predictions: dict[Any, list[tuple[float, float]]] = defaultdict(list)
    for pred in predictions:
        user_predictions[pred.uid].append((pred.est, pred.r_ui))

    ndcg_scores: list[float] = []

    for uid, user_preds in user_predictions.items():
        user_preds.sort(key=lambda x: x[0], reverse=True)
        top_k = user_preds[:k]

        # DCG: sum of relevance / log2(rank + 1)
        dcg = sum(r_ui / math.log2(rank + 2) for rank, (_, r_ui) in enumerate(top_k))

        # IDCG: best possible DCG using true relevance sorted descending
        ideal = sorted([r_ui for _, r_ui in user_preds], reverse=True)[:k]
        idcg = sum(rel / math.log2(rank + 2) for rank, rel in enumerate(ideal))

        ndcg_scores.append(dcg / idcg if idcg > 0 else 0.0)

    ndcg = sum(ndcg_scores) / len(ndcg_scores)
    logger.info("[METRICS] NDCG@%d=%.4f", k, ndcg)
    return ndcg
