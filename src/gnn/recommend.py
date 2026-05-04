# ============================================================
# MODULE: gnn/recommend
# PURPOSE: Inference over trained SongEmbeddingModel. Resolves
#          song titles to embeddings, computes cosine similarity
#          across the target vocabulary, and returns top-K songs.
# NORMATIVE BASIS: Instructor notebook specification —
#                  Music RecSys, UCB MSc DS&AI 2026
# AUTHOR: Guillermo Carvajal Vaca — UCB MSc Data Science & AI
# VERSION: 1.0.1
# ============================================================
from __future__ import annotations

# --- stdlib ---
import logging
from functools import wraps
from typing import Any, Callable, TypeVar

# --- third-party ---
import pandas as pd
import torch
import torch.nn.functional as torch_f

# --- local ---
from src.config import TOP_K
from src.gnn.model import SongEmbeddingModel

logger = logging.getLogger(__name__)

FuncT = TypeVar("FuncT", bound=Callable[..., Any])


def with_error_context(func: FuncT) -> FuncT:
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
def recommend_songs_gnn(
    song_titles: list[str],
    model: SongEmbeddingModel,
    song_to_idx: dict[str, int],
    idx_to_title: dict[int, str],
    top_k: int = TOP_K,
) -> pd.DataFrame:
    """
    Return top_k song recommendations using cosine similarity over target embeddings.

    Resolves each query title to its vocabulary index, retrieves its target
    embedding, aggregates scores across all query titles, excludes the query
    songs from the output, and returns the top_k most similar songs.

    Args:
        song_titles:  List of query song titles to use as the recommendation seed.
        model:        Trained SongEmbeddingModel with target_embedding populated.
        song_to_idx:  Mapping from song title to integer vocabulary index.
        idx_to_title: Reverse mapping from integer vocabulary index to song title.
        top_k:        Number of recommendations to return. Defaults to config.TOP_K.

    Returns:
        DataFrame with columns [title, cosine_score] sorted descending by
        cosine_score. Query titles are excluded. Scores are in [-1, 1].

    Raises:
        ValueError: If none of the query titles are found in song_to_idx.
    """
    valid_titles = [t for t in song_titles if t in song_to_idx]
    if not valid_titles:
        raise ValueError(f"None of the query titles found in vocabulary: {song_titles}")

    device = next(model.parameters()).device
    model.eval()

    with torch.no_grad():
        # Retrieve all target embeddings once — avoids repeated forward passes
        all_embeddings = model.target_embedding.weight  # shape: (vocab_size, dim)
        all_norm = torch_f.normalize(all_embeddings, dim=-1)

        query_indices = torch.tensor(
            [song_to_idx[t] for t in valid_titles],
            dtype=torch.long,
            device=device,
        )
        query_vecs = torch_f.normalize(model.target_embedding(query_indices), dim=-1)
        # Aggregate query embeddings by mean to handle multi-title seeds
        query_mean = query_vecs.mean(dim=0, keepdim=True)
        scores = (all_norm @ query_mean.T).squeeze(-1)

    scores_np = scores.cpu().numpy()
    exclude = {song_to_idx[t] for t in valid_titles}

    rows = [
        {"title": idx_to_title[idx], "cosine_score": float(scores_np[idx])}
        for idx in range(len(scores_np))
        if idx not in exclude and idx in idx_to_title
    ]
    result = (
        pd.DataFrame(rows)
        .sort_values("cosine_score", ascending=False)
        .head(top_k)
        .reset_index(drop=True)
    )
    logger.info(
        "[RECOMMEND] Top-%d GNN recommendations for %s generated.",
        top_k,
        valid_titles,
    )
    return result
