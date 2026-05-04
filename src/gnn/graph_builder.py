# ============================================================
# MODULE: gnn/graph_builder
# PURPOSE: Construct the song-song undirected co-occurrence graph
#          and bidirectional vocabulary mapping consumed by the
#          random walk and skip-gram pipeline.
# NORMATIVE BASIS: Instructor notebook specification —
#                  Music RecSys, UCB MSc DS&AI 2026
# AUTHOR: Guillermo Carvajal Vaca — UCB MSc Data Science & AI
# VERSION: 1.0.0
# ============================================================
from __future__ import annotations

# --- stdlib ---
import logging
from collections import defaultdict
from functools import wraps
from typing import Any, Callable, TypeVar

# --- third-party ---
import networkx as nx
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
def build_graph(
    df: pd.DataFrame,
    min_cooc: int = 1,
) -> tuple[nx.Graph[int], dict[int, int], dict[int, int]]:
    """
    Build a song-song undirected co-occurrence graph from interaction data.

    Edge weight is pair_frequency / item_frequency[origin], applying
    asymmetric source-normalisation to reduce popularity bias in the
    embedding geometry.

    Args:
        df:        Filtered interaction DataFrame with user_id and song_id columns.
        min_cooc:  Minimum co-occurrence frequency required to create an edge.
                   Defaults to 1 to retain all observed co-listens.

    Returns:
        Tuple of (graph, song_to_idx, idx_to_song) where:
        - graph:        networkx.Graph with song nodes and weighted edges.
        - song_to_idx:  Mapping from song_id to integer vocabulary index.
        - idx_to_song:  Reverse mapping from integer index to song_id.

    Raises:
        ValueError: If df is empty or required columns are absent.
    """
    required = {"user_id", "song_id"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns for graph construction: {missing}")
    if df.empty:
        raise ValueError("DataFrame is empty — cannot build co-occurrence graph.")

    # Group songs by user to enumerate co-listened pairs
    user_songs: dict[Any, list[Any]] = (
        df.groupby("user_id")["song_id"].apply(list).to_dict()
    )

    pair_freq: dict[tuple[Any, Any], int] = defaultdict(int)
    item_freq: dict[Any, int] = defaultdict(int)

    for songs in user_songs.values():
        for song in songs:
            item_freq[song] += 1
        # Generate all unordered pairs within each user's listening session
        for i in range(len(songs)):
            for j in range(i + 1, len(songs)):
                pair = (min(songs[i], songs[j]), max(songs[i], songs[j]))
                pair_freq[pair] += 1

    # Build vocabulary: deterministic integer index per unique song
    all_songs = sorted(item_freq.keys())
    song_to_idx: dict[int, int] = {song: idx for idx, song in enumerate(all_songs)}
    idx_to_song: dict[int, int] = {idx: song for song, idx in song_to_idx.items()}

    graph: nx.Graph[int] = nx.Graph()
    graph.add_nodes_from(song_to_idx.values())

    for (s1, s2), freq in pair_freq.items():
        if freq >= min_cooc:
            # Normalise by origin item frequency to down-weight popular songs
            weight = freq / item_freq[s1] if item_freq[s1] > 0 else 0.0
            graph.add_edge(song_to_idx[s1], song_to_idx[s2], weight=weight)

    logger.info(
        "[GRAPH] Built — nodes: %d | edges: %d | avg degree: %.2f",
        graph.number_of_nodes(),
        graph.number_of_edges(),
        sum(d for _, d in graph.degree()) / max(graph.number_of_nodes(), 1),
    )
    return graph, song_to_idx, idx_to_song
