# ============================================================
# MODULE: gnn/walks
# PURPOSE: Random walk generation and skip-gram pair extraction
#          over the song-song co-occurrence graph. Anchored to
#          instructor spec: p=1, q=1, num_walks=5, num_steps=10.
# NORMATIVE BASIS: Instructor notebook specification —
#                  Music RecSys, UCB MSc DS&AI 2026
# AUTHOR: Guillermo Carvajal Vaca — UCB MSc Data Science & AI
# VERSION: 1.0.1
# ============================================================
from __future__ import annotations

# --- stdlib ---
import logging
import random
from functools import wraps
from typing import Any, Callable, TypeVar

# --- third-party ---
import networkx as nx

# --- local ---
from src.config import N2V_NUM_STEPS, N2V_NUM_WALKS, N2V_P, N2V_Q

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


def next_step(
    graph: nx.Graph[int],
    current: int,
    previous: int | None,
    p: float = N2V_P,
    q: float = N2V_Q,
) -> int:
    """
    Sample the next node in a Node2Vec-style biased random walk.

    With p=q=1 the walk degenerates to an unbiased DeepWalk, visiting
    neighbours proportional to edge weight only.

    Args:
        graph:    The song-song co-occurrence graph.
        current:  Index of the current node in the walk.
        previous: Index of the node visited before current, or None at walk start.
        p:        Return parameter controlling backtrack probability.
        q:        In-out parameter controlling BFS vs DFS exploration bias.

    Returns:
        Integer index of the next node selected by the biased transition.

    Raises:
        ValueError: If current has no neighbours in graph.
    """
    neighbours = list(graph.neighbors(current))
    if not neighbours:
        raise ValueError(f"Node {current} has no neighbours — isolated node in graph.")

    weights: list[float] = []
    for nb in neighbours:
        base_weight: float = graph[current][nb].get("weight", 1.0)
        if previous is None or nb == previous:
            # Backtrack to previous node — penalised by return parameter p
            weights.append(base_weight / p)
        elif graph.has_edge(nb, previous):
            # Neighbour is also adjacent to previous — BFS-like, unnormalised
            weights.append(base_weight)
        else:
            # Distant node — penalised by in-out parameter q for DFS control
            weights.append(base_weight / q)

    total = sum(weights)
    normalised = [w / total for w in weights]
    # Cast required: random.choices returns list[Any] under strict mypy
    return int(random.choices(neighbours, weights=normalised, k=1)[0])


@with_error_context
def random_walk(
    graph: nx.Graph[int],
    start: int,
    num_steps: int = N2V_NUM_STEPS,
) -> list[int]:
    """
    Execute a single biased random walk from a start node.

    Args:
        graph:     The song-song co-occurrence graph.
        start:     Integer index of the starting node.
        num_steps: Number of steps to take from the start node.
                   Defaults to config.N2V_NUM_STEPS.

    Returns:
        List of integer node indices visited during the walk,
        including the start node (length = num_steps + 1).

    Raises:
        ValueError: If start node is not present in graph.
    """
    if start not in graph:
        raise ValueError(f"Start node {start} is not present in the graph.")

    walk: list[int] = [start]
    for _ in range(num_steps):
        current = walk[-1]
        previous = walk[-2] if len(walk) > 1 else None
        walk.append(next_step(graph, current, previous))

    return walk


@with_error_context
def generate_skipgram_pairs(
    graph: nx.Graph[int],
    num_walks: int = N2V_NUM_WALKS,
    num_steps: int = N2V_NUM_STEPS,
    context_window: int = 2,
) -> list[tuple[int, int]]:
    """
    Generate all (target, context) skip-gram pairs from random walks over the graph.

    Args:
        graph:          The song-song co-occurrence graph.
        num_walks:      Number of walks to start from each node.
                        Defaults to config.N2V_NUM_WALKS.
        num_steps:      Steps per walk. Defaults to config.N2V_NUM_STEPS.
        context_window: Radius around each target node within the walk
                        from which context nodes are sampled.

    Returns:
        List of (target_idx, context_idx) integer tuples used as positive
        training pairs for the BCEWithLogitsLoss skip-gram objective.

    Raises:
        ValueError: If graph has no nodes.
    """
    if graph.number_of_nodes() == 0:
        raise ValueError("Graph has no nodes — cannot generate skip-gram pairs.")

    pairs: list[tuple[int, int]] = []
    nodes = list(graph.nodes())

    for _ in range(num_walks):
        # Shuffle node order per walk to reduce positional bias in pair generation
        random.shuffle(nodes)
        for start in nodes:
            walk = random_walk(graph, start, num_steps)
            for i, target in enumerate(walk):
                lo = max(0, i - context_window)
                hi = min(len(walk), i + context_window + 1)
                for j in range(lo, hi):
                    if j != i:
                        pairs.append((target, walk[j]))

    logger.info(
        "[WALKS] Generated %d skip-gram pairs from %d walks x %d nodes.",
        len(pairs),
        num_walks,
        len(nodes),
    )
    return pairs
