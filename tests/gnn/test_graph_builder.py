# ============================================================
# MODULE:  tests/gnn/test_graph_builder.py
# PURPOSE: Unit tests for src/gnn/graph_builder.py — build_graph,
#          vocabulary mappings, edge weights, min_cooc filtering
# AUTHOR:  Guillermo Carvajal Vaca — UCB MSc Data Science & AI
# VERSION: 1.0.0
# ============================================================
from __future__ import annotations

import sys
from pathlib import Path

import networkx as nx
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.gnn.graph_builder import build_graph


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def interactions() -> pd.DataFrame:
    """
    Three users with overlapping song sets — produces known pair frequencies:
    u0 listens to {0, 1, 2}: pairs (0,1)=1, (0,2)=1, (1,2)=1
    u1 listens to {0, 1}:    pairs (0,1)+=1  -> (0,1)=2
    u2 listens to {1, 2}:    pairs (1,2)+=1  -> (1,2)=2
    Final pair_freq: (0,1)=2, (0,2)=1, (1,2)=2
    item_freq:       0->2, 1->3, 2->2
    With min_cooc=1: all three edges present.
    With min_cooc=2: only (0,1) and (1,2) survive — (0,2) dropped.
    """
    return pd.DataFrame({
        "user_id": [0, 0, 0, 1, 1, 2, 2],
        "song_id": [0, 1, 2, 0, 1, 1, 2],
    })


@pytest.fixture(scope="module")
def built_graph(
    interactions: pd.DataFrame,
) -> tuple[nx.Graph[int], dict[int, int], dict[int, int]]:
    return build_graph(interactions, min_cooc=1)


# ---------------------------------------------------------------------------
# TestBuildGraph — return types and structure
# ---------------------------------------------------------------------------

class TestBuildGraphReturnTypes:
    def test_returns_tuple_of_three(self, built_graph: tuple) -> None:  # type: ignore[type-arg]
        assert isinstance(built_graph, tuple) and len(built_graph) == 3

    def test_first_element_is_nx_graph(
        self, built_graph: tuple  # type: ignore[type-arg]
    ) -> None:
        graph, _, _ = built_graph
        assert isinstance(graph, nx.Graph)

    def test_song_to_idx_is_dict(
        self, built_graph: tuple  # type: ignore[type-arg]
    ) -> None:
        _, song_to_idx, _ = built_graph
        assert isinstance(song_to_idx, dict)

    def test_idx_to_song_is_dict(
        self, built_graph: tuple  # type: ignore[type-arg]
    ) -> None:
        _, _, idx_to_song = built_graph
        assert isinstance(idx_to_song, dict)


# ---------------------------------------------------------------------------
# TestVocabulary — bidirectional mapping correctness
# ---------------------------------------------------------------------------

class TestVocabulary:
    def test_song_to_idx_covers_all_songs(
        self,
        interactions: pd.DataFrame,
        built_graph: tuple,  # type: ignore[type-arg]
    ) -> None:
        _, song_to_idx, _ = built_graph
        # Every unique song_id in interactions must have a vocabulary entry
        assert set(song_to_idx.keys()) == set(interactions["song_id"].unique())

    def test_idx_to_song_is_inverse_of_song_to_idx(
        self, built_graph: tuple  # type: ignore[type-arg]
    ) -> None:
        _, song_to_idx, idx_to_song = built_graph
        # Round-trip: song -> idx -> song must recover the original song_id
        for song, idx in song_to_idx.items():
            assert idx_to_song[idx] == song

    def test_indices_are_contiguous_from_zero(
        self, built_graph: tuple  # type: ignore[type-arg]
    ) -> None:
        _, song_to_idx, _ = built_graph
        indices = sorted(song_to_idx.values())
        # Vocabulary indices must be 0, 1, ..., n-1 — required by embedding layer
        assert indices == list(range(len(indices)))


# ---------------------------------------------------------------------------
# TestGraphStructure — nodes, edges, weights
# ---------------------------------------------------------------------------

class TestGraphStructure:
    def test_node_count_equals_unique_songs(
        self,
        interactions: pd.DataFrame,
        built_graph: tuple,  # type: ignore[type-arg]
    ) -> None:
        graph, _, _ = built_graph
        n_unique = interactions["song_id"].nunique()
        assert graph.number_of_nodes() == n_unique

    def test_all_edges_have_weight_attribute(
        self, built_graph: tuple  # type: ignore[type-arg]
    ) -> None:
        graph, _, _ = built_graph
        for _, _, data in graph.edges(data=True):
            assert "weight" in data

    def test_edge_weights_are_positive(
        self, built_graph: tuple  # type: ignore[type-arg]
    ) -> None:
        graph, _, _ = built_graph
        for _, _, data in graph.edges(data=True):
            assert data["weight"] > 0.0

    def test_graph_is_undirected(
        self, built_graph: tuple  # type: ignore[type-arg]
    ) -> None:
        graph, _, _ = built_graph
        assert not graph.is_directed()

    def test_min_cooc_filters_edges(
        self, interactions: pd.DataFrame
    ) -> None:
        # With min_cooc=2: only pairs (0,1) and (1,2) with freq=2 survive
        # pair (0,2) has freq=1 and must be absent
        graph, song_to_idx, _ = build_graph(interactions, min_cooc=2)
        idx0 = song_to_idx[0]
        idx2 = song_to_idx[2]
        assert not graph.has_edge(idx0, idx2)

    def test_nodes_present_even_without_edges(
        self, interactions: pd.DataFrame
    ) -> None:
        # Impossibly high min_cooc removes all edges — nodes must still be present
        graph, _, _ = build_graph(interactions, min_cooc=9999)
        assert graph.number_of_nodes() == interactions["song_id"].nunique()
        assert graph.number_of_edges() == 0


# ---------------------------------------------------------------------------
# TestBuildGraphErrors — schema gate and empty DataFrame
# ---------------------------------------------------------------------------

class TestBuildGraphErrors:
    def test_raises_on_missing_columns(self) -> None:
        bad_df = pd.DataFrame({"user_id": [0, 1]})  # song_id absent
        with pytest.raises(ValueError):
            build_graph(bad_df)

    def test_raises_on_empty_dataframe(self) -> None:
        empty = pd.DataFrame({"user_id": [], "song_id": []})
        with pytest.raises(ValueError):
            build_graph(empty)