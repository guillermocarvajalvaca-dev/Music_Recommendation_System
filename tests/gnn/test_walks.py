# ============================================================
# MODULE:  tests/gnn/test_walks.py
# PURPOSE: Unit tests for src/gnn/walks.py -- next_step,
#          random_walk, generate_skipgram_pairs
# AUTHOR:  Guillermo Carvajal Vaca -- UCB MSc Data Science & AI
# VERSION: 1.1.0
# ============================================================
from __future__ import annotations

import sys
from pathlib import Path

import networkx as nx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.gnn.walks import generate_skipgram_pairs, next_step, random_walk


@pytest.fixture(scope="module")
def triangle_graph() -> nx.Graph[int]:
    """
    Triangle: nodes 0-1-2, all edges weight=1.0.
    Every node has degree 2 -- no isolated nodes -- safe for walk generation.
    """
    g: nx.Graph[int] = nx.Graph()
    g.add_edge(0, 1, weight=1.0)
    g.add_edge(1, 2, weight=1.0)
    g.add_edge(0, 2, weight=1.0)
    return g


@pytest.fixture(scope="module")
def isolated_node_graph() -> nx.Graph[int]:
    """Node 0 has no neighbours -- used to test ValueError paths."""
    g: nx.Graph[int] = nx.Graph()
    g.add_node(0)
    return g


@pytest.fixture(scope="module")
def empty_graph() -> nx.Graph[int]:
    """Zero nodes -- used to test generate_skipgram_pairs guard."""
    return nx.Graph()


class TestNextStep:
    def test_returns_int(self, triangle_graph: nx.Graph[int]) -> None:
        result = next_step(triangle_graph, current=0, previous=None)
        assert isinstance(result, int)

    def test_returns_valid_neighbour(self, triangle_graph: nx.Graph[int]) -> None:
        result = next_step(triangle_graph, current=0, previous=None)
        assert result in list(triangle_graph.neighbors(0))

    def test_deterministic_with_single_neighbour(self) -> None:
        # Graph: 0 -- 1 only; next_step from 0 must always return 1
        g: nx.Graph[int] = nx.Graph()
        g.add_edge(0, 1, weight=1.0)
        for _ in range(10):
            assert next_step(g, current=0, previous=None) == 1

    def test_raises_on_isolated_node(
        self, isolated_node_graph: nx.Graph[int]
    ) -> None:
        with pytest.raises(ValueError):
            next_step(isolated_node_graph, current=0, previous=None)


class TestRandomWalk:
    def test_returns_list(self, triangle_graph: nx.Graph[int]) -> None:
        assert isinstance(random_walk(triangle_graph, start=0, num_steps=3), list)

    def test_length_is_num_steps_plus_one(
        self, triangle_graph: nx.Graph[int]
    ) -> None:
        # Walk includes start node + num_steps transitions = num_steps + 1 total
        assert len(random_walk(triangle_graph, start=0, num_steps=5)) == 6

    def test_first_element_is_start(self, triangle_graph: nx.Graph[int]) -> None:
        assert random_walk(triangle_graph, start=2, num_steps=4)[0] == 2

    def test_all_elements_are_valid_nodes(
        self, triangle_graph: nx.Graph[int]
    ) -> None:
        valid_nodes = set(triangle_graph.nodes())
        walk = random_walk(triangle_graph, start=0, num_steps=10)
        assert all(node in valid_nodes for node in walk)

    def test_raises_on_absent_start_node(
        self, triangle_graph: nx.Graph[int]
    ) -> None:
        with pytest.raises(ValueError):
            random_walk(triangle_graph, start=99, num_steps=3)


class TestGenerateSkipgramPairs:
    def test_returns_list(self, triangle_graph: nx.Graph[int]) -> None:
        pairs = generate_skipgram_pairs(
            triangle_graph, num_walks=1, num_steps=3, context_window=1
        )
        assert isinstance(pairs, list)

    def test_all_pairs_are_tuples_of_two_ints(
        self, triangle_graph: nx.Graph[int]
    ) -> None:
        pairs = generate_skipgram_pairs(
            triangle_graph, num_walks=1, num_steps=3, context_window=1
        )
        for pair in pairs:
            assert isinstance(pair, tuple) and len(pair) == 2
            assert isinstance(pair[0], int) and isinstance(pair[1], int)

    def test_pairs_reference_valid_nodes(
        self, triangle_graph: nx.Graph[int]
    ) -> None:
        # Exclusion is by walk position (j != i), not by value -- a node can
        # appear as both target and context at different walk positions.
        # All node indices in pairs must belong to the graph vocabulary.
        valid_nodes = set(triangle_graph.nodes())
        pairs = generate_skipgram_pairs(
            triangle_graph, num_walks=1, num_steps=4, context_window=2
        )
        for target, context in pairs:
            assert target in valid_nodes
            assert context in valid_nodes

    def test_non_empty_output_for_connected_graph(
        self, triangle_graph: nx.Graph[int]
    ) -> None:
        pairs = generate_skipgram_pairs(
            triangle_graph, num_walks=1, num_steps=2, context_window=1
        )
        assert len(pairs) > 0

    def test_raises_on_empty_graph(self, empty_graph: nx.Graph[int]) -> None:
        with pytest.raises(ValueError):
            generate_skipgram_pairs(empty_graph, num_walks=1, num_steps=3)