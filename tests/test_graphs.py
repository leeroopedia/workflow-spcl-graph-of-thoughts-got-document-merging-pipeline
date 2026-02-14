"""Tests for the graph topology builders."""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.doc_merge.graphs import io, cot, tot, got, got2


def test_io_graph_structure():
    graph = io()
    assert len(graph.operations) == 2
    assert len(graph.roots) == 1
    assert len(graph.leaves) == 1


def test_cot_graph_structure():
    graph = cot()
    assert len(graph.operations) == 2
    assert len(graph.roots) == 1
    assert len(graph.leaves) == 1


def test_tot_graph_structure():
    graph = tot()
    # Generate + Score + KeepBest, repeated 3 times = 9 operations
    assert len(graph.operations) == 9
    assert len(graph.roots) == 1


def test_got_graph_structure():
    graph = got()
    # Generate(5) + Score + KeepBest3 + Aggregate(5) + Score + KeepBest1 +
    # Generate(10) + Score + KeepBest1 = 9 operations
    assert len(graph.operations) == 9
    assert len(graph.roots) == 1


def test_got2_graph_structure():
    graph = got2()
    # 2 pairs * (Selector + Generate + Score + KeepBest) = 8
    # 1 merge level * (Aggregate + Score + KeepBest + Generate + Score + KeepBest) = 6
    # Total = 14
    assert len(graph.operations) == 14
    assert len(graph.roots) == 2  # Two Selector roots


def test_all_operations_have_types():
    for builder in [io, cot, tot, got, got2]:
        graph = builder()
        for op in graph.operations:
            assert op.operation_type is not None, (
                f"Operation {op.id} in {builder.__name__} has no type"
            )


if __name__ == "__main__":
    test_io_graph_structure()
    test_cot_graph_structure()
    test_tot_graph_structure()
    test_got_graph_structure()
    test_got2_graph_structure()
    test_all_operations_have_types()
    print("All tests passed.")
