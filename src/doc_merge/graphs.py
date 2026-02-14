"""
Graph of Operations topologies for document merging.

Defines five reasoning approaches:
- IO:   Single-shot merge (Generate -> Score)
- CoT:  Chain-of-thought merge (Generate -> Score)
- ToT:  Tree-of-thought with iterative refinement
- GoT:  Graph-of-thought with full document merge
- GoT2: Graph-of-thought with pairwise partial merge
"""

from src.got_framework.operations import (
    GraphOfOperations,
    Generate,
    Score,
    KeepBestN,
    Aggregate,
    Selector,
    Thought,
)


def io() -> GraphOfOperations:
    """IO: single prompt, single response, LLM-scored."""
    graph = GraphOfOperations()
    graph.append_operation(Generate(1, 1))
    graph.append_operation(Score(3, False))
    return graph


def cot() -> GraphOfOperations:
    """CoT: chain-of-thought prompt, single response, LLM-scored."""
    graph = GraphOfOperations()
    graph.append_operation(Generate(1, 1))
    graph.append_operation(Score(3, False))
    return graph


def tot() -> GraphOfOperations:
    """ToT: tree-of-thought with branching and iterative improvement."""
    graph = GraphOfOperations()
    branch_factor = 10

    graph.append_operation(Generate(1, branch_factor))
    graph.append_operation(Score(3, False))
    keep_best_1 = KeepBestN(1, True)
    graph.append_operation(keep_best_1)

    for _ in range(2):
        graph.append_operation(Generate(1, branch_factor))
        graph.append_operation(Score(3, False))
        keep_best_2 = KeepBestN(1, True)
        keep_best_2.add_predecessor(keep_best_1)
        graph.append_operation(keep_best_2)
        keep_best_1 = keep_best_2

    return graph


def got() -> GraphOfOperations:
    """GoT: full document merge with generate-score-aggregate-refine."""
    graph = GraphOfOperations()

    # Generate 5 candidates, score, keep best 3
    graph.append_operation(Generate(1, 5))
    graph.append_operation(Score(3, False))
    keep_best = KeepBestN(3, True)
    graph.append_operation(keep_best)

    # Aggregate the best 3, score, keep best 1
    graph.append_operation(Aggregate(5))
    graph.append_operation(Score(3, False))
    keep_best2 = KeepBestN(1, True)
    keep_best2.add_predecessor(keep_best)
    graph.append_operation(keep_best2)

    # Generate 10 improvement candidates, score, keep best 1
    graph.append_operation(Generate(1, 10))
    graph.append_operation(Score(3, False))
    keep_best3 = KeepBestN(1, True)
    keep_best3.add_predecessor(keep_best2)
    graph.append_operation(keep_best3)

    return graph


def got2() -> GraphOfOperations:
    """GoT2: pairwise partial merge with hierarchical aggregation."""
    graph = GraphOfOperations()

    sub_parts = []
    for i in range(0, 4, 2):
        sub_text = Selector(
            lambda thoughts, list_id=i: [
                Thought(
                    state={**thoughts[0].state, "parts": {list_id, list_id + 1}}
                )
            ]
        )
        graph.add_operation(sub_text)

        gen_nda = Generate(1, 5)
        gen_nda.add_predecessor(sub_text)
        graph.add_operation(gen_nda)

        score_nda = Score(3, False)
        score_nda.add_predecessor(gen_nda)
        graph.add_operation(score_nda)

        keep_best_nda = KeepBestN(1, True)
        keep_best_nda.add_predecessor(score_nda)
        graph.add_operation(keep_best_nda)

        sub_parts.append(keep_best_nda)

    # Hierarchical aggregation of pairwise merges
    while len(sub_parts) > 1:
        new_sub_parts = []
        for i in range(0, len(sub_parts), 2):
            if i + 1 == len(sub_parts):
                new_sub_parts.append(sub_parts[i])
                continue

            aggregate = Aggregate(5)
            aggregate.add_predecessor(sub_parts[i])
            aggregate.add_predecessor(sub_parts[i + 1])
            graph.add_operation(aggregate)

            score = Score(3, False)
            score.add_predecessor(aggregate)
            graph.add_operation(score)

            keep_best = KeepBestN(1, True)
            keep_best.add_predecessor(score)
            graph.add_operation(keep_best)

            gen_nda = Generate(1, 5)
            gen_nda.add_predecessor(keep_best)
            graph.add_operation(gen_nda)

            score_nda = Score(3, False)
            score_nda.add_predecessor(gen_nda)
            graph.add_operation(score_nda)

            keep_best_nda = KeepBestN(1, True)
            keep_best_nda.add_predecessor(score_nda)
            keep_best_nda.add_predecessor(keep_best)
            graph.add_operation(keep_best_nda)

            new_sub_parts.append(keep_best_nda)
        sub_parts = new_sub_parts

    return graph
