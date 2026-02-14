"""
Graph of Operations (GoO) — the DAG that prescribes the execution plan.

Supports two construction modes:
- ``append_operation``: attaches to all current leaves (linear / fan-out).
- ``add_operation``: uses explicit predecessor/successor links (arbitrary DAG).
"""

from __future__ import annotations
from typing import List

from src.got_framework.operations.operations import Operation


class GraphOfOperations:
    """DAG of operations that defines the reasoning topology."""

    def __init__(self) -> None:
        self.operations: List[Operation] = []
        self.roots: List[Operation] = []
        self.leaves: List[Operation] = []

    def append_operation(self, operation: Operation) -> None:
        """Append an operation to all current leaves (linear chain or fan-out)."""
        self.operations.append(operation)
        if len(self.roots) == 0:
            self.roots = [operation]
        else:
            for leaf in self.leaves:
                leaf.add_successor(operation)
        self.leaves = [operation]

    def add_operation(self, operation: Operation) -> None:
        """Add an operation respecting its explicit predecessor/successor links."""
        self.operations.append(operation)
        if len(self.roots) == 0:
            self.roots = [operation]
            self.leaves = [operation]
            assert len(operation.predecessors) == 0, (
                "First operation should have no predecessors"
            )
        else:
            if len(operation.predecessors) == 0:
                self.roots.append(operation)
            for predecessor in operation.predecessors:
                if predecessor in self.leaves:
                    self.leaves.remove(predecessor)
            if len(operation.successors) == 0:
                self.leaves.append(operation)
