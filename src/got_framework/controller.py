"""
Controller — the execution engine for Graph of Thoughts.

Processes operations from the Graph of Operations in BFS order,
generating the Graph Reasoning State.
"""

import json
import logging
from typing import List

from src.got_framework.language_models.abstract_language_model import AbstractLanguageModel
from src.got_framework.operations.graph_of_operations import GraphOfOperations
from src.got_framework.operations.thought import Thought
from src.got_framework.prompter import Prompter
from src.got_framework.parser import Parser


class Controller:
    """Manage the execution flow of a Graph of Operations."""

    def __init__(
        self,
        lm: AbstractLanguageModel,
        graph: GraphOfOperations,
        prompter: Prompter,
        parser: Parser,
        problem_parameters: dict,
    ) -> None:
        self.logger = logging.getLogger(self.__class__.__module__)
        self.lm = lm
        self.graph = graph
        self.prompter = prompter
        self.parser = parser
        self.problem_parameters = problem_parameters
        self.run_executed = False

    def run(self) -> None:
        """Execute all operations in topological (BFS) order."""
        assert self.graph.roots is not None, "The operations graph has no root"

        execution_queue = [
            op for op in self.graph.operations if op.can_be_executed()
        ]
        while len(execution_queue) > 0:
            current = execution_queue.pop(0)
            self.logger.info("Executing operation %s", current.operation_type)
            current.execute(self.lm, self.prompter, self.parser, **self.problem_parameters)
            for successor in current.successors:
                assert successor in self.graph.operations, (
                    "Successor not in operations graph"
                )
                if successor.can_be_executed():
                    execution_queue.append(successor)

        self.logger.info("All operations executed")
        self.run_executed = True

    def get_final_thoughts(self) -> List[List[Thought]]:
        """Retrieve the final thoughts from all leaf operations."""
        assert self.run_executed, "The run method has not been executed"
        return [op.get_thoughts() for op in self.graph.leaves]

    def output_graph(self, path: str) -> None:
        """Serialize the execution graph state and results to JSON."""
        output = []
        for operation in self.graph.operations:
            entry = {
                "operation": operation.operation_type.name,
                "thoughts": [t.state for t in operation.get_thoughts()],
            }
            if any(t.scored for t in operation.get_thoughts()):
                entry["scored"] = [t.scored for t in operation.get_thoughts()]
                entry["scores"] = [t.score for t in operation.get_thoughts()]
            if any(t.validated for t in operation.get_thoughts()):
                entry["validated"] = [t.validated for t in operation.get_thoughts()]
                entry["validity"] = [t.valid for t in operation.get_thoughts()]
            if any(t.compared_to_ground_truth for t in operation.get_thoughts()):
                entry["compared_to_ground_truth"] = [
                    t.compared_to_ground_truth for t in operation.get_thoughts()
                ]
                entry["problem_solved"] = [t.solved for t in operation.get_thoughts()]
            output.append(entry)

        output.append({
            "prompt_tokens": self.lm.prompt_tokens,
            "completion_tokens": self.lm.completion_tokens,
            "cost": self.lm.cost,
        })

        with open(path, "w") as f:
            f.write(json.dumps(output, indent=2))
