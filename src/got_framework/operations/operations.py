"""
All nine operation types for the Graph of Thoughts framework.

Operations are executed in topological order by the Controller.
Each operation reads thoughts from its predecessors, processes them
(potentially querying the LM), and produces new thoughts.
"""

from __future__ import annotations
import logging
from enum import Enum
from typing import List, Iterator, Dict, Callable, Union
from abc import ABC, abstractmethod
import itertools

from src.got_framework.operations.thought import Thought
from src.got_framework.language_models.abstract_language_model import AbstractLanguageModel
from src.got_framework.prompter import Prompter
from src.got_framework.parser import Parser


class OperationType(Enum):
    score: int = 0
    validate_and_improve: int = 1
    generate: int = 2
    improve: int = 3
    aggregate: int = 4
    keep_best_n: int = 5
    keep_valid: int = 6
    ground_truth_evaluator: int = 7
    selector: int = 8


class Operation(ABC):
    """Abstract base class for all graph operations."""

    _ids: Iterator[int] = itertools.count(0)
    operation_type: OperationType = None

    def __init__(self) -> None:
        self.logger: logging.Logger = logging.getLogger(self.__class__.__name__)
        self.id: int = next(Operation._ids)
        self.predecessors: List[Operation] = []
        self.successors: List[Operation] = []
        self.executed: bool = False

    def can_be_executed(self) -> bool:
        return all(pred.executed for pred in self.predecessors)

    def get_previous_thoughts(self) -> List[Thought]:
        return [
            thought
            for pred in self.predecessors
            for thought in pred.get_thoughts()
        ]

    def add_predecessor(self, operation: Operation) -> None:
        self.predecessors.append(operation)
        operation.successors.append(self)

    def add_successor(self, operation: Operation) -> None:
        self.successors.append(operation)
        operation.predecessors.append(self)

    def execute(
        self, lm: AbstractLanguageModel, prompter: Prompter, parser: Parser, **kwargs
    ) -> None:
        assert self.can_be_executed(), "Not all predecessors have been executed"
        self.logger.info("Executing operation %d of type %s", self.id, self.operation_type)
        self._execute(lm, prompter, parser, **kwargs)
        self.logger.debug("Operation %d executed", self.id)
        self.executed = True

    @abstractmethod
    def _execute(
        self, lm: AbstractLanguageModel, prompter: Prompter, parser: Parser, **kwargs
    ) -> None:
        pass

    @abstractmethod
    def get_thoughts(self) -> List[Thought]:
        pass


# ---------------------------------------------------------------------------
# Concrete operations
# ---------------------------------------------------------------------------

class Score(Operation):
    """Score thoughts using either a callable or the LM."""

    operation_type = OperationType.score

    def __init__(
        self,
        num_samples: int = 1,
        combined_scoring: bool = False,
        scoring_function: Callable[
            [Union[List[Dict], Dict]], Union[List[float], float]
        ] = None,
    ) -> None:
        super().__init__()
        self.num_samples = num_samples
        self.combined_scoring = combined_scoring
        self.thoughts: List[Thought] = []
        self.scoring_function = scoring_function

    def get_thoughts(self) -> List[Thought]:
        return self.thoughts

    def _execute(self, lm, prompter, parser, **kwargs) -> None:
        previous_thoughts = self.get_previous_thoughts()
        assert len(self.predecessors) > 0, "Score needs at least one predecessor"

        if self.combined_scoring:
            states = [t.state for t in previous_thoughts]
            if self.scoring_function is not None:
                scores = self.scoring_function(states)
            else:
                prompt = prompter.score_prompt(states)
                responses = lm.get_response_texts(
                    lm.query(prompt, num_responses=self.num_samples)
                )
                scores = parser.parse_score_answer(states, responses)
            for thought, score in zip(previous_thoughts, scores):
                new_thought = Thought.from_thought(thought)
                new_thought.score = score
                self.thoughts.append(new_thought)
        else:
            for thought in previous_thoughts:
                new_thought = Thought.from_thought(thought)
                if self.scoring_function is not None:
                    score = self.scoring_function(thought.state)
                else:
                    prompt = prompter.score_prompt([thought.state])
                    responses = lm.get_response_texts(
                        lm.query(prompt, num_responses=self.num_samples)
                    )
                    score = parser.parse_score_answer([thought.state], responses)[0]
                new_thought.score = score
                self.thoughts.append(new_thought)

        self.logger.info("Score operation %d scored %d thoughts", self.id, len(self.thoughts))


class ValidateAndImprove(Operation):
    """Validate thoughts and optionally improve invalid ones via LM retries."""

    operation_type = OperationType.validate_and_improve

    def __init__(
        self,
        num_samples: int = 1,
        improve: bool = True,
        num_tries: int = 3,
        validate_function: Callable[[Dict], bool] = None,
    ) -> None:
        super().__init__()
        self.num_samples = num_samples
        self.improve = improve
        self.num_tries = num_tries
        self.validate_function = validate_function
        self.thoughts: List[List[Thought]] = []

    def get_thoughts(self) -> List[Thought]:
        return [tl[-1] for tl in self.thoughts]

    def _execute(self, lm, prompter, parser, **kwargs) -> None:
        previous_thoughts = self.get_previous_thoughts()
        assert len(self.predecessors) > 0, "ValidateAndImprove needs at least one predecessor"

        for thought in previous_thoughts:
            thought_list = []
            current_thought = Thought.from_thought(thought)
            current_try = 0
            while True:
                if self.validate_function is not None:
                    valid = self.validate_function(current_thought.state)
                else:
                    prompt = prompter.validation_prompt(**current_thought.state)
                    responses = lm.get_response_texts(
                        lm.query(prompt, num_responses=self.num_samples)
                    )
                    valid = parser.parse_validation_answer(current_thought.state, responses)
                current_thought.valid = valid
                thought_list.append(current_thought)
                if not self.improve or current_thought.valid or current_try >= self.num_tries:
                    break
                improve_prompt = prompter.improve_prompt(**current_thought.state)
                responses = lm.get_response_texts(lm.query(improve_prompt, num_responses=1))
                state_update = parser.parse_improve_answer(current_thought.state, responses)
                current_thought = Thought({**current_thought.state, **state_update})
                current_try += 1
            self.thoughts.append(thought_list)

        self.logger.info(
            "ValidateAndImprove %d: %d valid from %d",
            self.id,
            len([tl[-1] for tl in self.thoughts if tl[-1].valid]),
            len(previous_thoughts),
        )


class Generate(Operation):
    """Generate new thoughts by prompting the LM."""

    operation_type = OperationType.generate

    def __init__(self, num_branches_prompt: int = 1, num_branches_response: int = 1) -> None:
        super().__init__()
        self.num_branches_prompt = num_branches_prompt
        self.num_branches_response = num_branches_response
        self.thoughts: List[Thought] = []

    def get_thoughts(self) -> List[Thought]:
        return self.thoughts

    def _execute(self, lm, prompter, parser, **kwargs) -> None:
        previous_thoughts = self.get_previous_thoughts()

        if len(previous_thoughts) == 0 and len(self.predecessors) > 0:
            return
        if len(previous_thoughts) == 0:
            previous_thoughts = [Thought(state=kwargs)]

        for thought in previous_thoughts:
            base_state = thought.state
            prompt = prompter.generate_prompt(self.num_branches_prompt, **base_state)
            responses = lm.get_response_texts(
                lm.query(prompt, num_responses=self.num_branches_response)
            )
            for new_state in parser.parse_generate_answer(base_state, responses):
                new_state = {**base_state, **new_state}
                self.thoughts.append(Thought(new_state))

        self.logger.info("Generate %d created %d thoughts", self.id, len(self.thoughts))


class Improve(Operation):
    """Improve existing thoughts via LM prompting."""

    operation_type = OperationType.improve

    def __init__(self) -> None:
        super().__init__()
        self.thoughts: List[Thought] = []

    def get_thoughts(self) -> List[Thought]:
        return self.thoughts

    def _execute(self, lm, prompter, parser, **kwargs) -> None:
        previous_thoughts = self.get_previous_thoughts()
        assert len(self.predecessors) > 0, "Improve needs at least one predecessor"
        for thought in previous_thoughts:
            improve_prompt = prompter.improve_prompt(**thought.state)
            responses = lm.get_response_texts(lm.query(improve_prompt, num_responses=1))
            state_update = parser.parse_improve_answer(thought.state, responses)
            self.thoughts.append(Thought({**thought.state, **state_update}))
        self.logger.info("Improve %d improved %d thoughts", self.id, len(self.thoughts))


class Aggregate(Operation):
    """Aggregate multiple thoughts into one via LM prompting."""

    operation_type = OperationType.aggregate

    def __init__(self, num_responses: int = 1) -> None:
        super().__init__()
        self.thoughts: List[Thought] = []
        self.num_responses = num_responses

    def get_thoughts(self) -> List[Thought]:
        return self.thoughts

    def _execute(self, lm, prompter, parser, **kwargs) -> None:
        assert len(self.predecessors) >= 1, "Aggregate needs at least one predecessor"
        previous_thoughts = self.get_previous_thoughts()
        if len(previous_thoughts) == 0:
            return

        base_state: Dict = {}
        for thought in sorted(previous_thoughts, key=lambda t: t.score):
            base_state = {**base_state, **thought.state}

        states = [t.state for t in previous_thoughts]
        prompt = prompter.aggregation_prompt(states)
        responses = lm.get_response_texts(
            lm.query(prompt, num_responses=self.num_responses)
        )
        parsed = parser.parse_aggregation_answer(states, responses)
        if isinstance(parsed, dict):
            parsed = [parsed]
        for new_state in parsed:
            self.thoughts.append(Thought({**base_state, **new_state}))


class KeepBestN(Operation):
    """Keep the top N thoughts ranked by score."""

    operation_type = OperationType.keep_best_n

    def __init__(self, n: int, higher_is_better: bool = True) -> None:
        super().__init__()
        assert n > 0, "KeepBestN must keep at least one thought"
        self.n = n
        self.higher_is_better = higher_is_better
        self.thoughts: List[Thought] = []

    def get_thoughts(self) -> List[Thought]:
        return self.thoughts

    def get_best_n(self) -> List[Thought]:
        previous_thoughts = self.get_previous_thoughts()
        assert all(t.scored for t in previous_thoughts), "Not all thoughts scored"
        try:
            return sorted(
                previous_thoughts, key=lambda t: t.score, reverse=self.higher_is_better
            )[: self.n]
        except Exception:
            self.logger.error("Error in KeepBestN, filtering non-float scores")
            return sorted(
                [t for t in previous_thoughts if isinstance(t.score, float)],
                key=lambda t: t.score,
                reverse=self.higher_is_better,
            )[: self.n]

    def _execute(self, lm, prompter, parser, **kwargs) -> None:
        assert len(self.predecessors) >= 1, "KeepBestN needs at least one predecessor"
        self.thoughts = [Thought.from_thought(t) for t in self.get_best_n()]
        self.logger.info("KeepBestN %d kept %d thoughts", self.id, len(self.thoughts))


class KeepValid(Operation):
    """Keep only valid (or unvalidated) thoughts."""

    operation_type = OperationType.keep_valid

    def __init__(self) -> None:
        super().__init__()
        self.thoughts: List[Thought] = []

    def get_thoughts(self) -> List[Thought]:
        return self.thoughts

    def _execute(self, lm, prompter, parser, **kwargs) -> None:
        assert len(self.predecessors) >= 1, "KeepValid needs at least one predecessor"
        self.thoughts = [
            Thought.from_thought(t)
            for t in self.get_previous_thoughts()
            if not t.validated or t.valid
        ]
        self.logger.info("KeepValid %d kept %d thoughts", self.id, len(self.thoughts))


class GroundTruth(Operation):
    """Evaluate whether thoughts correctly solve the problem."""

    operation_type = OperationType.ground_truth_evaluator

    def __init__(self, ground_truth_evaluator: Callable[[Dict], bool]) -> None:
        super().__init__()
        self.ground_truth_evaluator = ground_truth_evaluator
        self.thoughts: List[Thought] = []

    def get_thoughts(self) -> List[Thought]:
        return self.thoughts

    def _execute(self, lm, prompter, parser, **kwargs) -> None:
        assert len(self.predecessors) >= 1, "GroundTruth needs at least one predecessor"
        for thought in self.get_previous_thoughts():
            new_thought = Thought.from_thought(thought)
            try:
                new_thought.solved = self.ground_truth_evaluator(new_thought.state)
            except Exception:
                new_thought.solved = False
            self.thoughts.append(new_thought)
        self.logger.info(
            "GroundTruth %d: %d/%d solved",
            self.id,
            len([t for t in self.thoughts if t.solved]),
            len(self.thoughts),
        )


class Selector(Operation):
    """Select/transform thoughts using a custom selector function."""

    operation_type = OperationType.selector

    def __init__(self, selector: Callable[[List[Thought]], List[Thought]]) -> None:
        super().__init__()
        self.selector = selector
        self.thoughts: List[Thought] = []

    def get_thoughts(self) -> List[Thought]:
        return self.thoughts

    def _execute(self, lm, prompter, parser, **kwargs) -> None:
        previous_thoughts = self.get_previous_thoughts()
        if len(previous_thoughts) == 0:
            previous_thoughts = [Thought(kwargs)]
        self.thoughts = [
            Thought.from_thought(t) for t in self.selector(previous_thoughts)
        ]
        self.logger.info("Selector %d selected %d thoughts", self.id, len(self.thoughts))
