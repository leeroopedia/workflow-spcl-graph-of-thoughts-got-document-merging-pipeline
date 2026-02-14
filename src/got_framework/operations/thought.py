"""
Thought state container for the Graph of Thoughts framework.

A Thought represents a single reasoning state produced by an LLM,
including the state dictionary, score, validity, and ground truth flags.
"""

from __future__ import annotations
import logging
from typing import Iterator, Dict, Optional
import itertools


class Thought:
    """Represents an LLM thought with its state, constructed by the parser."""

    _ids: Iterator[int] = itertools.count(0)

    def __init__(self, state: Optional[Dict] = None) -> None:
        self.logger: logging.Logger = logging.getLogger(self.__class__.__name__)
        self.id: int = next(Thought._ids)
        self.state: Dict = state
        self._score: float = 0.0
        self._valid: bool = False
        self._solved: bool = False
        self.scored: bool = False
        self.validated: bool = False
        self.compared_to_ground_truth: bool = False

    @staticmethod
    def from_thought(thought: Thought) -> Thought:
        """Create a new Thought cloned from an existing one."""
        new_thought = Thought(thought.state)
        new_thought.score = thought.score
        new_thought.valid = thought.valid
        new_thought.solved = thought.solved
        new_thought.scored = thought.scored
        new_thought.validated = thought.validated
        new_thought.compared_to_ground_truth = thought.compared_to_ground_truth
        return new_thought

    @property
    def valid(self) -> bool:
        return self._valid

    @valid.setter
    def valid(self, valid: bool) -> None:
        self.validated = True
        self._valid = valid

    @property
    def score(self) -> float:
        return self._score

    @score.setter
    def score(self, new_score: float) -> None:
        self.scored = True
        self._score = new_score

    @property
    def solved(self) -> bool:
        return self._solved

    @solved.setter
    def solved(self, solved: bool) -> None:
        self.compared_to_ground_truth = True
        self._solved = solved
