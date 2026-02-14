"""
Abstract Prompter interface for the GoT framework.

Every problem domain must implement a concrete Prompter that knows how
to turn thought states into natural-language prompts for the LM.
"""

from __future__ import annotations
from abc import ABC, abstractmethod
from typing import Dict, List


class Prompter(ABC):
    """Abstract base class for all prompters."""

    @abstractmethod
    def aggregation_prompt(self, state_dicts: List[Dict], **kwargs) -> str:
        pass

    @abstractmethod
    def improve_prompt(self, **kwargs) -> str:
        pass

    @abstractmethod
    def generate_prompt(self, num_branches: int, **kwargs) -> str:
        pass

    @abstractmethod
    def validation_prompt(self, **kwargs) -> str:
        pass

    @abstractmethod
    def score_prompt(self, state_dicts: List[Dict], **kwargs) -> str:
        pass
