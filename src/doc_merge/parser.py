"""
Document merge parser — extracts structured data from LM responses.

Handles extraction of merged documents from ``<Merged>`` tags and
parsing of redundancy/retention scores from ``<Redundancy>``/``<Retained>``
tags, combining them into an F1 metric.
"""

import re
import logging
from statistics import fmean
from typing import Dict, List, Union

from src.got_framework.parser import Parser

logger = logging.getLogger(__name__)


class DocMergeParser(Parser):
    """Parses LM responses for the document merging pipeline."""

    def __init__(self) -> None:
        self.cache: dict = {}

    def strip_answer_helper(self, text: str, tag: str = "") -> str:
        """Remove XML-style tags from the text, extracting the inner content."""
        text = text.strip()
        if "Output:" in text:
            text = text[text.index("Output:") + len("Output:") :].strip()
        if tag != "":
            start = text.rfind(f"<{tag}>")
            end = text.rfind(f"</{tag}>")
            if start != -1 and end != -1:
                text = text[start + len(f"<{tag}>") : end].strip()
            elif start != -1:
                logger.warning(
                    "Only found start tag <%s> in answer. Returning everything after it.", tag
                )
                text = text[start + len(f"<{tag}>") :].strip()
            elif end != -1:
                logger.warning(
                    "Only found end tag </%s> in answer. Returning everything before it.", tag
                )
                text = text[:end].strip()
            else:
                logger.warning("Could not find tag <%s> in answer. Returning full text.", tag)
        return text

    def parse_aggregation_answer(
        self, states: List[Dict], texts: List[str]
    ) -> Union[Dict, List[Dict]]:
        new_states = []
        for text in texts:
            if len(states[0]["parts"]) < len(states[0]["documents"]):
                # Sub-part aggregation
                text = self.strip_answer_helper(text, "Merged")
                new_state = states[0].copy()
                new_state["current"] = text
                new_state["parts"] = set()
                for state in states:
                    new_state["parts"] = new_state["parts"] | state["parts"]
                new_states.append(new_state)
            else:
                # Full NDA aggregation
                text = self.strip_answer_helper(text, "Merged")
                new_state = states[0].copy()
                new_state["current"] = text
                new_states.append(new_state)
        return new_states

    def parse_generate_answer(self, state: Dict, texts: List[str]) -> List[Dict]:
        new_states = []
        for text in texts:
            text = self.strip_answer_helper(text, "Merged")
            new_state = state.copy()
            new_state["current"] = text
            new_states.append(new_state)
        return new_states

    def parse_score_answer(self, states: List[Dict], texts: List[str]) -> List[float]:
        """Parse redundancy and retention scores, combine into F1."""
        assert len(states) == 1, "Only one state is allowed for scoring."
        redundancy_scores: List[float] = []
        retain_scores: List[float] = []

        for text in texts:
            # Parse redundancy
            answer = self.strip_answer_helper(text, "Redundancy")
            res = re.findall(r"\d+\.?\d*", answer)
            if len(res) == 1:
                redundancy_scores.append(float(res[0]))
            elif len(res) > 1:
                logger.warning("Multiple redundancy scores found; using last one.")
                redundancy_scores.append(float(res[-1]))
            else:
                logger.warning("No redundancy score found; ignoring this answer.")

            # Parse retention
            answer = self.strip_answer_helper(text, "Retained")
            res = re.findall(r"\d+\.?\d*", answer)
            if len(res) == 1:
                retain_scores.append(float(res[0]))
            elif len(res) > 1:
                logger.warning("Multiple retained scores found; using last one.")
                retain_scores.append(float(res[-1]))
            else:
                logger.warning("No retained score found; ignoring this answer.")

        if len(redundancy_scores) == 0 or len(retain_scores) == 0:
            logger.warning("No valid scores found. Returning 0.0.")
            return [0.0]

        mean_redundancy = fmean(redundancy_scores)
        mean_retain = fmean(retain_scores)
        if mean_redundancy + mean_retain == 0:
            return [0.0]
        f1 = 2 * mean_redundancy * mean_retain / (mean_redundancy + mean_retain)
        return [f1]

    def parse_improve_answer(self, state: Dict, texts: List[str]) -> Dict:
        # Not used in the document merge pipeline
        pass

    def parse_validation_answer(self, state: Dict, texts: List[str]) -> bool:
        # Not used in the document merge pipeline
        pass
