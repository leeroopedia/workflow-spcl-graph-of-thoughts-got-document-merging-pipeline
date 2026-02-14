"""Tests for the DocMergeParser."""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.doc_merge.parser import DocMergeParser


def test_strip_answer_helper_merged_tag():
    parser = DocMergeParser()
    text = "Some preamble <Merged>This is the merged NDA.</Merged> some trailing text"
    result = parser.strip_answer_helper(text, "Merged")
    assert result == "This is the merged NDA."


def test_strip_answer_helper_no_tag():
    parser = DocMergeParser()
    text = "No tags here, just plain text."
    result = parser.strip_answer_helper(text, "Merged")
    assert result == "No tags here, just plain text."


def test_parse_score_answer_valid():
    parser = DocMergeParser()
    states = [{"documents": ["doc1"], "parts": set(), "current": "merged"}]
    texts = [
        "Reasoning here. <Redundancy>7</Redundancy> <Retained>8</Retained>",
        "More reasoning. <Redundancy>6</Redundancy> <Retained>9</Retained>",
        "Final. <Redundancy>8</Redundancy> <Retained>7</Retained>",
    ]
    scores = parser.parse_score_answer(states, texts)
    assert len(scores) == 1
    assert scores[0] > 0


def test_parse_score_answer_empty():
    parser = DocMergeParser()
    states = [{"documents": ["doc1"], "parts": set(), "current": "merged"}]
    texts = ["No scores here at all."]
    scores = parser.parse_score_answer(states, texts)
    assert scores == [0.0]


def test_parse_generate_answer():
    parser = DocMergeParser()
    state = {"documents": ["d1", "d2"], "parts": set(), "current": "", "method": "io"}
    texts = ["<Merged>Merged doc content here.</Merged>"]
    result = parser.parse_generate_answer(state, texts)
    assert len(result) == 1
    assert result[0]["current"] == "Merged doc content here."


if __name__ == "__main__":
    test_strip_answer_helper_merged_tag()
    test_strip_answer_helper_no_tag()
    test_parse_score_answer_valid()
    test_parse_score_answer_empty()
    test_parse_generate_answer()
    print("All tests passed.")
