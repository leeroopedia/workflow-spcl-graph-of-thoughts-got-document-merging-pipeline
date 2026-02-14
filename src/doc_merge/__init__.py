"""Document merging pipeline using Graph of Thoughts."""

from src.doc_merge.prompter import DocMergePrompter
from src.doc_merge.parser import DocMergeParser
from src.doc_merge.graphs import io, cot, tot, got, got2
from src.doc_merge.pipeline import run
