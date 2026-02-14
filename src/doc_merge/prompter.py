"""
Document merge prompter — generates all LM prompts for the NDA merging task.

Handles merge prompts (IO, CoT, ToT, GoT), scoring prompts that request
LLM-evaluated redundancy and retention ratings, and aggregation prompts
for combining multiple merge candidates.
"""

import logging
from typing import Dict, List, Set

from src.got_framework.prompter import Prompter

logger = logging.getLogger(__name__)


class DocMergePrompter(Prompter):
    """Generates prompts for the document merging pipeline."""

    # ----- Merge prompts -----
    merge_doc_prompt_start = (
        "Merge the following {num} NDA documents <Doc1> - <Doc{num}> into a "
        "single NDA, maximizing retained information and minimizing redundancy. "
        "Output only the created NDA between the tags <Merged> and </Merged>, "
        "without any additional text.\n"
        "Here are NDAs <Doc1> - <Doc{num}>\n"
    )

    merge_doc_prompt_block = "\n<Doc{num}>\n{document}\n</Doc{num}>\n"

    merge_doc_prompt_cot_start = (
        "Merge the following {num} NDA documents <Doc1> - <Doc{num}> into a "
        "single NDA, maximizing retained information and minimizing redundancy.\n"
        "You can generate any intermediate thoughts and documents you want, but "
        "the final output should be the merged NDA, placed between the two tags "
        "<Merged> and </Merged>.\n"
        "For instance you might want to follow this approach:\n"
        "1. Split each NDA into their logical subparts.\n"
        "2. Merge the subparts of the {num} NDAs.\n"
        "3. Combine the merged subparts into a single NDA.\n"
        "4. Place the merged NDA between the tags <Merged> and </Merged>.\n\n"
        "Here are NDAs <Doc1> - <Doc{num}>:\n"
    )

    # ----- Improve prompts -----
    improve_summary_prompt_start = (
        "The following NDA <S> merges initial NDAs <Doc1> - <Doc{num}>.\n"
        "Please improve the summary NDA <S> by adding more information and "
        "removing redundancy. Output only the improved NDA, placed between "
        "the two tags <Merged> and </Merged>, without any additional text.\n\n"
        "Here are NDAs <Doc1> - <Doc{num}>:\n"
    )

    improve_summary_prompt_block = "\n<Doc{num}>\n{document}\n</Doc{num}>\n"

    improve_summary_prompt_end = (
        "\nHere is the summary NDA <S>:\n<S>\n{summary}\n</S>\n"
    )

    # ----- Scoring prompts -----
    score_prompt_base = (
        "The following NDA <S> merges NDAs <Doc1> - <Doc{num}>.\n"
        "Please score the merged NDA <S> in terms of how much redundant "
        "information is contained, independent of the original NDAs, as well as "
        "how much information is retained from the original NDAs.\n"
        "A score of 10 for redundancy implies that absolutely no information is "
        "redundant, while a score of 0 implies that at least half of the "
        "information is redundant (so everything is at least mentioned twice).\n"
        "A score of 10 for retained information implies that all information from "
        "the original NDAs is retained, while a score of 0 implies that no "
        "information is retained.\n"
        "You may provide reasoning for your scoring, but the final score for "
        "redundancy should be between the tags <Redundancy> and </Redundancy>, "
        "and the final score for retained information should be between the tags "
        "<Retained> and </Retained>, without any additional text within any of "
        "those tags.\n\n"
        "Here are NDAs <Doc1> - <Doc{num}>:\n"
    )

    score_prompt_block = "\n<Doc{num}>\n{document}\n</Doc{num}>\n"

    score_prompt_end = "\nHere is the summary NDA <S>:\n<S>\n{summary}\n</S>\n"

    # ----- Full aggregation prompts -----
    aggregate_full_prompt_base = (
        "The following NDAs <S1> - <S{num_ndas_summary}> each merge the initial "
        "NDAs <Doc1> - <Doc{num_ndas}>.\nCombine the merged NDAs <S1> - "
        "<S{num_ndas_summary}> into a new one, maximizing their advantages and "
        "overall information retention, while minimizing redundancy.\n"
        "Output only the new NDA between the tags <Merged> and </Merged>, "
        "without any additional text.\n\n"
        "Here are the original NDAs <Doc1> - <Doc{num_ndas}>:\n"
    )

    aggregate_full_prompt_block1 = "\n<Doc{num}>\n{document}\n</Doc{num}>\n"

    aggregate_full_prompt_mid = (
        "\nHere are the summary NDAs <S1> - <S{num_ndas_summary}>:\n"
    )

    aggregate_full_prompt_block2 = "\n<S{num}>\n{summary}\n</S{num}>\n"

    # ----- Sub-part aggregation prompts -----
    aggregate_sub_prompt_base = (
        "The following NDAs <S1> - <S{num_ndas}> are summaries of some other NDAs.\n"
        "Combine them into a new one, make sure to maximize their advantages and "
        "overall information retention, while minimizing redundancy.\n"
        "Output only the new NDA between the tags <Merged> and </Merged>, "
        "without any additional text.\n\n"
        "Here are NDAs <S1> - <S{num_ndas}>:\n"
    )

    aggregate_sub_prompt_generate = "\nNDA <S{num}>:\n{nda}\n</S{num}>\n"

    # ---- Interface methods ----

    def aggregation_prompt(self, state_dicts: List[Dict], **kwargs) -> str:
        if len(state_dicts[0]["parts"]) > 0 and len(state_dicts[0]["parts"]) < len(
            state_dicts[0]["documents"]
        ):
            # Sub-part aggregation
            prompt = self.aggregate_sub_prompt_base.format(num_ndas=len(state_dicts))
            for i, sd in enumerate(state_dicts):
                prompt += self.aggregate_sub_prompt_generate.format(
                    nda=sd["current"], num=i + 1
                )
            return prompt
        else:
            # Full NDA aggregation
            prompt = self.aggregate_full_prompt_base.format(
                num_ndas=len(state_dicts[0]["documents"]),
                num_ndas_summary=len(state_dicts),
            )
            for i, doc in enumerate(state_dicts[0]["documents"]):
                prompt += self.aggregate_full_prompt_block1.format(document=doc, num=i + 1)
            prompt += self.aggregate_full_prompt_mid.format(
                num_ndas_summary=len(state_dicts)
            )
            for i, sd in enumerate(state_dicts):
                prompt += self.aggregate_full_prompt_block2.format(
                    summary=sd["current"], num=i + 1
                )
            return prompt

    def generate_prompt(
        self,
        num_branches: int,
        documents: List[str],
        method: str,
        parts: Set[str],
        current: str,
        **kwargs,
    ) -> str:
        prompt = ""
        if method.startswith("io") or method.startswith("cot"):
            if method.startswith("io"):
                prompt += self.merge_doc_prompt_start.format(num=len(documents))
            else:
                prompt += self.merge_doc_prompt_cot_start.format(num=len(documents))
            for i, doc in enumerate(documents):
                prompt += self.merge_doc_prompt_block.format(document=doc, num=i + 1)
            return prompt
        elif method.startswith("tot"):
            if current is None or current == "":
                prompt += self.merge_doc_prompt_start.format(num=len(documents))
                for i, doc in enumerate(documents):
                    prompt += self.merge_doc_prompt_block.format(document=doc, num=i + 1)
                return prompt
            else:
                prompt += self.improve_summary_prompt_start.format(num=len(documents))
                for i, doc in enumerate(documents):
                    prompt += self.improve_summary_prompt_block.format(
                        document=doc, num=i + 1
                    )
                prompt += self.improve_summary_prompt_end.format(summary=current)
                return prompt
        elif method.startswith("got"):
            parts_list = (
                sorted(list(parts)) if len(parts) > 0 else list(range(len(documents)))
            )
            if current is None or current == "":
                prompt += self.merge_doc_prompt_start.format(num=len(parts_list))
                for i, part in enumerate(sorted(list(parts_list))):
                    prompt += self.merge_doc_prompt_block.format(
                        document=documents[part], num=i + 1
                    )
                return prompt
            else:
                prompt += self.improve_summary_prompt_start.format(num=len(parts_list))
                for i, part in enumerate(sorted(list(parts_list))):
                    prompt += self.improve_summary_prompt_block.format(
                        document=documents[part], num=i + 1
                    )
                prompt += self.improve_summary_prompt_end.format(summary=current)
                return prompt
        else:
            raise ValueError(f"Unknown method: {method}")

    def score_prompt(self, state_dicts: List[Dict], **kwargs) -> str:
        if len(state_dicts) > 1:
            raise NotImplementedError("Combined scoring not implemented for doc merge.")
        parts = (
            [
                state_dicts[0]["documents"][p]
                for p in sorted(list(state_dicts[0]["parts"]))
            ]
            if len(state_dicts[0]["parts"]) > 0
            else state_dicts[0]["documents"]
        )
        prompt = self.score_prompt_base.format(num=len(parts))
        for i, part in enumerate(parts):
            prompt += self.score_prompt_block.format(document=part, num=i + 1)
        prompt += self.score_prompt_end.format(summary=state_dicts[0]["current"])
        return prompt

    def improve_prompt(self, **kwargs) -> str:
        # Not used in the document merge pipeline
        pass

    def validation_prompt(self, **kwargs) -> str:
        # Not used in the document merge pipeline
        pass
