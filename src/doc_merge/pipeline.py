"""
Pipeline runner — orchestrates the full document merging benchmark.

Iterates over data samples and reasoning approaches, executes each
through the GoT Controller, and saves per-sample JSON results.
"""

import os
import csv
import json
import logging
import datetime
from typing import List, Callable

from src.got_framework.operations import GraphOfOperations
from src.got_framework.controller import Controller
from src.got_framework.language_models.chatgpt import ChatGPT
from src.doc_merge.prompter import DocMergePrompter
from src.doc_merge.parser import DocMergeParser

logger = logging.getLogger(__name__)


def run(
    data_ids: List[int],
    methods: List[Callable[[], GraphOfOperations]],
    budget: float,
    lm_name: str,
    data_path: str = None,
    config_path: str = None,
    output_dir: str = None,
) -> float:
    """
    Run the document merging benchmark across samples and methods.

    Args:
        data_ids: Indices of samples to evaluate.
        methods: List of graph builder functions (io, cot, tot, got, got2).
        budget: Maximum LM spend in dollars.
        lm_name: Language model config key (e.g. "chatgpt", "chatgpt4").
        data_path: Path to the documents CSV file.
        config_path: Path to the LM config JSON file.
        output_dir: Base directory for results output.

    Returns:
        Total dollars spent.
    """
    orig_budget = budget

    # Resolve paths
    if data_path is None:
        data_path = os.path.join(os.path.dirname(__file__), "..", "..", "data", "documents.csv")
    if config_path is None:
        config_path = os.path.join(
            os.path.dirname(__file__), "..", "..", "config", "lm_config.json"
        )
    if output_dir is None:
        output_dir = os.path.join(os.path.dirname(__file__), "..", "..", "results")

    # Load data
    data = []
    with open(data_path, "r", encoding="utf8") as f:
        reader = csv.reader(f)
        next(reader)  # skip header
        for row in reader:
            row[0] = int(row[0])
            data.append(row)

    if data_ids is None or len(data_ids) == 0:
        data_ids = list(range(len(data)))
    selected_data = [data[i] for i in data_ids]

    # Create results directory
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    extra_info = f"{lm_name}_{'-'.join([m.__name__ for m in methods])}"
    folder_name = f"{extra_info}_{timestamp}"
    results_folder = os.path.join(output_dir, folder_name)
    os.makedirs(results_folder)

    # Save run config
    config = {
        "data": selected_data,
        "methods": [m.__name__ for m in methods],
        "lm": lm_name,
        "budget": budget,
    }
    with open(os.path.join(results_folder, "config.json"), "w") as f:
        json.dump(config, f)

    logging.basicConfig(
        filename=os.path.join(results_folder, "log.log"),
        filemode="w",
        format="%(name)s - %(levelname)s - %(message)s",
        level=logging.DEBUG,
    )

    for method in methods:
        os.makedirs(os.path.join(results_folder, method.__name__))

    # Run all samples x methods
    for sample in selected_data:
        logger.info("Running data %s: %s", sample[0], sample[1])
        if budget <= 0.0:
            logger.error("Budget depleted, stopping. Data %s not run.", sample[0])
            break
        for method in methods:
            logger.info("Running method %s", method.__name__)
            logger.info("Budget left: $%.4f", budget)
            if budget <= 0.0:
                logger.error("Budget depleted. Method %s not run.", method.__name__)
                break

            lm = ChatGPT(config_path, model_name=lm_name, cache=True)
            operations_graph = method()
            executor = Controller(
                lm,
                operations_graph,
                DocMergePrompter(),
                DocMergeParser(),
                {
                    "documents": [sample[2], sample[3], sample[4], sample[5]],
                    "parts": set(),
                    "current": "",
                    "method": method.__name__,
                },
            )
            try:
                executor.run()
            except Exception as e:
                logger.error("Exception: %s", e)

            path = os.path.join(results_folder, method.__name__, f"{sample[0]}.json")

            # Convert sets to lists for JSON serialization
            for operation in operations_graph.operations:
                for thought in operation.get_thoughts():
                    if isinstance(thought.state.get("parts"), set):
                        thought.state["parts"] = list(thought.state["parts"])

            executor.output_graph(path)
            budget -= lm.cost

    return orig_budget - budget
