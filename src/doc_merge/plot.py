"""
Visualization utilities for document merging results.

Generates comparative boxplots of F1 scores and total costs
across reasoning approaches (IO, CoT, ToT, GoT, GoT2).
"""

import json
import os
from typing import Dict, List, Optional

import matplotlib.pyplot as plt


def get_complete_results(base_directory: str) -> Dict:
    """Load all JSON result files from a results directory."""
    results_complete: Dict = {}
    for folder_name in os.listdir(base_directory):
        folder_path = os.path.join(base_directory, folder_name)
        if os.path.isdir(folder_path):
            results_complete[folder_name] = []
            for file_name in os.listdir(folder_path):
                if file_name.endswith(".json"):
                    file_path = os.path.join(folder_path, file_name)
                    with open(file_path, "r") as f:
                        data = json.load(f)
                        results_complete[folder_name].append(
                            {"key": int(file_name.split(".")[0]), "data": data}
                        )
            results_complete[folder_name] = sorted(
                results_complete[folder_name], key=lambda x: x["key"]
            )
    return results_complete


def get_final_scores(results_complete: Dict) -> Dict:
    """Extract final scores and cost from complete results."""
    scores: Dict = {}
    for method in results_complete:
        scores[method] = []
        for result in results_complete[method]:
            score = 0.0
            solved = False
            cost = 1.0
            prompt_tokens = 0
            completion_tokens = 0
            for op in reversed(result["data"]):
                if "cost" in op:
                    cost = op["cost"]
                    prompt_tokens = op["prompt_tokens"]
                    completion_tokens = op["completion_tokens"]
                if "operation" in op and op["operation"] == "score":
                    try:
                        score = max(op["scores"])
                        break
                    except Exception:
                        continue
            scores[method].append(
                [result["key"], score, solved, prompt_tokens, completion_tokens, cost]
            )
        scores[method] = sorted(scores[method], key=lambda x: x[0])
    return scores


def get_plotting_data(base_directory: str) -> Dict:
    """Prepare plotting data from a results directory."""
    results_complete = get_complete_results(base_directory)
    scores = get_final_scores(results_complete)
    return {
        method: {
            "scores": [x[1] for x in scores[method]],
            "solved": sum(1 for x in scores[method] if x[2]),
            "costs": [x[5] for x in scores[method]],
        }
        for method in scores
    }


def plot_results(
    results: Dict,
    methods_order: Optional[List[str]] = None,
    model: str = "GPT-3.5",
    num_ndas: int = 4,
    y_lower: float = 0,
    y_upper: float = 10,
    cost_upper: float = 1.8,
    display_solved: bool = True,
    annotation_offset: float = 1,
    display_left_ylabel: bool = False,
    display_right_ylabel: bool = False,
    output_path: Optional[str] = None,
) -> None:
    """Generate a comparative boxplot of scores and costs across methods."""
    if methods_order is None:
        methods_order = ["io", "cot", "tot", "got", "got2"]
    methods_order = [m for m in methods_order if m in results]
    scores_ordered = [results[m]["scores"] for m in methods_order]
    total_costs = [sum(results[m]["costs"]) for m in methods_order]

    fig, ax = plt.subplots(dpi=150, figsize=(3.75, 5))
    positions = range(1, len(methods_order) + 1)
    ax.boxplot(scores_ordered, positions=positions)

    fig_fontsize = 12
    labels = ["IO", "CoT", "ToT", "GoT", "GoT2"]
    ax.set_xticks(range(1, len(methods_order) + 1))
    ax.set_xticklabels(labels[: len(methods_order)])
    ax.set_ylim(y_lower, 12 if display_solved else 9.75)
    plt.yticks(fontsize=fig_fontsize)

    if display_left_ylabel:
        ax.set_ylabel("Score (out of 10); the higher the better", fontsize=fig_fontsize)

    ax2 = ax.twinx()
    ax2.bar(positions, total_costs, alpha=0.5, color="blue", label="Total Cost ($)")
    ax2.yaxis.set_tick_params(colors="#1919ff", labelsize=fig_fontsize)
    ax2.set_ylim(0, cost_upper)
    number_of_ticks = len(ax.get_yticks())
    tick_interval = cost_upper / number_of_ticks
    ax2.set_yticks([tick_interval * i for i in range(number_of_ticks)])

    if display_right_ylabel:
        ax2.set_ylabel(
            "Total Cost ($); the lower the better",
            color="#1919ff",
            fontsize=fig_fontsize,
        )

    if display_solved:
        annotation_height = y_upper + annotation_offset
        for count, method in enumerate(methods_order, 1):
            solved = results[method]["solved"]
            ax.text(count, annotation_height, f"Solved: {solved}", ha="center", va="bottom")

    model_clean = model.replace(".", "").replace("-", "").lower()
    if output_path is None:
        output_path = f"doc_merge_{model_clean}_{num_ndas}.pdf"
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Plot saved to {output_path}")
