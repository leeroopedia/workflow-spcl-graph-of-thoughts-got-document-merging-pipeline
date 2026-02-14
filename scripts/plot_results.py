#!/usr/bin/env python3
"""
Plot results from the GoT Document Merging Pipeline.

Reads a results directory and generates a comparative boxplot of
F1 scores and total costs across reasoning approaches.

Usage:
    python scripts/plot_results.py results/chatgpt_io-cot-tot-got-got2_2024-01-01_12-00-00
    python scripts/plot_results.py --help
"""

import argparse
import logging
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.doc_merge.plot import get_plotting_data, plot_results

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "results_dir",
        type=str,
        help="Path to the results directory containing method subdirectories",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output file path for the plot (default: doc_merge_<model>_4.pdf)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="GPT-3.5",
        help="Model name for plot labeling (default: GPT-3.5)",
    )
    parser.add_argument(
        "--cost-upper",
        type=float,
        default=15.0,
        help="Upper limit for cost axis (default: 15.0)",
    )
    args = parser.parse_args()

    logger.info("Loading results from %s", args.results_dir)
    data = get_plotting_data(args.results_dir)
    logger.info("Found methods: %s", list(data.keys()))

    plot_results(
        data,
        model=args.model,
        num_ndas=4,
        display_solved=False,
        y_upper=10,
        display_left_ylabel=True,
        cost_upper=args.cost_upper,
        output_path=args.output,
    )


if __name__ == "__main__":
    main()
