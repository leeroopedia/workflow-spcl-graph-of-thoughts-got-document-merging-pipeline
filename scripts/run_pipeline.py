#!/usr/bin/env python3
"""
Run the GoT Document Merging Pipeline.

Executes document merging across selected samples and reasoning approaches,
outputting per-sample JSON results and cost tracking.

Usage:
    python scripts/run_pipeline.py --config config/lm_config.json
    python scripts/run_pipeline.py --methods got got2 --budget 10 --samples 0 1 2
    python scripts/run_pipeline.py --help
"""

import argparse
import logging
import sys
import os

# Allow running from the repository root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.doc_merge.graphs import io, cot, tot, got, got2
from src.doc_merge.pipeline import run

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

METHOD_MAP = {
    "io": io,
    "cot": cot,
    "tot": tot,
    "got": got,
    "got2": got2,
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/lm_config.json",
        help="Path to the LM configuration JSON file (default: config/lm_config.json)",
    )
    parser.add_argument(
        "--data",
        type=str,
        default="data/documents.csv",
        help="Path to the documents CSV file (default: data/documents.csv)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results",
        help="Directory to write results (default: results)",
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=list(METHOD_MAP.keys()),
        default=["io", "cot", "tot", "got", "got2"],
        help="Reasoning approaches to run (default: all five)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="chatgpt",
        help="LM config key to use, e.g. 'chatgpt' or 'chatgpt4' (default: chatgpt)",
    )
    parser.add_argument(
        "--budget",
        type=float,
        default=30.0,
        help="Maximum LM spending budget in dollars (default: 30.0)",
    )
    parser.add_argument(
        "--samples",
        nargs="*",
        type=int,
        default=None,
        help="Sample indices to run. If omitted, runs all samples.",
    )
    args = parser.parse_args()

    methods = [METHOD_MAP[m] for m in args.methods]
    sample_ids = args.samples if args.samples else []

    logger.info("Starting GoT Document Merging Pipeline")
    logger.info("Methods: %s", [m.__name__ for m in methods])
    logger.info("Model: %s", args.model)
    logger.info("Budget: $%.2f", args.budget)

    spent = run(
        data_ids=sample_ids,
        methods=methods,
        budget=args.budget,
        lm_name=args.model,
        data_path=args.data,
        config_path=args.config,
        output_dir=args.output_dir,
    )

    logger.info("Pipeline complete. Spent $%.4f of $%.2f budget.", spent, args.budget)


if __name__ == "__main__":
    main()
