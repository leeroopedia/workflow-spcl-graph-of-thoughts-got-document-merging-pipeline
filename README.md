# GoT Document Merging Pipeline

> Merge multiple NDA documents into one consolidated agreement using Graph of Thoughts reasoning with LLM-based quality scoring.

## Overview

### What is this?

This pipeline uses the **Graph of Thoughts (GoT)** framework to merge multiple Non-Disclosure Agreement (NDA) documents into a single consolidated NDA. Instead of asking an LLM to merge documents in one shot, it structures the reasoning process as a directed acyclic graph (DAG) of operations — generating multiple merge candidates, scoring them for information retention and redundancy, selecting the best, and iteratively refining the result.

### Why use this?

Merging legal documents is a nuanced task where a single LLM call often produces suboptimal results — either losing important clauses or introducing redundancy. This pipeline addresses that by:

- **Generating multiple candidates** and selecting the best ones via LLM-evaluated scoring
- **Iteratively refining** through aggregation and improvement rounds
- **Comparing reasoning strategies** (IO, CoT, ToT, GoT, GoT2) to find the best approach for your use case

Without this pipeline, you would need to manually prompt an LLM multiple times, evaluate outputs by hand, and iterate — a tedious and inconsistent process.

### When to use this?

Use this pipeline when you need to:

- Merge multiple documents covering overlapping topics into a single comprehensive document
- Evaluate document quality subjectively (information coverage vs. redundancy) rather than against a fixed ground truth
- Compare how different LLM reasoning topologies affect generation quality
- Benchmark GoT against simpler approaches (IO, CoT, ToT) on creative generation tasks

**Example use cases:**
- Consolidating multiple NDA templates into a master NDA
- Merging overlapping policy documents, contracts, or legal agreements
- Benchmarking LLM reasoning strategies on document synthesis tasks

---

## Quick Start

### Prerequisites

- Python 3.10+
- An OpenAI API key (GPT-3.5-turbo or GPT-4)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-spcl-graph-of-thoughts-got-document-merging-pipeline.git
cd workflow-spcl-graph-of-thoughts-got-document-merging-pipeline
pip install -r requirements.txt
```

### Configuration

1. Add your OpenAI API key to `config/lm_config.json`:

```json
{
    "chatgpt": {
        "model_id": "gpt-3.5-turbo",
        "api_key": "sk-your-key-here",
        ...
    }
}
```

Or set the `OPENAI_API_KEY` environment variable (takes precedence over config):

```bash
export OPENAI_API_KEY="sk-your-key-here"
```

2. Place your documents CSV in `data/documents.csv`. The CSV should have columns: `id, description, doc1, doc2, doc3, doc4`.

### Basic Usage

```bash
# Run all five approaches on all samples with a $30 budget
python scripts/run_pipeline.py

# Run only GoT and GoT2 on samples 0-4 with GPT-4
python scripts/run_pipeline.py --methods got got2 --samples 0 1 2 3 4 --model chatgpt4

# Plot results after a run
python scripts/plot_results.py results/<run-folder-name>
```

---

## Project Structure

```
workflow-spcl-graph-of-thoughts-got-document-merging-pipeline/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── lm_config.json              # LM configuration (model, costs, tokens)
├── data/
│   └── .gitkeep                     # Place documents.csv here
├── scripts/
│   ├── run_pipeline.py              # Main entry point for the benchmark
│   └── plot_results.py              # Generate comparison plots
├── src/
│   ├── __init__.py
│   ├── got_framework/               # Core GoT framework (domain-agnostic)
│   │   ├── __init__.py
│   │   ├── controller.py            # Execution engine (BFS over operation DAG)
│   │   ├── prompter.py              # Abstract prompter interface
│   │   ├── parser.py                # Abstract parser interface
│   │   ├── operations/
│   │   │   ├── __init__.py
│   │   │   ├── thought.py           # Thought state container
│   │   │   ├── graph_of_operations.py  # DAG builder
│   │   │   └── operations.py        # All 9 operation types
│   │   └── language_models/
│   │       ├── __init__.py
│   │       ├── abstract_language_model.py  # LM interface
│   │       └── chatgpt.py           # OpenAI ChatGPT integration
│   └── doc_merge/                   # Document merging domain logic
│       ├── __init__.py
│       ├── prompter.py              # NDA merge/score/aggregate prompts
│       ├── parser.py                # Extract merged docs, parse F1 scores
│       ├── graphs.py                # 5 graph topologies (IO/CoT/ToT/GoT/GoT2)
│       ├── pipeline.py              # Benchmark orchestration
│       └── plot.py                  # Result visualization
└── tests/
    ├── __init__.py
    ├── test_graphs.py               # Graph topology structure tests
    └── test_parser.py               # Parser extraction tests
```

**Why this structure?** The repository separates the **domain-agnostic GoT framework** (`src/got_framework/`) from the **document merging application** (`src/doc_merge/`). This mirrors the original [spcl/graph-of-thoughts](https://github.com/spcl/graph-of-thoughts) architecture and makes it straightforward to adapt the framework for other tasks (sorting, keyword counting, etc.) by adding a new domain module alongside `doc_merge/`.

---

## Configuration

### Language Model Config (`config/lm_config.json`)

| Parameter | Description | Default |
|-----------|-------------|---------|
| `model_id` | OpenAI model identifier | `gpt-3.5-turbo` |
| `prompt_token_cost` | Cost per 1K prompt tokens ($) | `0.0015` |
| `response_token_cost` | Cost per 1K response tokens ($) | `0.002` |
| `temperature` | Sampling temperature | `1.0` |
| `max_tokens` | Maximum tokens per response | `1536` |
| `api_key` | OpenAI API key (or use `OPENAI_API_KEY` env var) | `""` |

### Pipeline Arguments

| Argument | Description | Default |
|----------|-------------|---------|
| `--methods` | Reasoning approaches to run | All five |
| `--model` | LM config key | `chatgpt` |
| `--budget` | Max spend in dollars | `30.0` |
| `--samples` | Sample indices to evaluate | All |
| `--config` | Path to LM config | `config/lm_config.json` |
| `--data` | Path to documents CSV | `data/documents.csv` |
| `--output-dir` | Results output directory | `results` |

---

## Detailed Usage

### Step-by-Step Guide

1. **Prepare your data**: Create a CSV file with columns `id, description, doc1, doc2, doc3, doc4` where each row contains four NDA documents to merge. Place it at `data/documents.csv`.

2. **Configure the LM**: Edit `config/lm_config.json` with your API key and preferred model settings.

3. **Run the pipeline**:
   ```bash
   python scripts/run_pipeline.py --methods got got2 --budget 10 --samples 0 1 2
   ```

4. **Inspect results**: Each run creates a timestamped folder in `results/` containing:
   - `config.json` — run parameters
   - `log.log` — detailed execution log
   - `<method>/<sample_id>.json` — per-sample operation graph with scores and merged text

5. **Generate plots**:
   ```bash
   python scripts/plot_results.py results/<run-folder>
   ```

### Reasoning Approaches

| Method | Strategy | Graph Topology |
|--------|----------|---------------|
| **IO** | Single-shot merge | Generate(1) → Score(3) |
| **CoT** | Chain-of-thought merge | Generate(1) → Score(3) |
| **ToT** | Tree-of-thought with 3 refinement rounds | Generate(10) → Score → KeepBest(1) × 3 |
| **GoT** | Full merge with generate-aggregate-refine | Generate(5) → Score → KeepBest(3) → Aggregate(5) → Score → KeepBest(1) → Generate(10) → Score → KeepBest(1) |
| **GoT2** | Pairwise partial merge with hierarchical aggregation | Pairwise: Selector → Generate(5) → Score → KeepBest(1), then hierarchical Aggregate → Score → KeepBest → Generate → Score → KeepBest |

### Scoring

Quality is measured by an **LLM-evaluated F1 score** combining:
- **Redundancy** (0-10): How much repeated information exists in the merged document
- **Retention** (0-10): How much information from the source documents is preserved

The F1 score is: `2 * redundancy * retention / (redundancy + retention)`

Each Score operation queries the LLM 3 times and averages the ratings.

---

## Development

### Running Tests

```bash
python -m pytest tests/ -v
```

Or run directly:

```bash
python tests/test_graphs.py
python tests/test_parser.py
```

---

## References

- [Graph of Thoughts: Solving Elaborate Problems with Large Language Models](https://arxiv.org/pdf/2308.09687.pdf) — Besta et al., 2023
- [spcl/graph-of-thoughts](https://github.com/spcl/graph-of-thoughts) — Original reference implementation by ETH Zurich SPCL

---

## License

This project is based on the [Graph of Thoughts](https://github.com/spcl/graph-of-thoughts) framework by ETH Zurich, licensed under a BSD-style license.
