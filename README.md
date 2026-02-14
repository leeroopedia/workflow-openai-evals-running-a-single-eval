# Running a Single Eval with OpenAI Evals

> Execute a single language model evaluation against a registered eval task using the `oaieval` CLI workflow, step by step.

## Overview

### What is this?

This repository walks through the end-to-end process of running a single model evaluation using the [OpenAI Evals](https://github.com/openai/evals) framework. It breaks down the five key steps — environment setup, completion function selection, eval selection, execution, and result review — into documented, runnable code that mirrors the original `oaieval` CLI.

### Why use this?

The OpenAI Evals framework provides 358+ community-contributed evaluation tasks for testing LLM capabilities, but understanding how all the pieces fit together (registry, completion functions, recorders, eval classes) requires reading across many source files. This repository distills the workflow into a structured walkthrough with clear entry points and example data, so you can understand and extend the framework without digging through the full codebase.

### When to use this?

Use this workflow when you want to:

- Evaluate a specific model (e.g., gpt-3.5-turbo, gpt-4) on a single task
- Understand how the `oaieval` CLI works under the hood
- Build custom evals using the same patterns as the framework
- Analyze eval results from JSONL log files

**Example use cases:**

- Test whether gpt-4o-mini can do basic arithmetic by running the `test-match` eval
- Evaluate a model on a custom dataset before deploying to production
- Compare accuracy between different models on the same eval task

---

## Quick Start

### Prerequisites

- Python 3.9+
- An OpenAI API key (for running against real models)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-openai-evals-running-a-single-eval.git
cd workflow-openai-evals-running-a-single-eval
pip install -r requirements.txt
```

### Basic Usage

```bash
# Set your API key
export OPENAI_API_KEY="sk-..."

# Run the example eval against gpt-3.5-turbo
python scripts/run_eval.py gpt-3.5-turbo test-match \
    --registry_path examples/registry \
    --max_samples 5

# Dry run (no API calls, uses dummy responses)
python scripts/run_eval.py dummy test-match \
    --registry_path examples/registry \
    --dry_run
```

---

## Project Structure

```
workflow-openai-evals-running-a-single-eval/
├── README.md
├── requirements.txt
├── config/
│   └── default.yaml              # Default configuration parameters
├── src/
│   ├── registry/
│   │   └── registry.py           # YAML-driven registry for evals and completion fns
│   ├── completion_fns/
│   │   ├── protocol.py           # CompletionFn protocol and CompletionResult ABC
│   │   └── openai_fn.py          # OpenAI chat completion implementation
│   ├── evaluation/
│   │   ├── eval_base.py          # Eval base class with parallel sample execution
│   │   └── match_eval.py         # Exact match eval (simplest built-in eval type)
│   ├── recording/
│   │   └── recorder.py           # Event recording (local JSONL, dummy for dry runs)
│   └── utils/
│       ├── config.py             # Config loading and merging
│       ├── data_loader.py        # JSONL/JSON data loading utilities
│       └── metrics.py            # Accuracy, precision, recall, F-score
├── scripts/
│   ├── run_eval.py               # Main entry point — runs a single eval
│   ├── analyze_results.py        # Parse and display JSONL log files
│   └── list_evals.py             # List available evals from registry
├── examples/
│   ├── data/
│   │   └── test_match.jsonl      # Sample evaluation dataset
│   └── registry/
│       └── evals/
│           └── test.yaml         # Example eval registry entries
└── .gitignore
```

**Why this structure?** The layout mirrors the architecture of the OpenAI Evals framework itself (registry, completion functions, eval classes, recorders), making it straightforward to map each module back to the corresponding source file in `openai/evals`. The `scripts/` directory provides clear entry points, while `examples/` includes working data and registry files for immediate use.

---

## Configuration

### Config File

The `config/default.yaml` file defines default parameters:

```yaml
completion_fn:
  name: "gpt-3.5-turbo"
eval:
  name: "test-match"
execution:
  max_samples: null    # null = all samples
  seed: 20220722
  threads: 10
```

### Key Parameters

| Parameter | CLI Flag | Description | Default |
|-----------|----------|-------------|---------|
| Completion fn | `completion_fn` (positional) | Model name or registry key | — |
| Eval name | `eval` (positional) | Registered eval task name | — |
| Max samples | `--max_samples` | Limit number of samples | All |
| Seed | `--seed` | Random seed for reproducibility | `20220722` |
| Record path | `--record_path` | Output JSONL log path | Auto-generated |
| Registry path | `--registry_path` | Custom registry directory | None |
| Extra params | `--extra_eval_params` | Override eval params (`key=val,...`) | None |
| Dry run | `--dry_run` | Skip API calls | `false` |

### Environment Variables

| Variable | Description |
|----------|-------------|
| `OPENAI_API_KEY` | OpenAI API key for model access |
| `EVALS_THREADS` | Number of parallel threads (default: 10) |
| `EVALS_SEQUENTIAL` | Set to `1` for sequential execution |

---

## Detailed Usage

### Step-by-Step Guide

The workflow follows five steps, matching the `oaieval` CLI:

#### Step 1: Environment Setup

Ensure Python 3.9+ and install dependencies. Set the `OPENAI_API_KEY` environment variable.

```bash
pip install -r requirements.txt
export OPENAI_API_KEY="sk-your-key-here"
```

#### Step 2: Identify the Completion Function

The first positional argument to `run_eval.py` specifies the model. Chat models like `gpt-3.5-turbo` and `gpt-4` are automatically wrapped in `OpenAIChatCompletionFn`. Use `dummy` for testing without API calls.

```bash
# OpenAI chat model
python scripts/run_eval.py gpt-4o-mini test-match --registry_path examples/registry

# Dummy (no API calls)
python scripts/run_eval.py dummy test-match --registry_path examples/registry --dry_run
```

#### Step 3: Select the Eval

The second positional argument is the eval name, resolved through the YAML registry. Eval names support aliases (e.g., `test-match` resolves to `test-match.dev.match-v1`).

```bash
# List available evals
python scripts/list_evals.py --registry_path examples/registry

# Show details for an eval
python scripts/list_evals.py --registry_path examples/registry --eval test-match
```

#### Step 4: Execute the Eval

The script instantiates the eval class, loads samples from the dataset, and runs them in parallel. Each sample is sent to the completion function, and the result is compared to the expected answer.

```bash
# Run with limited samples for quick testing
python scripts/run_eval.py gpt-3.5-turbo test-match \
    --registry_path examples/registry \
    --max_samples 3

# Override eval parameters
python scripts/run_eval.py gpt-3.5-turbo test-match \
    --registry_path examples/registry \
    --extra_eval_params "max_tokens=20"
```

#### Step 5: Review Results

After execution, the script prints a final report with accuracy metrics. Detailed event logs are written to a JSONL file.

```bash
# Analyze a specific log file
python scripts/analyze_results.py /tmp/evallogs/<run_id>_gpt-3.5-turbo_test-match.jsonl

# Show per-sample details
python scripts/analyze_results.py /tmp/evallogs/<run_id>.jsonl --verbose

# Analyze all logs
python scripts/analyze_results.py /tmp/evallogs/ --all
```

### Creating a Custom Eval

To evaluate a model on your own dataset:

1. Create a JSONL dataset in `examples/data/`:
   ```json
   {"input": [{"role": "user", "content": "Your prompt"}], "ideal": "expected answer"}
   ```

2. Register it in `examples/registry/evals/`:
   ```yaml
   my-eval:
     id: my-eval.dev.match-v1

   my-eval.dev.match-v1:
     class: src.evaluation.match_eval.Match
     args:
       samples_jsonl: examples/data/my_dataset.jsonl
       max_tokens: 100
   ```

3. Run it:
   ```bash
   python scripts/run_eval.py gpt-4o-mini my-eval --registry_path examples/registry
   ```

---

## Mapping to OpenAI Evals Source Code

Each module in this repository corresponds to specific files in the [openai/evals](https://github.com/openai/evals) repository:

| This Repository | OpenAI Evals Source |
|-----------------|-------------------|
| `src/registry/registry.py` | `evals/registry.py` — Registry, make_completion_fn, get_eval |
| `src/completion_fns/protocol.py` | `evals/api.py` — CompletionFn protocol, CompletionResult |
| `src/completion_fns/openai_fn.py` | `evals/completion_fns/openai.py` — OpenAIChatCompletionFn |
| `src/evaluation/eval_base.py` | `evals/eval.py` — Eval base class, eval_all_samples |
| `src/evaluation/match_eval.py` | `evals/elsuite/basic/match.py` — Match eval |
| `src/recording/recorder.py` | `evals/record.py` — RecorderBase, LocalRecorder |
| `src/utils/data_loader.py` | `evals/data.py` — get_jsonl, data loading |
| `src/utils/metrics.py` | `evals/metrics.py` — get_accuracy, get_bootstrap_accuracy_std |
| `scripts/run_eval.py` | `evals/cli/oaieval.py` — Main CLI entry point |

---

## References

- [OpenAI Evals Repository](https://github.com/openai/evals)
- [Running Evals Guide](https://github.com/openai/evals/blob/main/docs/run-evals.md)
- [Eval Templates Documentation](https://github.com/openai/evals/blob/main/docs/eval-templates.md)
- [CompletionFn Protocol](https://github.com/openai/evals/blob/main/docs/completion-fns.md)

---

## License

This project is provided under the MIT License. The OpenAI Evals framework it references is licensed under its own terms — see the [original repository](https://github.com/openai/evals) for details.
