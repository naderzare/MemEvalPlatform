#!/usr/bin/env python
"""MemEvalPlatform — command-line interface.

Three subcommands:

* ``eval``  — run a full evaluation (ingest → answer → score → report)
* ``score`` — score an existing predictions.jsonl file
* ``list``  — show available systems and benchmarks

Examples::

    # Full evaluation with scoring
    python run.py eval --system simple_agent --system-llm my_azure \\
        --benchmark longmemeval --dataset oracle --judge my_azure --limit 5

    # Evaluation without scoring (produces predictions.jsonl only)
    python run.py eval --system simple_agent --system-llm my_azure \\
        --benchmark longmemeval --dataset oracle --limit 20

    # Score an existing predictions file
    python run.py score --input runs/.../predictions.jsonl \\
        --ref benchmarks/longmemeval/data/longmemeval_oracle.json \\
        --judge my_azure

    # List available systems and benchmarks
    python run.py list
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Load environment variables from .env before anything else.
# ---------------------------------------------------------------------------
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # python-dotenv is optional at import time


from benchmarks.longmemeval.benchmark import LongMemEvalBenchmark
from memeval.llm_config import create_llm_client, load_llm_configs
from memeval.loader import list_builtin_systems, load_adapter_by_name, load_adapter_from_path
from memeval.http_adapter import HttpMemoryAdapter
from memeval.runner import EvalRunner, create_run_dir

logger = logging.getLogger("memeval")

# ---------------------------------------------------------------------------
# Registry of known benchmarks  (extend here when new benchmarks are added)
# ---------------------------------------------------------------------------
_BENCHMARKS: dict[str, object] = {
    "longmemeval": LongMemEvalBenchmark(),
}


# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------

def _configure_logging(log_file: Path | None = None) -> None:
    """Set up logging to console (and optionally to a file).

    Console shows INFO+; file (when provided) captures DEBUG+.
    """
    root = logging.getLogger()
    root.setLevel(logging.DEBUG)

    # Console handler — INFO level, concise format
    console = logging.StreamHandler(sys.stderr)
    console.setLevel(logging.INFO)
    console.setFormatter(logging.Formatter("%(levelname)-8s %(name)s — %(message)s"))
    root.addHandler(console)

    # File handler — DEBUG level, timestamped
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(str(log_file), encoding="utf-8")
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(
            logging.Formatter("%(asctime)s  %(levelname)-8s  %(name)s  %(message)s")
        )
        root.addHandler(fh)


# ---------------------------------------------------------------------------
# Subcommand: eval
# ---------------------------------------------------------------------------

def _cmd_eval(args: argparse.Namespace) -> None:
    """Execute the ``eval`` subcommand."""
    # ---- Load LLM configs (needed for judge and/or system) ---------------
    config_path = Path(args.config)
    llm_configs: dict[str, dict] = {}
    if config_path.exists():
        llm_configs = load_llm_configs(config_path)
        logger.info("Loaded LLM configs from %s", config_path)
    else:
        # Config is required if --judge or --system-llm is specified
        if args.judge or args.system_llm:
            logger.error(
                "LLM config file not found: %s  "
                "(required by --judge and/or --system-llm)",
                config_path,
            )
            sys.exit(1)

    # ---- Resolve the adapter ---------------------------------------------
    adapter = _resolve_adapter(args)
    logger.info("Adapter: %s", adapter.name)

    # ---- Set up the adapter with its LLM config --------------------------
    system_config: dict | None = None
    if args.system_llm:
        if args.system_llm not in llm_configs:
            logger.error(
                "LLM config %r not found.  Available: %s",
                args.system_llm,
                ", ".join(llm_configs) or "(none)",
            )
            sys.exit(1)
        system_config = llm_configs[args.system_llm]
    adapter.setup(system_config)

    # ---- Resolve the benchmark -------------------------------------------
    benchmark_name = args.benchmark
    if benchmark_name not in _BENCHMARKS:
        logger.error(
            "Unknown benchmark %r.  Available: %s",
            benchmark_name,
            ", ".join(_BENCHMARKS),
        )
        sys.exit(1)
    benchmark = _BENCHMARKS[benchmark_name]

    # ---- Load dataset ----------------------------------------------------
    dataset = benchmark.load_dataset(variant=args.dataset, limit=args.limit)

    # ---- Resolve judge (optional) ----------------------------------------
    judge_client = None
    judge_model = None
    if args.judge:
        if args.judge not in llm_configs:
            logger.error(
                "Judge config %r not found.  Available: %s",
                args.judge,
                ", ".join(llm_configs) or "(none)",
            )
            sys.exit(1)
        judge_client, judge_model = create_llm_client(llm_configs[args.judge])
        logger.info("Judge: %s (model=%s)", args.judge, judge_model)

    # ---- Create run directory --------------------------------------------
    run_dir = create_run_dir("runs", adapter.name, benchmark.name, args.dataset)
    logger.info("Run directory: %s", run_dir)

    # Redirect file-logging into the run directory
    _configure_logging(log_file=run_dir / "run.log")

    # ---- Run evaluation --------------------------------------------------
    runner = EvalRunner(benchmark, adapter, judge_client, judge_model)
    try:
        runner.run_evaluation(dataset, run_dir)
    finally:
        adapter.teardown()

    logger.info("Done.  Results saved to %s", run_dir)


def _resolve_adapter(args: argparse.Namespace):
    """Build the correct adapter from the mutually-exclusive CLI flags."""
    if args.system:
        return load_adapter_by_name(args.system)
    if args.system_path:
        return load_adapter_from_path(args.system_path)
    if args.system_url:
        adapter = HttpMemoryAdapter(args.system_url)
        adapter.name = f"http_{args.system_url.split('/')[-1]}"
        return adapter
    # argparse validation should prevent reaching here, but just in case:
    logger.error("No system specified.  Use --system, --system-path, or --system-url.")
    sys.exit(1)


# ---------------------------------------------------------------------------
# Subcommand: score
# ---------------------------------------------------------------------------

def _cmd_score(args: argparse.Namespace) -> None:
    """Execute the ``score`` subcommand."""
    config_path = Path(args.config)
    llm_configs = load_llm_configs(config_path)

    if args.judge not in llm_configs:
        logger.error(
            "Judge config %r not found.  Available: %s",
            args.judge,
            ", ".join(llm_configs) or "(none)",
        )
        sys.exit(1)

    judge_client, judge_model = create_llm_client(llm_configs[args.judge])
    logger.info("Judge: %s (model=%s)", args.judge, judge_model)

    # Load reference data
    ref_path = Path(args.ref)
    if not ref_path.exists():
        logger.error("Reference file not found: %s", ref_path)
        sys.exit(1)
    with open(ref_path, encoding="utf-8") as fh:
        ref_data: list[dict] = json.load(fh)
    logger.info("Loaded %d reference(s) from %s", len(ref_data), ref_path)

    # Determine output directory — co-locate with the input file
    input_path = Path(args.input)
    if not input_path.exists():
        logger.error("Predictions file not found: %s", input_path)
        sys.exit(1)
    run_dir = input_path.parent

    # Use a dummy benchmark for scoring (we only need score + aggregate)
    benchmark = LongMemEvalBenchmark()
    runner = EvalRunner(benchmark, adapter=None, judge_client=judge_client, judge_model=judge_model)
    runner.score_file(input_path, ref_data, run_dir)

    logger.info("Done.  Scored results saved alongside %s", input_path)


# ---------------------------------------------------------------------------
# Subcommand: list
# ---------------------------------------------------------------------------

def _cmd_list(_args: argparse.Namespace) -> None:
    """Execute the ``list`` subcommand."""
    systems = list_builtin_systems()
    benchmarks = list(_BENCHMARKS.keys())

    print("\nAvailable built-in systems:")
    if systems:
        for name in systems:
            print(f"  - {name}")
    else:
        print("  (none found under systems/)")

    print("\nAvailable benchmarks:")
    for name in benchmarks:
        print(f"  - {name}")

    print()


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    """Build the top-level ``argparse`` parser with subcommands."""
    parser = argparse.ArgumentParser(
        prog="run.py",
        description="MemEvalPlatform — evaluate and compare AI agent memory systems.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # ---- eval subcommand -------------------------------------------------
    p_eval = subparsers.add_parser(
        "eval",
        help="Run a full evaluation (ingest → answer → score → report).",
    )
    # System selection — mutually exclusive
    sys_group = p_eval.add_mutually_exclusive_group(required=True)
    sys_group.add_argument(
        "--system",
        type=str,
        help="Name of a built-in system (e.g. simple_agent).",
    )
    sys_group.add_argument(
        "--system-path",
        type=str,
        help="Path to an adapter.py file.",
    )
    sys_group.add_argument(
        "--system-url",
        type=str,
        help="Base URL of an HTTP memory system.",
    )
    p_eval.add_argument(
        "--system-llm",
        type=str,
        default=None,
        help="LLM config name to pass to the adapter's setup().",
    )
    p_eval.add_argument(
        "--benchmark",
        type=str,
        default="longmemeval",
        help="Benchmark to run (default: longmemeval).",
    )
    p_eval.add_argument(
        "--dataset",
        type=str,
        default="oracle",
        help="Dataset variant (default: oracle).",
    )
    p_eval.add_argument(
        "--judge",
        type=str,
        default=None,
        help="LLM config name for the judge.  Omit to skip scoring.",
    )
    p_eval.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Evaluate only the first N questions.",
    )
    p_eval.add_argument(
        "--config",
        type=str,
        default="llm_config.yaml",
        help="Path to the LLM configuration YAML (default: ./llm_config.yaml).",
    )
    p_eval.set_defaults(func=_cmd_eval)

    # ---- score subcommand ------------------------------------------------
    p_score = subparsers.add_parser(
        "score",
        help="Score an existing predictions.jsonl file.",
    )
    p_score.add_argument(
        "--input",
        type=str,
        required=True,
        help="Path to the predictions.jsonl file.",
    )
    p_score.add_argument(
        "--ref",
        type=str,
        required=True,
        help="Path to the reference dataset JSON.",
    )
    p_score.add_argument(
        "--judge",
        type=str,
        required=True,
        help="LLM config name for the judge.",
    )
    p_score.add_argument(
        "--config",
        type=str,
        default="llm_config.yaml",
        help="Path to the LLM configuration YAML (default: ./llm_config.yaml).",
    )
    p_score.set_defaults(func=_cmd_score)

    # ---- list subcommand -------------------------------------------------
    p_list = subparsers.add_parser(
        "list",
        help="Show available systems and benchmarks.",
    )
    p_list.set_defaults(func=_cmd_list)

    return parser


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    """Parse CLI arguments and dispatch to the appropriate subcommand."""
    parser = _build_parser()
    args = parser.parse_args()

    # Set up basic console logging before any subcommand runs.
    # The eval subcommand will add a file handler later.
    _configure_logging()

    args.func(args)


if __name__ == "__main__":
    main()
