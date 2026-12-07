"""Run and analyze repeated-seed E1 or equal-wall-clock E2 experiments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from experiments.robustness_analysis import write_analysis_artifacts
from experiments.robustness_runner import (
    collect_trace_rows,
    experiment_completeness,
    load_representatives,
    parse_time_limits,
    parse_seed_values,
    run_experiment,
)


def parse_args() -> argparse.Namespace:
    """Parse reproducible E1/E2 command-line arguments."""
    parser = argparse.ArgumentParser(
        description="BPM E1 repeated-seed and E2 equal-wall-clock experiments"
    )
    parser.add_argument("experiment", choices=("e1", "e2"))
    parser.add_argument(
        "--representatives",
        default=None,
        help=(
            "Manifest path. Defaults to the 5-instance/size E1 manifest or the "
            "10-instance/size E2 manifest according to the selected experiment"
        ),
    )
    parser.add_argument(
        "--policy-path",
        default="results/train_lot100_9action_rewardv2_full/checkpoint-best.pt",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        default=None,
        help=(
            "Integers, comma lists, or inclusive ranges. Defaults to 1..10 for "
            "E1 and one fixed seed (1) for E2"
        ),
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=200,
        help="E1 iteration budget and fixed policy/SA search horizon",
    )
    parser.add_argument(
        "--iteration-cap",
        type=int,
        default=1_000_000,
        help="E2 safety cap; wall-clock time remains the primary stopping rule",
    )
    parser.add_argument(
        "--time-limit-s",
        nargs="+",
        default=None,
        help="One shared value or size budgets, e.g. E2 short: 100:70 200:400 300:1400",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument(
        "--stochastic-policy",
        action="store_true",
        help="Sample PPO actions; default evaluation uses deterministic argmax",
    )
    parser.add_argument(
        "--analyze-only",
        action="store_true",
        help="Regenerate tables/plots from committed artifacts without running search",
    )
    parser.add_argument("--time-grid-points", type=int, default=101)
    parser.add_argument(
        "--allow-partial-analysis",
        action="store_true",
        help="Generate explicitly partial descriptive artifacts; final inference is blocked by default",
    )
    return parser.parse_args()


def main() -> None:
    """Execute/resume search runs and regenerate persisted analyses."""
    args = parse_args()
    representatives_path = args.representatives or (
        "experiments/representative_scalability_instances.csv"
        if args.experiment == "e1"
        else "experiments/equal_time_scalability_instances.csv"
    )
    output = Path(
        args.output_dir
        or ("test_results/robustness_e1" if args.experiment == "e1" else "test_results/equal_time_e2")
    ).resolve()
    seeds = parse_seed_values(args.seeds or (["1..10"] if args.experiment == "e1" else ["1"]))
    if args.experiment == "e2" and len(seeds) != 1:
        raise ValueError("E2 uses exactly one fixed algorithm seed per instance")
    time_limits = parse_time_limits(args.time_limit_s) if args.time_limit_s else None
    if not args.analyze_only:
        run_results_path = run_experiment(
            experiment=args.experiment,
            representatives_path=representatives_path,
            policy_path=args.policy_path,
            seeds=seeds,
            iterations=args.iterations,
            output_dir=output,
            device=args.device,
            time_limit_s=time_limits,
            iteration_cap=args.iteration_cap,
            deterministic=not args.stochastic_policy,
        )
    else:
        run_results_path = output / "run_results.csv"
    if not run_results_path.is_file():
        raise FileNotFoundError(f"No committed run results found: {run_results_path}")
    representatives = load_representatives(
        representatives_path,
        expected_per_size=5 if args.experiment == "e1" else 10,
    )
    completeness = experiment_completeness(
        output, args.experiment, representatives, seeds
    )
    (output / "analysis_status.json").write_text(
        json.dumps(completeness, indent=2, sort_keys=True), encoding="utf-8"
    )
    if not completeness["complete"] and not args.allow_partial_analysis:
        raise RuntimeError(
            "Experiment is incomplete; final statistical inference was not generated. "
            f"See {output / 'analysis_status.json'} or pass --allow-partial-analysis "
            "for clearly partial diagnostics."
        )
    trace_rows = collect_trace_rows(output)
    if not trace_rows:
        raise RuntimeError(f"No committed trace artifacts found under {output}")
    run_results = pd.read_csv(run_results_path)
    run_results["n_requested"] = len(seeds)
    artifacts = write_analysis_artifacts(
        run_results,
        pd.DataFrame(trace_rows),
        output / "analysis",
        time_grid_points=args.time_grid_points,
    )
    print(f"[{args.experiment}] run_results={run_results_path}")
    for name, path in artifacts.items():
        print(f"[{args.experiment}] {name}={path}")


if __name__ == "__main__":
    main()
