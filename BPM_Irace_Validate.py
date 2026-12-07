"""Re-run irace elites and the manuscript setting on held-out validation instances.

Example::

    python BPM_Irace_Validate.py --algorithm alns \
        --elites-csv tuning/irace/results-alns-reaction/elites.csv --top 1 \
        --instances-dir dataset/validation --seeds 1 2 3 4 5 --workers 8 \
        --output-dir tuning/irace/results-alns-reaction/validation

The output directory is bound to the experimental design in
``validation_design.json``; rerunning with different elites, seeds, instances,
iteration budget or policy checkpoint stops with an error instead of reusing
old runs. Use a new ``--output-dir`` for a new design.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from data.loader import list_dataset_files
from tuning.irace_target import AlnsConfig, DEFAULT_POLICY_PATH, DrlConfig, resolve_repo_path
from tuning.validation import (
    DesignMismatchError,
    SUMMARY_COLUMNS,
    read_elites,
    run_validation,
    summarize_runs,
    write_config_table,
    write_rows,
)


BASELINE_LABEL = "manuscript_default"


def parse_args() -> argparse.Namespace:
    """Parse validation arguments."""
    parser = argparse.ArgumentParser(description="Validate irace elites against the manuscript setting")
    parser.add_argument("--algorithm", choices=("alns", "drl"), required=True)
    parser.add_argument("--elites-csv", required=True)
    parser.add_argument("--top", type=int, default=1,
                        help="Number of elites to compare (default 1: the rank-1 elite, a single test). "
                             "With more than one, base decisions on the Holm-adjusted p-values.")
    parser.add_argument("--instances-dir", default="dataset/validation")
    parser.add_argument("--seeds", type=int, nargs="+", default=(1, 2, 3, 4, 5))
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--policy-path", default=str(DEFAULT_POLICY_PATH))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--workers", type=int, default=1,
                        help="Parallel processes (makespans do not depend on CPU contention)")
    return parser.parse_args()


def main() -> None:
    """Run the comparison and write the design, runs, summary and compared parameters."""
    args = parse_args()
    output_dir = Path(args.output_dir)
    instances = list_dataset_files(resolve_repo_path(args.instances_dir))
    if not instances:
        raise SystemExit(f"No .xlsx instances under {args.instances_dir}")
    default = AlnsConfig() if args.algorithm == "alns" else DrlConfig()
    configs = {BASELINE_LABEL: default, **read_elites(args.elites_csv, args.algorithm, args.top)}

    try:
        design, runs = run_validation(
            instances,
            configs,
            args.algorithm,
            args.seeds,
            output_dir,
            baseline_label=BASELINE_LABEL,
            iterations=args.iterations,
            workers=args.workers,
            policy_path=resolve_repo_path(args.policy_path) if args.algorithm == "drl" else None,
            device=args.device,
        )
    except DesignMismatchError as error:
        raise SystemExit(f"[validate] {error}") from None

    write_config_table(design, output_dir / "compared_configurations.csv")
    summary = summarize_runs(runs, design)
    path = write_rows(summary, output_dir / "validation_summary.csv", SUMMARY_COLUMNS)
    for row in summary:
        print(
            f"[validate] {row['label']}: mean_cmax={row['mean_cmax']:.2f} "
            f"diff_vs_baseline={row['mean_difference_vs_baseline']:+.2f} "
            f"W/T/L={row['wins_vs_baseline']}/{row['ties_vs_baseline']}/{row['losses_vs_baseline']} "
            f"p={row['wilcoxon_p_value']} p_holm={row['wilcoxon_p_holm']}"
        )
    print(f"[validate] summary={path.resolve()}")
    print("[validate] p >= 0.05 means no improvement was established on held-out instances, not equivalence.")


if __name__ == "__main__":
    main()
