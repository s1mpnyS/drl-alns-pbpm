"""Generate held-out instance sets for irace tuning and post-tuning validation.

Example (24 tuning + 12 validation instances, 100 jobs, all 12 (M, E) pairs)::

    python BPM_Generate_Tuning_Instances.py --split tuning --instances-per-config 2
    python BPM_Generate_Tuning_Instances.py --split validation --instances-per-config 1
"""

from __future__ import annotations

import argparse
from pathlib import Path

from tuning.instances import (
    ALL_CONFIGURATIONS,
    SPLIT_SEED_BASES,
    generate_split,
    read_manifest_seeds,
    write_irace_instance_list,
)


REPO_ROOT = Path(__file__).resolve().parent
TEST_MANIFEST = REPO_ROOT / "dataset" / "generated_scalability" / "manifest.csv"


def parse_args() -> argparse.Namespace:
    """Parse instance-generation arguments."""
    parser = argparse.ArgumentParser(description="Generate BPM tuning/validation instances")
    parser.add_argument("--split", choices=sorted(SPLIT_SEED_BASES), required=True)
    parser.add_argument("--lots", type=int, nargs="+", choices=(100, 200, 300), default=(100,))
    parser.add_argument("--instances-per-config", type=int, default=2)
    parser.add_argument("--output-dir", default=None, help="Default: dataset/<split>")
    parser.add_argument("--irace-list", default=None,
                        help="Default for the tuning split: tuning/irace/instances-tuning.txt")
    parser.add_argument("--absolute-paths", action="store_true",
                        help="Write absolute paths in the irace instance list")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    """Generate one split, check it against the test seeds, and write the irace list."""
    args = parse_args()
    output_dir = Path(args.output_dir) if args.output_dir else REPO_ROOT / "dataset" / args.split
    test_seeds = read_manifest_seeds(TEST_MANIFEST)
    generated = generate_split(
        output_dir,
        split=args.split,
        lot_sizes=args.lots,
        configurations=ALL_CONFIGURATIONS,
        instances_per_config=args.instances_per_config,
        forbidden_seeds=test_seeds,
        overwrite=args.overwrite,
    )
    print(f"[generate-tuning] split={args.split} instances={len(generated)} dir={output_dir.resolve()}")
    if test_seeds:
        print(f"[generate-tuning] checked against {len(test_seeds)} test-set seeds: no collision")
    else:
        print(f"[generate-tuning] WARNING: test manifest not found at {TEST_MANIFEST}; seed check skipped")

    list_path = args.irace_list
    if list_path is None and args.split == "tuning":
        list_path = REPO_ROOT / "tuning" / "irace" / "instances-tuning.txt"
    if list_path is not None:
        written = write_irace_instance_list(generated, list_path, REPO_ROOT, absolute=args.absolute_paths)
        print(f"[generate-tuning] irace instance list={Path(written).resolve()}")


if __name__ == "__main__":
    main()
