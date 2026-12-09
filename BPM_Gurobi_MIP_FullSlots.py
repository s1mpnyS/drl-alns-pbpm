"""Rerun the small benchmark with N potential batch slots per machine."""

from __future__ import annotations

import argparse
import csv
import hashlib
import math
import os
import tempfile
from contextlib import contextmanager
from dataclasses import asdict, fields
from pathlib import Path

from BPM_Gurobi_MIP import (
    GurobiMIPResult,
    expand_excel_inputs,
    solve_gurobi_mip,
    solve_gurobi_mip_with_schedule,
)
from data.loader import load_instance_from_excel


ROOT = Path(__file__).resolve().parent
GROUPS = {"15:2": (15, 2), "15:3": (15, 3), "20:2": (20, 2), "20:3": (20, 3)}
RESULT_FIELDS = [field.name for field in fields(GurobiMIPResult)]
CSV_FIELDS = RESULT_FIELDS + [
    "source_file", "instance_sha256", "batch_slots", "time_limit_s", "threads", "gurobi_version",
]
# Extra columns used only with --strengthen or --warm-start-time, so the
# schema of runs made without these options is unchanged and still resumes.
EXTENDED_FIELDS = CSV_FIELDS + [
    "strengthen", "warm_start_time_s", "warm_start_status", "warm_start_objective", "warm_start_runtime_s",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=ROOT / "dataset")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reproduced/mip_full_slots")
    parser.add_argument("--groups", nargs="+", choices=GROUPS, default=list(GROUPS))
    parser.add_argument("--time-limit", type=float, default=3600.0, help="Seconds per instance")
    parser.add_argument("--threads", type=int, default=4, help="Gurobi threads per solve")
    parser.add_argument("--limit", type=int, help="Only evaluate the first N files in each selected group")
    parser.add_argument(
        "--instances", nargs="+", metavar="TOKEN",
        help="Only evaluate files whose name contains one of these tokens, e.g. r1R1s2-8-job",
    )
    parser.add_argument(
        "--strengthen", action="store_true",
        help="Add the valid inequalities and symmetry-breaking constraints S1-S7",
    )
    parser.add_argument(
        "--warm-start-time", type=float, default=0.0,
        help="Seconds for a floor(N/M)-slot solve whose schedule seeds the B=N model (0 disables)",
    )
    parser.add_argument("--solver-log", action="store_true")
    args = parser.parse_args()
    if not math.isfinite(args.time_limit) or args.time_limit <= 0:
        parser.error("--time-limit must be positive and finite")
    if args.threads < 0:
        parser.error("--threads must be nonnegative")
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")
    if not math.isfinite(args.warm_start_time) or args.warm_start_time < 0:
        parser.error("--warm-start-time must be nonnegative and finite")
    return args


@contextmanager
def group_lock(output: Path):
    """Prevent concurrent writers for one group, including after a process crash."""
    with output.with_suffix(".lock").open("a+b") as lock:
        try:
            if os.name == "nt":
                import msvcrt

                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(f"Another process is writing {output}.") from exc
        yield


def read_results(
    output: Path, inputs: dict[str, Path], settings: dict[str, str], fields: list[str] = CSV_FIELDS,
) -> dict[str, dict[str, object]]:
    if not output.exists():
        return {}

    completed = {}
    with output.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames != fields:
            raise ValueError(f"{output} has a different CSV schema. Use a new --output-dir.")
        for row in reader:
            filename = row["source_file"]
            if filename not in inputs or filename in completed or not row["status"]:
                raise ValueError(f"Unexpected or duplicate row {filename!r} in {output}.")
            expected = settings | {"instance_sha256": hashlib.sha256(inputs[filename].read_bytes()).hexdigest()}
            if any(row[name] != value for name, value in expected.items()):
                raise ValueError(f"Run settings or input changed for {filename!r}. Use a new --output-dir.")
            completed[filename] = dict(row)
    return completed


def save_results(
    output: Path, rows: dict[str, dict[str, object]], fields: list[str] = CSV_FIELDS,
) -> None:
    """Replace the CSV only after the next complete version has been written."""
    fd, name = tempfile.mkstemp(dir=output.parent, suffix=".tmp")
    temporary = Path(name)
    try:
        with os.fdopen(fd, "w", newline="", encoding="utf-8-sig") as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows.values())
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)


def run_group(args: argparse.Namespace, n_lots: int, n_machines: int, version: str) -> None:
    source = args.dataset_dir / f"{n_lots} lot_{n_machines} machine"
    paths = expand_excel_inputs([source])
    inputs = {path.name: path for path in paths}
    output = args.output_dir / f"gurobi_{n_lots}lot_{n_machines}machine.csv"
    settings = {
        "batch_slots": str(n_lots),
        "time_limit_s": str(args.time_limit),
        "threads": str(args.threads),
        "gurobi_version": version,
    }
    extended = args.strengthen or args.warm_start_time > 0
    fields = EXTENDED_FIELDS if extended else CSV_FIELDS
    if extended:
        settings |= {"strengthen": str(args.strengthen), "warm_start_time_s": str(args.warm_start_time)}
    selected = paths
    if args.instances:
        selected = [path for path in paths if any(token in path.name for token in args.instances)]
        if not selected:
            print(f"[full-slots] N={n_lots} M={n_machines}: no file matches {args.instances}", flush=True)
            return
    selected = selected[:args.limit]
    backend = "gurobi_python_api_full_slots" + ("_strengthened" if args.strengthen else "")

    with group_lock(output):
        completed = read_results(output, inputs, settings, fields)
        for index, path in enumerate(selected, start=1):
            if path.name in completed:
                continue
            print(f"[full-slots] N={n_lots} M={n_machines} B={n_lots} {index}/{len(selected)} {path.name}", flush=True)
            input_hash = hashlib.sha256(path.read_bytes()).hexdigest()
            instance = load_instance_from_excel(path, n_machines=n_machines)
            if instance.n_lots != n_lots:
                raise ValueError(f"{path} contains {instance.n_lots} lots, expected {n_lots}.")
            warm: dict[str, object] = {}
            start_schedule = None
            if args.warm_start_time > 0:
                # Restricted floor(N/M)-slot model: fast, and any schedule it
                # finds is feasible for the B=N model. Its time is reported
                # separately and not added to runtime_s.
                seed, start_schedule = solve_gurobi_mip_with_schedule(
                    instance,
                    time_limit=args.warm_start_time,
                    mip_gap=0.0,
                    threads=args.threads,
                    solver_log=False,
                )
                if seed.status == "interrupted":
                    raise KeyboardInterrupt
                start_schedule = start_schedule or None
                warm = {
                    "warm_start_status": seed.status,
                    "warm_start_objective": seed.objective,
                    "warm_start_runtime_s": seed.runtime_s,
                }
                print(f"[full-slots] warm start {seed.status} cmax={seed.objective} runtime_s={seed.runtime_s:.3f}", flush=True)
            result = solve_gurobi_mip(
                instance,
                batch_slots=instance.n_lots,
                time_limit=args.time_limit,
                mip_gap=0.0,
                threads=args.threads,
                solver_log=args.solver_log,
                strengthen=args.strengthen,
                start_schedule=start_schedule,
            )
            if result.status == "interrupted":
                raise KeyboardInterrupt
            if hashlib.sha256(path.read_bytes()).hexdigest() != input_hash:
                raise ValueError(f"{path} changed during the solve.")
            row = asdict(result) | settings | {
                "backend": backend,
                "source_file": path.name,
                "instance_sha256": input_hash,
            }
            if extended:
                row |= {"warm_start_status": "", "warm_start_objective": "", "warm_start_runtime_s": ""} | warm
            completed[path.name] = row
            save_results(output, completed, fields)
            print(
                f"[full-slots] {result.status} cmax={result.objective} "
                f"bound={result.best_bound} gap={result.mip_gap} runtime_s={result.runtime_s:.3f}",
                flush=True,
            )
        print(f"[full-slots] {output.resolve()} ({len(completed)}/{len(paths)} rows)", flush=True)


def main() -> None:
    args = parse_args()
    from gurobipy import GRB, GurobiError, gurobi

    version = ".".join(map(str, gurobi.version()))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for group in dict.fromkeys(args.groups):
        try:
            run_group(args, *GROUPS[group], version)
        except GurobiError as exc:
            if exc.errno == GRB.Error.SIZE_LIMIT_EXCEEDED:
                raise SystemExit(
                    f"Gurobi's size-limited license cannot solve group {group} with B=N. "
                    "Use a license that supports the full model on the server."
                ) from None
            raise


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit("Stopped. Run the same command to resume.") from None
