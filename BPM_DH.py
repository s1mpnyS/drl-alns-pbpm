"""Run the original Nguyen-Sheen decomposition heuristic on BPM datasets."""

from __future__ import annotations

import argparse
import copy
import csv
import operator
import re
import time
from collections import OrderedDict
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Any, Sequence

from data.instance import Instance
from data.loader import load_instance_from_excel


DHRow = dict[str, float | int | str]

RESULT_COLUMNS = (
    "dataset_group",
    "problem_code",
    "run",
    "source_file",
    "machines",
    "lots",
    "status",
    "dh_cmax",
    "dh_runtime_s",
    "n_batches",
)


@dataclass(frozen=True)
class DHSolution:
    """Store one result produced by the original Nguyen-Sheen DH logic."""

    status: str
    cmax: float | None
    runtime_s: float
    machine_batches: dict[int, list[int]]
    batches: dict[int, list[int]]

    @property
    def n_batches(self) -> int:
        """Return the number of final batches formed by DH."""
        return len(self.batches)


def solve_dh(instance: Instance) -> DHSolution:
    """Run the active batching and scheduling logic from the authors' DH script."""
    started = time.perf_counter()
    lot_count = instance.n_lots
    machine_number = instance.n_machines
    processing_time = {index: lot.processing_time for index, lot in enumerate(instance.lots)}
    release_time = {index: lot.release_time for index, lot in enumerate(instance.lots)}
    remaining_life_time = {
        index: lot.remaining_lifetime for index, lot in enumerate(instance.lots)
    }
    job_size = {index: lot.size for index, lot in enumerate(instance.lots)}
    recipe = {index: lot.recipe for index, lot in enumerate(instance.lots)}
    batch_size_limit_for_recipe = dict(instance.capacity_per_recipe)

    set_b = set(range(lot_count))
    belong_to_batch_dict: dict[int, int] = {}
    batch_info: dict[int, dict[str, Any]] = {}
    batch_size: dict[int, float] = {}

    for batch in range(lot_count):
        batch_size[batch] = job_size[batch]
    for batch in range(lot_count):
        belong_to_batch_dict[batch] = batch
        batch_info[batch] = {
            "recipe": recipe[batch],
            "accum_job_size": job_size[batch],
            "processing_time": processing_time[batch],
            "LB_time_window": release_time[batch],
            "UB_time_window": release_time[batch] + remaining_life_time[batch],
            "jobs_in_this_batch": {batch},
        }

    def condition_1(batch_j: int, batch_k: int) -> bool:
        return batch_info[batch_j]["recipe"] == batch_info[batch_k]["recipe"]

    def condition_2(batch_j: int, batch_k: int) -> bool:
        jobs = batch_info[batch_j]["jobs_in_this_batch"].union(
            batch_info[batch_k]["jobs_in_this_batch"]
        )
        total_size = sum(batch_size[job] for job in jobs)
        batch_recipe = batch_info[batch_j]["recipe"]
        return total_size <= batch_size_limit_for_recipe[batch_recipe]

    def condition_3(batch_j: int, batch_k: int) -> bool:
        return max(
            batch_info[batch_j]["LB_time_window"],
            batch_info[batch_k]["LB_time_window"],
        ) <= min(
            batch_info[batch_j]["UB_time_window"],
            batch_info[batch_k]["UB_time_window"],
        )

    def condition_4(batch_j: int, batch_k: int) -> bool:
        merged_jobs = batch_info[batch_j]["jobs_in_this_batch"].union(
            batch_info[batch_k]["jobs_in_this_batch"]
        )
        return all(
            merged_jobs != batch_info[batch]["jobs_in_this_batch"]
            for batch in batch_info
        )

    def saving(batch_j: int, batch_k: int) -> float:
        if not (
            condition_1(batch_j, batch_k)
            and condition_2(batch_j, batch_k)
            and condition_3(batch_j, batch_k)
            and condition_4(batch_j, batch_k)
        ):
            return 0.0
        recipe_j = batch_info[batch_j]["recipe"]
        recipe_k = batch_info[batch_k]["recipe"]
        current_cost = (
            (batch_size_limit_for_recipe[recipe_j] - batch_info[batch_j]["accum_job_size"])
            * batch_info[batch_j]["processing_time"]
            + (batch_size_limit_for_recipe[recipe_k] - batch_info[batch_k]["accum_job_size"])
            * batch_info[batch_k]["processing_time"]
        )
        if batch_info[batch_j]["LB_time_window"] <= batch_info[batch_k]["LB_time_window"]:
            merged_cost = (
                (
                    batch_size_limit_for_recipe[recipe_j]
                    - batch_info[batch_j]["accum_job_size"]
                    - batch_info[batch_k]["accum_job_size"]
                )
                * batch_info[batch_j]["processing_time"]
                + batch_info[batch_j]["accum_job_size"]
                * (
                    batch_info[batch_k]["LB_time_window"]
                    - batch_info[batch_j]["LB_time_window"]
                )
            )
        else:
            merged_cost = (
                (
                    batch_size_limit_for_recipe[recipe_j]
                    - batch_info[batch_j]["accum_job_size"]
                    - batch_info[batch_k]["accum_job_size"]
                )
                * batch_info[batch_j]["processing_time"]
                + batch_info[batch_k]["accum_job_size"]
                * (
                    batch_info[batch_j]["LB_time_window"]
                    - batch_info[batch_k]["LB_time_window"]
                )
            )
        return float(current_cost - merged_cost)

    saving_values = {
        pair: saving(*pair)
        for pair in combinations(list(set_b), 2)
    }
    next_batch = lot_count - 1
    active_batches = set_b.copy()

    while saving_values and max(saving_values.values()) > 0:
        batch_j, batch_k = max(saving_values.items(), key=operator.itemgetter(1))[0]
        if max(saving_values.values()) > 0:
            containing_j = belong_to_batch_dict[batch_j]
            containing_k = belong_to_batch_dict[batch_k]
            earliest_start = max(
                batch_info[containing_j]["LB_time_window"],
                batch_info[containing_k]["LB_time_window"],
            )
            latest_start = min(
                batch_info[containing_j]["UB_time_window"],
                batch_info[containing_k]["UB_time_window"],
            )
            if (
                condition_1(containing_j, containing_k)
                and condition_2(containing_j, containing_k)
                and condition_3(containing_j, containing_k)
                and condition_4(containing_j, containing_k)
            ):
                next_batch += 1
                merged_jobs = batch_info[containing_j]["jobs_in_this_batch"].union(
                    batch_info[containing_k]["jobs_in_this_batch"]
                )
                batch_info[next_batch] = {
                    "recipe": batch_info[containing_j]["recipe"],
                    "accum_job_size": sum(batch_size[job] for job in merged_jobs),
                    "processing_time": batch_info[containing_j]["processing_time"],
                    "LB_time_window": earliest_start,
                    "UB_time_window": latest_start,
                    "jobs_in_this_batch": merged_jobs,
                }
                belong_to_batch_dict[next_batch] = next_batch
                belong_to_batch_dict[batch_j] = next_batch
                belong_to_batch_dict[batch_k] = next_batch
                active_batches.remove(batch_j)
                active_batches.remove(batch_k)
                active_batches.add(next_batch)
                saving_values = {
                    pair: saving(*pair)
                    for pair in combinations(list(active_batches), 2)
                }

    final_batch_info = copy.deepcopy(batch_info)
    for batch in list(final_batch_info.keys())[::-1]:
        if batch not in final_batch_info:
            continue
        for other in list(final_batch_info.keys())[::-1]:
            if batch == other:
                continue
            if (
                final_batch_info[batch]["jobs_in_this_batch"]
                & final_batch_info[other]["jobs_in_this_batch"]
            ):
                del final_batch_info[other]

    sorted_lb = OrderedDict(
        sorted(
            ((batch, batch_info[batch]["LB_time_window"]) for batch in final_batch_info),
            key=operator.itemgetter(1),
        )
    )
    sorted_ub = OrderedDict(
        sorted(
            ((batch, batch_info[batch]["UB_time_window"]) for batch in final_batch_info),
            key=operator.itemgetter(1),
        )
    )

    machine_batches, machine_finish, failed = _schedule_batches(
        list(sorted_lb), final_batch_info, machine_number
    )
    if failed:
        machine_batches, machine_finish, failed = _schedule_batches(
            list(sorted_ub), final_batch_info, machine_number, fallback=True
        )

    runtime = time.perf_counter() - started
    batches = {
        batch: [instance.lots[position].idx for position in sorted(info["jobs_in_this_batch"])]
        for batch, info in final_batch_info.items()
    }
    if failed:
        return DHSolution("infeasible", None, runtime, machine_batches, batches)

    cmax = max(machine_finish.values(), default=0.0)
    _validate_dh_schedule(instance, machine_batches, final_batch_info, cmax)
    return DHSolution("feasible", float(cmax), runtime, machine_batches, batches)


def save_dh_results(rows: list[DHRow], output_path: str | Path) -> Path:
    """Write naturally ordered DH result rows to CSV."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=RESULT_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return path


def parse_args() -> argparse.Namespace:
    """Parse Nguyen-Sheen DH command-line arguments."""
    parser = argparse.ArgumentParser(description="Run the original Nguyen-Sheen DH heuristic")
    parser.add_argument("inputs", nargs="+", help="Excel instance paths or folders")
    parser.add_argument(
        "--machines",
        type=int,
        default=None,
        help="Override the number of machines; otherwise infer it from each input folder name",
    )
    parser.add_argument("--instances", type=int, default=None, help="Optional maximum number of files")
    parser.add_argument("--output-path", default="test_results/dh_results.csv")
    return parser.parse_args()


def main() -> None:
    """Run DH for requested instances and save incremental CSV results."""
    args = parse_args()
    files = _expand_excel_inputs(args.inputs)
    if args.instances is not None:
        files = files[: args.instances]
    rows: list[DHRow] = []
    for index, path in enumerate(files, start=1):
        instance = load_instance_from_excel(path, n_machines=args.machines)
        solution = solve_dh(instance)
        dataset_group, source_file = _instance_source(instance.name)
        problem_code, run = _parse_instance_identity(instance.name)
        row: DHRow = {
            "dataset_group": dataset_group,
            "problem_code": problem_code,
            "run": run,
            "source_file": source_file,
            "machines": instance.n_machines,
            "lots": instance.n_lots,
            "status": solution.status,
            "dh_cmax": "" if solution.cmax is None else solution.cmax,
            "dh_runtime_s": solution.runtime_s,
            "n_batches": solution.n_batches,
        }
        rows.append(row)
        save_dh_results(rows, args.output_path)
        print(
            f"[dh] completed={index}/{len(files)} code={problem_code} run={run} "
            f"status={solution.status} cmax={solution.cmax} runtime_s={solution.runtime_s:.6f}",
            flush=True,
        )
    print(f"[dh] results={Path(args.output_path).resolve()}")


def _schedule_batches(
    ordered_batches: list[int],
    batch_info: dict[int, dict[str, Any]],
    machine_number: int,
    fallback: bool = False,
) -> tuple[dict[int, list[int]], dict[int, float], bool]:
    machine_batches: dict[int, list[int]] = {}
    machine_finish = {machine: 0.0 for machine in range(machine_number)}
    remaining = ordered_batches.copy()
    while remaining:
        batch_1 = remaining[0]
        machine = min(machine_finish, key=machine_finish.get)  # type: ignore[arg-type]
        available = machine_finish[machine]
        if batch_info[batch_1]["UB_time_window"] < available:
            return machine_batches, machine_finish, True

        selected = batch_1
        if fallback and len(remaining) > 1:
            alternatives = remaining.copy()
            alternatives.remove(batch_1)
            alternative_finish = {
                batch: max(available, batch_info[batch]["LB_time_window"])
                + batch_info[batch]["processing_time"]
                for batch in alternatives
            }
            batch_2 = min(alternative_finish, key=alternative_finish.get)  # type: ignore[arg-type]
            if alternative_finish[batch_2] <= batch_info[batch_1]["UB_time_window"]:
                selected = batch_2

        finish = (
            max(available, batch_info[selected]["LB_time_window"])
            + batch_info[selected]["processing_time"]
        )
        remaining.remove(selected)
        machine_batches.setdefault(machine + 1, []).append(selected)
        machine_finish[machine] = finish
    return machine_batches, machine_finish, False


def _validate_dh_schedule(
    instance: Instance,
    machine_batches: dict[int, list[int]],
    batch_info: dict[int, dict[str, Any]],
    cmax: float,
) -> None:
    assigned: list[int] = []
    max_finish = 0.0
    for sequence in machine_batches.values():
        available = 0.0
        for batch in sequence:
            info = batch_info[batch]
            positions = sorted(info["jobs_in_this_batch"])
            assigned.extend(positions)
            lots = [instance.lots[position] for position in positions]
            start = max(available, info["LB_time_window"])
            if start > info["UB_time_window"] + 1e-9:
                raise RuntimeError(f"DH returned a time-window violation in batch {batch}")
            if len({lot.recipe for lot in lots}) != 1:
                raise RuntimeError(f"DH returned mixed recipes in batch {batch}")
            recipe = lots[0].recipe
            if sum(lot.size for lot in lots) > instance.get_capacity(recipe) + 1e-9:
                raise RuntimeError(f"DH returned an over-capacity batch {batch}")
            available = start + info["processing_time"]
            max_finish = max(max_finish, available)
    if sorted(assigned) != list(range(instance.n_lots)):
        raise RuntimeError("DH did not schedule every lot exactly once")
    if abs(max_finish - cmax) > 1e-9:
        raise RuntimeError("DH makespan does not match its decoded schedule")


def _expand_excel_inputs(inputs: Sequence[str | Path]) -> list[Path]:
    files: list[Path] = []
    for value in inputs:
        path = Path(value)
        if path.is_dir():
            files.extend(
                candidate
                for candidate in path.glob("*.xlsx")
                if candidate.is_file() and not candidate.name.startswith("~$")
            )
        elif path.is_file():
            files.append(path)
        else:
            raise FileNotFoundError(f"Excel input does not exist: {path}")
    if not files:
        raise ValueError("No .xlsx instance files found in the requested inputs")
    return sorted(files, key=_natural_path_key)


def _natural_path_key(path: Path) -> str:
    return re.sub(
        r"\d+",
        lambda match: f"{int(match.group()):020d}",
        str(path).casefold(),
    )


def _instance_source(instance_name: str) -> tuple[str, str]:
    normalized = instance_name.replace("\\", "/")
    parts = normalized.rsplit("/", 1)
    if len(parts) == 1:
        return "generated", parts[0]
    return parts[0].rsplit("/", 1)[-1], parts[1]


def _parse_instance_identity(instance_name: str) -> tuple[str, int]:
    stem = instance_name.replace("\\", "/").rsplit("/", 1)[-1]
    match = re.search(
        r"(?P<code>r\d+r\d+s\d+)[\s_-]+(?P<run>\d+)(?=[\s_-]|$)",
        stem,
        flags=re.IGNORECASE,
    )
    if match:
        return match.group("code"), int(match.group("run"))

    generated = re.match(r"(?P<code>.+?)[\s_-]+(?P<run>\d+)$", stem)
    if generated:
        return generated.group("code"), int(generated.group("run"))

    raise ValueError(f"Cannot determine instance identity from {instance_name!r}")


if __name__ == "__main__":
    main()
