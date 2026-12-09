"""Solve BPM instances with the original Nguyen-Sheen Gurobi formulation."""

from __future__ import annotations

import argparse
import csv
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

from data.instance import Instance
from data.loader import load_instance_from_excel


@dataclass(frozen=True)
class GurobiMIPResult:
    """Store one result from the paper-compatible Gurobi MIP model."""

    instance: str
    status: str
    objective: float | None
    best_bound: float | None
    mip_gap: float | None
    node_count: int | None
    runtime_s: float
    backend: str
    message: str


def solve_gurobi_mip(
    instance: Instance,
    time_limit: float = 3600.0,
    mip_gap: float = 0.0,
    threads: int = 0,
    solver_log: bool = False,
    batch_slots: int | None = None,
    strengthen: bool = False,
    start_schedule: Sequence[dict[str, object]] | None = None,
) -> GurobiMIPResult:
    """Solve one instance using the authors' active MIP formulation.

    ``batch_slots`` overrides the per-machine slot bound floor(N/M) of the
    paper. The paper bound keeps the comparison with the published model; a
    bound of N slots per machine never cuts off a feasible schedule and is
    used when a proven optimum is required (illustrative example).

    ``strengthen`` adds valid inequalities and symmetry-breaking constraints
    (S1)-(S7) of the supplementary material (see ``_add_strengthening``); they remove no optimal schedule. A decoded
    ``start_schedule`` from another solve is passed to Gurobi as a MIP start.
    """
    result, _ = _solve_gurobi_model(
        instance, time_limit, mip_gap, threads, solver_log, batch_slots, strengthen, start_schedule,
    )
    return result


def solve_gurobi_mip_with_schedule(
    instance: Instance,
    time_limit: float = 3600.0,
    mip_gap: float = 0.0,
    threads: int = 0,
    solver_log: bool = False,
    batch_slots: int | None = None,
    strengthen: bool = False,
    start_schedule: Sequence[dict[str, object]] | None = None,
) -> tuple[GurobiMIPResult, list[dict[str, object]]]:
    """Solve one instance and also return the decoded batch schedule.

    Each schedule entry uses the keys of ``BPM_MIP`` (machine, batch_slot,
    recipe, lot_indices, total_size, capacity, start_time, finish_time).
    """
    return _solve_gurobi_model(
        instance, time_limit, mip_gap, threads, solver_log, batch_slots, strengthen, start_schedule,
    )


def _solve_gurobi_model(
    instance: Instance,
    time_limit: float,
    mip_gap: float,
    threads: int,
    solver_log: bool,
    batch_slots: int | None,
    strengthen: bool = False,
    start_schedule: Sequence[dict[str, object]] | None = None,
) -> tuple[GurobiMIPResult, list[dict[str, object]]]:
    gp, grb = _require_gurobi()
    lot_count = instance.n_lots
    machine_count = instance.n_machines
    recipe_count = instance.n_recipes
    if batch_slots is None:
        batch_count = paper_batch_slots(lot_count, machine_count)
    elif batch_slots < 1:
        raise ValueError("batch_slots must be positive")
    else:
        batch_count = int(batch_slots)
    big_m = 1_000_000

    lots = range(lot_count)
    machines = range(machine_count)
    batches = range(batch_count)
    recipes = range(recipe_count)
    recipe_by_lot = {lot: instance.lots[lot].recipe for lot in lots}
    lots_by_recipe = {
        recipe: [lot for lot in lots if recipe_by_lot[lot] == recipe]
        for recipe in recipes
    }
    h = {
        (lot, recipe): int(recipe_by_lot[lot] == recipe)
        for lot in lots
        for recipe in recipes
    }

    model = gp.Model(_safe_name(instance.name))
    try:
        x = {
            (lot, machine, batch): model.addVar(
                vtype=grb.BINARY,
                lb=0.0,
                ub=1.0,
                name=f"X{lot}_{machine}_{batch}",
            )
            for lot in lots
            for machine in machines
            for batch in batches
        }
        y = {
            (machine, batch, recipe): model.addVar(
                vtype=grb.BINARY,
                lb=0.0,
                ub=1.0,
                name=f"Y{machine}_{batch}_{recipe}",
            )
            for machine in machines
            for batch in batches
            for recipe in recipes
        }
        start = {
            (machine, batch): model.addVar(
                vtype=grb.INTEGER,
                name=f"S{machine}_{batch}",
            )
            for machine in machines
            for batch in batches
        }
        finish = {
            (machine, batch): model.addVar(
                vtype=grb.INTEGER,
                name=f"F{machine}_{batch}",
            )
            for machine in machines
            for batch in batches
        }
        machine_end = {
            machine: model.addVar(vtype=grb.INTEGER, name=f"E{machine}")
            for machine in machines
        }
        cmax = model.addVar(vtype=grb.INTEGER, name="Cmax")
        model.update()
        model.setObjective(cmax, grb.MINIMIZE)

        # (2) Each lot is assigned to exactly one batch on one machine.
        for lot in lots:
            model.addConstr(
                gp.quicksum(x[lot, machine, batch] for machine in machines for batch in batches)
                == 1
            )

        # (3)-(4) Activate recipe e exactly when an e-lot uses the batch.
        for machine in machines:
            for batch in batches:
                for recipe in recipes:
                    assigned_recipe_lots = gp.quicksum(
                        x[lot, machine, batch] * h[lot, recipe]
                        for lot in lots
                    )
                    model.addConstr(big_m * y[machine, batch, recipe] >= assigned_recipe_lots)
                    model.addConstr(assigned_recipe_lots >= y[machine, batch, recipe])

        # (5) Recipe-dependent batch capacity.
        for machine in machines:
            for batch in batches:
                for recipe in recipes:
                    model.addConstr(
                        gp.quicksum(
                            x[lot, machine, batch] * instance.lots[lot].size
                            for lot in lots_by_recipe[recipe]
                        )
                        <= instance.get_capacity(recipe) * y[machine, batch, recipe]
                    )

        # (6) A batch processes at most one recipe.
        for machine in machines:
            for batch in batches:
                model.addConstr(
                    gp.quicksum(y[machine, batch, recipe] for recipe in recipes) <= 1
                )

        # (7)-(8) Hard start-time windows.
        for machine in machines:
            for batch in batches:
                for lot in lots:
                    assignment = x[lot, machine, batch]
                    lot_data = instance.lots[lot]
                    model.addConstr(start[machine, batch] >= lot_data.release_time * assignment)
                    model.addConstr(
                        start[machine, batch]
                        <= big_m * (1 - assignment) + lot_data.release_time + lot_data.remaining_lifetime
                    )

        # (9) Batch duration dominates every assigned lot processing time.
        for machine in machines:
            for batch in batches:
                for lot in lots:
                    model.addConstr(
                        finish[machine, batch] - start[machine, batch]
                        >= x[lot, machine, batch] * instance.lots[lot].processing_time
                    )

        # (10)-(11) Consecutive slots on one machine cannot overlap.
        for machine in machines:
            for batch in range(batch_count - 1):
                model.addConstr(finish[machine, batch] <= start[machine, batch + 1])
                model.addConstr(
                    start[machine, batch + 1]
                    <= finish[machine, batch]
                    + big_m * gp.quicksum(
                        x[lot, machine, batch + 1] for lot in lots
                    )
                )

        # (12) Machine completion and makespan.
        for machine in machines:
            for batch in batches:
                model.addConstr(finish[machine, batch] <= machine_end[machine])
            model.addConstr(cmax >= machine_end[machine])

        if strengthen:
            _add_strengthening(gp, model, instance, x, y, start, finish, cmax, batch_count)
        if start_schedule is not None:
            _set_mip_start(instance, x, y, start, finish, start_schedule, batch_count, strengthen)

        model.Params.OutputFlag = int(solver_log)
        model.Params.TimeLimit = float(time_limit)
        model.Params.MIPGap = float(mip_gap)
        model.Params.Threads = int(threads)
        # The paper uses M=1,000,000. With Gurobi's default integrality
        # tolerance, a near-one binary can otherwise relax a time window by
        # several time units through M * (1 - X).
        model.Params.IntFeasTol = 1e-9
        model.Params.FeasibilityTol = 1e-9
        model.Params.NumericFocus = 3
        model.optimize()

        status_code = int(model.Status)
        status = _normalize_status(status_code, grb)
        has_solution = int(model.SolCount) > 0
        objective = float(model.ObjVal) if has_solution else None
        best_bound = float(model.ObjBound) if _has_bound(status_code, grb) else None
        relative_gap = float(model.MIPGap) if has_solution else None
        node_count = int(model.NodeCount) if _has_bound(status_code, grb) else None
        schedule: list[dict[str, object]] = []
        if has_solution:
            _validate_solution(instance, x, y, start, finish, batch_count)
            schedule = _decode_schedule(instance, x, start, finish, batch_count)
        result = GurobiMIPResult(
            instance=instance.name,
            status=status,
            objective=objective,
            best_bound=best_bound,
            mip_gap=relative_gap,
            node_count=node_count,
            runtime_s=float(model.Runtime),
            backend="gurobi_python_api_paper_strengthened" if strengthen else "gurobi_python_api_paper",
            message=f"Gurobi status {status_code}",
        )
        return result, schedule
    finally:
        model.dispose()


def recipe_processing_times(instance: Instance) -> dict[int, float]:
    """Return P_e; all lots of one recipe share the same processing time."""
    times: dict[int, float] = {}
    for lot in instance.lots:
        known = times.setdefault(lot.recipe, lot.processing_time)
        if known != lot.processing_time:
            raise ValueError(f"Recipe {lot.recipe} has more than one processing time")
    return times


def min_batches_by_recipe(instance: Instance) -> dict[int, int]:
    """Return ceil(total size / capacity), a lower bound on the batches of each recipe."""
    totals: dict[int, float] = {}
    for lot in instance.lots:
        totals[lot.recipe] = totals.get(lot.recipe, 0.0) + lot.size
    return {
        recipe: max(1, math.ceil(total / instance.get_capacity(recipe) - 1e-9))
        for recipe, total in totals.items()
    }


def _add_strengthening(
    gp: Any,
    model: Any,
    instance: Instance,
    x: dict[tuple[int, int, int], Any],
    y: dict[tuple[int, int, int], Any],
    start: dict[tuple[int, int], Any],
    finish: dict[tuple[int, int], Any],
    cmax: Any,
    batch_count: int,
) -> None:
    """Add constraints that tighten the relaxation without removing any optimum.

    (S1) Y[j,b,e] >= X[i,j,b] for lots i of recipe e. Disaggregates (3), so a
         used slot has Y = 1 in the relaxation as well.
    (S2) F[j,b] - S[j,b] >= sum_e P_e Y[j,b,e]. A batch of recipe e lasts P_e.
    (S3) z[j,b+1] <= z[j,b] with z[j,b] = sum_e Y[j,b,e]. Used slots come
         first on each machine; any schedule can be renumbered this way.
    (S4) sum_b z[j,b] >= sum_b z[j+1,b]. Machines are identical, so they can
         be ordered by their number of batches.
    (S5) sum_e n_e^min <= sum_{j,b} Y[j,b,e] per recipe, with
         n_e^min = ceil(sum_{i in J_e} s_i / UB_e).
    (S6) r_min + sum_{b,e} P_e Y[j,b,e] <= Cmax per machine. Batches on one
         machine are disjoint, start no earlier than r_min, finish by Cmax.
    (S7) Cmax >= r_i + p_i for every lot.
    Applying a permutation of machines and a renumbering of used slots to an
    optimal schedule satisfies S3-S4 and keeps its makespan; S1, S2 and S5-S7
    hold for every feasible schedule.
    """
    machines = range(instance.n_machines)
    batches = range(batch_count)
    recipe_time = recipe_processing_times(instance)
    recipes = sorted(recipe_time)
    lots_by_recipe = {recipe: [i for i, lot in enumerate(instance.lots) if lot.recipe == recipe] for recipe in recipes}
    used = {(j, b): gp.quicksum(y[j, b, e] for e in recipes) for j in machines for b in batches}

    for j in machines:
        for b in batches:
            for e in recipes:
                for i in lots_by_recipe[e]:
                    model.addConstr(y[j, b, e] >= x[i, j, b], name=f"S1_{j}_{b}_{e}_{i}")
            model.addConstr(
                finish[j, b] - start[j, b] >= gp.quicksum(recipe_time[e] * y[j, b, e] for e in recipes),
                name=f"S2_{j}_{b}",
            )
            if b + 1 < batch_count:
                model.addConstr(used[j, b + 1] <= used[j, b], name=f"S3_{j}_{b}")
    for j in range(instance.n_machines - 1):
        model.addConstr(
            gp.quicksum(used[j, b] for b in batches) >= gp.quicksum(used[j + 1, b] for b in batches),
            name=f"S4_{j}",
        )
    for e, minimum in min_batches_by_recipe(instance).items():
        model.addConstr(
            gp.quicksum(y[j, b, e] for j in machines for b in batches) >= minimum,
            name=f"S5_{e}",
        )
    r_min = min(lot.release_time for lot in instance.lots)
    for j in machines:
        model.addConstr(
            r_min + gp.quicksum(recipe_time[e] * y[j, b, e] for b in batches for e in recipes) <= cmax,
            name=f"S6_{j}",
        )
    cmax.LB = max(lot.release_time + lot.processing_time for lot in instance.lots)


def _set_mip_start(
    instance: Instance,
    x: dict[tuple[int, int, int], Any],
    y: dict[tuple[int, int, int], Any],
    start: dict[tuple[int, int], Any],
    finish: dict[tuple[int, int], Any],
    schedule: Sequence[dict[str, object]],
    batch_count: int,
    ordered: bool,
) -> None:
    """Load a decoded schedule as a MIP start.

    Used slots are renumbered from 0 by start time on each machine and, when
    ``ordered`` is set, machines are relabelled by decreasing batch count, so
    the start satisfies the symmetry-breaking constraints S3-S4.
    """
    position = {lot.idx: i for i, lot in enumerate(instance.lots)}
    per_machine: dict[int, list[dict[str, object]]] = {j: [] for j in range(instance.n_machines)}
    for entry in schedule:
        per_machine[int(entry["machine"])].append(entry)
    order = list(range(instance.n_machines))
    if ordered:
        order.sort(key=lambda j: (-len(per_machine[j]), j))
    for var in x.values():
        var.Start = 0.0
    for var in y.values():
        var.Start = 0.0
    for new_machine, old_machine in enumerate(order):
        entries = sorted(per_machine[old_machine], key=lambda entry: float(entry["start_time"]))
        if len(entries) > batch_count:
            raise ValueError("Start schedule uses more slots than the model provides")
        last_finish = 0.0
        for slot, entry in enumerate(entries):
            for idx in entry["lot_indices"]:
                x[position[int(idx)], new_machine, slot].Start = 1.0
            y[new_machine, slot, int(entry["recipe"])].Start = 1.0
            start[new_machine, slot].Start = float(entry["start_time"])
            finish[new_machine, slot].Start = float(entry["finish_time"])
            last_finish = float(entry["finish_time"])
        for slot in range(len(entries), batch_count):
            start[new_machine, slot].Start = last_finish
            finish[new_machine, slot].Start = last_finish


def solve_files(
    files: Sequence[str | Path],
    output_path: str | Path,
    n_machines: int,
    time_limit: float = 3600.0,
    mip_gap: float = 0.0,
    threads: int = 0,
    solver_log: bool = False,
) -> list[GurobiMIPResult]:
    """Solve Excel instances and save incremental paper-compatible CSV results."""
    paths = expand_excel_inputs(files)
    results: list[GurobiMIPResult] = []
    for index, path in enumerate(paths, start=1):
        print(f"[gurobi-mip] instance={index}/{len(paths)} file={path}", flush=True)
        instance = load_instance_from_excel(path, n_machines=n_machines)
        result = solve_gurobi_mip(
            instance,
            time_limit=time_limit,
            mip_gap=mip_gap,
            threads=threads,
            solver_log=solver_log,
        )
        results.append(result)
        save_results(results, output_path)
        print(
            f"[gurobi-mip] status={result.status} cmax={result.objective} "
            f"bound={result.best_bound} gap={result.mip_gap} runtime_s={result.runtime_s:.3f}",
            flush=True,
        )
    return results


def save_results(results: Sequence[GurobiMIPResult], output_path: str | Path) -> Path:
    """Write Gurobi MIP result rows to CSV."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(asdict(results[0]))
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(asdict(result) for result in results)
    return path


def paper_batch_slots(n_lots: int, n_machines: int) -> int:
    """Return the authors' per-machine batch bound floor(N/M)."""
    if n_lots < 1:
        raise ValueError("n_lots must be positive")
    if n_machines < 1:
        raise ValueError("n_machines must be positive")
    slots = int(n_lots / n_machines)
    if slots < 1:
        raise ValueError("The paper formulation requires n_lots >= n_machines")
    return slots


def expand_excel_inputs(inputs: Sequence[str | Path]) -> list[Path]:
    """Expand files and folders into naturally sorted job-attribute workbooks."""
    files: list[Path] = []
    for value in inputs:
        path = Path(value)
        if path.is_dir():
            files.extend(
                candidate
                for candidate in path.glob("*.xlsx")
                if "job attributes" in candidate.name.casefold()
            )
        elif path.is_file():
            files.append(path)
        else:
            raise FileNotFoundError(f"Excel input does not exist: {path}")
    if not files:
        raise ValueError("No job-attribute .xlsx files found in the requested inputs")
    return sorted(files, key=_natural_path_key)


def parse_args() -> argparse.Namespace:
    """Parse paper-compatible Gurobi MIP command-line arguments."""
    parser = argparse.ArgumentParser(description="Solve BPM with the Nguyen-Sheen Gurobi MIP")
    parser.add_argument("files", nargs="+", help="Excel instance paths or folders")
    parser.add_argument("--machines", type=int, required=True)
    parser.add_argument("--time-limit", type=float, default=3600.0)
    parser.add_argument("--mip-gap", type=float, default=0.0)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--output-path", default="test_results/mip_results/gurobi_mip.csv")
    parser.add_argument("--solver-log", action="store_true")
    return parser.parse_args()


def main() -> None:
    """Run the Nguyen-Sheen Gurobi MIP for requested files."""
    args = parse_args()
    results = solve_files(
        args.files,
        args.output_path,
        n_machines=args.machines,
        time_limit=args.time_limit,
        mip_gap=args.mip_gap,
        threads=args.threads,
        solver_log=args.solver_log,
    )
    print(f"[gurobi-mip] completed={len(results)} results={Path(args.output_path).resolve()}")


def _require_gurobi() -> tuple[Any, Any]:
    try:
        import gurobipy as gp
        from gurobipy import GRB
    except ImportError as exc:
        raise RuntimeError(
            "gurobipy is required. Install it with: python -m pip install gurobipy"
        ) from exc
    return gp, GRB


def _normalize_status(status: int, grb: Any) -> str:
    names = {
        int(grb.OPTIMAL): "optimal",
        int(grb.INFEASIBLE): "infeasible",
        int(grb.INF_OR_UNBD): "infeasible_or_unbounded",
        int(grb.UNBOUNDED): "unbounded",
        int(grb.TIME_LIMIT): "limit_reached",
        int(grb.NODE_LIMIT): "limit_reached",
        int(grb.ITERATION_LIMIT): "limit_reached",
        int(grb.INTERRUPTED): "interrupted",
    }
    return names.get(status, f"status_{status}")


def _has_bound(status: int, grb: Any) -> bool:
    return status not in {int(grb.LOADED), int(grb.INPROGRESS)}


def _validate_solution(
    instance: Instance,
    x: dict[tuple[int, int, int], Any],
    y: dict[tuple[int, int, int], Any],
    start: dict[tuple[int, int], Any],
    finish: dict[tuple[int, int], Any],
    batch_count: int,
) -> None:
    tolerance = 1e-5
    assigned: list[int] = []
    for machine in range(instance.n_machines):
        previous_finish = 0.0
        for batch in range(batch_count):
            lots = [
                lot
                for lot in range(instance.n_lots)
                if float(x[lot, machine, batch].X) > 0.5
            ]
            if not lots:
                continue
            assigned.extend(lots)
            lot_data = [instance.lots[lot] for lot in lots]
            recipes = {lot.recipe for lot in lot_data}
            if len(recipes) != 1:
                raise RuntimeError("Gurobi returned a mixed-recipe batch")
            recipe = next(iter(recipes))
            if float(y[machine, batch, recipe].X) <= 0.5:
                raise RuntimeError("Gurobi returned an inactive recipe for a used batch")
            if sum(lot.size for lot in lot_data) > instance.get_capacity(recipe) + tolerance:
                raise RuntimeError("Gurobi returned an over-capacity batch")
            start_time = float(start[machine, batch].X)
            finish_time = float(finish[machine, batch].X)
            if start_time + tolerance < previous_finish:
                raise RuntimeError("Gurobi returned overlapping batches")
            for lot_index, lot in zip(lots, lot_data):
                if start_time < lot.release_time - tolerance or start_time > lot.deadline + tolerance:
                    assignment = float(x[lot_index, machine, batch].X)
                    raise RuntimeError(
                        "Gurobi returned a time-window violation for "
                        f"lot {lot.idx}: start={start_time:.9g}, "
                        f"window=[{lot.release_time:.9g}, {lot.deadline:.9g}], "
                        f"X={assignment:.12g}, machine={machine}, batch={batch}"
                    )
                if finish_time - start_time < lot.processing_time - tolerance:
                    raise RuntimeError(f"Gurobi returned insufficient duration for lot {lot.idx}")
            previous_finish = finish_time
    if sorted(assigned) != list(range(instance.n_lots)):
        raise RuntimeError("Gurobi did not assign every lot exactly once")


def _decode_schedule(
    instance: Instance,
    x: dict[tuple[int, int, int], Any],
    start: dict[tuple[int, int], Any],
    finish: dict[tuple[int, int], Any],
    batch_count: int,
) -> list[dict[str, object]]:
    schedule: list[dict[str, object]] = []
    for machine in range(instance.n_machines):
        for batch in range(batch_count):
            lots = [lot for lot in range(instance.n_lots) if float(x[lot, machine, batch].X) > 0.5]
            if not lots:
                continue
            recipe = instance.lots[lots[0]].recipe
            schedule.append(
                {
                    "machine": machine,
                    "batch_slot": batch,
                    "recipe": recipe,
                    "lot_indices": [instance.lots[lot].idx for lot in lots],
                    "total_size": sum(instance.lots[lot].size for lot in lots),
                    "capacity": instance.get_capacity(recipe),
                    "start_time": float(start[machine, batch].X),
                    "finish_time": float(finish[machine, batch].X),
                }
            )
    return schedule


def _natural_path_key(path: Path) -> str:
    return re.sub(
        r"\d+",
        lambda match: f"{int(match.group()):020d}",
        str(path).casefold(),
    )


def _safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_") or "bpm_mip"


if __name__ == "__main__":
    main()
