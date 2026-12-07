"""Repair operators for BPM ALNS neighborhoods."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Optional

from data.instance import Batch, Lot
from alns.solution import Solution


@dataclass(frozen=True)
class InsertionMove:
    """A feasible lot insertion candidate."""

    lot: Lot
    machine_idx: int
    position: int
    batch_idx: Optional[int]
    cost: float


def _rng_or_default(rng: Optional[random.Random]) -> random.Random:
    return rng if rng is not None else random.Random()


def _choose_tie(moves: list[InsertionMove], rng: Optional[random.Random]) -> InsertionMove:
    """Choose reproducibly among equivalent insertion moves when an RNG is supplied."""
    return rng.choice(moves) if rng is not None else moves[0]


def _next_batch_idx(solution: Solution) -> int:
    used = [batch.idx for batch in solution.get_all_batches()]
    return max(used, default=-1) + 1


def _apply_move(solution: Solution, move: InsertionMove) -> Solution:
    lot = move.lot
    machine = solution.machines[move.machine_idx]

    if move.batch_idx is None:
        batch = solution.instance.make_empty_batch(_next_batch_idx(solution), lot.recipe)
        batch.add_lot(lot)
        batch.machine_idx = machine.idx
        machine.schedule.insert(move.position, batch)
    else:
        target = next(batch for batch in machine.schedule if batch.idx == move.batch_idx)
        target.add_lot(lot)

    solution.unassigned_lots.discard(lot)
    solution.update_timeline()
    return solution


def _candidate_cost(
    solution: Solution,
    lot: Lot,
    machine_idx: int,
    position: int,
    batch_idx: Optional[int],
) -> Optional[float]:
    """Return makespan for one insertion without cloning the full solution."""
    machine = solution.machines[machine_idx]
    current_time = 0.0

    def advance(earliest_start: float, latest_start: float, processing_time: float) -> bool:
        nonlocal current_time
        start_time = max(current_time, earliest_start)
        if start_time > latest_start + 1e-9:
            return False
        current_time = start_time + processing_time
        return True

    for schedule_position in range(len(machine.schedule) + 1):
        if batch_idx is None and schedule_position == position:
            if not advance(lot.release_time, lot.deadline, lot.processing_time):
                return None
        if schedule_position == len(machine.schedule):
            break

        batch = machine.schedule[schedule_position]
        earliest_start = batch.earliest_start or 0.0
        latest_start = batch.latest_start
        processing_time = batch.processing_time or 0.0
        if batch_idx == batch.idx:
            earliest_start = max(earliest_start, lot.release_time)
            latest_start = min(latest_start, lot.deadline) if latest_start is not None else lot.deadline
        if not advance(
            earliest_start,
            latest_start if latest_start is not None else float("inf"),
            processing_time,
        ):
            return None

    other_finish = max(
        (other.finish_time for idx, other in enumerate(solution.machines) if idx != machine_idx),
        default=0.0,
    )
    return max(current_time, other_finish)


def _candidate_moves(solution: Solution, lot: Lot) -> list[InsertionMove]:
    moves: list[InsertionMove] = []

    for machine in solution.machines:
        for position, batch in enumerate(machine.schedule):
            if not batch.can_add_lot(lot):
                continue
            cost = _candidate_cost(solution, lot, machine.idx, position, batch.idx)
            if cost is not None:
                moves.append(
                    InsertionMove(
                        lot=lot,
                        machine_idx=machine.idx,
                        position=position,
                        batch_idx=batch.idx,
                        cost=cost,
                    )
                )

        for position in range(len(machine.schedule) + 1):
            new_batch = solution.instance.make_empty_batch(-1, lot.recipe)
            if not new_batch.can_add_lot(lot):
                continue
            cost = _candidate_cost(solution, lot, machine.idx, position, None)
            if cost is not None:
                moves.append(
                    InsertionMove(
                        lot=lot,
                        machine_idx=machine.idx,
                        position=position,
                        batch_idx=None,
                        cost=cost,
                    )
                )

    return sorted(moves, key=lambda move: move.cost)


def R_greedy(solution: Solution, rng: Optional[random.Random] = None) -> Solution:
    """Iteratively insert the lot with the best feasible makespan insertion."""
    repaired = solution.clone()

    while repaired.unassigned_lots:
        best_moves: list[InsertionMove] = []
        best_cost = float("inf")
        for lot in sorted(repaired.unassigned_lots, key=lambda item: (item.release_time, item.deadline, item.idx)):
            moves = _candidate_moves(repaired, lot)
            if not moves:
                continue
            move = moves[0]
            if move.cost < best_cost - 1e-9:
                best_cost = move.cost
                best_moves = [move]
            elif math.isclose(move.cost, best_cost, abs_tol=1e-9):
                best_moves.append(move)
        if not best_moves:
            break
        repaired = _apply_move(repaired, _choose_tie(best_moves, rng))

    repaired.update_timeline()
    return repaired


def R_regret(solution: Solution, rng: Optional[random.Random] = None) -> Solution:
    """Apply regret-2 insertion, prioritizing lots with largest second-best loss."""
    repaired = solution.clone()

    while repaired.unassigned_lots:
        selected_moves: list[InsertionMove] = []
        selected_regret = -float("inf")
        selected_cost = float("inf")

        for lot in sorted(repaired.unassigned_lots, key=lambda item: item.idx):
            moves = _candidate_moves(repaired, lot)
            if not moves:
                continue
            best = moves[0]
            second_cost = moves[1].cost if len(moves) > 1 else float("inf")
            regret = second_cost - best.cost
            if regret > selected_regret or (regret == selected_regret and best.cost < selected_cost - 1e-9):
                selected_regret = regret
                selected_cost = best.cost
                selected_moves = [best]
            elif regret == selected_regret and math.isclose(best.cost, selected_cost, abs_tol=1e-9):
                selected_moves.append(best)

        if not selected_moves:
            break
        repaired = _apply_move(repaired, _choose_tie(selected_moves, rng))

    repaired.update_timeline()
    return repaired


def R_rand(solution: Solution, rng: Optional[random.Random] = None) -> Solution:
    """Insert unassigned lots using random feasible insertion choices."""
    local_rng = _rng_or_default(rng)
    repaired = solution.clone()

    while repaired.unassigned_lots:
        lots = list(repaired.unassigned_lots)
        local_rng.shuffle(lots)
        inserted = False
        for lot in lots:
            moves = _candidate_moves(repaired, lot)
            if not moves:
                continue
            repaired = _apply_move(repaired, local_rng.choice(moves))
            inserted = True
            break
        if not inserted:
            break

    repaired.update_timeline()
    return repaired
