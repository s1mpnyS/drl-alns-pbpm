"""Greedy construction heuristic for initial BPM schedules."""

from __future__ import annotations

from data.instance import Batch, Instance
from alns.solution import Solution


class GreedyInitializer:
    """Build an initial schedule by batching per recipe and assigning by earliest finish time."""

    def __init__(self, instance: Instance, repair_unassigned: bool = True) -> None:
        """Store the instance used by the construction heuristic."""
        self.instance = instance
        self.repair_unassigned = repair_unassigned

    def solve(self) -> Solution:
        """Construct and return a greedy initial solution."""
        solution = Solution(self.instance)
        batches = self._build_batches()

        for batch in batches:
            if not self._assign_batch_eft(solution, batch):
                solution.unassigned_lots.update(batch.lots)

        solution.update_timeline()
        if self.repair_unassigned and solution.unassigned_lots:
            from alns.repair import R_greedy

            solution = R_greedy(solution)
        return solution

    def _build_batches(self) -> list[Batch]:
        """Build feasible recipe batches sorted by release time and deadline."""
        batches: list[Batch] = []
        next_batch_idx = 0

        for recipe, lots in self.instance.lots_by_recipe.items():
            sorted_lots = sorted(lots, key=lambda lot: (lot.release_time, lot.deadline))
            open_batches: list[Batch] = []
            for lot in sorted_lots:
                batch = next((candidate for candidate in open_batches if candidate.can_add_lot(lot)), None)
                if batch is None:
                    batch = self.instance.make_empty_batch(next_batch_idx, recipe)
                    next_batch_idx += 1
                    open_batches.append(batch)
                    batches.append(batch)
                batch.add_lot(lot)

        return sorted(batches, key=lambda batch: (batch.earliest_start or 0.0, batch.latest_start or float("inf")))

    def _assign_batch_eft(self, solution: Solution, batch: Batch) -> bool:
        """Assign a batch to the machine yielding the earliest feasible finish time."""
        best_machine_idx: int | None = None
        best_finish = float("inf")

        for machine in solution.machines:
            start_time = max(machine.finish_time, batch.earliest_start or 0.0)
            latest_start = batch.latest_start
            if latest_start is not None and start_time > latest_start + 1e-9:
                continue
            finish_time = start_time + (batch.processing_time or 0.0)
            if finish_time < best_finish:
                best_finish = finish_time
                best_machine_idx = machine.idx

        if best_machine_idx is None:
            return False

        assigned = Batch(idx=batch.idx, recipe=batch.recipe, capacity=batch.capacity)
        for lot in batch.lots:
            assigned.add_lot(lot)
            solution.unassigned_lots.discard(lot)
        assigned.machine_idx = best_machine_idx
        solution.machines[best_machine_idx].schedule.append(assigned)
        solution.update_timeline()
        return True
