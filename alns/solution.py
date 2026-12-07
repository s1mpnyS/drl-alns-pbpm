"""Solution representation and schedule timeline utilities."""

from __future__ import annotations

from typing import List, Set

from data.instance import Batch, Instance, Lot, Machine


class Solution:
    """Represent a complete or partial BPM schedule."""

    def __init__(self, instance: Instance) -> None:
        """Create an empty schedule for an instance."""
        self.instance = instance
        self.machines: List[Machine] = self.instance.make_machines()
        self.unassigned_lots: Set[Lot] = set(self.instance.lots)

    def clone(self) -> "Solution":
        """Deep-copy machines and batches while sharing immutable lot objects."""
        new_sol = Solution(self.instance)
        new_sol.unassigned_lots = set(self.unassigned_lots)

        for idx, machine in enumerate(self.machines):
            new_machine = new_sol.machines[idx]
            for batch in machine.schedule:
                new_batch = Batch(
                    idx=batch.idx,
                    recipe=batch.recipe,
                    capacity=batch.capacity,
                )
                new_batch.lots = list(batch.lots)
                new_batch._current_size = batch._current_size
                new_batch.machine_idx = batch.machine_idx
                new_batch.start_time = batch.start_time
                new_batch.finish_time = batch.finish_time
                new_machine.schedule.append(new_batch)
            new_machine.available_time = machine.available_time

        return new_sol

    def update_timeline(self) -> None:
        """Recompute start and finish times for all batches on all machines."""
        for machine in self.machines:
            current_time = 0.0
            for batch in machine.schedule:
                batch.machine_idx = machine.idx
                earliest_start = batch.earliest_start if batch.earliest_start is not None else 0.0
                start_time = max(current_time, earliest_start)
                batch.start_time = start_time
                batch.finish_time = start_time + (batch.processing_time or 0.0)
                current_time = batch.finish_time
            machine.available_time = current_time

    @property
    def makespan(self) -> float:
        """Return the maximum completion time across machines."""
        if not self.machines:
            return 0.0
        return max(machine.finish_time for machine in self.machines)

    @property
    def is_feasible(self) -> bool:
        """Return whether every lot is assigned and every batch starts within its time window."""
        if self.unassigned_lots:
            return False
        for machine in self.machines:
            for batch in machine.schedule:
                if batch.start_time is None:
                    return False
                latest_start = batch.latest_start
                if latest_start is not None and batch.start_time > latest_start + 1e-9:
                    return False
        return True

    def get_all_batches(self) -> List[Batch]:
        """Return all scheduled batches across machines."""
        batches: list[Batch] = []
        for machine in self.machines:
            batches.extend(machine.schedule)
        return batches

    def __repr__(self) -> str:
        """Return a concise solution summary."""
        return (
            f"<Solution: C_max={self.makespan:.2f}, "
            f"Unassigned={len(self.unassigned_lots)} lots, Feasible={self.is_feasible}>"
        )

