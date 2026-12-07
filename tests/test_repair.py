"""Unit tests for ALNS repair insertion evaluation."""

from __future__ import annotations

import random
import unittest

from alns.destroy import D_rand
from alns.greedy_init import GreedyInitializer
from alns.repair import R_greedy, R_rand, R_regret, _candidate_moves
from alns.solution import Solution
from data.generator import InstanceGenerator
from data.instance import Lot


class RepairOperatorTests(unittest.TestCase):
    """Validate optimized repair logic against full-solution simulation."""

    def setUp(self) -> None:
        """Create a reproducible partial schedule for repair tests."""
        instance = InstanceGenerator(seed=31).generate_training_small("repair", 20, 2)
        complete = GreedyInitializer(instance).solve()
        self.partial = D_rand(complete, 0.4, rng=random.Random(7))

    def test_should_match_clone_based_candidate_costs(self) -> None:
        """Ensure fast candidate evaluation preserves all feasible insertion costs."""
        for lot in self.partial.unassigned_lots:
            fast = {
                (move.machine_idx, move.position, move.batch_idx): move.cost
                for move in _candidate_moves(self.partial, lot)
            }
            brute_force = self._brute_force_moves(self.partial, lot)

            self.assertEqual(fast.keys(), brute_force.keys())
            for key, cost in fast.items():
                self.assertAlmostEqual(cost, brute_force[key])

    def test_should_keep_all_repair_operators_feasible(self) -> None:
        """Ensure in-place move application still returns complete feasible clones."""
        for repair in (R_greedy, R_regret, R_rand):
            repaired = repair(self.partial, rng=random.Random(11))

            self.assertTrue(repaired.is_feasible)
            self.assertFalse(repaired.unassigned_lots)
            self.assertTrue(self.partial.unassigned_lots)

    @staticmethod
    def _brute_force_moves(solution: Solution, lot: Lot) -> dict[tuple[int, int, int | None], float]:
        moves: dict[tuple[int, int, int | None], float] = {}
        next_batch_idx = max((batch.idx for batch in solution.get_all_batches()), default=-1) + 1

        for machine in solution.machines:
            for position, batch in enumerate(machine.schedule):
                if not batch.can_add_lot(lot):
                    continue
                trial = solution.clone()
                trial_batch = trial.machines[machine.idx].schedule[position]
                trial_batch.add_lot(lot)
                trial.unassigned_lots.discard(lot)
                trial.update_timeline()
                if RepairOperatorTests._scheduled_batches_are_feasible(trial):
                    moves[(machine.idx, position, batch.idx)] = trial.makespan

            for position in range(len(machine.schedule) + 1):
                trial = solution.clone()
                new_batch = trial.instance.make_empty_batch(next_batch_idx, lot.recipe)
                if not new_batch.can_add_lot(lot):
                    continue
                new_batch.add_lot(lot)
                trial.machines[machine.idx].schedule.insert(position, new_batch)
                trial.unassigned_lots.discard(lot)
                trial.update_timeline()
                if RepairOperatorTests._scheduled_batches_are_feasible(trial):
                    moves[(machine.idx, position, None)] = trial.makespan

        return moves

    @staticmethod
    def _scheduled_batches_are_feasible(solution: Solution) -> bool:
        return all(
            batch.start_time is not None
            and (batch.latest_start is None or batch.start_time <= batch.latest_start + 1e-9)
            for machine in solution.machines
            for batch in machine.schedule
        )


if __name__ == "__main__":
    unittest.main()
