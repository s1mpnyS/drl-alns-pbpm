"""Unit tests for the Gurobi MIP helpers and the strengthened B=N model."""

from __future__ import annotations

import importlib.util
import random
import unittest

from BPM_Gurobi_MIP import min_batches_by_recipe, paper_batch_slots, recipe_processing_times
from data.instance import Instance, Lot

HAS_GUROBI = importlib.util.find_spec("gurobipy") is not None


def tiny_instance(seed: int, n_lots: int = 8, n_machines: int = 2, n_recipes: int = 3) -> Instance | None:
    """Small integer instance; ``None`` if some recipe has no lot."""
    rng = random.Random(seed)
    processing = {recipe: rng.randint(3, 9) for recipe in range(n_recipes)}
    capacity = {recipe: float(rng.choice([10, 12, 15])) for recipe in range(n_recipes)}
    lots = []
    for idx in range(n_lots):
        recipe = rng.randrange(n_recipes)
        lifetime = rng.choice([1, 2, 3]) * processing[recipe]
        lots.append(
            Lot(idx, recipe, float(rng.randint(2, 9)), float(processing[recipe]), float(rng.randint(0, 12)), float(lifetime))
        )
    if len({lot.recipe for lot in lots}) < n_recipes:
        return None
    return Instance(f"tiny_seed{seed}", lots, n_machines, n_recipes, capacity)


class GurobiMIPHelperTests(unittest.TestCase):
    """Validate model dimensions and the constants used by (S5)-(S6)."""

    def test_should_use_authors_floor_batch_bound(self) -> None:
        """Keep B=floor(N/M) available for the original implementation."""
        self.assertEqual(paper_batch_slots(15, 2), 7)
        self.assertEqual(paper_batch_slots(15, 3), 5)
        self.assertEqual(paper_batch_slots(20, 2), 10)
        self.assertEqual(paper_batch_slots(20, 3), 6)

    def test_should_reject_more_machines_than_lots(self) -> None:
        """Reject configurations where the authors' bound creates zero slots."""
        with self.assertRaises(ValueError):
            paper_batch_slots(2, 3)

    def test_should_derive_recipe_bounds(self) -> None:
        """P_e per recipe and ceil(total size / capacity) batches per recipe."""
        lots = [
            Lot(0, 0, 7.0, 6.0, 0.0, 6.0),
            Lot(1, 0, 8.0, 6.0, 0.0, 6.0),
            Lot(2, 1, 3.0, 9.0, 0.0, 9.0),
        ]
        instance = Instance("bounds", lots, 2, 2, {0: 12.0, 1: 15.0})
        self.assertEqual(recipe_processing_times(instance), {0: 6.0, 1: 9.0})
        self.assertEqual(min_batches_by_recipe(instance), {0: 2, 1: 1})


@unittest.skipUnless(HAS_GUROBI, "gurobipy not installed")
class StrengthenedModelTests(unittest.TestCase):
    """Constraints (S1)-(S7) must not change the optimum of the B=N model."""

    def test_should_keep_the_optimal_makespan(self) -> None:
        from BPM_Gurobi_MIP import solve_gurobi_mip, solve_gurobi_mip_with_schedule

        checked = 0
        for seed in range(1, 30):
            for n_lots, n_machines in ((8, 2), (8, 3)):
                instance = tiny_instance(seed, n_lots, n_machines)
                if instance is None:
                    continue
                with self.subTest(seed=seed, n_lots=n_lots, n_machines=n_machines):
                    plain = solve_gurobi_mip(instance, batch_slots=n_lots, time_limit=120, threads=1)
                    strengthened = solve_gurobi_mip(
                        instance, batch_slots=n_lots, time_limit=120, threads=1, strengthen=True,
                    )
                    self.assertEqual(strengthened.status, plain.status)
                    if plain.status != "optimal":
                        continue
                    self.assertEqual(strengthened.objective, plain.objective)
                    _, schedule = solve_gurobi_mip_with_schedule(instance, time_limit=120, threads=1)
                    seeded = solve_gurobi_mip(
                        instance, batch_slots=n_lots, time_limit=120, threads=1,
                        strengthen=True, start_schedule=schedule or None,
                    )
                    self.assertEqual(seeded.objective, plain.objective)
                    checked += 1
        self.assertGreater(checked, 15)


if __name__ == "__main__":
    unittest.main()
