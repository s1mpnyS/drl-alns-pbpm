"""Unit tests for BPM instance generation."""

from __future__ import annotations

import unittest

from data.generator import PROFILE_GROUPS, InstanceGenerator


class TrainingInstanceGeneratorTests(unittest.TestCase):
    """Validate generated training instances against the benchmark factors."""

    def test_should_use_one_remaining_lifetime_factor_per_small_instance(self) -> None:
        """Ensure every lot in an instance shares the paper's alpha factor."""
        for seed in range(20):
            instance = InstanceGenerator(seed=seed).generate_training_small(
                name=f"small_{seed}",
                n_lots=20,
                n_machines=2,
            )

            alpha_values = {
                lot.remaining_lifetime / lot.processing_time
                for lot in instance.lots
            }

            self.assertEqual(len(alpha_values), 1)
            self.assertIn(alpha_values.pop(), {5.0, 10.0})

    def test_should_cover_all_large_benchmark_combinations_for_lot100(self) -> None:
        """Ensure lot100 balances all machine and recipe factor combinations."""
        expected = {
            (n_machines, n_recipes)
            for n_machines in (10, 30, 50)
            for n_recipes in (5, 10, 15, 20)
        }
        observed = {
            (n_machines, n_recipes)
            for n_lots, n_machines, n_recipes, family, weight in PROFILE_GROUPS["lot100"]
            if n_lots == 100 and family == "large_tw" and weight == 1
        }

        self.assertEqual(observed, expected)
        self.assertEqual(len(PROFILE_GROUPS["lot100"]), 12)

    def test_should_add_hard_time_windows_to_large_distribution(self) -> None:
        """Ensure N=100 keeps large factors while adding large-scale time windows."""
        observed_alphas: set[float] = set()
        observed_release_bounds: set[float] = set()

        for seed in range(100):
            instance = InstanceGenerator(seed=seed).generate_training_large_tw(
                name=f"large_tw_{seed}",
                n_machines=(10, 30, 50)[seed % 3],
                n_recipes=(5, 10, 15, 20)[seed % 4],
            )
            alpha_values = {
                lot.remaining_lifetime / lot.processing_time
                for lot in instance.lots
            }

            self.assertEqual(instance.n_lots, 100)
            self.assertEqual(len(alpha_values), 1)
            observed_alphas.update(alpha_values)
            observed_release_bounds.add(max(lot.release_time for lot in instance.lots))
            self.assertTrue(all(capacity == 1.0 for capacity in instance.capacity_per_recipe.values()))
            self.assertTrue(all(0.01 <= lot.size <= 1.0 for lot in instance.lots))
            self.assertTrue(
                all(abs(lot.size * 100 - round(lot.size * 100)) < 1e-9 for lot in instance.lots)
            )
            self.assertTrue(all(float(lot.release_time).is_integer() for lot in instance.lots))
            for lot in instance.lots:
                lower = 10.0 * (lot.recipe + 1)
                self.assertLessEqual(lower, lot.processing_time)
                self.assertLessEqual(lot.processing_time, lower + 10.0)

        self.assertEqual(observed_alphas, {20.0, 30.0})
        self.assertTrue(any(maximum <= 60.0 for maximum in observed_release_bounds))
        self.assertTrue(any(maximum > 60.0 for maximum in observed_release_bounds))
        self.assertTrue(all(maximum <= 100.0 for maximum in observed_release_bounds))


if __name__ == "__main__":
    unittest.main()
