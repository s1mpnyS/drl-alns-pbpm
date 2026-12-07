"""Regression tests for the Nguyen-Sheen decomposition heuristic wrapper."""

from __future__ import annotations

import unittest

from BPM_DH import _parse_instance_identity, solve_dh
from data.instance import Instance, Lot


class NguyenSheenDHTests(unittest.TestCase):
    """Ensure the wrapper preserves the active logic in the authors' script."""

    def test_should_match_original_script_oracle(self) -> None:
        """Match the original script's Cmax, batches, and machine sequences."""
        raw_lots = [
            (0, 2, 2, 3, 11, 15),
            (1, 0, 6, 7, 2, 35),
            (2, 2, 1, 3, 11, 15),
            (3, 1, 8, 9, 16, 45),
            (4, 1, 2, 9, 3, 45),
            (5, 0, 4, 7, 0, 35),
            (6, 1, 3, 9, 19, 45),
            (7, 2, 11, 3, 24, 15),
            (8, 0, 6, 7, 22, 35),
            (9, 0, 8, 7, 0, 35),
            (10, 2, 1, 3, 11, 15),
            (11, 0, 3, 7, 26, 35),
            (12, 2, 15, 3, 10, 15),
            (13, 1, 4, 9, 30, 45),
            (14, 1, 8, 9, 14, 45),
            (15, 0, 5, 7, 11, 35),
            (16, 1, 7, 9, 6, 45),
            (17, 0, 1, 7, 17, 35),
            (18, 0, 6, 7, 13, 35),
            (19, 1, 8, 9, 0, 45),
        ]
        instance = Instance(
            name="20 lot_3 machine/r1R1s1-1-job attributes",
            lots=[Lot(*values) for values in raw_lots],
            n_machines=3,
            n_recipes=3,
            capacity_per_recipe={0: 61.0, 1: 61.0, 2: 66.0},
        )

        solution = solve_dh(instance)

        self.assertEqual(solution.status, "feasible")
        self.assertEqual(solution.cmax, 39.0)
        self.assertEqual(solution.machine_batches, {1: [27, 30], 2: [33, 34], 3: [7]})
        self.assertEqual(
            solution.batches,
            {
                7: [7],
                27: [1, 5, 9],
                30: [8, 11, 15, 17, 18],
                33: [0, 2, 10, 12],
                34: [3, 4, 6, 13, 14, 16, 19],
            },
        )

    def test_should_parse_generated_instance_identity(self) -> None:
        """Parse fixed generated data names without requiring benchmark labels."""
        self.assertEqual(
            _parse_instance_identity("100 lot_10 machine_5 recipe/n100_m10_e5-10"),
            ("n100_m10_e5", 10),
        )


if __name__ == "__main__":
    unittest.main()
