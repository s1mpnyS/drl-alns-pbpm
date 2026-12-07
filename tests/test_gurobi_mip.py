"""Unit tests for paper-compatible Gurobi MIP helpers."""

from __future__ import annotations

import unittest

from BPM_Gurobi_MIP import paper_batch_slots


class GurobiMIPHelperTests(unittest.TestCase):
    """Validate model dimensions inherited from the authors' formulation."""

    def test_should_use_authors_floor_batch_bound(self) -> None:
        """Preserve B=floor(N/M) for direct paper comparison."""
        self.assertEqual(paper_batch_slots(15, 2), 7)
        self.assertEqual(paper_batch_slots(15, 3), 5)
        self.assertEqual(paper_batch_slots(20, 2), 10)
        self.assertEqual(paper_batch_slots(20, 3), 6)

    def test_should_reject_more_machines_than_lots(self) -> None:
        """Reject configurations where the authors' bound creates zero slots."""
        with self.assertRaises(ValueError):
            paper_batch_slots(2, 3)


if __name__ == "__main__":
    unittest.main()
