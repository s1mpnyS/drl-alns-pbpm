"""Unit tests for reproducible scalability test-set generation."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from BPM_Generate_Test_Data import generate_fixed_test_set
from data.loader import load_instance_from_excel


class FixedTestDataGeneratorTests(unittest.TestCase):
    """Validate generated Excel compatibility and manifest metadata."""

    def test_should_generate_loadable_200_lot_instance_with_manifest(self) -> None:
        """Ensure scalability instances round-trip through the production loader."""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir) / "scalability"
            manifest_path = generate_fixed_test_set(
                root,
                lot_sizes=(200,),
                configurations=((10, 5),),
                instances_per_config=1,
                seed=1234,
            )

            manifest = pd.read_csv(manifest_path)
            excel_path = root / str(manifest.loc[0, "relative_path"])
            instance = load_instance_from_excel(excel_path, default_n_machines=None)
            self.assertEqual(len(manifest), 1)
            self.assertEqual(instance.n_lots, 200)
            self.assertEqual(instance.n_machines, 10)
            self.assertEqual(instance.n_recipes, 5)
            self.assertTrue(all(lot.remaining_lifetime > 0 for lot in instance.lots))


if __name__ == "__main__":
    unittest.main()
