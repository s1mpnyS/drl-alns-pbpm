"""Unit tests for dataset loading logic."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from openpyxl import Workbook

from data.loader import load_instance_from_excel


class DatasetLoaderTests(unittest.TestCase):
    """Validate Excel dataset parsing by column name."""

    def test_should_load_columns_by_name_when_blank_index_column_exists(self) -> None:
        """Ensure unnamed leading index columns do not shift parsed fields."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "case.xlsx"
            self._write_workbook(
                path,
                [None, "job_id", "recipe_id", "job_size", "release_time", "processing_time", "remaining_life_time", "batch_size_limit"],
                [
                    [99, 7, 2, 11, 4, 3, 30, 67],
                    [100, 8, 2, 12, 5, 3, 30, 67],
                ],
            )

            instance = load_instance_from_excel(path, n_machines=2)

            self.assertEqual(instance.n_lots, 2)
            self.assertEqual(instance.n_machines, 2)
            self.assertEqual(instance.n_recipes, 3)
            self.assertEqual(instance.lots[0].idx, 7)
            self.assertEqual(instance.lots[0].recipe, 2)
            self.assertEqual(instance.lots[0].size, 11.0)
            self.assertEqual(instance.lots[0].release_time, 4.0)
            self.assertEqual(instance.lots[0].processing_time, 3.0)
            self.assertEqual(instance.lots[0].remaining_lifetime, 30.0)
            self.assertEqual(instance.capacity_per_recipe[2], 67.0)

    def test_should_load_columns_by_name_when_empty_columns_are_interleaved(self) -> None:
        """Ensure blank separator columns between named fields are ignored."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "case.xlsx"
            self._write_workbook(
                path,
                ["job_id", "recipe_id", "job_size", None, "release_time", None, "processing_time", None, "remaining_life_time", "batch_size_limit"],
                [[1, 0, 5, None, 12, None, 7, None, 35, 50]],
            )

            instance = load_instance_from_excel(path, n_machines=3)

            self.assertEqual(instance.n_lots, 1)
            self.assertEqual(instance.lots[0].idx, 1)
            self.assertEqual(instance.lots[0].release_time, 12.0)
            self.assertEqual(instance.lots[0].processing_time, 7.0)
            self.assertEqual(instance.capacity_per_recipe[0], 50.0)

    def test_should_raise_when_required_column_is_missing(self) -> None:
        """Ensure malformed workbooks fail with a clear validation error."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "case.xlsx"
            self._write_workbook(
                path,
                ["job_id", "recipe_id", "job_size", "release_time", "processing_time", "batch_size_limit"],
                [[1, 0, 5, 12, 7, 50]],
            )

            with self.assertRaisesRegex(ValueError, "remaining_life_time"):
                load_instance_from_excel(path, n_machines=2)

    def test_should_raise_when_machine_count_cannot_be_inferred(self) -> None:
        """Ensure ambiguous folders require an explicit machine count default."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "case.xlsx"
            self._write_workbook(
                path,
                ["job_id", "recipe_id", "job_size", "release_time", "processing_time", "remaining_life_time", "batch_size_limit"],
                [[1, 0, 5, 12, 7, 35, 50]],
            )

            with self.assertRaisesRegex(ValueError, "Cannot infer n_machines"):
                load_instance_from_excel(path, default_n_machines=None)

    def _write_workbook(self, path: Path, header: list[object], rows: list[list[object]]) -> None:
        workbook = Workbook()
        worksheet = workbook.active
        worksheet.append(header)
        for row in rows:
            worksheet.append(row)
        workbook.save(path)


if __name__ == "__main__":
    unittest.main()

