"""Unit tests for benchmark result identity and ordering logic."""

from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from BPM_Tester import _instance_sort_key, _load_instances, parse_instance_identity, save_evaluation_results


class TesterOutputTests(unittest.TestCase):
    """Validate benchmark file numbering and CSV output."""

    def test_should_extract_code_and_run_from_standard_file_name(self) -> None:
        """Ensure the benchmark run comes from the number before job attributes."""
        identity = parse_instance_identity(
            "15 lot_2 machine/r1R1s1-10-job attributes 122020 (2021_08_09 13_56_23 UTC)"
        )

        self.assertEqual(identity, ("r1R1s1", 10))

    def test_should_extract_run_when_file_name_contains_only_number(self) -> None:
        """Ensure shortened numeric file names retain their true run number."""
        self.assertEqual(parse_instance_identity("r1R1s1/7"), ("r1R1s1", 7))
        self.assertEqual(parse_instance_identity("15 lot_2 machine/3"), ("15 lot_2 machine", 3))

    def test_should_extract_run_from_generated_instance_name(self) -> None:
        """Ensure generated-data evaluation remains compatible with result sorting."""
        self.assertEqual(parse_instance_identity("lot15_0007"), ("lot15", 7))

    def test_should_sort_runs_numerically_instead_of_lexically(self) -> None:
        """Ensure run 10 is placed after runs 1 and 2."""
        instances = [
            SimpleNamespace(name="15 lot_2 machine/r1R1s1-10-job attributes"),
            SimpleNamespace(name="15 lot_2 machine/r1R1s1-2-job attributes"),
            SimpleNamespace(name="15 lot_2 machine/r1R1s1-1-job attributes"),
        ]

        ordered = sorted(instances, key=_instance_sort_key)

        self.assertEqual([parse_instance_identity(item.name)[1] for item in ordered], [1, 2, 10])

    def test_should_write_auditable_csv_columns(self) -> None:
        """Ensure result files preserve both parsed identity and source file."""
        row = {
            "dataset_group": "15 lot_2 machine",
            "problem_code": "r1R1s1",
            "run": 1,
            "source_file": "r1R1s1-1-job attributes",
            "greedy_cmax": 40.0,
            "greedy_runtime_s": 0.01,
            "alns_rw_cmax": 38.0,
            "alns_rw_runtime_s": 0.2,
            "alns_drl_cmax": 37.0,
            "alns_drl_runtime_s": 0.3,
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            path = save_evaluation_results([row], Path(tmpdir) / "results.csv")
            with path.open(encoding="utf-8-sig") as file:
                saved = list(csv.DictReader(file))

        self.assertEqual(saved[0]["problem_code"], "r1R1s1")
        self.assertEqual(saved[0]["run"], "1")
        self.assertEqual(saved[0]["source_file"], "r1R1s1-1-job attributes")

    def test_should_load_multiple_dataset_folders_with_inferred_machine_counts(self) -> None:
        """Combine fixed configurations while applying the instance limit globally."""
        args = SimpleNamespace(
            data_source="dataset",
            dataset_dir=["config-a", "config-b"],
            dataset_default_machines=10,
            instances=40,
        )
        first = [SimpleNamespace(name=f"a-{index}") for index in range(10)]
        second = [SimpleNamespace(name=f"b-{index}") for index in range(10)]

        with patch("BPM_Tester.load_dataset", side_effect=[first, second]) as loader:
            instances = _load_instances(args)

        self.assertEqual(len(instances), 20)
        self.assertEqual(loader.call_args_list[0].kwargs, {"default_n_machines": None, "limit": 40})
        self.assertEqual(loader.call_args_list[1].kwargs, {"default_n_machines": None, "limit": 30})


if __name__ == "__main__":
    unittest.main()
