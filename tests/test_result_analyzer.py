"""Unit tests for publication-ready BPM result aggregation."""

from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from BPM_Result_Analyzer import _parse_configuration, analyze_results


class ResultAnalyzerTests(unittest.TestCase):
    """Validate instance joins, gap direction, and paired summaries."""

    def test_should_parse_small_and_large_configuration_names(self) -> None:
        """Infer N, M, and E from benchmark and generated folder labels."""
        self.assertEqual(_parse_configuration("20 lot_3 machine", 3), (20, 3, 3))
        self.assertEqual(_parse_configuration("100 lot_50 machine_20 recipe", 3), (100, 50, 20))

    def test_should_merge_methods_and_summarize_paired_outcomes(self) -> None:
        """Create detailed, Avg GAP, method, and statistical outputs from known rows."""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            test_path = root / "tester.csv"
            dh_path = root / "dh.csv"
            mip_path = root / "mip.csv"
            output = root / "analysis"
            group = "20 lot_2 machine"
            sources = ["case-1", "case-2", "case-3"]
            self._write_csv(
                test_path,
                [
                    {
                        "dataset_group": group,
                        "problem_code": "case",
                        "run": index,
                        "source_file": source,
                        "greedy_cmax": greedy,
                        "greedy_runtime_s": 0.01,
                        "alns_rw_cmax": rw,
                        "alns_rw_runtime_s": 0.1,
                        "alns_drl_cmax": drl,
                        "alns_drl_runtime_s": 0.2,
                    }
                    for index, (source, greedy, rw, drl) in enumerate(
                        zip(sources, [12, 14, 16], [11, 13, 15], [10, 13, 14]),
                        start=1,
                    )
                ],
            )
            self._write_csv(
                dh_path,
                [
                    {
                        "dataset_group": group,
                        "problem_code": "case",
                        "run": index,
                        "source_file": source,
                        "machines": 2,
                        "lots": 20,
                        "status": "feasible",
                        "dh_cmax": cmax,
                        "dh_runtime_s": 0.02,
                        "n_batches": 4,
                    }
                    for index, (source, cmax) in enumerate(zip(sources, [12, 13, 16]), start=1)
                ],
            )
            self._write_csv(
                mip_path,
                [
                    {
                        "instance": f"{group}/{source}",
                        "status": "optimal",
                        "objective": cmax,
                        "runtime_s": 1.0,
                    }
                    for source, cmax in zip(sources, [9, 12, 13])
                ],
            )

            artifacts = analyze_results([test_path], output, [dh_path], [mip_path])

            detailed = pd.read_csv(artifacts["instance_results"])
            gaps = pd.read_csv(artifacts["gap_summary"])
            methods = pd.read_csv(artifacts["method_summary"])
            problem_codes = pd.read_csv(artifacts["problem_code_summary"])
            overall = pd.read_csv(artifacts["overall_summary"])
            optimality = pd.read_csv(artifacts["optimality_gap_summary"])
            tests = pd.read_csv(artifacts["paired_tests"])
            rw = gaps[gaps["comparison"] == "DRL-ALNS vs ALNS-RW"].iloc[0]

            self.assertEqual(len(detailed), 3)
            self.assertEqual((int(rw["wins"]), int(rw["ties"]), int(rw["losses"])), (2, 1, 0))
            self.assertGreater(float(rw["avg_gap_pct"]), 0.0)
            self.assertEqual(set(methods["method"]), {"Greedy", "ALNS-RW", "DRL-ALNS", "DH", "MIP"})
            self.assertEqual(len(problem_codes), 1)
            self.assertEqual(int(problem_codes.iloc[0]["instances"]), 3)
            self.assertEqual(int(overall.iloc[0]["drl_optimal_hits"]), 0)
            self.assertEqual(
                set(optimality["method"]), {"Greedy", "ALNS-RW", "DH", "DRL-ALNS"}
            )
            drl_gap = optimality[optimality["method"] == "DRL-ALNS"].iloc[0]
            self.assertAlmostEqual(float(drl_gap["median_gap_pct"]), 100.0 / 12.0)
            self.assertIn("friedman", set(tests["test"]))
            self.assertIn("wilcoxon", set(tests["test"]))

    def test_should_build_five_method_ablation_statistics(self) -> None:
        """Use canonical baselines and distinguish both DRL ablation policies."""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            full_path = root / "full.csv"
            no_sa_path = root / "no_sa.csv"
            quality_path = root / "quality.csv"
            group = "100 lot_10 machine_20 recipe"
            sources = [f"case-{index}" for index in range(1, 5)]

            def rows(drl_values: list[int]) -> list[dict[str, object]]:
                return [
                    {
                        "dataset_group": group,
                        "problem_code": "case",
                        "run": index,
                        "source_file": source,
                        "greedy_cmax": 120 + index,
                        "greedy_runtime_s": 0.01,
                        "alns_rw_cmax": 110 + index,
                        "alns_rw_runtime_s": 0.1,
                        "alns_drl_cmax": drl,
                        "alns_drl_runtime_s": 0.2,
                    }
                    for index, (source, drl) in enumerate(zip(sources, drl_values), start=1)
                ]

            self._write_csv(full_path, rows([100, 101, 102, 103]))
            self._write_csv(no_sa_path, rows([104, 105, 106, 107]))
            self._write_csv(quality_path, rows([103, 104, 105, 106]))

            artifacts = analyze_results(
                [full_path],
                root / "analysis",
                no_sa_inputs=[no_sa_path],
                quality_only_inputs=[quality_path],
            )
            summary = pd.read_csv(artifacts["ablation_summary"])
            tests = pd.read_csv(artifacts["ablation_tests"])

            self.assertEqual(
                set(summary["method"]),
                {"Greedy", "ALNS-RW", "DRL-NoSA", "DRL-StateQualityOnly", "DRL-ALNS Full"},
            )
            self.assertEqual((tests["test"] == "friedman").sum(), 1)
            self.assertEqual((tests["test"] == "wilcoxon").sum(), 4)
            self.assertTrue(tests.loc[tests["test"] == "wilcoxon", "p_value_holm"].notna().all())

    def test_should_include_all_mip_objectives_in_gap_analysis(self) -> None:
        """Use every available MIP objective in GAP summaries and paired tests."""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            group = "15 lot_2 machine"
            sources = ["case-1", "case-2"]
            common = [
                {
                    "dataset_group": group,
                    "problem_code": "case",
                    "run": index,
                    "source_file": source,
                    "greedy_cmax": value + 2,
                    "greedy_runtime_s": 0.01,
                    "alns_rw_cmax": value + 1,
                    "alns_rw_runtime_s": 0.1,
                    "alns_drl_cmax": value,
                    "alns_drl_runtime_s": 0.2,
                }
                for index, (source, value) in enumerate(zip(sources, [10, 20]), start=1)
            ]
            self._write_csv(root / "test.csv", common)
            self._write_csv(
                root / "mip.csv",
                [
                    {"instance": f"{group}/case-1", "status": "optimal", "objective": 10, "runtime_s": 1},
                    {"instance": f"{group}/case-2", "status": "limit_reached", "objective": 18, "runtime_s": 2},
                ],
            )

            artifacts = analyze_results(
                [root / "test.csv"], root / "analysis", mip_inputs=[root / "mip.csv"]
            )
            overall = pd.read_csv(artifacts["overall_summary"]).iloc[0]
            optimality = pd.read_csv(artifacts["optimality_gap_summary"])
            tests = pd.read_csv(artifacts["paired_tests"])

            self.assertEqual(int(overall["mip_available"]), 2)
            self.assertEqual(int(overall["mip_optimal"]), 1)
            self.assertEqual(set(optimality["instances"]), {2})
            self.assertTrue((tests["comparison"] == "DRL-ALNS vs MIP").any())

    @staticmethod
    def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
        with path.open("w", newline="", encoding="utf-8-sig") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    unittest.main()
