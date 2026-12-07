"""Unit tests for repeated-seed and equal-time experiment analysis."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.robustness_analysis import (
    aggregate_action_frequencies,
    action_phase_contrasts,
    assign_phase,
    convergence_by_iteration,
    convergence_by_time,
    paired_method_statistics,
    summarize_runs,
    write_analysis_artifacts,
)


class RobustnessAnalysisTests(unittest.TestCase):
    """Validate statistics without invoking a solver or any external I/O."""

    def test_should_summarize_cmax_and_runtime_with_sample_sd(self) -> None:
        rows = pd.DataFrame(
            [
                self._run("i1", "DRL-ALNS", 1, 10, 2),
                self._run("i1", "DRL-ALNS", 2, 14, 4),
                self._run("i1", "ALNS-RW", 1, 15, 1),
            ]
        )

        summary = summarize_runs(rows)
        drl = summary[summary["method"] == "DRL-ALNS"].iloc[0]

        self.assertEqual(int(drl["runs"]), 2)
        self.assertEqual(float(drl["cmax_min"]), 10.0)
        self.assertEqual(float(drl["cmax_mean"]), 12.0)
        self.assertAlmostEqual(float(drl["cmax_sd"]), np.sqrt(8.0))
        self.assertEqual(float(drl["cmax_median"]), 12.0)
        self.assertEqual(float(drl["runtime_mean_s"]), 3.0)

    def test_should_pair_only_exact_instance_and_seed_matches(self) -> None:
        rows = pd.DataFrame(
            [
                self._run("i1", "DRL-ALNS", 1, 90, 2),
                self._run("i1", "ALNS-RW", 1, 100, 1),
                self._run("i1", "DRL-ALNS", 2, 100, 2),
                self._run("i1", "ALNS-RW", 2, 100, 1),
                self._run("i2", "DRL-ALNS", 1, 110, 2),  # no RW partner
                self._run("i2", "ALNS-RW", 2, 120, 1),  # no DRL partner
            ]
        )

        statistics = paired_method_statistics(rows)
        instance = statistics[
            (statistics["scope"] == "instance") & (statistics["instance_id"] == "i1")
        ].iloc[0]
        pooled = statistics[statistics["scope"] == "size_pooled"].iloc[0]

        self.assertEqual(int(instance["pairs"]), 2)
        self.assertEqual((int(instance["wins"]), int(instance["ties"]), int(instance["losses"])), (1, 1, 0))
        self.assertAlmostEqual(float(instance["mean_difference_drl_minus_rw"]), -5.0)
        self.assertEqual(int(pooled["pairs"]), 2)
        self.assertIn("not independent", str(pooled["inference_unit"]))
        self.assertTrue(np.isfinite(float(instance["wilcoxon_p_value"])))

    def test_should_reject_duplicate_exact_pairs(self) -> None:
        row = self._run("i1", "DRL-ALNS", 1, 90, 2)
        rows = pd.DataFrame([row, row, self._run("i1", "ALNS-RW", 1, 100, 1)])

        with self.assertRaisesRegex(ValueError, "duplicate method rows"):
            paired_method_statistics(rows)

    def test_should_assign_boundary_phases(self) -> None:
        self.assertEqual(assign_phase(0.0), "early")
        self.assertEqual(assign_phase(0.2999), "early")
        self.assertEqual(assign_phase(0.3), "middle")
        self.assertEqual(assign_phase(0.6999), "middle")
        self.assertEqual(assign_phase(0.7), "late")
        self.assertEqual(assign_phase(1.0), "late")
        with self.assertRaises(ValueError):
            assign_phase(1.1)

    def test_should_average_action_frequency_per_run_not_per_row(self) -> None:
        trace_rows: list[dict[str, object]] = []
        # Run 1 selects action 0 on all four early observations.
        for iteration in range(4):
            trace_rows.append(self._trace("i1", "DRL-ALNS", 1, iteration, iteration, 100, action=0, progress=0.1))
        # Run 2 has one early observation selecting action 1.
        trace_rows.append(self._trace("i1", "DRL-ALNS", 2, 0, 0, 100, action=1, progress=0.1))

        per_run, by_size, by_configuration = aggregate_action_frequencies(pd.DataFrame(trace_rows))
        early = by_size[(by_size["phase"] == "early")]
        action_zero = early[early["action"] == 0].iloc[0]
        action_one = early[early["action"] == 1].iloc[0]

        self.assertEqual(len(per_run), 18)
        self.assertAlmostEqual(float(action_zero["mean_frequency"]), 0.5)
        self.assertAlmostEqual(float(action_one["mean_frequency"]), 0.5)
        self.assertEqual(str(action_zero["method"]), "DRL-ALNS")
        self.assertIn("difficulty_group", by_configuration.columns)

    def test_should_ignore_blank_initial_action_and_postdeadline_step(self) -> None:
        initial = self._trace("i1", "DRL-ALNS", 1, 0, 0, 100, progress=0.0)
        initial.update({"action": "", "within_budget": "True"})
        in_budget = self._trace(
            "i1", "DRL-ALNS", 1, 1, 1, 90, action=2, progress=0.0
        )
        in_budget["within_budget"] = "True"
        overshoot = self._trace(
            "i1", "DRL-ALNS", 1, 2, 2, 80, action=3, progress=0.5
        )
        overshoot["within_budget"] = "False"

        per_run, _, _ = aggregate_action_frequencies(
            pd.DataFrame([initial, in_budget, overshoot])
        )

        self.assertEqual(int(per_run["action_count"].sum()), 1)
        selected = per_run[per_run["action"] == 2].iloc[0]
        self.assertEqual(float(selected["frequency"]), 1.0)

    def test_should_ignore_blank_action_with_pandas_string_dtype(self) -> None:
        initial = self._trace("i1", "DRL-ALNS", 1, 0, 0, 100, progress=0.0)
        initial["action"] = ""
        action = self._trace(
            "i1", "DRL-ALNS", 1, 1, 1, 90, action=2, progress=0.1
        )
        traces = pd.DataFrame([initial, action])
        traces["action"] = traces["action"].astype("string")

        per_run, _, _ = aggregate_action_frequencies(traces)

        self.assertEqual(int(per_run["action_count"].sum()), 1)
        self.assertEqual(
            int(per_run.loc[per_run["action"] == 2, "action_count"].iloc[0]), 1
        )

    def test_should_compute_within_run_early_late_operator_contrast(self) -> None:
        rows = []
        for instance_index in range(5):
            for seed in (1, 2):
                rows.append(
                    self._trace(
                        f"i{instance_index}", "DRL-ALNS", seed, 1, 1, 100,
                        action=0, progress=0.1,
                    )
                )
                rows.append(
                    self._trace(
                        f"i{instance_index}", "DRL-ALNS", seed, 2, 2, 100,
                        action=1, progress=0.8,
                    )
                )
        per_run, _, _ = aggregate_action_frequencies(pd.DataFrame(rows))

        contrast, summary = action_phase_contrasts(per_run)

        action_zero = summary[summary["action"] == 0].iloc[0]
        self.assertEqual(action_zero["operator_name"], "D_rand+R_greedy")
        self.assertEqual(float(action_zero["mean_late_minus_early_frequency"]), -1.0)
        self.assertEqual(int(action_zero["instances"]), 5)
        self.assertFalse(contrast.empty)

    def test_should_normalize_iteration_curve_against_initial_cmax(self) -> None:
        traces = pd.DataFrame(
            [
                self._trace("i1", "DRL-ALNS", 1, 0, 0, 100, initial=100),
                self._trace("i1", "DRL-ALNS", 1, 1, 1, 80, initial=100),
                self._trace("i1", "DRL-ALNS", 2, 0, 0, 200, initial=200),
                self._trace("i1", "DRL-ALNS", 2, 1, 1, 180, initial=200),
            ]
        )

        curve = convergence_by_iteration(traces)
        last = curve[curve["iteration"] == 1].iloc[0]

        self.assertAlmostEqual(float(last["mean_normalized_best_cmax"]), 0.85)
        self.assertAlmostEqual(float(last["mean_improvement_pct"]), 15.0)

    def test_should_locf_to_shortest_common_elapsed_horizon(self) -> None:
        traces = pd.DataFrame(
            [
                self._trace("i1", "DRL-ALNS", 1, 0, 0, 100, initial=100),
                self._trace("i1", "DRL-ALNS", 1, 1, 10, 80, initial=100),
                self._trace("i1", "ALNS-RW", 1, 0, 0, 100, initial=100),
                self._trace("i1", "ALNS-RW", 1, 1, 5, 90, initial=100),
            ]
        )

        curve = convergence_by_time(traces, grid_points=3)

        self.assertEqual(float(curve["elapsed_search_s"].max()), 5.0)
        drl_end = curve[(curve["method"] == "DRL-ALNS") & (curve["elapsed_search_s"] == 5.0)].iloc[0]
        rw_end = curve[(curve["method"] == "ALNS-RW") & (curve["elapsed_search_s"] == 5.0)].iloc[0]
        self.assertEqual(float(drl_end["mean_normalized_best_cmax"]), 1.0)
        self.assertEqual(float(rw_end["mean_normalized_best_cmax"]), 0.9)

    def test_should_extend_e2_locf_curve_to_declared_budget(self) -> None:
        traces = pd.DataFrame(
            [
                {
                    **self._trace("i1", "DRL-ALNS", 1, 0, 0, 100, initial=100),
                    "experiment": "e2",
                    "budget_s": 10,
                    "within_budget": True,
                },
                {
                    **self._trace("i1", "DRL-ALNS", 1, 1, 5, 80, initial=100),
                    "experiment": "e2",
                    "budget_s": 10,
                    "within_budget": True,
                },
            ]
        )

        curve = convergence_by_time(traces, grid_points=3)

        self.assertEqual(float(curve["elapsed_search_s"].max()), 10.0)
        endpoint = curve[curve["elapsed_search_s"] == 10.0].iloc[0]
        self.assertEqual(float(endpoint["mean_normalized_best_cmax"]), 0.8)

    def test_should_write_csv_and_plot_artifacts(self) -> None:
        runs = pd.DataFrame([
            self._run("i1", "DRL-ALNS", 1, 90, 2),
            self._run("i1", "ALNS-RW", 1, 100, 1),
        ])
        traces = pd.DataFrame([
            self._trace("i1", "DRL-ALNS", 1, 0, 0, 90, action=0, progress=0.0, initial=100),
            self._trace("i1", "ALNS-RW", 1, 0, 0, 100, action=1, progress=0.0, initial=100),
        ])
        with tempfile.TemporaryDirectory() as tmpdir:
            artifacts = write_analysis_artifacts(runs, traces, Path(tmpdir), time_grid_points=2)

            self.assertTrue(all(path.is_file() for path in artifacts.values()))
            self.assertIn("paired_statistics", artifacts)
            self.assertIn("convergence_time_plot", artifacts)

    @staticmethod
    def _run(instance: str, method: str, seed: int, cmax: float, runtime: float) -> dict[str, object]:
        return {
            "experiment": "E1", "size": 100, "instance_id": instance,
            "configuration": "100_10_20", "difficulty_group": "easy",
            "method": method, "algorithm_seed": seed, "best_cmax": cmax,
            "search_runtime_s": runtime,
        }

    @staticmethod
    def _trace(
        instance: str,
        method: str,
        seed: int,
        iteration: int,
        elapsed: float,
        best: float,
        *,
        action: int | None = None,
        progress: float | None = None,
        initial: float | None = None,
    ) -> dict[str, object]:
        row: dict[str, object] = {
            "experiment": "E1", "size": 100, "instance_id": instance,
            "configuration": "100_10_20", "difficulty_group": "easy",
            "method": method, "algorithm_seed": seed, "iteration": iteration,
            "elapsed_search_s": elapsed, "current_cmax": best,
            "candidate_cmax": best, "best_cmax": best,
        }
        if action is not None:
            row["action"] = action
        if progress is not None:
            row["progress"] = progress
        if initial is not None:
            row["initial_cmax"] = initial
        return row


if __name__ == "__main__":
    unittest.main()
