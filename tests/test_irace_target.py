"""Tests for the irace target runner and the tunable search parameters."""

from __future__ import annotations

import importlib.util
import json
import math
import random
import tempfile
import unittest
from pathlib import Path

from alns.acceptance import SACalibration, SimulatedAnnealingAcceptance
from alns.baseline import search_alns_rw
from alns.roulette import DESTROY_FRACTION, default_operator_pairs
from BPM_Generate_Test_Data import write_instance_excel
from data.generator import InstanceGenerator
from env.bpm_env import BPMALNSEnv
from tuning.irace_target import (
    AlnsConfig,
    DrlConfig,
    evaluate_alns,
    evaluate_drl,
    format_irace_output,
    parse_target_args,
    run_target,
)


def _instance(seed: int = 11):
    return InstanceGenerator(seed).generate_small("tiny", n_lots=15, n_machines=2, r_large=True, alpha=10)


class SACalibrationTests(unittest.TestCase):
    """The value object must reproduce the original calibration."""

    def test_default_calibration_matches_original_schedule(self) -> None:
        original = SimulatedAnnealingAcceptance.calibrated(500.0, 200)
        built = SACalibration().build(500.0, 200)
        self.assertAlmostEqual(original.temperature, built.temperature)
        self.assertAlmostEqual(original.alpha, built.alpha)

    def test_custom_targets_change_the_schedule(self) -> None:
        built = SACalibration(initial_acceptance=0.9, final_acceptance=0.01, delta_ratio=0.1).build(500.0, 200)
        expected_t0 = -(0.1 * 500.0) / math.log(0.9)
        self.assertAlmostEqual(built.temperature, expected_t0)

    def test_rejects_inconsistent_targets(self) -> None:
        for kwargs in (
            {"initial_acceptance": 0.05, "final_acceptance": 0.5},
            {"final_acceptance": 0.0},
            {"initial_acceptance": 1.0},
            {"delta_ratio": 0.0},
            {"delta_ratio": float("nan")},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                SACalibration(**kwargs)


class TunableSearchTests(unittest.TestCase):
    """Exposing parameters must not change default behaviour."""

    def test_explicit_defaults_reproduce_default_search(self) -> None:
        instance = _instance()
        reference = search_alns_rw(instance, max_iterations=15, seed=3, search_horizon=15)
        explicit = search_alns_rw(
            instance,
            max_iterations=15,
            seed=3,
            search_horizon=15,
            destroy_fraction=0.4,
            reaction=0.2,
            sa_calibration=SACalibration(0.8, 0.05, 0.05),
        )
        self.assertEqual(reference.best_cmax, explicit.best_cmax)
        self.assertEqual(reference.iterations, explicit.iterations)

    def test_destroy_fraction_reaches_every_operator_pair(self) -> None:
        pairs = default_operator_pairs(random.Random(0), destroy_fraction=0.25)
        self.assertEqual(len(pairs), 9)
        self.assertTrue(all(pair.destroy_fraction == 0.25 for pair in pairs))
        self.assertTrue(all(pair.destroy_fraction == DESTROY_FRACTION for pair in default_operator_pairs()))

    def test_invalid_destroy_fraction_is_rejected(self) -> None:
        for value in (0.0, -0.1, 1.5):
            with self.subTest(value=value), self.assertRaises(ValueError):
                default_operator_pairs(destroy_fraction=value)

    def test_environment_uses_custom_calibration(self) -> None:
        instance = _instance()
        calibration = SACalibration(initial_acceptance=0.6, final_acceptance=0.01, delta_ratio=0.02)
        env = BPMALNSEnv(instance=instance, max_iterations=10, seed=1, sa_calibration=calibration)
        env.reset(seed=1)
        expected = calibration.build(env.reference_makespan, 10)
        self.assertAlmostEqual(env.acceptance.temperature, expected.temperature)
        self.assertAlmostEqual(env.acceptance.alpha, expected.alpha)

    def test_environment_rejects_two_temperature_definitions(self) -> None:
        with self.assertRaises(ValueError):
            BPMALNSEnv(instance=_instance(), initial_temperature=5.0, alpha=0.99, sa_calibration=SACalibration())


class TargetArgumentTests(unittest.TestCase):
    """The parser must follow the irace calling convention."""

    def test_parses_irace_call_with_switches(self) -> None:
        request = parse_target_args(
            [
                "--algorithm", "alns", "--iterations", "50",
                "7", "3", "123456", "dataset/tuning/x.xlsx",
                "--destroy-fraction", "0.35", "--reaction", "0.1",
                "--initial-acceptance", "0.7", "--final-acceptance", "0.02", "--delta-ratio", "0.03",
            ]
        )
        self.assertEqual((request.configuration_id, request.instance_id, request.seed), ("7", "3", 123456))
        self.assertEqual(request.iterations, 50)
        self.assertEqual(
            request.config,
            AlnsConfig(0.35, 0.1, SACalibration(0.7, 0.02, 0.03)),
        )

    def test_missing_switches_fall_back_to_manuscript_defaults(self) -> None:
        request = parse_target_args(["--algorithm", "alns", "1", "1", "5", "x.xlsx"])
        self.assertEqual(request.config, AlnsConfig())
        self.assertEqual(request.search_horizon, 200)

    def test_ignores_capping_bound_positional(self) -> None:
        request = parse_target_args(["--algorithm", "alns", "1", "1", "5", "x.xlsx", "999.0"])
        self.assertEqual(request.config, AlnsConfig())

    def test_rejects_invalid_or_inapplicable_values(self) -> None:
        bad_calls = (
            ["--algorithm", "alns", "1", "1", "5", "x.xlsx", "--final-acceptance", "0.9"],
            ["--algorithm", "alns", "1", "1", "5", "x.xlsx", "--reaction", "0"],
            ["--algorithm", "drl", "1", "1", "5", "x.xlsx", "--reaction", "0.3"],
            ["--algorithm", "drl", "1", "1", "5", "x.xlsx", "--destroy-fraction", "0.3"],
            ["--algorithm", "alns", "1", "1", "5", "x.xlsx", "--iterations", "0"],
        )
        for argv in bad_calls:
            with self.subTest(argv=argv), self.assertRaises(SystemExit):
                parse_target_args(argv)

    def test_drl_destroy_fraction_requires_explicit_flag(self) -> None:
        request = parse_target_args(
            ["--algorithm", "drl", "--allow-policy-shift", "1", "1", "5", "x.xlsx", "--destroy-fraction", "0.3"]
        )
        self.assertEqual(request.config, DrlConfig(destroy_fraction=0.3))


class TargetEvaluationTests(unittest.TestCase):
    """Evaluations must match the search code and produce the irace output line."""

    def test_alns_cost_equals_direct_search(self) -> None:
        instance = _instance()
        config = AlnsConfig(destroy_fraction=0.3, reaction=0.5, sa=SACalibration(0.7, 0.02, 0.03))
        evaluation = evaluate_alns(instance, config, seed=9, iterations=12)
        direct = search_alns_rw(
            instance, max_iterations=12, seed=9, search_horizon=12,
            destroy_fraction=0.3, reaction=0.5, sa_calibration=SACalibration(0.7, 0.02, 0.03),
        )
        self.assertEqual(evaluation.cost, direct.best_cmax)
        self.assertLessEqual(evaluation.best_cmax, evaluation.initial_cmax)

    def test_drl_evaluation_is_seed_deterministic(self) -> None:
        instance = _instance()
        first = evaluate_drl(instance, DrlConfig(), seed=4, select_action=lambda obs: 4, iterations=10)
        second = evaluate_drl(instance, DrlConfig(), seed=4, select_action=lambda obs: 4, iterations=10)
        self.assertEqual(first.best_cmax, second.best_cmax)
        self.assertEqual(first.iterations, 10)

    def test_drl_evaluation_matches_manual_environment_loop(self) -> None:
        instance = _instance()
        calibration = SACalibration(0.7, 0.02, 0.03)
        evaluation = evaluate_drl(instance, DrlConfig(sa=calibration), seed=6, select_action=lambda obs: 7, iterations=8)
        env = BPMALNSEnv(instance=instance, max_iterations=8, search_horizon=8, seed=6, sa_calibration=calibration)
        env.reset(seed=6)
        for _ in range(8):
            env.step(7)
        self.assertEqual(evaluation.best_cmax, env.best_solution.makespan)

    def test_output_line_format(self) -> None:
        evaluation = evaluate_alns(_instance(), AlnsConfig(), seed=1, iterations=3)
        self.assertEqual(float(format_irace_output(evaluation)), evaluation.best_cmax)
        cost, runtime = format_irace_output(evaluation, report_time=True).split()
        self.assertEqual(float(cost), evaluation.best_cmax)
        self.assertGreaterEqual(float(runtime), 0.0)

    def test_run_target_writes_audit_record(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            instance_path = write_instance_excel(_instance(), root / "2machine" / "tiny.xlsx", distribution="test")
            request = parse_target_args(
                [
                    "--algorithm", "alns", "--iterations", "4", "--log-dir", str(root / "logs"),
                    "c1", "i2", "77", str(instance_path), "--reaction", "0.3",
                ]
            )
            evaluation, line = run_target(request)
            records = list((root / "logs").glob("*.json"))
            self.assertEqual(len(records), 1)
            record = json.loads(records[0].read_text(encoding="utf-8"))
            self.assertEqual(record["parameters"]["reaction"], 0.3)
            self.assertEqual(record["best_cmax"], evaluation.best_cmax)
            self.assertEqual(float(line), evaluation.best_cmax)
            self.assertEqual(list((root / "logs").glob("*.tmp")), [])

    def test_run_target_reports_missing_instance(self) -> None:
        request = parse_target_args(["--algorithm", "alns", "1", "1", "5", "does/not/exist.xlsx"])
        with self.assertRaises(FileNotFoundError):
            run_target(request)


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch not installed")
class DrlReproductionTests(unittest.TestCase):
    """With the real checkpoint, the default DRL config must reproduce the E1 runner."""

    CHECKPOINT = Path(__file__).resolve().parents[1] / "results" / "train_lot100_9action_rewardv2_full" / "checkpoint-best.pt"

    @unittest.skipUnless(CHECKPOINT.is_file(), "Policy-100 checkpoint not available")
    def test_default_config_matches_search_alns_drl_traced(self) -> None:
        import torch

        from experiments.robustness_runner import load_frozen_policy, search_alns_drl_traced
        from tuning.irace_target import make_policy_selector

        instance = InstanceGenerator(5).generate_training_large_tw("n100", n_lots=100, n_machines=10, n_recipes=5)
        policy, device, _, _ = load_frozen_policy(self.CHECKPOINT, "cpu")
        reference, _ = search_alns_drl_traced(
            instance, policy, max_iterations=5, seed=3, device=device, search_horizon=5
        )
        selector = make_policy_selector(self.CHECKPOINT, "cpu")
        evaluation = evaluate_drl(instance, DrlConfig(), seed=3, select_action=selector, iterations=5)
        self.assertEqual(evaluation.best_cmax, reference.best_cmax)
        self.assertIsInstance(torch.__version__, str)


if __name__ == "__main__":
    unittest.main()
