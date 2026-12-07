"""Unit tests for E1/E2 planning, DRL timing, and resumable artifacts."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from experiments.robustness_runner import (
    METHOD_DRL,
    METHOD_RW,
    Representative,
    RunSpec,
    _commit_run,
    _is_valid_complete,
    _load_policy100_provenance,
    _run_dir,
    build_run_specs,
    experiment_completeness,
    load_representatives,
    parse_seed_values,
    parse_time_limits,
    phase_for_action,
    search_alns_drl_traced,
    run_experiment,
)
from alns.search_result import SearchOutcome, SearchStep


class SequenceClock:
    """Return deterministic monotonic timestamps for timing tests."""

    def __init__(self, *values: float) -> None:
        self.values = values
        self.index = 0

    def __call__(self) -> float:
        value = self.values[min(self.index, len(self.values) - 1)]
        self.index += 1
        return value


class FixedPolicy(torch.nn.Module):
    """Minimal policy that always prefers action zero."""

    def network(self, observation: torch.Tensor) -> torch.Tensor:
        return observation

    def actor(self, features: torch.Tensor) -> torch.Tensor:
        logits = torch.zeros((features.shape[0], 9), device=features.device)
        logits[:, 0] = 1.0
        return logits


class FakeEnv:
    """One-step environment whose improvement finishes after the deadline."""

    def __init__(self, **kwargs) -> None:
        self.kwargs = kwargs

    def reset(self, seed=None):
        return np.zeros(40, dtype=np.float32), {"best_makespan": 100.0}

    def step(self, action: int):
        info = {
            "best_makespan": 80.0,
            "current_makespan": 80.0,
            "candidate_makespan": 80.0,
            "operator_name": "D_rand+R_greedy",
            "destroy_fraction": 0.4,
            "accepted": True,
            "candidate_feasible": True,
            "improved_best": True,
            "temperature": 1.0,
        }
        return SimpleNamespace(
            observation=np.zeros(40, dtype=np.float32),
            info=info,
            terminated=False,
            truncated=False,
        )


class RobustnessRunnerTests(unittest.TestCase):
    """Validate the experiment's true internal logic without CLI or HTTP layers."""

    def test_should_parse_powershell_seed_range(self) -> None:
        self.assertEqual(parse_seed_values(["1..3", "5,7"]), [1, 2, 3, 5, 7])
        with self.assertRaises(ValueError):
            parse_seed_values(["1", "1"])

    def test_should_parse_shared_or_size_specific_time_limits(self) -> None:
        self.assertEqual(parse_time_limits(["5"]), {100: 5.0, 200: 5.0, 300: 5.0})
        self.assertEqual(
            parse_time_limits(["100:1", "200:2", "300:3"]),
            {100: 1.0, 200: 2.0, 300: 3.0},
        )
        with self.assertRaises(ValueError):
            parse_time_limits(["100:1", "200:2"])
        with self.assertRaises(ValueError):
            parse_time_limits(["0"])

    def test_should_reject_size_specific_checkpoint_provenance(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "checkpoint-best.pt"
            checkpoint.write_bytes(b"checkpoint")
            (root / "run_config.json").write_text(
                json.dumps(
                    {
                        "cli": {
                            "profile": "lot15",
                            "data_source": "generated",
                            "max_iterations": 200,
                            "save_path": str(checkpoint),
                        },
                        "environment": {
                            "state_dim": 40,
                            "action_dim": 9,
                            "max_iterations": 200,
                        },
                    }
                ),
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ValueError, "100-lot"):
                _load_policy100_provenance(checkpoint)

    def test_should_create_300_e1_specs_with_exact_pairing(self) -> None:
        representatives = load_representatives(
            "experiments/representative_scalability_instances.csv"
        )
        specs = build_run_specs("e1", representatives, range(1, 11))

        self.assertEqual(len(specs), 300)
        for representative in representatives:
            selected = [spec for spec in specs if spec.representative == representative]
            self.assertEqual({spec.algorithm_seed for spec in selected}, set(range(1, 11)))
            for seed in range(1, 11):
                methods = {
                    spec.method for spec in selected if spec.algorithm_seed == seed
                }
                self.assertEqual(methods, {METHOD_DRL, METHOD_RW})

    def test_should_create_60_e2_specs_for_ten_instances_per_size(self) -> None:
        representatives = load_representatives(
            "experiments/equal_time_scalability_instances.csv",
            expected_per_size=10,
        )
        specs = build_run_specs("e2", representatives, [1])

        self.assertEqual(len(representatives), 30)
        self.assertEqual(len(specs), 60)
        for size in (100, 200, 300):
            selected = [item for item in representatives if item.n_lots == size]
            self.assertEqual(len(selected), 10)
            self.assertEqual(
                sum(item.difficulty_group == "difficult" for item in selected), 5
            )
            self.assertEqual(
                sum(item.difficulty_group == "easy" for item in selected), 5
            )
            size_specs = [spec for spec in specs if spec.representative.n_lots == size]
            self.assertEqual(len(size_specs), 20)
            self.assertEqual({spec.algorithm_seed for spec in size_specs}, {1})
            self.assertEqual({spec.method for spec in size_specs}, {METHOD_DRL, METHOD_RW})

    def test_should_reject_multiple_search_seeds_for_e2(self) -> None:
        with self.assertRaisesRegex(ValueError, "one fixed algorithm seed"):
            run_experiment(
                "e2",
                "unused.csv",
                "unused.pt",
                [1, 2],
                200,
                "unused-output",
                "cpu",
                time_limit_s={100: 1.0, 200: 1.0, 300: 1.0},
            )

    def test_should_assign_60_80_60_actions_to_fixed_phases(self) -> None:
        phases = [phase_for_action(index, 200) for index in range(200)]
        self.assertEqual(phases.count("early"), 60)
        self.assertEqual(phases.count("middle"), 80)
        self.assertEqual(phases.count("late"), 60)

    def test_should_discard_drl_improvement_finishing_after_deadline(self) -> None:
        clock = SequenceClock(0.0, 0.1, 0.1, 1.2)
        with patch("experiments.robustness_runner.BPMALNSEnv", FakeEnv):
            outcome, trace = search_alns_drl_traced(
                SimpleNamespace(),
                FixedPolicy(),
                max_iterations=10,
                seed=3,
                device=torch.device("cpu"),
                time_limit_s=1.0,
                clock=clock,
            )

        self.assertEqual(outcome.best_cmax, 100.0)
        self.assertEqual(outcome.iterations, 1)
        self.assertEqual(outcome.iterations_within_budget, 0)
        self.assertEqual(outcome.stop_reason, "time_limit")
        self.assertEqual(len(trace), 2)
        self.assertFalse(trace[-1]["within_budget"])
        self.assertFalse(trace[-1]["improved_best"])
        self.assertEqual(trace[-1]["best_cmax"], 100.0)

    def test_should_validate_then_reject_tampered_completed_run(self) -> None:
        representative = Representative(
            relative_path="dummy.xlsx",
            n_lots=100,
            n_machines=10,
            n_recipes=5,
            run=1,
            difficulty_group="difficult",
            selection_rationale="test",
            instance_id="case-1",
            configuration="n100_m10_e5",
            instance_seed=11,
            instance_sha256="abc",
        )
        spec = RunSpec("e1", representative, 1, METHOD_DRL, 1)
        result = {
            "status": "complete",
            "run_key": spec.key,
            "instance_sha256": "abc",
            "algorithm_seed": 1,
            "method": METHOD_DRL,
        }
        trace = [
            {"iteration": 0, "elapsed_search_s": 0.0, "best_cmax": 100.0},
            {"iteration": 1, "elapsed_search_s": 0.1, "best_cmax": 95.0},
            {"iteration": 2, "elapsed_search_s": 0.2, "best_cmax": 90.0},
        ]
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            run_dir = _run_dir(output, spec)
            run_dir.mkdir(parents=True)
            _commit_run(run_dir, result, trace, "config")
            self.assertTrue(_is_valid_complete(output, spec, "config", 2))

            with (run_dir / "trace.csv").open("a", encoding="utf-8") as file:
                file.write("tampered")
            self.assertFalse(_is_valid_complete(output, spec, "config", 2))

    def test_should_commit_then_resume_without_duplicate_search(self) -> None:
        representative = Representative(
            relative_path="dummy.xlsx",
            n_lots=100,
            n_machines=10,
            n_recipes=5,
            run=1,
            difficulty_group="difficult",
            selection_rationale="test",
            instance_id="case-1",
            configuration="n100_m10_e5",
            instance_seed=11,
            instance_sha256="abc",
        )
        outcome = SearchOutcome(90.0, 100.0, 0.2, 0.1, 1, 1, "max_iterations", 0.0)
        drl_trace = [
            {"iteration": 0, "elapsed_search_s": 0.0, "best_cmax": 100.0},
            {"iteration": 1, "elapsed_search_s": 0.2, "best_cmax": 90.0},
        ]

        def rw_search(*args, **kwargs):
            kwargs["on_step"](
                SearchStep(1, 0.2, 90.0, 90.0, 90.0, 0, "D+R", 0.4, True, True, True, 1.0, True)
            )
            return outcome

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            representative_file = root / "representatives.csv"
            policy_file = root / "policy.pt"
            representative_file.write_text("fixed", encoding="utf-8")
            policy_file.write_bytes(b"policy")
            output = root / "output"
            patches = (
                patch("experiments.robustness_runner.load_representatives", return_value=[representative]),
                patch(
                    "experiments.robustness_runner.load_frozen_policy",
                    return_value=(
                        FixedPolicy(),
                        torch.device("cpu"),
                        "checkpoint",
                        {
                            "run_config_path": "run_config.json",
                            "run_config_sha256": "config",
                        },
                    ),
                ),
                patch(
                    "experiments.robustness_runner.load_instance_from_excel",
                    return_value=SimpleNamespace(
                        n_lots=100,
                        n_machines=10,
                        n_recipes=5,
                        name="case-1",
                    ),
                ),
                patch(
                    "experiments.robustness_runner.search_alns_drl_traced",
                    return_value=(outcome, drl_trace),
                ),
                patch("experiments.robustness_runner.search_alns_rw", side_effect=rw_search),
                patch("experiments.robustness_runner.file_sha256", return_value="abc"),
            )
            started = [current.start() for current in patches]
            try:
                first = run_experiment(
                    "e1", representative_file, policy_file, [1], 1, output, "cpu"
                )
                self.assertTrue(first.is_file())
                self.assertEqual(len(list(output.rglob("complete.json"))), 2)
                self.assertTrue(
                    experiment_completeness(output, "e1", [representative], [1])[
                        "complete"
                    ]
                )
                drl_calls = started[3].call_count
                rw_calls = started[4].call_count
                run_experiment("e1", representative_file, policy_file, [1], 1, output, "cpu")
                self.assertEqual(started[3].call_count, drl_calls)
                self.assertEqual(started[4].call_count, rw_calls)
            finally:
                for current in reversed(patches):
                    current.stop()


if __name__ == "__main__":
    unittest.main()
