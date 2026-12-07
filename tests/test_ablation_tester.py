"""Unit tests for the standalone PPO ablation tester."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch

from agent.policy import ActorCritic
from BPM_Ablation_Tester import ABLATION_ENVS, run_alns_ablation
from data.generator import InstanceGenerator
from env.state import STATE_DIM


class AblationTesterTests(unittest.TestCase):
    """Validate variant selection and checkpoint execution."""

    def test_should_run_both_ablation_environments_with_compatible_checkpoint(self) -> None:
        """Ensure both variants complete and return a finite feasible objective."""
        instance = InstanceGenerator(seed=23).generate_training_small("test", 15, 2)
        policy = ActorCritic(STATE_DIM, 9)
        with tempfile.TemporaryDirectory() as tmpdir:
            checkpoint = Path(tmpdir) / "checkpoint.pt"
            torch.save(policy.state_dict(), checkpoint)

            results = {
                name: run_alns_ablation(
                    instance,
                    checkpoint,
                    name,
                    iterations=2,
                    seed=3,
                    device="cpu",
                )
                for name in ABLATION_ENVS
            }

        self.assertEqual(set(results), {"quality-only", "no-sa"})
        self.assertTrue(all(value > 0 for value in results.values()))

    def test_should_reject_unknown_ablation_before_loading_policy(self) -> None:
        """Ensure misspelled variants fail with an explicit contract error."""
        instance = InstanceGenerator(seed=29).generate_training_small("test", 15, 2)

        with self.assertRaisesRegex(ValueError, "Unknown ablation"):
            run_alns_ablation(instance, "missing.pt", "full", 2, 1, device="cpu")


if __name__ == "__main__":
    unittest.main()
