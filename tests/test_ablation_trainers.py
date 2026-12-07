"""Unit tests for standalone QualityOnly and NoSA training entry points."""

from __future__ import annotations

import sys
import random
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import BPM_Trainer_NoSA as nosa
import BPM_Trainer_QualityOnly as quality_only
import BPM_Trainer as full
from alns.acceptance import SimulatedAnnealingAcceptance
from data.generator import InstanceGenerator
from env.bpm_env import BPMALNSEnv
from env.state import STATE_DIM


class AblationCLITests(unittest.TestCase):
    """Validate configuration parity and checkpoint namespace protection."""

    def test_should_inherit_full_defaults_except_save_path(self) -> None:
        """Ensure both ablations stay aligned with all full trainer defaults."""
        with patch.object(sys, "argv", ["BPM_Trainer.py"]):
            full_args = vars(full.parse_args())
        with patch.object(sys, "argv", ["BPM_Trainer_QualityOnly.py"]):
            quality_args = vars(quality_only.parse_args())
        with patch.object(sys, "argv", ["BPM_Trainer_NoSA.py"]):
            nosa_args = vars(nosa.parse_args())

        for key, value in full_args.items():
            if key != "save_path":
                self.assertEqual(quality_args[key], value)
                self.assertEqual(nosa_args[key], value)
        self.assertEqual(quality_args["save_path"], quality_only.DEFAULT_SAVE_PATH)
        self.assertEqual(nosa_args["save_path"], nosa.DEFAULT_SAVE_PATH)

    def test_should_reject_full_policy_checkpoint_paths(self) -> None:
        """Ensure ablation scripts cannot overwrite an ordinary full-policy path."""
        protected = Path("results/train_lot100_full/checkpoint-best.pt")

        with self.assertRaises(ValueError):
            quality_only._validate_save_path(protected)
        with self.assertRaises(ValueError):
            nosa._validate_save_path(protected)

        quality_only._validate_save_path("results/ablation_quality_only/checkpoint-best.pt")
        nosa._validate_save_path("results/ablation_no_sa/checkpoint-best.pt")


class QualityOnlyAblationTests(unittest.TestCase):
    """Validate the reduced observation contract."""

    def test_should_expose_only_five_quality_features(self) -> None:
        """Ensure operator, structure, and instance features are absent."""
        instance = InstanceGenerator(seed=17).generate_training_small("quality", 15, 2)
        full_env = BPMALNSEnv(instance=instance, max_iterations=10, seed=17)
        env = quality_only.QualityOnlyBPMALNSEnv(
            instance=instance,
            max_iterations=10,
            seed=17,
        )

        full_observation, _ = full_env.reset(seed=17)
        observation, _ = env.reset(seed=17)
        result = env.step(0)

        self.assertEqual(observation.shape, (STATE_DIM,))
        self.assertEqual(result.observation.shape, (STATE_DIM,))
        np.testing.assert_allclose(
            observation[: quality_only.N_QUALITY_FEATURES],
            full_observation[: quality_only.N_QUALITY_FEATURES],
        )
        self.assertTrue(np.allclose(observation[quality_only.N_QUALITY_FEATURES :], 0.0))
        self.assertTrue(np.allclose(result.observation[quality_only.N_QUALITY_FEATURES :], 0.0))
        self.assertTrue(np.isfinite(result.observation).all())


class NoSAAblationTests(unittest.TestCase):
    """Validate deterministic non-worsening acceptance behavior."""

    def test_should_accept_only_non_worsening_candidates(self) -> None:
        """Ensure NoSA removes probabilistic acceptance of worsening moves."""
        acceptance = nosa.NonWorseningAcceptance(10.0, alpha=0.5)
        better = SimpleNamespace(makespan=9.0)
        equal = SimpleNamespace(makespan=10.0)
        worse = SimpleNamespace(makespan=11.0)
        current = SimpleNamespace(makespan=10.0)

        self.assertTrue(acceptance.accept(current, better))
        self.assertTrue(acceptance.accept(current, equal))
        self.assertFalse(acceptance.accept(current, worse))
        self.assertAlmostEqual(acceptance.temperature, 1.25)

    def test_should_keep_full_state_dimension(self) -> None:
        """Ensure NoSA changes acceptance only, not policy inputs or actions."""
        instance = InstanceGenerator(seed=19).generate_training_small("nosa", 15, 2)
        env = nosa.NoSABPMALNSEnv(instance=instance, max_iterations=10, seed=19)

        observation, _ = env.reset(seed=19)

        self.assertEqual(observation.shape, (STATE_DIM,))
        self.assertIsInstance(env.acceptance, nosa.NonWorseningAcceptance)
        self.assertGreater(env.acceptance.temperature, 0.0)

    def test_should_preserve_sa_random_stream_and_temperature(self) -> None:
        """Ensure NoSA does not alter later neighborhood randomness or search phase."""
        full_rng = random.Random(17)
        nosa_rng = random.Random(17)
        full_acceptance = SimulatedAnnealingAcceptance(10.0, alpha=0.9, rng=full_rng)
        nosa_acceptance = nosa.NonWorseningAcceptance(10.0, alpha=0.9, rng=nosa_rng)
        current = SimpleNamespace(makespan=50.0)
        worse = SimpleNamespace(makespan=55.0)

        full_acceptance.accept(current, worse)
        nosa_acceptance.accept(current, worse)

        self.assertEqual(full_rng.random(), nosa_rng.random())
        self.assertEqual(full_acceptance.temperature, nosa_acceptance.temperature)


if __name__ == "__main__":
    unittest.main()
