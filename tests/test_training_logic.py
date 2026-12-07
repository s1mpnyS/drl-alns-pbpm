"""Unit tests for DRL-ALNS training logic."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from agent.ppo import PPOConfig, PPOTrainer
from alns.acceptance import SimulatedAnnealingAcceptance
from alns.greedy_init import GreedyInitializer
from BPM_Trainer import _build_validation_instances
from data.generator import InstanceGenerator
from env.bpm_env import BPMALNSEnv
from env.reward import RewardCalculator
from env.state import N_ACTIONS, STATE_DIM, OperatorStats, StateGenerator


class RewardCalculatorTests(unittest.TestCase):
    """Validate candidate-based reward and best-solution credit."""

    def test_should_penalize_worsening_candidate_even_when_current_does_not_change(self) -> None:
        """Ensure a rejected worsening proposal still provides negative action credit."""
        calculator = RewardCalculator()
        current_before = self._solution(50.0)
        candidate = self._solution(55.0)
        best = self._solution(45.0)

        reward = calculator.compute(
            current_before,
            best,
            best,
            reference_makespan=50.0,
            candidate=candidate,
        )

        self.assertAlmostEqual(reward, -0.25)

    def test_should_reward_new_best_and_terminal_quality(self) -> None:
        """Ensure objective progress produces a clearly positive learning signal."""
        calculator = RewardCalculator()
        before = self._solution(50.0)
        after = self._solution(45.0)

        reward = calculator.compute(
            before,
            before,
            after,
            reference_makespan=50.0,
            candidate=after,
            terminal=True,
        )

        self.assertAlmostEqual(reward, 2.25)

    def test_should_cancel_worsening_and_recovery_without_new_best(self) -> None:
        """Ensure a round trip to the same makespan has zero transition reward."""
        calculator = RewardCalculator()
        cost_50 = self._solution(50.0)
        cost_55 = self._solution(55.0)
        best = self._solution(45.0)

        worsening = calculator.compute(cost_50, best, best, 50.0, cost_55)
        recovery = calculator.compute(cost_55, best, best, 50.0, cost_50)

        self.assertAlmostEqual(worsening + recovery, 0.0)

    @staticmethod
    def _solution(makespan: float, feasible: bool = True) -> SimpleNamespace:
        return SimpleNamespace(
            makespan=makespan,
            unassigned_lots=set(),
            is_feasible=feasible,
            instance=SimpleNamespace(n_lots=10),
        )


class SimulatedAnnealingTests(unittest.TestCase):
    """Validate scale-aware SA temperature calibration."""

    def test_should_match_target_acceptance_at_start_and_end(self) -> None:
        """Ensure representative worsening moves cool from 80% to 5% acceptance."""
        acceptance = SimulatedAnnealingAcceptance.calibrated(
            reference_cost=100.0,
            max_iterations=200,
            initial_acceptance=0.8,
            final_acceptance=0.05,
            delta_ratio=0.05,
        )
        representative_delta = 5.0
        start_probability = math.exp(-representative_delta / acceptance.temperature)
        final_temperature = acceptance.temperature * acceptance.alpha**199
        final_probability = math.exp(-representative_delta / final_temperature)

        self.assertAlmostEqual(start_probability, 0.8)
        self.assertAlmostEqual(final_probability, 0.05)


class StateAndEnvironmentTests(unittest.TestCase):
    """Validate observation completeness and fixed-strength action mapping."""

    def setUp(self) -> None:
        self.instance = InstanceGenerator(seed=7).generate_training_small("test", 15, 2)

    def test_should_include_search_phase_and_temperature_in_state(self) -> None:
        """Ensure the policy can observe the non-stationary SA phase."""
        solution = GreedyInitializer(self.instance).solve()
        state = StateGenerator(max_iterations=200).extract(
            solution,
            solution,
            stagnation_count=50,
            operator_stats=OperatorStats(),
            iteration=100,
            temperature=5.0,
            initial_temperature=10.0,
        )

        self.assertEqual(state.shape, (STATE_DIM,))
        self.assertEqual(STATE_DIM, 40)
        self.assertAlmostEqual(float(state[3]), 0.5)
        self.assertAlmostEqual(float(state[4]), 0.5)
        self.assertTrue(np.isfinite(state).all())

    def test_should_map_nine_actions_to_fixed_destroy_strength(self) -> None:
        """Ensure every operator pair uses the fixed neighborhood strength."""
        env = BPMALNSEnv(instance=self.instance, max_iterations=100, seed=3)
        fractions = []
        for action in range(N_ACTIONS):
            env.reset(seed=3)
            fractions.append(float(env.step(action).info["destroy_fraction"]))

        self.assertEqual(env.action_space_size, N_ACTIONS)
        self.assertEqual(N_ACTIONS, 9)
        self.assertEqual(fractions, [0.4] * N_ACTIONS)

    def test_should_handle_zero_processing_and_lifetime_in_instance_features(self) -> None:
        """Ensure malformed zero-scale windows produce finite observations."""
        self.instance.lots[0].processing_time = 0.0
        self.instance.lots[0].remaining_lifetime = 0.0
        env = BPMALNSEnv(instance=self.instance, max_iterations=10, seed=3)

        observation, _ = env.reset(seed=3)

        self.assertEqual(observation.shape, (STATE_DIM,))
        self.assertTrue(np.isfinite(observation).all())


class PPOValidationTests(unittest.TestCase):
    """Validate fixed-set evaluation and true best-checkpoint persistence."""

    def test_should_keep_validation_instances_fixed_across_training_seeds(self) -> None:
        """Ensure training seed changes do not change paired validation data."""
        first_args = SimpleNamespace(
            seed=1,
            validation_seed=1_000_004,
            validation_instances=2,
            profile="lot15",
        )
        second_args = SimpleNamespace(
            seed=99,
            validation_seed=1_000_004,
            validation_instances=2,
            profile="lot15",
        )

        first = _build_validation_instances(first_args)
        second = _build_validation_instances(second_args)
        first_lots = [[vars(lot) for lot in instance.lots] for instance in first]
        second_lots = [[vars(lot) for lot in instance.lots] for instance in second]

        self.assertEqual(first_lots, second_lots)
        self.assertEqual(
            [(instance.n_machines, instance.n_recipes) for instance in first],
            [(instance.n_machines, instance.n_recipes) for instance in second],
        )

    def test_should_save_checkpoint_when_validation_improves(self) -> None:
        """Ensure the best checkpoint path is written by validation selection."""
        train_instance = InstanceGenerator(seed=11).generate_training_small("train", 15, 2)
        validation_instance = InstanceGenerator(seed=12).generate_training_small("validation", 15, 2)
        env = BPMALNSEnv(instance=train_instance, max_iterations=2, seed=11)
        config = PPOConfig(
            total_timesteps=2,
            num_steps=2,
            num_minibatches=1,
            update_epochs=1,
            device="cpu",
            log_interval=0,
            validation_interval=1,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            checkpoint = Path(tmpdir) / "checkpoint-best.pt"
            last_checkpoint = Path(tmpdir) / "checkpoint-last.pt"
            trainer = PPOTrainer(env, config)
            baseline = GreedyInitializer(validation_instance).solve().makespan
            metrics = trainer.train(
                [validation_instance],
                validation_iterations=2,
                validation_baselines=[baseline],
                checkpoint_path=checkpoint,
                last_checkpoint_path=last_checkpoint,
            )

            self.assertTrue(checkpoint.exists())
            self.assertTrue(last_checkpoint.exists())
            self.assertTrue(np.isfinite(metrics["validation_gap_vs_rw_pct"]))
            self.assertEqual(metrics["is_best_checkpoint"], 1.0)
            self.assertEqual(len(trainer.validation_history), 1)
            self.assertIn("gap_vs_rw_pct", trainer.validation_history[0])


if __name__ == "__main__":
    unittest.main()
