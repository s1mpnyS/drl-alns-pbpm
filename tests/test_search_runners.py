"""Unit tests for reusable traced ALNS search runners."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from alns.baseline import run_alns_rw, search_alns_rw
from data.generator import InstanceGenerator


class SequenceClock:
    """Return deterministic timestamps and then repeat the final value."""

    def __init__(self, *values: float) -> None:
        self.values = list(values)
        self.index = 0

    def __call__(self) -> float:
        value = self.values[min(self.index, len(self.values) - 1)]
        self.index += 1
        return value


class AdvancingClock:
    """Clock whose time can be advanced by algorithm or telemetry callbacks."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class FakeSolution:
    """Minimal solution contract used to isolate runner control flow."""

    def __init__(self, makespan: float, feasible: bool = True) -> None:
        self.makespan = makespan
        self.is_feasible = feasible

    def clone(self) -> "FakeSolution":
        return FakeSolution(self.makespan, self.is_feasible)


class SearchRunnerTests(unittest.TestCase):
    """Validate RW tracing, time budgets, and legacy compatibility."""

    def test_should_emit_completed_step_and_score_in_budget_improvement(self) -> None:
        current = FakeSolution(100.0)
        candidate = FakeSolution(90.0)
        pair = SimpleNamespace(
            name="D_worst+R_regret",
            destroy_fraction=0.4,
            destroy=lambda solution, fraction: solution,
            repair=lambda solution: candidate,
        )
        selector = SimpleNamespace(
            select=lambda: (4, pair),
            update=lambda action, score: None,
        )
        acceptance = SimpleNamespace(
            temperature=3.0,
            accept=lambda before, after: True,
        )
        steps = []

        with self._patched_search(current, selector, acceptance):
            outcome = search_alns_rw(
                SimpleNamespace(),
                max_iterations=1,
                seed=7,
                time_limit_s=1.0,
                on_step=steps.append,
                clock=SequenceClock(0.0, 0.1, 0.1, 0.5),
            )

        self.assertEqual(outcome.best_cmax, 90.0)
        self.assertEqual(outcome.initial_cmax, 100.0)
        self.assertEqual(outcome.initialization_runtime_s, 0.1)
        self.assertEqual(outcome.iterations, 1)
        self.assertEqual(outcome.iterations_within_budget, 1)
        self.assertEqual(outcome.stop_reason, "max_iterations")
        self.assertEqual(len(steps), 1)
        step = steps[0]
        self.assertEqual(step.iteration, 1)
        self.assertEqual(step.action, 4)
        self.assertEqual(step.operator_name, "D_worst+R_regret")
        self.assertEqual(step.current_cmax, 90.0)
        self.assertEqual(step.candidate_cmax, 90.0)
        self.assertEqual(step.best_cmax, 90.0)
        self.assertTrue(step.accepted)
        self.assertTrue(step.candidate_feasible)
        self.assertTrue(step.improved_best)
        self.assertTrue(step.within_budget)
        self.assertEqual(step.temperature, 3.0)

    def test_should_emit_overshooting_step_without_scoring_its_improvement(self) -> None:
        current = FakeSolution(100.0)
        candidate = FakeSolution(80.0)
        pair = SimpleNamespace(
            name="D_rand+R_greedy",
            destroy_fraction=0.4,
            destroy=lambda solution, fraction: solution,
            repair=lambda solution: candidate,
        )
        selector = SimpleNamespace(select=lambda: (0, pair), update=lambda action, score: None)
        acceptance = SimpleNamespace(temperature=2.0, accept=lambda before, after: True)
        steps = []

        with self._patched_search(current, selector, acceptance):
            outcome = search_alns_rw(
                SimpleNamespace(),
                max_iterations=5,
                seed=3,
                time_limit_s=1.0,
                on_step=steps.append,
                clock=SequenceClock(0.0, 0.2, 0.2, 1.3),
            )

        self.assertEqual(outcome.best_cmax, 100.0)
        self.assertEqual(outcome.iterations, 1)
        self.assertEqual(outcome.iterations_within_budget, 0)
        self.assertEqual(outcome.stop_reason, "time_limit")
        self.assertAlmostEqual(outcome.runtime_s, 1.1)
        self.assertAlmostEqual(outcome.overshoot_s, 0.1)
        self.assertEqual(len(steps), 1)
        self.assertFalse(steps[0].within_budget)
        self.assertFalse(steps[0].improved_best)
        self.assertEqual(steps[0].current_cmax, 80.0)
        self.assertEqual(steps[0].best_cmax, 100.0)

    def test_should_stop_before_first_iteration_when_budget_is_zero(self) -> None:
        current = FakeSolution(100.0)
        selector = SimpleNamespace(
            select=lambda: self.fail("selector must not be called"),
            update=lambda action, score: None,
        )
        acceptance = SimpleNamespace(temperature=1.0, accept=lambda before, after: True)
        steps = []

        with self._patched_search(current, selector, acceptance):
            outcome = search_alns_rw(
                SimpleNamespace(),
                max_iterations=5,
                seed=1,
                time_limit_s=0.0,
                on_step=steps.append,
                clock=SequenceClock(0.0, 0.4, 0.4, 0.4, 0.5),
            )

        self.assertEqual(outcome.best_cmax, 100.0)
        self.assertEqual(outcome.iterations, 0)
        self.assertEqual(outcome.stop_reason, "time_limit")
        self.assertEqual(steps, [])

    def test_should_preserve_legacy_scalar_result(self) -> None:
        instance = InstanceGenerator(seed=19).generate_training_small("legacy", 15, 2)

        legacy = run_alns_rw(instance, iterations=2, seed=11)
        traced = search_alns_rw(
            instance,
            max_iterations=2,
            seed=11,
            search_horizon=2,
        )

        self.assertIsInstance(legacy, float)
        self.assertEqual(legacy, traced.best_cmax)

    def test_should_exclude_trace_callback_materialization_from_budget(self) -> None:
        clock = AdvancingClock()
        current = FakeSolution(100.0)

        def repair(solution):
            clock.advance(0.4)
            return FakeSolution(100.0)

        pair = SimpleNamespace(
            name="D_rand+R_rand",
            destroy_fraction=0.4,
            destroy=lambda solution, fraction: solution,
            repair=repair,
        )
        selector = SimpleNamespace(select=lambda: (2, pair), update=lambda action, score: None)
        acceptance = SimpleNamespace(temperature=1.0, accept=lambda before, after: True)

        with self._patched_search(current, selector, acceptance):
            outcome = search_alns_rw(
                SimpleNamespace(),
                max_iterations=2,
                seed=1,
                time_limit_s=1.0,
                on_step=lambda step: clock.advance(100.0),
                clock=clock,
            )

        self.assertEqual(outcome.iterations_within_budget, 2)
        self.assertAlmostEqual(outcome.runtime_s, 0.8)

    def test_should_reject_invalid_limits(self) -> None:
        instance = SimpleNamespace()
        for max_iterations, time_limit_s, search_horizon in (
            (0, None, 200),
            (1, -0.1, 200),
            (1, float("inf"), 200),
            (1, None, 0),
        ):
            with self.subTest(
                max_iterations=max_iterations,
                time_limit_s=time_limit_s,
                search_horizon=search_horizon,
            ):
                with self.assertRaises(ValueError):
                    search_alns_rw(
                        instance,
                        max_iterations=max_iterations,
                        seed=1,
                        time_limit_s=time_limit_s,
                        search_horizon=search_horizon,
                    )

    @staticmethod
    def _patched_search(current, selector, acceptance):
        greedy = SimpleNamespace(solve=lambda: current)
        return _PatchStack(
            patch("alns.baseline.GreedyInitializer", return_value=greedy),
            patch("alns.baseline.RouletteWheelSelector", return_value=selector),
            patch(
                "alns.baseline.SimulatedAnnealingAcceptance.calibrated",
                return_value=acceptance,
            ),
        )


class _PatchStack:
    """Small context manager for a fixed group of unittest patches."""

    def __init__(self, *patchers) -> None:
        self.patchers = patchers

    def __enter__(self):
        for patcher in self.patchers:
            patcher.start()
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        for patcher in reversed(self.patchers):
            patcher.stop()


if __name__ == "__main__":
    unittest.main()
