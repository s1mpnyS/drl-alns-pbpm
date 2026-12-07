"""Gym-like environment for BPM DRL-ALNS iterations."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

from agent.selector import OperatorSelector
from alns.acceptance import SACalibration, SimulatedAnnealingAcceptance
from alns.roulette import DESTROY_FRACTION
from alns.greedy_init import GreedyInitializer
from alns.solution import Solution
from data.instance import Instance
from env.reward import RewardCalculator
from env.state import N_ACTIONS, STATE_DIM, OperatorStats, StateGenerator


InstanceFactory = Callable[[], Instance]


@dataclass
class StepResult:
    """Container returned by BPMALNSEnv.step."""

    observation: np.ndarray
    reward: float
    terminated: bool
    truncated: bool
    info: dict[str, object]


class BPMALNSEnv:
    """A lightweight environment where actions select ALNS operator pairs."""

    def __init__(
        self,
        instance: Optional[Instance] = None,
        instance_factory: Optional[InstanceFactory] = None,
        max_iterations: int = 200,
        search_horizon: Optional[int] = None,
        initial_temperature: Optional[float] = None,
        alpha: Optional[float] = None,
        seed: Optional[int] = None,
        log_resets: bool = False,
        sa_calibration: Optional[SACalibration] = None,
        destroy_fraction: float = DESTROY_FRACTION,
    ) -> None:
        """Initialize the environment configuration and random sources.

        ``sa_calibration`` replaces the default acceptance targets of the
        calibrated SA schedule and cannot be combined with an explicit
        ``initial_temperature``/``alpha`` pair. ``destroy_fraction`` defaults to
        the value used to train the reported policy.
        """
        if instance is None and instance_factory is None:
            raise ValueError("Either instance or instance_factory must be provided")
        if sa_calibration is not None and (initial_temperature is not None or alpha is not None):
            raise ValueError("sa_calibration cannot be combined with initial_temperature/alpha")
        if max_iterations < 1:
            raise ValueError("max_iterations must be >= 1")
        if search_horizon is not None and search_horizon < 1:
            raise ValueError("search_horizon must be >= 1")
        self.instance = instance
        self.instance_factory = instance_factory
        self.max_iterations = max_iterations
        self.search_horizon = search_horizon or max_iterations
        self.initial_temperature = initial_temperature
        self.alpha = alpha
        self.sa_calibration = sa_calibration if sa_calibration is not None else SACalibration()
        self.log_resets = log_resets
        self.rng = random.Random(seed)
        self.selector = OperatorSelector(self.rng, destroy_fraction)
        self.reward_calculator = RewardCalculator()
        self.state_generator = StateGenerator(self.search_horizon)
        self.operator_stats = OperatorStats(N_ACTIONS)
        self.current_solution: Optional[Solution] = None
        self.best_solution: Optional[Solution] = None
        self.acceptance: Optional[SimulatedAnnealingAcceptance] = None
        self.iteration = 0
        self.stagnation_count = 0
        self.reference_makespan = 0.0
        self.acceptance_initial_temperature = 1.0

    def reset(self, seed: Optional[int] = None, instance: Optional[Instance] = None) -> tuple[np.ndarray, dict[str, object]]:
        """Start a new ALNS episode and return the initial observation."""
        if seed is not None:
            self.rng.seed(seed)
        if instance is not None:
            self.instance = instance
        elif self.instance_factory is not None:
            self.instance = self.instance_factory()
        if self.instance is None:
            raise ValueError("No instance available for reset")
        if self.log_resets:
            print(
                "[env] "
                f"instance={self.instance.name} "
                f"lots={self.instance.n_lots} "
                f"machines={self.instance.n_machines} "
                f"recipes={self.instance.n_recipes}",
                flush=True,
            )

        self.current_solution = GreedyInitializer(self.instance).solve()
        self.best_solution = self.current_solution.clone()
        self.reference_makespan = self.current_solution.makespan
        if self.initial_temperature is None and self.alpha is None:
            self.acceptance = self.sa_calibration.build(
                self.reference_makespan,
                self.search_horizon,
                rng=self.rng,
            )
        elif self.initial_temperature is not None and self.alpha is not None:
            self.acceptance = SimulatedAnnealingAcceptance(self.initial_temperature, self.alpha, self.rng)
        else:
            raise ValueError("initial_temperature and alpha must be provided together")
        self.acceptance_initial_temperature = self.acceptance.temperature
        self.operator_stats.reset()
        self.iteration = 0
        self.stagnation_count = 0

        return self._observation(), self._info(action=None, candidate=None, reward=0.0, accepted=False, improved_best=False)

    def step(self, action: int) -> StepResult:
        """Run one DRL-ALNS iteration using the selected action."""
        if self.current_solution is None or self.best_solution is None or self.acceptance is None:
            raise RuntimeError("Environment must be reset before calling step")
        if self.iteration >= self.max_iterations:
            return StepResult(
                observation=self._observation(),
                reward=0.0,
                terminated=True,
                truncated=False,
                info=self._info(action=action, candidate=None, reward=0.0, accepted=False, improved_best=False),
            )

        pair = self.selector.get_pair(action)
        current_before = self.current_solution
        best_before = self.best_solution
        destroy_fraction = pair.destroy_fraction
        candidate = self.selector.apply(action, current_before)
        accepted = candidate.is_feasible and self.acceptance.accept(current_before, candidate)

        if accepted:
            self.current_solution = candidate

        improved_best = candidate.is_feasible and candidate.makespan < best_before.makespan
        if improved_best:
            self.best_solution = candidate.clone()
            self.stagnation_count = 0
        else:
            self.stagnation_count += 1

        self.iteration += 1
        terminated = self.iteration >= self.max_iterations
        reward = self.reward_calculator.compute(
            current_before=current_before,
            best_before=best_before,
            best_after=self.best_solution,
            reference_makespan=self.reference_makespan,
            candidate=candidate,
            terminal=terminated,
        )
        self.operator_stats.record(action, reward, improved_best)
        info = self._info(action=action, candidate=candidate, reward=reward, accepted=accepted, improved_best=improved_best)
        info["operator_name"] = pair.name
        info["destroy_fraction"] = destroy_fraction
        info["candidate_relation"] = self._candidate_relation(current_before, candidate)
        info["rejected"] = not accepted
        info["accepted_equal"] = accepted and info["candidate_relation"] == "equal"
        return StepResult(self._observation(), reward, terminated, False, info)

    @property
    def action_space_size(self) -> int:
        """Return the number of discrete actions."""
        return self.selector.n_actions

    @property
    def observation_size(self) -> int:
        """Return the number of state features."""
        return self._observation().shape[0]

    def _observation(self) -> np.ndarray:
        if self.current_solution is None or self.best_solution is None:
            return np.zeros(STATE_DIM, dtype=np.float32)
        return self.state_generator.extract(
            self.current_solution,
            self.best_solution,
            self.stagnation_count,
            self.operator_stats,
            self.iteration,
            self.acceptance.temperature if self.acceptance is not None else 0.0,
            self.acceptance_initial_temperature,
        )

    def _info(
        self,
        action: Optional[int],
        candidate: Optional[Solution],
        reward: float,
        accepted: bool,
        improved_best: bool,
    ) -> dict[str, object]:
        current_makespan = self.current_solution.makespan if self.current_solution is not None else None
        best_makespan = self.best_solution.makespan if self.best_solution is not None else None
        improvement_pct = (
            100.0 * (self.reference_makespan - best_makespan) / max(self.reference_makespan, 1e-9)
            if best_makespan is not None and self.reference_makespan > 0
            else 0.0
        )
        return {
            "iteration": self.iteration,
            "action": action,
            "reward": reward,
            "accepted": accepted,
            "improved_best": improved_best,
            "current_makespan": current_makespan,
            "candidate_makespan": candidate.makespan if candidate is not None else None,
            "best_makespan": best_makespan,
            "reference_makespan": self.reference_makespan,
            "improvement_pct": improvement_pct,
            "candidate_feasible": candidate.is_feasible if candidate is not None else None,
            "temperature": self.acceptance.temperature if self.acceptance is not None else None,
        }

    @staticmethod
    def _candidate_relation(current: Solution, candidate: Solution) -> str:
        if candidate.unassigned_lots or not candidate.is_feasible:
            return "infeasible"
        delta = candidate.makespan - current.makespan
        if delta < -1e-9:
            return "improved"
        if delta > 1e-9:
            return "worsened"
        return "equal"
