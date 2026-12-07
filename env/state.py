"""State feature extraction for the BPM DRL-ALNS environment."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from alns.solution import Solution


N_OPERATOR_PAIRS = 9
N_ACTIONS = N_OPERATOR_PAIRS
STATE_DIM = 5 + 3 * N_ACTIONS + 3 + 5


@dataclass
class OperatorStats:
    """Track per-operator usage, accumulated scores, and successful improvements."""

    n_actions: int = N_ACTIONS
    usage_counts: np.ndarray = field(init=False)
    score_sums: np.ndarray = field(init=False)
    win_counts: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        """Initialize zero-filled statistic arrays."""
        self.usage_counts = np.zeros(self.n_actions, dtype=np.float32)
        self.score_sums = np.zeros(self.n_actions, dtype=np.float32)
        self.win_counts = np.zeros(self.n_actions, dtype=np.float32)

    def reset(self) -> None:
        """Clear all accumulated operator statistics."""
        self.usage_counts.fill(0.0)
        self.score_sums.fill(0.0)
        self.win_counts.fill(0.0)

    def record(self, action: int, reward: float, improved_best: bool) -> None:
        """Update statistics for one selected action."""
        self.usage_counts[action] += 1.0
        self.score_sums[action] += float(reward)
        if improved_best:
            self.win_counts[action] += 1.0

    @property
    def average_scores(self) -> np.ndarray:
        """Return mean reward per action, using zero for never-used actions."""
        return np.divide(
            self.score_sums,
            np.maximum(self.usage_counts, 1.0),
            out=np.zeros_like(self.score_sums),
            where=self.usage_counts > 0,
        )

    @property
    def win_rates(self) -> np.ndarray:
        """Return best-improvement rate per action."""
        return np.divide(
            self.win_counts,
            np.maximum(self.usage_counts, 1.0),
            out=np.zeros_like(self.win_counts),
            where=self.usage_counts > 0,
        )

    @property
    def usage_frequencies(self) -> np.ndarray:
        """Return normalized usage frequency per action."""
        total = float(np.sum(self.usage_counts))
        if total <= 0.0:
            return np.zeros_like(self.usage_counts)
        return self.usage_counts / total


class StateGenerator:
    """Convert a BPM solution and nine-action search history into a state vector."""

    def __init__(self, max_iterations: int) -> None:
        """Store normalization constants for state extraction."""
        self.max_iterations = max(1, max_iterations)

    def extract(
        self,
        current: Solution,
        best: Solution,
        stagnation_count: int,
        operator_stats: OperatorStats,
        iteration: int = 0,
        temperature: float = 0.0,
        initial_temperature: float = 1.0,
    ) -> np.ndarray:
        """Return the normalized DRL state vector."""
        quality_features = self._quality_features(
            current,
            best,
            stagnation_count,
            iteration,
            temperature,
            initial_temperature,
        )
        operator_features = self._operator_features(operator_stats)
        structure_features = self._structure_features(current)
        instance_features = self._instance_features(current)
        state = np.concatenate(
            [quality_features, operator_features, structure_features, instance_features]
        ).astype(np.float32)
        if state.shape != (STATE_DIM,):
            raise ValueError(f"Expected state shape {(STATE_DIM,)}, got {state.shape}")
        return np.nan_to_num(state, nan=0.0, posinf=1.0, neginf=-1.0)

    def _quality_features(
        self,
        current: Solution,
        best: Solution,
        stagnation_count: int,
        iteration: int,
        temperature: float,
        initial_temperature: float,
    ) -> np.ndarray:
        """Return objective-quality features."""
        scale = max(sum(lot.processing_time for lot in current.instance.lots), current.makespan, 1.0)
        current_cmax = current.makespan / scale
        gap_to_best = (current.makespan - best.makespan) / max(current.makespan, 1e-9)
        stagnation = min(stagnation_count / self.max_iterations, 1.0)
        progress = min(max(iteration / self.max_iterations, 0.0), 1.0)
        temperature_ratio = min(max(temperature / max(initial_temperature, 1e-9), 0.0), 1.0)
        return np.array(
            [current_cmax, gap_to_best, stagnation, progress, temperature_ratio],
            dtype=np.float32,
        )

    def _operator_features(self, operator_stats: OperatorStats) -> np.ndarray:
        """Return score, win-rate, and usage features for all operator pairs."""
        return np.concatenate(
            [
                operator_stats.average_scores,
                operator_stats.win_rates,
                operator_stats.usage_frequencies,
            ]
        ).astype(np.float32)

    def _structure_features(self, solution: Solution) -> np.ndarray:
        """Return capacity utilization, machine utilization, and finish-time dispersion."""
        batches = solution.get_all_batches()
        if batches:
            avg_capacity_util = float(np.mean([batch.total_size / max(batch.capacity, 1e-9) for batch in batches]))
        else:
            avg_capacity_util = 0.0

        makespan = max(solution.makespan, 1e-9)
        busy_time = sum(batch.processing_time or 0.0 for batch in batches)
        avg_machine_util = busy_time / (max(len(solution.machines), 1) * makespan)
        finish_times = np.array([machine.finish_time for machine in solution.machines], dtype=np.float32)
        makespan_std = float(np.std(finish_times) / makespan) if finish_times.size else 0.0
        return np.array([avg_capacity_util, avg_machine_util, makespan_std], dtype=np.float32)

    def _instance_features(self, solution: Solution) -> np.ndarray:
        """Return static workload and hard-window descriptors for the instance."""
        instance = solution.instance
        n_lots = max(instance.n_lots, 1)
        machine_ratio = instance.n_machines / n_lots
        recipe_ratio = instance.n_recipes / n_lots
        capacity_pressure = float(
            np.mean(
                [
                    lot.size / max(instance.get_capacity(lot.recipe), 1e-9)
                    for lot in instance.lots
                ]
            )
        )
        processing_times = np.array([lot.processing_time for lot in instance.lots], dtype=np.float64)
        remaining_lifetimes = np.array([lot.remaining_lifetime for lot in instance.lots], dtype=np.float64)
        window_scales = processing_times + remaining_lifetimes
        tightness_values = np.divide(
            processing_times,
            window_scales,
            out=np.zeros_like(processing_times),
            where=np.isfinite(window_scales) & (window_scales > 1e-9),
        )
        window_tightness = float(np.mean(tightness_values))
        release_times = np.array([lot.release_time for lot in instance.lots], dtype=np.float32)
        release_scale = max(float(np.max(release_times)), float(np.ptp(release_times)), 1.0)
        release_dispersion = float(np.std(release_times) / release_scale)
        return np.array(
            [machine_ratio, recipe_ratio, capacity_pressure, window_tightness, release_dispersion],
            dtype=np.float32,
        )
