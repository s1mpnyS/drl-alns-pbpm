"""Reward calculation for BPM DRL-ALNS."""

from __future__ import annotations

from dataclasses import dataclass

from alns.solution import Solution


@dataclass
class RewardCalculator:
    """Compute transition and best-solution rewards for DRL-guided ALNS."""

    candidate_improvement_weight: float = 5.0
    candidate_gain_clip: float = 0.05
    best_improvement_weight: float = 20.0
    terminal_quality_weight: float = 0.0
    infeasible_penalty: float = 1.0
    unassigned_penalty_weight: float = 0.1

    def compute(
        self,
        current_before: Solution,
        best_before: Solution,
        best_after: Solution,
        reference_makespan: float,
        candidate: Solution,
        terminal: bool = False,
    ) -> float:
        """Return candidate credit, best improvement, and feasibility penalties."""
        scale = max(reference_makespan, 1e-9)
        best_gain = max(0.0, best_before.makespan - best_after.makespan) / scale
        reward = self.best_improvement_weight * best_gain

        if not candidate.unassigned_lots and candidate.is_feasible:
            candidate_gain = (current_before.makespan - candidate.makespan) / scale
            candidate_gain = min(max(candidate_gain, -self.candidate_gain_clip), self.candidate_gain_clip)
            reward += self.candidate_improvement_weight * candidate_gain

        if terminal:
            terminal_gain = max(0.0, reference_makespan - best_after.makespan) / scale
            reward += self.terminal_quality_weight * terminal_gain

        if candidate.unassigned_lots:
            reward -= self.infeasible_penalty
            reward -= self.unassigned_penalty_weight * len(candidate.unassigned_lots) / max(candidate.instance.n_lots, 1)
        elif not candidate.is_feasible:
            reward -= self.infeasible_penalty

        return float(reward)
