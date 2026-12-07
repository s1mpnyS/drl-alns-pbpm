"""Experiment runners and analysis helpers for robustness studies."""

from .robustness_analysis import (
    ACTIONS,
    ACTION_NAMES,
    action_phase_contrasts,
    aggregate_action_frequencies,
    assign_phase,
    convergence_by_iteration,
    convergence_by_time,
    paired_method_statistics,
    summarize_runs,
    write_analysis_artifacts,
)

__all__ = [
    "ACTIONS",
    "ACTION_NAMES",
    "action_phase_contrasts",
    "aggregate_action_frequencies",
    "assign_phase",
    "convergence_by_iteration",
    "convergence_by_time",
    "paired_method_statistics",
    "summarize_runs",
    "write_analysis_artifacts",
]
