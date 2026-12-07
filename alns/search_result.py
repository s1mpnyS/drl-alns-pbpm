"""Shared result types for traced ALNS search runs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class SearchStep:
    """One completed atomic destroy-repair iteration."""

    iteration: int
    elapsed_search_s: float
    current_cmax: float
    candidate_cmax: float
    best_cmax: float
    action: int
    operator_name: str
    destroy_fraction: float
    accepted: bool
    candidate_feasible: bool
    improved_best: bool
    temperature: float
    within_budget: bool


@dataclass(frozen=True)
class SearchOutcome:
    """Scored outcome and timing metadata for one search run."""

    best_cmax: float
    initial_cmax: float
    runtime_s: float
    initialization_runtime_s: float
    iterations: int
    iterations_within_budget: int
    stop_reason: str
    overshoot_s: float


SearchStepCallback = Callable[[SearchStep], None]
