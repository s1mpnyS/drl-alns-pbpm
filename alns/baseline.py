"""Reusable ALNS roulette-wheel baseline for training validation and testing."""

from __future__ import annotations

import math
import random
import time
from typing import Callable, Optional

from alns.acceptance import SACalibration, SimulatedAnnealingAcceptance
from alns.greedy_init import GreedyInitializer
from alns.roulette import DESTROY_FRACTION, RouletteWheelSelector, default_operator_pairs
from alns.search_result import SearchOutcome, SearchStep, SearchStepCallback
from data.instance import Instance


def run_alns_rw(instance: Instance, iterations: int, seed: int) -> float:
    """Run adaptive roulette-wheel ALNS and return its best makespan."""
    return search_alns_rw(
        instance,
        max_iterations=iterations,
        seed=seed,
        search_horizon=iterations,
    ).best_cmax


def search_alns_rw(
    instance: Instance,
    max_iterations: int,
    seed: int,
    time_limit_s: Optional[float] = None,
    search_horizon: int = 200,
    on_step: Optional[SearchStepCallback] = None,
    clock: Callable[[], float] = time.perf_counter,
    *,
    destroy_fraction: float = DESTROY_FRACTION,
    reaction: float = 0.2,
    sa_calibration: Optional[SACalibration] = None,
) -> SearchOutcome:
    """Run roulette-wheel ALNS with optional tracing and a soft deadline.

    The wall-clock budget starts after greedy initialization. An atomic
    destroy-repair iteration that starts within the budget is allowed to
    finish and is emitted to ``on_step``. If it finishes after the deadline,
    the step is marked out of budget and cannot improve the scored best Cmax.

    ``destroy_fraction``, ``reaction`` and ``sa_calibration`` default to the
    settings reported in the manuscript; they are exposed for parameter
    tuning and leave the random-number stream unchanged.
    """
    _validate_search_limits(max_iterations, time_limit_s, search_horizon)
    calibration = sa_calibration if sa_calibration is not None else SACalibration()

    rng = random.Random(seed)
    initialization_start = clock()
    current = GreedyInitializer(instance).solve()
    initial_cmax = float(current.makespan)
    best = current.clone()
    acceptance = SimulatedAnnealingAcceptance.calibrated(
        current.makespan,
        search_horizon,
        initial_acceptance=calibration.initial_acceptance,
        final_acceptance=calibration.final_acceptance,
        delta_ratio=calibration.delta_ratio,
        rng=rng,
    )
    selector = RouletteWheelSelector(
        operator_pairs=default_operator_pairs(rng, destroy_fraction),
        reaction=reaction,
        rng=rng,
    )
    initialization_runtime_s = max(clock() - initialization_start, 0.0)
    active_search_s = 0.0
    completed_iterations = 0
    iterations_within_budget = 0
    stop_reason = "max_iterations"

    for iteration in range(1, max_iterations + 1):
        if time_limit_s is not None and active_search_s >= time_limit_s:
            stop_reason = "time_limit"
            break

        iteration_start = clock()
        action, pair = selector.select()
        candidate = pair.repair(pair.destroy(current, pair.destroy_fraction))
        reward = (current.makespan - candidate.makespan) / max(current.makespan, 1e-9)
        accepted = candidate.is_feasible and acceptance.accept(current, candidate)
        if accepted:
            current = candidate

        active_search_s += max(clock() - iteration_start, 0.0)
        elapsed_search_s = active_search_s
        within_budget = time_limit_s is None or elapsed_search_s <= time_limit_s
        candidate_improves_best = candidate.is_feasible and candidate.makespan < best.makespan
        improved_best = candidate_improves_best and within_budget
        if improved_best:
            best = candidate.clone()

        if candidate_improves_best:
            selector.update(action, 1.0 + max(reward, 0.0))
        else:
            selector.update(action, max(reward, 0.0))

        completed_iterations = iteration
        if within_budget:
            iterations_within_budget += 1
        if on_step is not None:
            on_step(
                SearchStep(
                    iteration=iteration,
                    elapsed_search_s=elapsed_search_s,
                    current_cmax=float(current.makespan),
                    candidate_cmax=float(candidate.makespan),
                    best_cmax=float(best.makespan),
                    action=action,
                    operator_name=pair.name,
                    destroy_fraction=float(pair.destroy_fraction),
                    accepted=accepted,
                    candidate_feasible=bool(candidate.is_feasible),
                    improved_best=improved_best,
                    temperature=float(acceptance.temperature),
                    within_budget=within_budget,
                )
            )

        if not within_budget:
            stop_reason = "time_limit"
            break

    runtime_s = active_search_s
    overshoot_s = (
        max(runtime_s - time_limit_s, 0.0)
        if time_limit_s is not None
        else 0.0
    )
    return SearchOutcome(
        best_cmax=float(best.makespan),
        initial_cmax=initial_cmax,
        runtime_s=runtime_s,
        initialization_runtime_s=initialization_runtime_s,
        iterations=completed_iterations,
        iterations_within_budget=iterations_within_budget,
        stop_reason=stop_reason,
        overshoot_s=overshoot_s,
    )


def _validate_search_limits(
    max_iterations: int,
    time_limit_s: Optional[float],
    search_horizon: int,
) -> None:
    if max_iterations < 1:
        raise ValueError("max_iterations must be >= 1")
    if search_horizon < 1:
        raise ValueError("search_horizon must be >= 1")
    if time_limit_s is not None and (
        not math.isfinite(time_limit_s) or time_limit_s < 0.0
    ):
        raise ValueError("time_limit_s must be finite and >= 0")
