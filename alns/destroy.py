"""Destroy operators for BPM ALNS neighborhoods."""

from __future__ import annotations

import random
from typing import Optional

from data.instance import Batch, Lot
from alns.solution import Solution


def _rng_or_default(rng: Optional[random.Random]) -> random.Random:
    return rng if rng is not None else random.Random()


def _num_to_remove(n_items: int, fraction: float, min_remove: int) -> int:
    if n_items <= 0:
        return 0
    return min(n_items, max(min_remove, int(round(fraction * n_items))))


def _remove_batches(solution: Solution, batch_indices_to_remove: set[int]) -> Solution:
    destroyed = solution.clone()
    for machine in destroyed.machines:
        kept: list[Batch] = []
        for batch in machine.schedule:
            if batch.idx in batch_indices_to_remove:
                destroyed.unassigned_lots.update(batch.lots)
            else:
                kept.append(batch)
        machine.schedule = kept
    destroyed.update_timeline()
    return destroyed


def relatedness(lot_i: Lot, lot_j: Lot, max_pt: float, max_rt: float) -> float:
    """Return Shaw relatedness between two lots; lower values mean more related."""
    pt_scale = max(max_pt, 1e-9)
    rt_scale = max(max_rt, 1e-9)
    return (
        abs(lot_i.processing_time - lot_j.processing_time) / pt_scale
        + abs(lot_i.release_time - lot_j.release_time) / rt_scale
    )


def D_rand(
    solution: Solution,
    destroy_fraction: float = 0.2,
    min_remove: int = 1,
    rng: Optional[random.Random] = None,
) -> Solution:
    """Randomly remove scheduled batches and return their lots to the unassigned set."""
    local_rng = _rng_or_default(rng)
    batches = solution.get_all_batches()
    k = _num_to_remove(len(batches), destroy_fraction, min_remove)
    selected = set(batch.idx for batch in local_rng.sample(batches, k)) if k else set()
    return _remove_batches(solution, selected)


def D_worst(
    solution: Solution,
    destroy_fraction: float = 0.2,
    min_remove: int = 1,
    rng: Optional[random.Random] = None,
) -> Solution:
    """Remove batches that contribute most to the current makespan."""
    _ = rng
    batches = solution.get_all_batches()
    k = _num_to_remove(len(batches), destroy_fraction, min_remove)
    worst_batches = sorted(
        batches,
        key=lambda batch: (
            batch.finish_time if batch.finish_time is not None else 0.0,
            batch.processing_time or 0.0,
            len(batch.lots),
        ),
        reverse=True,
    )[:k]
    return _remove_batches(solution, set(batch.idx for batch in worst_batches))


def D_shaw(
    solution: Solution,
    destroy_fraction: float = 0.2,
    min_remove: int = 1,
    rng: Optional[random.Random] = None,
) -> Solution:
    """Remove a seed lot's batch and batches containing lots most related to that seed."""
    local_rng = _rng_or_default(rng)
    batches = solution.get_all_batches()
    if not batches:
        return solution.clone()

    k = _num_to_remove(len(batches), destroy_fraction, min_remove)
    scheduled_lots = [lot for batch in batches for lot in batch.lots]
    if not scheduled_lots:
        return solution.clone()

    max_pt = max((lot.processing_time for lot in solution.instance.lots), default=1.0)
    max_rt = max((lot.release_time for lot in solution.instance.lots), default=1.0)
    seed = local_rng.choice(scheduled_lots)
    ranked_lots = sorted(scheduled_lots, key=lambda lot: relatedness(seed, lot, max_pt, max_rt))

    selected_batches: set[int] = set()
    for lot in ranked_lots:
        for batch in batches:
            if lot in batch.lots:
                selected_batches.add(batch.idx)
                break
        if len(selected_batches) >= k:
            break

    return _remove_batches(solution, selected_batches)
