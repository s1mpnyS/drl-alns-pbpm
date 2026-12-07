"""Core dataclasses for the parallel batch processing machine problem."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass(unsafe_hash=True)
class Lot:
    """A production lot with recipe, size, processing time, and hard time window."""

    idx: int
    recipe: int
    size: float
    processing_time: float
    release_time: float
    remaining_lifetime: float

    @property
    def deadline(self) -> float:
        """Return the latest allowed start time implied by the lot lifetime."""
        return self.release_time + self.remaining_lifetime

    def is_compatible(self, other: Lot) -> bool:
        """Return whether two lots can belong to the same recipe batch."""
        return self.recipe == other.recipe


@dataclass
class Batch:
    """A same-recipe batch assigned to one machine position."""

    idx: int
    recipe: Optional[int] = None
    capacity: float = 0.0
    lots: list[Lot] = field(default_factory=list)
    machine_idx: Optional[int] = None
    start_time: Optional[float] = None
    finish_time: Optional[float] = None
    _current_size: float = field(default=0.0, init=False, repr=False)

    def __post_init__(self) -> None:
        """Synchronize cached batch size when initialized with lots."""
        self._current_size = sum(lot.size for lot in self.lots)

    @property
    def total_size(self) -> float:
        """Return the total size of lots currently assigned to the batch."""
        return self._current_size

    @property
    def residual_capacity(self) -> float:
        """Return remaining batch capacity."""
        return self.capacity - self._current_size

    @property
    def earliest_start(self) -> Optional[float]:
        """Return the earliest start compatible with all lots in the batch."""
        if not self.lots:
            return None
        return max(lot.release_time for lot in self.lots)

    @property
    def latest_start(self) -> Optional[float]:
        """Return the latest start compatible with all lots in the batch."""
        if not self.lots:
            return None
        return min(lot.deadline for lot in self.lots)

    @property
    def processing_time(self) -> Optional[float]:
        """Return the recipe processing time for this batch."""
        if not self.lots:
            return None
        return self.lots[0].processing_time

    @property
    def is_feasible_window(self) -> bool:
        """Return whether the batch has a nonempty hard time-window interval."""
        es = self.earliest_start
        ls = self.latest_start
        if es is None or ls is None:
            return True
        return es <= ls

    @property
    def is_empty(self) -> bool:
        """Return whether the batch contains no lots."""
        return len(self.lots) == 0

    def can_add_lot(self, lot: Lot) -> bool:
        """Check recipe, capacity, and batch time-window compatibility."""
        if self.recipe is not None and lot.recipe != self.recipe:
            return False
        if self._current_size + lot.size > self.capacity + 1e-9:
            return False
        cur_es = self.earliest_start
        cur_ls = self.latest_start
        new_es = max(cur_es, lot.release_time) if cur_es is not None else lot.release_time
        new_ls = min(cur_ls, lot.deadline) if cur_ls is not None else lot.deadline
        return new_es <= new_ls

    def add_lot(self, lot: Lot) -> None:
        """Add a feasible lot to this batch and update cached size."""
        if self.recipe is None:
            self.recipe = lot.recipe
        self.lots.append(lot)
        self._current_size += lot.size

    def remove_lot(self, lot: Lot) -> None:
        """Remove a lot from this batch and clear recipe if it becomes empty."""
        self.lots.remove(lot)
        self._current_size -= lot.size
        if self.is_empty:
            self.recipe = None


@dataclass
class Machine:
    """A parallel batch processing machine with an ordered batch schedule."""

    idx: int
    available_time: float = 0.0
    schedule: list[Batch] = field(default_factory=list)

    @property
    def finish_time(self) -> float:
        """Return the finish time of the last scheduled batch."""
        if not self.schedule:
            return 0.0
        last = self.schedule[-1]
        return last.finish_time if last.finish_time is not None else 0.0

    def reset(self) -> None:
        """Clear the machine schedule and reset its availability."""
        self.available_time = 0.0
        self.schedule.clear()


@dataclass
class Instance:
    """A BPM scheduling instance with lots, machines, recipes, and capacities."""

    name: str
    lots: list[Lot]
    n_machines: int
    n_recipes: int
    capacity_per_recipe: dict[int, float]
    _lots_by_recipe_cache: dict[int, list[Lot]] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        """Validate instance data and build the recipe lookup cache."""
        if self.n_machines < 1:
            raise ValueError("n_machines must be >= 1")
        if self.n_recipes < 1:
            raise ValueError("n_recipes must be >= 1")
        if not self.lots:
            raise ValueError("lots must not be empty")
        for lot in self.lots:
            if lot.recipe not in self.capacity_per_recipe:
                raise ValueError(f"Lot {lot.idx}: missing capacity for recipe {lot.recipe}")
        self._lots_by_recipe_cache = {}
        for lot in self.lots:
            self._lots_by_recipe_cache.setdefault(lot.recipe, []).append(lot)

    @property
    def n_lots(self) -> int:
        """Return the number of lots in the instance."""
        return len(self.lots)

    @property
    def lots_by_recipe(self) -> dict[int, list[Lot]]:
        """Return lots grouped by recipe."""
        return self._lots_by_recipe_cache

    def get_capacity(self, recipe: int) -> float:
        """Return the batch capacity for a recipe."""
        return self.capacity_per_recipe[recipe]

    def make_machines(self) -> list[Machine]:
        """Create empty machines for this instance."""
        return [Machine(idx=j) for j in range(self.n_machines)]

    def make_empty_batch(self, idx: int, recipe: int) -> Batch:
        """Create an empty batch for a recipe using the instance capacity."""
        return Batch(idx=idx, recipe=recipe, capacity=self.get_capacity(recipe))

    def __repr__(self) -> str:
        """Return a concise instance summary."""
        return (
            f"Instance(name={self.name!r}, N={self.n_lots}, "
            f"M={self.n_machines}, E={self.n_recipes})"
        )

