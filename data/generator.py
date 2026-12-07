"""Random instance generation for the BPM benchmark settings."""

from __future__ import annotations

import random
from typing import Optional

from data.instance import Instance, Lot


ProfileSpec = tuple[int, int, int, str, int]

TRAINING_PROFILES: list[ProfileSpec] = [
    (20, 2, 3, "small", 78),
    (150, 10, 7, "large", 73),
    (20, 3, 3, "small", 72),
    (15, 2, 3, "small", 68),
    (15, 3, 3, "small", 63),
    (30, 3, 3, "small", 25),
    (30, 2, 3, "small", 13),
    (151, 10, 6, "large", 4),
    (150, 10, 6, "large", 3),
    (16, 2, 3, "small", 1),
]

PROFILE_GROUPS: dict[str, list[ProfileSpec]] = {
    "mixed": TRAINING_PROFILES,
    "lot15": [
        (15, 2, 3, "small", 1),
        (15, 3, 3, "small", 1),
    ],
    "lot20": [
        (20, 2, 3, "small", 1),
        (20, 3, 3, "small", 1),
    ],
    "lot30": [
        (30, 2, 3, "small", 1),
        (30, 3, 3, "small", 1),
    ],
    "lot100": [
        (100, n_machines, n_recipes, "large_tw", 1)
        for n_machines in (10, 30, 50)
        for n_recipes in (5, 10, 15, 20)
    ],
    "large150": [
        (150, 10, 7, "large", 1),
        (150, 10, 6, "large", 1),
        (151, 10, 6, "large", 1),
    ],
}


class InstanceGenerator:
    """Generate small and large BPM instances following Nguyen and Sheen settings."""

    def __init__(self, seed: Optional[int] = None) -> None:
        """Initialize the generator with an optional reproducibility seed."""
        self.rng = random.Random(seed)

    def generate_small(
        self,
        name: str,
        n_lots: int,
        n_machines: int,
        size_large: bool = False,
        r_large: bool = False,
        alpha: int = 5,
        n_recipes: int = 3,
    ) -> Instance:
        """Generate a small benchmark instance."""
        if n_lots not in (10, 15, 20):
            raise ValueError(f"n_lots must be 10, 15, or 20, got {n_lots}")
        if n_machines not in (2, 3):
            raise ValueError(f"n_machines must be 2 or 3, got {n_machines}")
        if alpha not in (5, 10):
            raise ValueError(f"alpha must be 5 or 10, got {alpha}")

        size_range = (15.0, 50.0) if size_large else (1.0, 15.0)
        release_range = (0.0, 60.0) if r_large else (0.0, 30.0)
        capacity_per_recipe: dict[int, float] = {}
        pt_per_recipe: dict[int, float] = {}

        for recipe in range(n_recipes):
            pt_per_recipe[recipe] = self.rng.uniform(1.0, 10.0)
            capacity_per_recipe[recipe] = self.rng.uniform(50.0, 70.0)

        lots: list[Lot] = []
        for idx in range(n_lots):
            recipe = self.rng.randint(0, n_recipes - 1)
            processing_time = pt_per_recipe[recipe]
            size = min(self.rng.uniform(*size_range), capacity_per_recipe[recipe])
            release_time = self.rng.uniform(*release_range)
            lots.append(
                Lot(
                    idx=idx,
                    recipe=recipe,
                    size=size,
                    processing_time=processing_time,
                    release_time=release_time,
                    remaining_lifetime=float(alpha * processing_time),
                )
            )

        return Instance(name, lots, n_machines, n_recipes, capacity_per_recipe)

    def generate_large(
        self,
        name: str,
        n_lots: int,
        n_machines: int,
        n_recipes: int,
    ) -> Instance:
        """Generate a large benchmark instance."""
        if n_lots not in (100, 200, 300):
            raise ValueError(f"n_lots must be 100, 200, or 300, got {n_lots}")
        if n_machines not in (10, 30, 50):
            raise ValueError(f"n_machines must be 10, 30, or 50, got {n_machines}")
        if n_recipes not in (5, 10, 15, 20):
            raise ValueError(f"n_recipes must be 5, 10, 15, or 20, got {n_recipes}")

        capacity_per_recipe = {recipe: 1.0 for recipe in range(n_recipes)}
        pt_per_recipe = {
            recipe: self.rng.uniform(10.0 * (recipe + 1), 10.0 * (recipe + 1) + 10.0)
            for recipe in range(n_recipes)
        }
        lots = [
            Lot(
                idx=idx,
                recipe=(recipe := self.rng.randint(0, n_recipes - 1)),
                size=min(self.rng.uniform(1.0, 100.0) / 100.0, 1.0),
                processing_time=pt_per_recipe[recipe],
                release_time=0.0,
                remaining_lifetime=float("inf"),
            )
            for idx in range(n_lots)
        ]
        return Instance(name, lots, n_machines, n_recipes, capacity_per_recipe)

    def sample_small(self, name: str) -> Instance:
        """Generate a random small instance from the allowed factor levels."""
        return self.generate_small(
            name=name,
            n_lots=self.rng.choice([10, 15, 20]),
            n_machines=self.rng.choice([2, 3]),
            size_large=self.rng.choice([False, True]),
            r_large=self.rng.choice([False, True]),
            alpha=self.rng.choice([5, 10]),
        )

    def sample_large(self, name: str) -> Instance:
        """Generate a random large instance from the allowed factor levels."""
        return self.generate_large(
            name=name,
            n_lots=self.rng.choice([100, 200, 300]),
            n_machines=self.rng.choice([10, 30, 50]),
            n_recipes=self.rng.choice([5, 10, 15, 20]),
        )

    def sample_training(self, name: str) -> Instance:
        """Generate a synthetic training instance matching the local benchmark mix."""
        n_lots, n_machines, n_recipes, family, _ = self.rng.choices(
            TRAINING_PROFILES,
            weights=_profile_weights(TRAINING_PROFILES),
            k=1,
        )[0]
        return self.generate_training_from_profile(name, n_lots, n_machines, n_recipes, family)

    def generate_training_from_profile(
        self,
        name: str,
        n_lots: int,
        n_machines: int,
        n_recipes: int,
        family: str,
    ) -> Instance:
        """Generate one synthetic training instance from a profile tuple."""
        if family == "small":
            return self.generate_training_small(
                name=name,
                n_lots=n_lots,
                n_machines=n_machines,
                n_recipes=n_recipes,
            )
        if family == "large_tw":
            return self.generate_training_large_tw(
                name=name,
                n_lots=n_lots,
                n_machines=n_machines,
                n_recipes=n_recipes,
            )
        if family != "large":
            raise ValueError(f"Unknown training profile family: {family}")
        return self.generate_training_large(
            name=name,
            n_lots=n_lots,
            n_machines=n_machines,
            n_recipes=n_recipes,
        )

    def generate_training_small(
        self,
        name: str,
        n_lots: int,
        n_machines: int,
        n_recipes: int = 3,
    ) -> Instance:
        """Generate a synthetic small/medium instance from the local benchmark profile."""
        if n_lots not in (15, 16, 20, 30):
            raise ValueError(f"n_lots must be 15, 16, 20, or 30, got {n_lots}")
        if n_machines not in (2, 3):
            raise ValueError(f"n_machines must be 2 or 3, got {n_machines}")
        if n_recipes != 3:
            raise ValueError(f"n_recipes must be 3 for this profile, got {n_recipes}")

        size_large = self.rng.choice([False, True])
        release_large = self.rng.choice([False, True])
        size_range = (15, 50) if size_large else (1, 15)
        release_range = (0, 60) if release_large else (0, 30)
        capacity_per_recipe = {
            recipe: float(self.rng.randint(50, 70))
            for recipe in range(n_recipes)
        }
        pt_per_recipe = {
            recipe: float(self.rng.randint(1, 10))
            for recipe in range(n_recipes)
        }
        alpha = self.rng.choice([5, 10])
        lots = []
        for idx in range(n_lots):
            recipe = self.rng.randint(0, n_recipes - 1)
            processing_time = pt_per_recipe[recipe]
            lots.append(
                Lot(
                    idx=idx,
                    recipe=recipe,
                    size=float(self.rng.randint(*size_range)),
                    processing_time=processing_time,
                    release_time=float(self.rng.randint(*release_range)),
                    remaining_lifetime=float(alpha * processing_time),
                )
            )
        return Instance(name, lots, n_machines, n_recipes, capacity_per_recipe)

    def generate_training_large_tw(
        self,
        name: str,
        n_lots: int = 100,
        n_machines: int = 10,
        n_recipes: int = 5,
    ) -> Instance:
        """Generate a large benchmark instance with hard time windows."""
        if n_lots not in (100, 200, 300):
            raise ValueError(f"n_lots must be 100, 200, or 300 for this profile, got {n_lots}")
        if n_machines not in (10, 30, 50):
            raise ValueError(f"n_machines must be 10, 30, or 50, got {n_machines}")
        if n_recipes not in (5, 10, 15, 20):
            raise ValueError(f"n_recipes must be 5, 10, 15, or 20, got {n_recipes}")

        release_upper = self.rng.choice([60, 100])
        alpha = self.rng.choice([20, 30])
        capacity_per_recipe = {recipe: 1.0 for recipe in range(n_recipes)}
        pt_per_recipe = {
            recipe: float(
                self.rng.randint(10 * (recipe + 1), 10 * (recipe + 1) + 10)
            )
            for recipe in range(n_recipes)
        }
        lots = []
        for idx in range(n_lots):
            recipe = self.rng.randint(0, n_recipes - 1)
            processing_time = pt_per_recipe[recipe]
            lots.append(
                Lot(
                    idx=idx,
                    recipe=recipe,
                    size=self.rng.randint(1, 100) / 100.0,
                    processing_time=processing_time,
                    release_time=float(self.rng.randint(0, release_upper)),
                    remaining_lifetime=float(alpha * processing_time),
                )
            )
        return Instance(name, lots, n_machines, n_recipes, capacity_per_recipe)

    def generate_training_large(
        self,
        name: str,
        n_lots: int = 150,
        n_machines: int = 10,
        n_recipes: int = 7,
    ) -> Instance:
        """Generate a 150-lot synthetic instance matching the local dataset scale."""
        if n_lots not in (150, 151):
            raise ValueError(f"n_lots must be 150 or 151 for this profile, got {n_lots}")
        if n_machines != 10:
            raise ValueError(f"n_machines must be 10 for this profile, got {n_machines}")
        if n_recipes not in (6, 7):
            raise ValueError(f"n_recipes must be 6 or 7 for this profile, got {n_recipes}")

        capacity_per_recipe = {
            recipe: float(self.rng.randint(50, 70))
            for recipe in range(n_recipes)
        }
        pt_per_recipe = {
            recipe: float(self.rng.randint(30, 50))
            for recipe in range(n_recipes)
        }
        alpha_per_recipe = {
            recipe: self.rng.choice([20, 30])
            for recipe in range(n_recipes)
        }
        lots = []
        for idx in range(n_lots):
            recipe = self.rng.randint(0, n_recipes - 1)
            processing_time = pt_per_recipe[recipe]
            lots.append(
                Lot(
                    idx=idx,
                    recipe=recipe,
                    size=float(self.rng.randint(1, 40) if self.rng.random() < 0.8 else self.rng.randint(41, 50)),
                    processing_time=processing_time,
                    release_time=float(self.rng.randint(0, 100)),
                    remaining_lifetime=float(alpha_per_recipe[recipe] * processing_time),
                )
            )
        return Instance(name, lots, n_machines, n_recipes, capacity_per_recipe)

    def generate_batch_small(self, n: int, prefix: str = "small") -> list[Instance]:
        """Generate multiple small instances."""
        return [self.sample_small(f"{prefix}_{idx:04d}") for idx in range(n)]

    def generate_batch_large(self, n: int, prefix: str = "large") -> list[Instance]:
        """Generate multiple large instances."""
        return [self.sample_large(f"{prefix}_{idx:04d}") for idx in range(n)]

    def generate_batch_training(self, n: int, prefix: str = "training") -> list[Instance]:
        """Generate multiple synthetic training instances from the benchmark mix."""
        return [self.sample_training(f"{prefix}_{idx:04d}") for idx in range(n)]


def _profile_weights(profiles: list[ProfileSpec]) -> list[int]:
    """Return sampling weights from training profile tuples."""
    return [profile[-1] for profile in profiles]
