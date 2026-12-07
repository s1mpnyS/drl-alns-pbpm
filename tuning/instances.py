"""Generate the instance sets used for parameter tuning and post-tuning validation.

The sets come from the same ``large_tw`` generator as the training and test
instances, but from separate seed ranges, so no tuning instance coincides with
a test instance. File and folder names contain no spaces because irace builds
the target-runner command line by string concatenation.
"""

from __future__ import annotations

import csv
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

from BPM_Generate_Test_Data import write_instance_excel
from data.generator import InstanceGenerator


ALL_CONFIGURATIONS: tuple[tuple[int, int], ...] = tuple(
    (n_machines, n_recipes) for n_machines in (10, 30, 50) for n_recipes in (5, 10, 15, 20)
)
# Seed bases far above the test-set base (2,026,081,100 + at most 3.5e8), so
# the generated seed ranges cannot overlap.
SPLIT_SEED_BASES: dict[str, int] = {
    "tuning": 7_026_120_300,
    "validation": 8_026_120_300,
}
MANIFEST_COLUMNS = (
    "instance",
    "split",
    "n_lots",
    "n_machines",
    "n_recipes",
    "run",
    "seed",
    "distribution",
    "relative_path",
    "sha256",
)


@dataclass(frozen=True)
class GeneratedInstance:
    """One generated tuning or validation instance."""

    name: str
    split: str
    n_lots: int
    n_machines: int
    n_recipes: int
    run: int
    seed: int
    path: Path
    sha256: str


def instance_seed(split: str, n_lots: int, n_machines: int, n_recipes: int, run: int) -> int:
    """Return the deterministic generator seed of one instance."""
    if split not in SPLIT_SEED_BASES:
        raise ValueError(f"split must be one of {sorted(SPLIT_SEED_BASES)}, got {split!r}")
    if not 1 <= run <= 99:
        raise ValueError("run must be in [1, 99]")
    return SPLIT_SEED_BASES[split] + n_lots * 1_000_000 + n_machines * 10_000 + n_recipes * 100 + run


def generate_split(
    output_dir: str | Path,
    split: str,
    lot_sizes: Sequence[int] = (100,),
    configurations: Sequence[tuple[int, int]] = ALL_CONFIGURATIONS,
    instances_per_config: int = 2,
    forbidden_seeds: Iterable[int] = (),
    overwrite: bool = False,
) -> list[GeneratedInstance]:
    """Generate one split and write its Excel files and manifest."""
    if instances_per_config < 1:
        raise ValueError("instances_per_config must be >= 1")
    root = Path(output_dir)
    if root.exists() and any(root.rglob("*.xlsx")) and not overwrite:
        raise FileExistsError(f"{root} already contains .xlsx files; pass overwrite=True to replace them")

    forbidden = set(forbidden_seeds)
    generated: list[GeneratedInstance] = []
    for n_lots in lot_sizes:
        for n_machines, n_recipes in configurations:
            for run in range(1, instances_per_config + 1):
                seed = instance_seed(split, n_lots, n_machines, n_recipes, run)
                if seed in forbidden:
                    raise ValueError(f"Seed {seed} collides with a forbidden (test) seed")
                name = f"n{n_lots}_m{n_machines}_e{n_recipes}-{run}"
                instance = InstanceGenerator(seed).generate_training_large_tw(
                    name=name,
                    n_lots=n_lots,
                    n_machines=n_machines,
                    n_recipes=n_recipes,
                )
                # "<M>machine" lets data.loader infer the machine count from the folder name.
                path = root / f"{n_lots}lot_{n_machines}machine_{n_recipes}recipe" / f"{name}.xlsx"
                write_instance_excel(instance, path, distribution="large_tw")
                generated.append(
                    GeneratedInstance(
                        name=name,
                        split=split,
                        n_lots=n_lots,
                        n_machines=n_machines,
                        n_recipes=n_recipes,
                        run=run,
                        seed=seed,
                        path=path,
                        sha256=file_sha256(path),
                    )
                )
    write_manifest(generated, root)
    return generated


def write_manifest(instances: Sequence[GeneratedInstance], root: Path) -> Path:
    """Write the manifest CSV of one split."""
    path = root / "manifest.csv"
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        for item in instances:
            writer.writerow(
                {
                    "instance": item.name,
                    "split": item.split,
                    "n_lots": item.n_lots,
                    "n_machines": item.n_machines,
                    "n_recipes": item.n_recipes,
                    "run": item.run,
                    "seed": item.seed,
                    "distribution": "large_tw",
                    "relative_path": item.path.relative_to(root).as_posix(),
                    "sha256": item.sha256,
                }
            )
    return path


def write_irace_instance_list(
    instances: Sequence[GeneratedInstance],
    list_path: str | Path,
    repo_root: Path,
    absolute: bool = False,
) -> Path:
    """Write the irace ``trainInstancesFile`` (one instance path per line).

    Paths are relative to the repository root by default; the target runner
    resolves them against the root, so the list works on any machine.
    """
    path = Path(list_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for item in instances:
        resolved = item.path.resolve()
        text = str(resolved) if absolute else resolved.relative_to(repo_root.resolve()).as_posix()
        if " " in text:
            raise ValueError(f"irace instance paths must not contain spaces: {text}")
        lines.append(text)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def read_manifest_seeds(manifest_path: str | Path) -> set[int]:
    """Return the seeds listed in an existing manifest (e.g. the test set)."""
    path = Path(manifest_path)
    if not path.is_file():
        return set()
    with path.open(newline="", encoding="utf-8-sig") as file:
        return {int(row["seed"]) for row in csv.DictReader(file) if row.get("seed")}


def file_sha256(path: str | Path) -> str:
    """Return the SHA-256 checksum of a file.

    The checksum identifies the file that was generated and shipped; it is not
    stable across regenerations because .xlsx files embed a write timestamp.
    Regenerating from the recorded seed reproduces the instance data.
    """
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
