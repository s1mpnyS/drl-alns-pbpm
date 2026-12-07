"""Generate reproducible held-out BPM test instances for scalability studies."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Sequence

from openpyxl import Workbook

from data.generator import InstanceGenerator
from data.instance import Instance


REPRESENTATIVE_CONFIGS: tuple[tuple[int, int], ...] = (
    (10, 5),
    (10, 20),
    (50, 5),
    (50, 20),
)
MANIFEST_COLUMNS = (
    "instance",
    "n_lots",
    "n_machines",
    "n_recipes",
    "run",
    "seed",
    "distribution",
    "relative_path",
)


def generate_fixed_test_set(
    output_dir: str | Path,
    lot_sizes: Sequence[int] = (100, 200, 300),
    configurations: Sequence[tuple[int, int]] = REPRESENTATIVE_CONFIGS,
    instances_per_config: int = 10,
    seed: int = 2_026_081_100,
    overwrite: bool = False,
) -> Path:
    """Generate fixed large-TW instances and return the manifest CSV path."""
    if instances_per_config < 1:
        raise ValueError("instances_per_config must be >= 1")
    root = Path(output_dir)
    existing_files = list(root.rglob("*.xlsx")) if root.exists() else []
    if existing_files and not overwrite:
        raise FileExistsError(
            f"Found {len(existing_files)} existing .xlsx files under {root}; "
            "pass overwrite=True to replace matching files"
        )

    root.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, int | str]] = []
    for n_lots in lot_sizes:
        for n_machines, n_recipes in configurations:
            for run in range(1, instances_per_config + 1):
                instance_seed = _instance_seed(seed, n_lots, n_machines, n_recipes, run)
                name = f"n{n_lots}_m{n_machines}_e{n_recipes}-{run}"
                instance = InstanceGenerator(instance_seed).generate_training_large_tw(
                    name=name,
                    n_lots=n_lots,
                    n_machines=n_machines,
                    n_recipes=n_recipes,
                )
                group_dir = root / f"{n_lots} lot_{n_machines} machine_{n_recipes} recipe"
                excel_path = group_dir / f"{name}.xlsx"
                write_instance_excel(instance, excel_path)
                rows.append(
                    {
                        "instance": name,
                        "n_lots": n_lots,
                        "n_machines": n_machines,
                        "n_recipes": n_recipes,
                        "run": run,
                        "seed": instance_seed,
                        "distribution": "large_tw",
                        "relative_path": excel_path.relative_to(root).as_posix(),
                    }
                )

    manifest_path = root / "manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return manifest_path


def write_instance_excel(
    instance: Instance,
    output_path: str | Path,
    distribution: str = "large_tw",
) -> Path:
    """Write one instance using the loader's column-name contract."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    workbook = Workbook(write_only=True)
    jobs = workbook.create_sheet("job_attributes")
    jobs.append(
        [
            "job_id",
            "recipe_id",
            "job_size",
            "release_time",
            "processing_time",
            "remaining_life_time",
            "batch_size_limit",
        ]
    )
    for lot in instance.lots:
        jobs.append(
            [
                lot.idx,
                lot.recipe,
                lot.size,
                lot.release_time,
                lot.processing_time,
                lot.remaining_lifetime,
                instance.get_capacity(lot.recipe),
            ]
        )
    metadata = workbook.create_sheet("metadata")
    metadata.append(["instance", "n_lots", "n_machines", "n_recipes", "distribution"])
    metadata.append(
        [instance.name, instance.n_lots, instance.n_machines, instance.n_recipes, distribution]
    )
    workbook.save(path)
    return path


def parse_config(value: str) -> tuple[int, int]:
    """Parse one machine:recipe configuration argument."""
    try:
        machine_text, recipe_text = value.split(":", maxsplit=1)
        configuration = int(machine_text), int(recipe_text)
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError("configuration must use M:E, for example 10:5") from exc
    if configuration[0] not in (10, 30, 50) or configuration[1] not in (5, 10, 15, 20):
        raise argparse.ArgumentTypeError(
            "M must be 10, 30, or 50 and E must be 5, 10, 15, or 20"
        )
    return configuration


def parse_args() -> argparse.Namespace:
    """Parse fixed test-set generation arguments."""
    parser = argparse.ArgumentParser(description="Generate fixed large-TW BPM test instances")
    parser.add_argument("--output-dir", default="dataset/generated_scalability")
    parser.add_argument("--lots", type=int, nargs="+", choices=(100, 200, 300), default=(100, 200, 300))
    parser.add_argument(
        "--config",
        type=parse_config,
        action="append",
        dest="configurations",
        help="Representative M:E configuration; repeat this option as needed",
    )
    parser.add_argument("--instances-per-config", type=int, default=10)
    parser.add_argument("--seed", type=int, default=2_026_081_100)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    """Generate the requested held-out test set and print its manifest path."""
    args = parse_args()
    configurations = args.configurations or REPRESENTATIVE_CONFIGS
    manifest = generate_fixed_test_set(
        output_dir=args.output_dir,
        lot_sizes=args.lots,
        configurations=configurations,
        instances_per_config=args.instances_per_config,
        seed=args.seed,
        overwrite=args.overwrite,
    )
    total = len(args.lots) * len(configurations) * args.instances_per_config
    print(f"[generate-test] instances={total} manifest={manifest.resolve()}")


def _instance_seed(base_seed: int, n_lots: int, n_machines: int, n_recipes: int, run: int) -> int:
    return base_seed + n_lots * 1_000_000 + n_machines * 10_000 + n_recipes * 100 + run


if __name__ == "__main__":
    main()
