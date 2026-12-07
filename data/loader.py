"""Load BPM benchmark instances from Excel dataset files."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable, Optional

from openpyxl import load_workbook

from data.instance import Instance, Lot


REQUIRED_COLUMNS = {
    "job_id",
    "recipe_id",
    "job_size",
    "release_time",
    "processing_time",
    "remaining_life_time",
    "batch_size_limit",
}


def list_dataset_files(dataset_dir: str | Path) -> list[Path]:
    """Return sorted Excel dataset files under a dataset directory."""
    root = Path(dataset_dir)
    if not root.exists():
        raise FileNotFoundError(f"Dataset directory not found: {root}")
    return sorted(path for path in root.rglob("*.xlsx") if not path.name.startswith("~$"))


def load_instance_from_excel(
    path: str | Path,
    n_machines: Optional[int] = None,
    default_n_machines: Optional[int] = None,
) -> Instance:
    """Load one BPM instance from an Excel file using column names, not column positions."""
    excel_path = Path(path)
    machines = n_machines or _infer_n_machines(excel_path, default_n_machines)
    workbook = load_workbook(excel_path, read_only=True, data_only=True)
    try:
        worksheet = workbook[workbook.sheetnames[0]]
        header = next(worksheet.iter_rows(min_row=1, max_row=1, values_only=True))
        column_map = _build_column_map(header)
        lots: list[Lot] = []
        capacity_per_recipe: dict[int, float] = {}

        for row in worksheet.iter_rows(min_row=2, values_only=True):
            record = _record_from_row(row, column_map)
            if _is_blank_record(record):
                continue
            lot = _lot_from_record(record)
            lots.append(lot)

            capacity = float(record["batch_size_limit"])
            existing_capacity = capacity_per_recipe.get(lot.recipe)
            if existing_capacity is not None and abs(existing_capacity - capacity) > 1e-9:
                raise ValueError(
                    f"Inconsistent batch_size_limit for recipe {lot.recipe} in {excel_path}: "
                    f"{existing_capacity} vs {capacity}"
                )
            capacity_per_recipe[lot.recipe] = capacity
    finally:
        workbook.close()

    if not lots:
        raise ValueError(f"No lot rows found in {excel_path}")

    recipe_ids = sorted(capacity_per_recipe)
    n_recipes = max(recipe_ids) + 1
    return Instance(
        name=_instance_name(excel_path),
        lots=lots,
        n_machines=machines,
        n_recipes=n_recipes,
        capacity_per_recipe=capacity_per_recipe,
    )


def load_dataset(
    dataset_dir: str | Path,
    default_n_machines: Optional[int] = 10,
    limit: Optional[int] = None,
) -> list[Instance]:
    """Load all Excel instances from a dataset directory."""
    files = list_dataset_files(dataset_dir)
    if limit is not None:
        files = files[:limit]
    return [
        load_instance_from_excel(path, default_n_machines=default_n_machines)
        for path in files
    ]


def iter_dataset(
    dataset_dir: str | Path,
    default_n_machines: Optional[int] = 10,
) -> Iterable[Instance]:
    """Yield Excel instances from a dataset directory one at a time."""
    for path in list_dataset_files(dataset_dir):
        yield load_instance_from_excel(path, default_n_machines=default_n_machines)


def _build_column_map(header: tuple[object, ...]) -> dict[str, int]:
    column_map: dict[str, int] = {}
    for idx, value in enumerate(header):
        if value is None:
            continue
        name = str(value).strip()
        if name in REQUIRED_COLUMNS and name not in column_map:
            column_map[name] = idx

    missing = REQUIRED_COLUMNS - set(column_map)
    if missing:
        raise ValueError(f"Missing required dataset columns: {sorted(missing)}")
    return column_map


def _record_from_row(row: tuple[object, ...], column_map: dict[str, int]) -> dict[str, object]:
    return {
        name: row[idx] if idx < len(row) else None
        for name, idx in column_map.items()
    }


def _is_blank_record(record: dict[str, object]) -> bool:
    return all(value is None for value in record.values())


def _lot_from_record(record: dict[str, object]) -> Lot:
    return Lot(
        idx=int(record["job_id"]),
        recipe=int(record["recipe_id"]),
        size=float(record["job_size"]),
        processing_time=float(record["processing_time"]),
        release_time=float(record["release_time"]),
        remaining_lifetime=float(record["remaining_life_time"]),
    )


def _infer_n_machines(path: Path, default_n_machines: Optional[int]) -> int:
    for part in [path.parent.name, path.stem]:
        match = re.search(r"(\d+)\s*machine", part, flags=re.IGNORECASE)
        if match:
            return int(match.group(1))
    if default_n_machines is None:
        raise ValueError(
            f"Cannot infer n_machines from {path}. Pass n_machines or default_n_machines."
        )
    return default_n_machines


def _instance_name(path: Path) -> str:
    return f"{path.parent.name}/{path.stem}"
