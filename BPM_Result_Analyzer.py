"""Merge BPM evaluation outputs and build publication-ready summary tables."""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, rankdata, ttest_rel, wilcoxon


INSTANCE_KEYS = ("dataset_group_key", "source_file_key")
OPTIMAL_TOLERANCE = 1e-6
TEST_REQUIRED = {
    "dataset_group",
    "problem_code",
    "run",
    "source_file",
    "greedy_cmax",
    "greedy_runtime_s",
    "alns_rw_cmax",
    "alns_rw_runtime_s",
    "alns_drl_cmax",
    "alns_drl_runtime_s",
}
DH_REQUIRED = {
    "dataset_group",
    "source_file",
    "machines",
    "lots",
    "status",
    "dh_cmax",
    "dh_runtime_s",
}
MIP_REQUIRED = {"instance", "status", "objective", "runtime_s"}


def analyze_results(
    test_inputs: Sequence[str | Path],
    output_dir: str | Path,
    dh_inputs: Sequence[str | Path] = (),
    mip_inputs: Sequence[str | Path] = (),
    default_recipes: int | None = 3,
    no_sa_inputs: Sequence[str | Path] = (),
    quality_only_inputs: Sequence[str | Path] = (),
) -> dict[str, Path]:
    """Merge selected result files and write detailed and aggregated CSV tables."""
    tests = _load_test_results(_expand_csv_inputs(test_inputs, "test"))
    dh = _load_dh_results(_expand_csv_inputs(dh_inputs, "DH")) if dh_inputs else None
    mip = _load_mip_results(_expand_csv_inputs(mip_inputs, "MIP")) if mip_inputs else None

    detailed = tests
    if dh is not None:
        detailed = detailed.merge(dh, on=list(INSTANCE_KEYS), how="left", validate="one_to_one")
    if mip is not None:
        detailed = detailed.merge(mip, on=list(INSTANCE_KEYS), how="left", validate="one_to_one")
    detailed = _add_configuration(detailed, default_recipes)
    detailed = _add_comparison_metrics(detailed)
    detailed = detailed.sort_values(
        ["n_lots", "n_machines", "n_recipes", "problem_code", "run", "source_file"],
        kind="stable",
        na_position="last",
    ).reset_index(drop=True)

    method_results = _to_method_results(detailed)
    method_summary = _summarize_methods(method_results)
    config_summary = _summarize_configurations(detailed)
    problem_code_summary = _summarize_problem_codes(detailed)
    overall_summary = _summarize_overall_results(detailed)
    optimality_gap_summary = _summarize_optimality_gaps(detailed)
    gap_summary = _summarize_gaps(detailed)
    paired_tests = _paired_statistical_tests(method_results)
    mip_summary = _summarize_mip(detailed)

    ablation_results = _build_ablation_results(
        full_results=tests,
        no_sa_inputs=no_sa_inputs,
        quality_only_inputs=quality_only_inputs,
        default_recipes=default_recipes,
    )
    ablation_summary = _summarize_ablation(ablation_results)
    ablation_tests = _ablation_statistical_tests(ablation_results)

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    artifacts = {
        "instance_results": _write_csv(detailed, output / "instance_results.csv"),
        "method_results": _write_csv(method_results, output / "method_results.csv"),
        "method_summary": _write_csv(method_summary, output / "method_summary.csv"),
        "config_summary": _write_csv(config_summary, output / "config_summary.csv"),
        "problem_code_summary": _write_csv(
            problem_code_summary, output / "problem_code_summary.csv"
        ),
        "overall_summary": _write_csv(overall_summary, output / "overall_summary.csv"),
        "optimality_gap_summary": _write_csv(
            optimality_gap_summary, output / "optimality_gap_summary.csv"
        ),
        "gap_summary": _write_csv(gap_summary, output / "gap_summary.csv"),
        "paired_tests": _write_csv(paired_tests, output / "paired_tests.csv"),
        "mip_summary": _write_csv(mip_summary, output / "mip_summary.csv"),
        "ablation_results": _write_csv(ablation_results, output / "ablation_results.csv"),
        "ablation_summary": _write_csv(ablation_summary, output / "ablation_summary.csv"),
        "ablation_tests": _write_csv(ablation_tests, output / "ablation_tests.csv"),
    }
    return artifacts


def parse_args() -> argparse.Namespace:
    """Parse result-analysis command-line arguments."""
    parser = argparse.ArgumentParser(description="Analyze BPM test, DH, and MIP result CSV files")
    parser.add_argument("--test-inputs", nargs="+", required=True, help="Tester CSV files or folders")
    parser.add_argument("--dh-inputs", nargs="*", default=(), help="DH CSV files or folders")
    parser.add_argument("--mip-inputs", nargs="*", default=(), help="MIP CSV files or folders")
    parser.add_argument("--no-sa-inputs", nargs="*", default=(), help="DRL-NoSA tester CSV files")
    parser.add_argument(
        "--quality-only-inputs",
        nargs="*",
        default=(),
        help="DRL-StateQualityOnly tester CSV files",
    )
    parser.add_argument("--output-dir", default="test_results/analysis")
    parser.add_argument(
        "--default-recipes",
        type=int,
        default=3,
        help="Recipe count when the dataset-group name does not contain it",
    )
    return parser.parse_args()


def main() -> None:
    """Analyze requested files and print generated artifact locations."""
    args = parse_args()
    artifacts = analyze_results(
        test_inputs=args.test_inputs,
        dh_inputs=args.dh_inputs,
        mip_inputs=args.mip_inputs,
        output_dir=args.output_dir,
        default_recipes=args.default_recipes,
        no_sa_inputs=args.no_sa_inputs,
        quality_only_inputs=args.quality_only_inputs,
    )
    print(f"[analyze] output={Path(args.output_dir).resolve()}")
    for name, path in artifacts.items():
        print(f"[analyze] {name}={path.resolve()}")


def _expand_csv_inputs(inputs: Sequence[str | Path], label: str) -> list[Path]:
    paths: list[Path] = []
    for value in inputs:
        path = Path(value)
        if path.is_dir():
            paths.extend(candidate for candidate in path.glob("*.csv") if candidate.is_file())
        elif path.is_file() and path.suffix.casefold() == ".csv":
            paths.append(path)
        else:
            raise FileNotFoundError(f"{label} CSV input does not exist: {path}")
    if not paths:
        raise ValueError(f"No {label} CSV files were found")
    return sorted(paths, key=lambda path: _natural_key(path.as_posix()))


def _load_test_results(paths: Sequence[Path]) -> pd.DataFrame:
    frames = [_read_required_csv(path, TEST_REQUIRED, "Tester") for path in paths]
    data = _drop_empty_columns(pd.concat(frames, ignore_index=True))
    data = _drop_rows_without_identity(data, ("dataset_group", "source_file"), "Tester")
    data = _normalize_identity(data)
    numeric = [
        "run",
        "greedy_cmax",
        "greedy_runtime_s",
        "alns_rw_cmax",
        "alns_rw_runtime_s",
        "alns_drl_cmax",
        "alns_drl_runtime_s",
    ]
    data = _coerce_numeric(data, numeric, "Tester")
    _reject_duplicates(data, "Tester")
    return data


def _load_dh_results(paths: Sequence[Path]) -> pd.DataFrame:
    frames = [_read_required_csv(path, DH_REQUIRED, "DH") for path in paths]
    data = _drop_empty_columns(pd.concat(frames, ignore_index=True))
    data = _drop_rows_without_identity(data, ("dataset_group", "source_file"), "DH")
    data = _normalize_identity(data)
    data = data.rename(
        columns={
            "machines": "dh_machines",
            "lots": "dh_lots",
            "status": "dh_status",
            "n_batches": "dh_n_batches",
        }
    )
    data = _coerce_numeric(
        data,
        ["dh_machines", "dh_lots", "dh_cmax", "dh_runtime_s", "dh_n_batches"],
        "DH",
    )
    _reject_duplicates(data, "DH")
    keep = [
        *INSTANCE_KEYS,
        "dh_machines",
        "dh_lots",
        "dh_status",
        "dh_cmax",
        "dh_runtime_s",
    ]
    if "dh_n_batches" in data:
        keep.append("dh_n_batches")
    return data[keep]


def _load_mip_results(paths: Sequence[Path]) -> pd.DataFrame:
    frames = [_read_required_csv(path, MIP_REQUIRED, "MIP") for path in paths]
    data = _drop_empty_columns(pd.concat(frames, ignore_index=True))
    data = _drop_rows_without_identity(data, ("instance",), "MIP")
    identities = data["instance"].map(_split_instance_path)
    data["dataset_group"] = identities.map(lambda value: value[0])
    data["source_file"] = identities.map(lambda value: value[1])
    data = _normalize_identity(data)
    data = data.rename(
        columns={
            "status": "mip_status",
            "objective": "mip_cmax",
            "runtime_s": "mip_runtime_s",
            "best_bound": "mip_best_bound",
            "mip_gap": "mip_solver_gap",
            "backend": "mip_backend",
        }
    )
    data = _coerce_numeric(
        data,
        ["mip_cmax", "mip_runtime_s", "mip_best_bound", "mip_solver_gap"],
        "MIP",
    )
    _reject_duplicates(data, "MIP")
    keep = [*INSTANCE_KEYS, "mip_status", "mip_cmax", "mip_runtime_s"]
    keep.extend(
        column
        for column in ("mip_best_bound", "mip_solver_gap", "mip_backend")
        if column in data
    )
    return data[keep]


def _read_required_csv(path: Path, required: set[str], label: str) -> pd.DataFrame:
    data = pd.read_csv(path)
    data.columns = [str(column).strip() for column in data.columns]
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"{label} file {path} is missing columns: {sorted(missing)}")
    if data.empty:
        raise ValueError(f"{label} file is empty: {path}")
    data["input_csv"] = path.as_posix()
    return data


def _drop_empty_columns(data: pd.DataFrame) -> pd.DataFrame:
    empty = [column for column in data if not column or str(column).startswith("Unnamed:")]
    return data.drop(columns=empty, errors="ignore")


def _drop_rows_without_identity(
    data: pd.DataFrame,
    columns: Sequence[str],
    label: str,
) -> pd.DataFrame:
    valid = pd.Series(True, index=data.index)
    for column in columns:
        valid &= data[column].notna() & data[column].astype(str).str.strip().ne("")
    filtered = data.loc[valid].copy()
    if filtered.empty:
        raise ValueError(f"{label} inputs contain no rows with instance identities")
    return filtered


def _normalize_identity(data: pd.DataFrame) -> pd.DataFrame:
    normalized = data.copy()
    normalized["dataset_group"] = normalized["dataset_group"].astype(str).str.strip()
    normalized["source_file"] = (
        normalized["source_file"].astype(str).str.strip().str.replace(r"\.xlsx$", "", regex=True)
    )
    normalized["dataset_group_key"] = normalized["dataset_group"].str.casefold()
    normalized["source_file_key"] = normalized["source_file"].str.casefold()
    return normalized


def _coerce_numeric(data: pd.DataFrame, columns: Iterable[str], label: str) -> pd.DataFrame:
    converted = data.copy()
    for column in columns:
        if column not in converted:
            continue
        original = converted[column]
        converted[column] = pd.to_numeric(original, errors="coerce")
        invalid = original.notna() & original.astype(str).str.strip().ne("") & converted[column].isna()
        if invalid.any():
            raise ValueError(f"{label} column {column!r} contains non-numeric values")
    return converted


def _reject_duplicates(data: pd.DataFrame, label: str) -> None:
    duplicates = data.duplicated(list(INSTANCE_KEYS), keep=False)
    if duplicates.any():
        examples = data.loc[duplicates, ["dataset_group", "source_file", "input_csv"]].head(4)
        raise ValueError(f"Duplicate {label} instances detected:\n{examples.to_string(index=False)}")


def _split_instance_path(value: object) -> tuple[str, str]:
    normalized = str(value).strip().replace("\\", "/").rstrip("/")
    parts = normalized.rsplit("/", 1)
    if len(parts) != 2:
        raise ValueError(f"MIP instance must contain a dataset folder and file name: {value!r}")
    dataset_group = parts[0].rsplit("/", 1)[-1].strip()
    source_file = re.sub(r"\.xlsx$", "", parts[1].strip(), flags=re.IGNORECASE)
    return dataset_group, source_file


def _add_configuration(data: pd.DataFrame, default_recipes: int | None) -> pd.DataFrame:
    enriched = data.copy()
    configs = enriched["dataset_group"].map(lambda value: _parse_configuration(value, default_recipes))
    enriched.insert(0, "n_lots", configs.map(lambda value: value[0]))
    enriched.insert(1, "n_machines", configs.map(lambda value: value[1]))
    enriched.insert(2, "n_recipes", configs.map(lambda value: value[2]))
    if "dh_lots" in enriched:
        enriched["n_lots"] = enriched["n_lots"].fillna(enriched["dh_lots"])
    if "dh_machines" in enriched:
        enriched["n_machines"] = enriched["n_machines"].fillna(enriched["dh_machines"])
    enriched["n_lots"] = enriched["n_lots"].astype("Int64")
    enriched["n_machines"] = enriched["n_machines"].astype("Int64")
    enriched["n_recipes"] = enriched["n_recipes"].astype("Int64")
    return enriched


def _parse_configuration(value: object, default_recipes: int | None) -> tuple[int, int, int | None]:
    match = re.search(
        r"(?P<lots>\d+)\s*lot[_\s-]+(?P<machines>\d+)\s*machine"
        r"(?:[_\s-]+(?P<recipes>\d+)\s*recipe)?",
        str(value),
        flags=re.IGNORECASE,
    )
    if not match:
        return 0, 0, default_recipes
    recipes = int(match.group("recipes")) if match.group("recipes") else default_recipes
    return int(match.group("lots")), int(match.group("machines")), recipes


def _add_comparison_metrics(data: pd.DataFrame) -> pd.DataFrame:
    enriched = data.copy()
    enriched["drl_improvement_vs_greedy_pct"] = _improvement(
        enriched["greedy_cmax"], enriched["alns_drl_cmax"]
    )
    enriched["drl_improvement_vs_rw_pct"] = _improvement(
        enriched["alns_rw_cmax"], enriched["alns_drl_cmax"]
    )
    enriched["drl_vs_rw_outcome"] = _outcome(enriched["alns_drl_cmax"], enriched["alns_rw_cmax"])
    if "dh_cmax" in enriched:
        enriched["drl_improvement_vs_dh_pct"] = _improvement(
            enriched["dh_cmax"], enriched["alns_drl_cmax"]
        )
        enriched["drl_vs_dh_outcome"] = _outcome(enriched["alns_drl_cmax"], enriched["dh_cmax"])
    if "mip_cmax" in enriched:
        enriched["drl_improvement_vs_mip_incumbent_pct"] = _improvement(
            enriched["mip_cmax"], enriched["alns_drl_cmax"]
        )
        enriched["drl_vs_mip_incumbent_outcome"] = _outcome(
            enriched["alns_drl_cmax"], enriched["mip_cmax"]
        )
        if "mip_best_bound" in enriched:
            bound_scale = enriched["mip_best_bound"].where(enriched["mip_best_bound"].abs() > 1e-12)
            enriched["drl_certified_gap_vs_mip_bound_pct"] = 100.0 * (
                enriched["alns_drl_cmax"] - enriched["mip_best_bound"]
            ) / bound_scale
        mip_scale = enriched["mip_cmax"].where(enriched["mip_cmax"].abs() > 1e-12)
        enriched["drl_gap_vs_mip_pct"] = 100.0 * (
            enriched["alns_drl_cmax"] - enriched["mip_cmax"]
        ) / mip_scale
        enriched["drl_vs_mip_outcome"] = _outcome(
            enriched["alns_drl_cmax"], enriched["mip_cmax"]
        )
        mip_reference = enriched["mip_cmax"]
        scale = mip_reference.where(mip_reference.abs() > 1e-12)
        for method, cmax_column in (
            ("greedy", "greedy_cmax"),
            ("alns_rw", "alns_rw_cmax"),
            ("dh", "dh_cmax"),
            ("drl", "alns_drl_cmax"),
        ):
            if cmax_column not in enriched:
                continue
            enriched[f"{method}_gap_vs_optimal_mip_pct"] = 100.0 * (
                enriched[cmax_column] - mip_reference
            ) / scale
            enriched[f"{method}_optimal_hit"] = (
                enriched[cmax_column].notna()
                & mip_reference.notna()
                & (enriched[cmax_column] - mip_reference).abs().le(OPTIMAL_TOLERANCE)
            )
        enriched["drl_gap_vs_optimal_mip_pct"] = 100.0 * (
            enriched["alns_drl_cmax"] - mip_reference
        ) / scale
        enriched["drl_vs_optimal_mip_outcome"] = _outcome(
            enriched["alns_drl_cmax"], mip_reference
        )
    return enriched


def _improvement(baseline: pd.Series, candidate: pd.Series) -> pd.Series:
    scale = baseline.where(baseline.abs() > 1e-12)
    return 100.0 * (baseline - candidate) / scale


def _outcome(candidate: pd.Series, baseline: pd.Series) -> pd.Series:
    valid = candidate.notna() & baseline.notna()
    values = np.select(
        [candidate < baseline - 1e-9, candidate > baseline + 1e-9],
        ["win", "loss"],
        default="tie",
    ).astype(object)
    values[~valid.to_numpy()] = None
    return pd.Series(values, index=candidate.index, dtype="object")


def _to_method_results(data: pd.DataFrame) -> pd.DataFrame:
    identity = [
        "n_lots",
        "n_machines",
        "n_recipes",
        "dataset_group",
        "problem_code",
        "run",
        "source_file",
    ]
    specs = [
        ("Greedy", "greedy_cmax", "greedy_runtime_s", None),
        ("ALNS-RW", "alns_rw_cmax", "alns_rw_runtime_s", None),
        ("DRL-ALNS", "alns_drl_cmax", "alns_drl_runtime_s", None),
        ("DH", "dh_cmax", "dh_runtime_s", "dh_status"),
        ("MIP", "mip_cmax", "mip_runtime_s", "mip_status"),
    ]
    frames: list[pd.DataFrame] = []
    for method, cmax_column, runtime_column, status_column in specs:
        if cmax_column not in data:
            continue
        columns = [*identity, cmax_column]
        if runtime_column in data:
            columns.append(runtime_column)
        if status_column and status_column in data:
            columns.append(status_column)
        frame = data[columns].copy()
        frame = frame.rename(columns={cmax_column: "cmax", runtime_column: "runtime_s"})
        frame["method"] = method
        frame["status"] = frame[status_column] if status_column and status_column in frame else "feasible"
        if status_column and status_column in frame:
            frame = frame.drop(columns=status_column)
        frame = frame[frame["cmax"].notna()]
        frames.append(frame)
    result = pd.concat(frames, ignore_index=True)
    return result[[*identity, "method", "status", "cmax", "runtime_s"]].sort_values(
        ["n_lots", "n_machines", "n_recipes", "method", "problem_code", "run"],
        kind="stable",
    )


def _summarize_methods(data: pd.DataFrame) -> pd.DataFrame:
    groups = ["n_lots", "n_machines", "n_recipes", "method", "status"]
    grouped = data.groupby(groups, dropna=False, sort=True)
    summary = grouped.agg(
        instances=("cmax", "count"),
        mean_cmax=("cmax", "mean"),
        std_cmax=("cmax", "std"),
        mean_runtime_s=("runtime_s", "mean"),
        std_runtime_s=("runtime_s", "std"),
    ).reset_index()
    summary["cmax_ci95"] = 1.96 * summary["std_cmax"].fillna(0.0) / np.sqrt(summary["instances"])
    summary["runtime_ci95"] = (
        1.96 * summary["std_runtime_s"].fillna(0.0) / np.sqrt(summary["instances"])
    )
    return summary


def _summarize_configurations(data: pd.DataFrame) -> pd.DataFrame:
    groups = ["n_lots", "n_machines", "n_recipes"]
    grouped = data.groupby(groups, dropna=False, sort=True)
    summary = grouped.size().rename("instances").reset_index()
    mean_columns = [
        "greedy_cmax",
        "alns_rw_cmax",
        "alns_drl_cmax",
        "dh_cmax",
        "mip_cmax",
        "greedy_runtime_s",
        "alns_rw_runtime_s",
        "alns_drl_runtime_s",
        "dh_runtime_s",
        "mip_runtime_s",
        "drl_improvement_vs_greedy_pct",
        "drl_improvement_vs_rw_pct",
        "drl_improvement_vs_dh_pct",
        "drl_gap_vs_mip_pct",
    ]
    for column in mean_columns:
        if column in data:
            means = grouped[column].mean().rename(f"mean_{column}").reset_index()
            summary = summary.merge(means, on=groups, how="left")
    for column, prefix in (
        ("drl_vs_rw_outcome", "drl_vs_rw"),
        ("drl_vs_dh_outcome", "drl_vs_dh"),
        ("drl_vs_mip_outcome", "drl_vs_mip"),
    ):
        if column in data:
            counts = _outcome_counts(data, groups, column, prefix)
            summary = summary.merge(counts, on=groups, how="left")
    count_columns = [column for column in summary if column.endswith(("_wins", "_ties", "_losses"))]
    summary[count_columns] = summary[count_columns].fillna(0).astype(int)
    return summary


def _summarize_problem_codes(data: pd.DataFrame) -> pd.DataFrame:
    """Summarize each benchmark code, normally representing ten instances."""
    groups = ["n_lots", "n_machines", "n_recipes", "problem_code"]
    return _summarize_wide_comparison(data, groups)


def _summarize_overall_results(data: pd.DataFrame) -> pd.DataFrame:
    """Summarize all instances for each problem-size and machine configuration."""
    groups = ["n_lots", "n_machines", "n_recipes"]
    return _summarize_wide_comparison(data, groups)


def _summarize_wide_comparison(
    data: pd.DataFrame,
    groups: Sequence[str],
) -> pd.DataFrame:
    """Build a publication-oriented wide comparison table."""
    rows: list[dict[str, object]] = []
    methods = (
        ("greedy", "greedy_cmax", "greedy_runtime_s", None),
        ("alns_rw", "alns_rw_cmax", "alns_rw_runtime_s", None),
        ("dh", "dh_cmax", "dh_runtime_s", "dh_status"),
        ("drl", "alns_drl_cmax", "alns_drl_runtime_s", None),
    )
    for config, frame in data.groupby(list(groups), dropna=False, sort=True):
        config_values = config if isinstance(config, tuple) else (config,)
        row: dict[str, object] = {
            **dict(zip(groups, config_values)),
            "instances": len(frame),
        }
        mip_status = frame.get("mip_status", pd.Series(index=frame.index, dtype="object"))
        mip_optimal = mip_status.astype(str).str.casefold().eq("optimal")
        row["mip_available"] = int(frame.get("mip_cmax", pd.Series(index=frame.index)).notna().sum())
        row["mip_optimal"] = int(mip_optimal.sum())
        row["mip_optimal_rate_pct"] = 100.0 * float(mip_optimal.mean())
        if "mip_cmax" in frame:
            row["mip_mean_cmax_optimal"] = float(frame["mip_cmax"].where(mip_optimal).mean())
            row["mip_mean_runtime_s"] = float(frame["mip_runtime_s"].mean())

        for prefix, cmax_column, runtime_column, status_column in methods:
            if cmax_column not in frame:
                continue
            values = frame[cmax_column]
            feasible = values.notna()
            if status_column and status_column in frame:
                feasible &= frame[status_column].astype(str).str.casefold().eq("feasible")
            row[f"{prefix}_feasible"] = int(feasible.sum())
            row[f"{prefix}_feasible_rate_pct"] = 100.0 * float(feasible.mean())
            row[f"{prefix}_mean_cmax"] = float(values.where(feasible).mean())
            row[f"{prefix}_mean_runtime_s"] = float(frame[runtime_column].where(feasible).mean())
            gap_column = f"{prefix}_gap_vs_optimal_mip_pct"
            hit_column = f"{prefix}_optimal_hit"
            if gap_column in frame:
                valid_gap = frame[gap_column].dropna()
                row[f"{prefix}_mean_gap_pct"] = float(valid_gap.mean())
                row[f"{prefix}_optimal_hits"] = int(frame.loc[valid_gap.index, hit_column].sum())
                row[f"{prefix}_optimal_rate_pct"] = (
                    100.0 * row[f"{prefix}_optimal_hits"] / len(valid_gap)
                    if len(valid_gap)
                    else float("nan")
                )
        rows.append(row)
    return pd.DataFrame(rows)


def _summarize_optimality_gaps(data: pd.DataFrame) -> pd.DataFrame:
    """Return long-form GAP statistics using every available MIP objective."""
    groups = ["n_lots", "n_machines", "n_recipes"]
    methods = (
        ("Greedy", "greedy_gap_vs_optimal_mip_pct", "greedy_optimal_hit"),
        ("ALNS-RW", "alns_rw_gap_vs_optimal_mip_pct", "alns_rw_optimal_hit"),
        ("DH", "dh_gap_vs_optimal_mip_pct", "dh_optimal_hit"),
        ("DRL-ALNS", "drl_gap_vs_optimal_mip_pct", "drl_optimal_hit"),
    )
    rows: list[dict[str, object]] = []
    for config, frame in data.groupby(groups, dropna=False, sort=True):
        for method, gap_column, hit_column in methods:
            if gap_column not in frame:
                continue
            values = frame[gap_column].dropna()
            if values.empty:
                continue
            hits = int(frame.loc[values.index, hit_column].sum())
            rows.append(
                {
                    **dict(zip(groups, config)),
                    "method": method,
                    "instances": len(values),
                    "mean_gap_pct": float(values.mean()),
                    "sd_gap_pct": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
                    "median_gap_pct": float(values.median()),
                    "min_gap_pct": float(values.min()),
                    "max_gap_pct": float(values.max()),
                    "optimal_hits": hits,
                    "optimal_rate_pct": 100.0 * hits / len(values),
                }
            )
    return pd.DataFrame(rows)


def _summarize_gaps(data: pd.DataFrame) -> pd.DataFrame:
    groups = ["n_lots", "n_machines", "n_recipes"]
    specs = [
        ("DRL-ALNS vs Greedy", "improvement_pct", "drl_improvement_vs_greedy_pct", None),
        ("DRL-ALNS vs ALNS-RW", "improvement_pct", "drl_improvement_vs_rw_pct", "drl_vs_rw_outcome"),
        ("DRL-ALNS vs DH", "improvement_pct", "drl_improvement_vs_dh_pct", "drl_vs_dh_outcome"),
        ("DRL-ALNS vs MIP", "gap_pct", "drl_gap_vs_mip_pct", "drl_vs_mip_outcome"),
        (
            "DRL-ALNS vs optimal MIP",
            "optimality_gap_pct",
            "drl_gap_vs_optimal_mip_pct",
            "drl_vs_optimal_mip_outcome",
        ),
        (
            "DRL-ALNS vs MIP incumbent",
            "improvement_pct",
            "drl_improvement_vs_mip_incumbent_pct",
            "drl_vs_mip_incumbent_outcome",
        ),
        (
            "DRL-ALNS vs MIP bound",
            "certified_gap_pct",
            "drl_certified_gap_vs_mip_bound_pct",
            None,
        ),
    ]
    rows: list[dict[str, object]] = []
    for config, frame in data.groupby(groups, dropna=False, sort=True):
        for comparison, metric, value_column, outcome_column in specs:
            if value_column not in frame:
                continue
            values = frame[value_column].dropna()
            if values.empty:
                continue
            std = float(values.std(ddof=1)) if len(values) > 1 else 0.0
            row: dict[str, object] = {
                **dict(zip(groups, config)),
                "comparison": comparison,
                "metric": metric,
                "instances": len(values),
                "avg_gap_pct": float(values.mean()),
                "sd_gap_pct": std,
                "gap_ci95": 1.96 * std / np.sqrt(len(values)),
            }
            if outcome_column and outcome_column in frame:
                outcomes = frame.loc[values.index, outcome_column]
                row.update(
                    wins=int((outcomes == "win").sum()),
                    ties=int((outcomes == "tie").sum()),
                    losses=int((outcomes == "loss").sum()),
                )
            rows.append(row)
    return pd.DataFrame(rows)


def _paired_statistical_tests(data: pd.DataFrame) -> pd.DataFrame:
    groups = ["n_lots", "n_machines", "n_recipes"]
    rows: list[dict[str, object]] = []
    for config, frame in data.groupby(groups, dropna=False, sort=True):
        pivot = frame.pivot_table(
            index=["dataset_group", "source_file"],
            columns="method",
            values="cmax",
            aggfunc="first",
        )
        if "DRL-ALNS" not in pivot:
            continue
        comparison_rows: list[dict[str, object]] = []
        for baseline in ("Greedy", "ALNS-RW", "DH", "MIP"):
            if baseline not in pivot:
                continue
            paired = pivot[["DRL-ALNS", baseline]].dropna()
            if len(paired) < 2:
                continue
            candidate = paired["DRL-ALNS"].to_numpy(dtype=float)
            reference = paired[baseline].to_numpy(dtype=float)
            difference = candidate - reference
            if np.all(np.abs(difference) <= 1e-12):
                t_statistic, t_p = 0.0, 1.0
                wilcoxon_statistic, wilcoxon_p = 0.0, 1.0
            else:
                if np.allclose(difference, difference[0]):
                    t_statistic = float(np.sign(difference[0]) * np.inf)
                    t_p = 0.0
                else:
                    t_result = ttest_rel(candidate, reference)
                    t_statistic, t_p = float(t_result.statistic), float(t_result.pvalue)
                w_result = wilcoxon(candidate, reference, alternative="two-sided")
                wilcoxon_statistic, wilcoxon_p = float(w_result.statistic), float(w_result.pvalue)
            common = {
                **dict(zip(groups, config)),
                "comparison": f"DRL-ALNS vs {baseline}",
                "instances": len(paired),
                "mean_cmax_difference": float(np.mean(difference)),
                "mean_improvement_pct": float(np.mean(100.0 * (reference - candidate) / reference)),
            }
            comparison_rows.extend(
                [
                    {
                        **common,
                        "test": "paired_t",
                        "statistic": t_statistic,
                        "p_value": t_p,
                    },
                    {
                        **common,
                        "test": "wilcoxon",
                        "statistic": wilcoxon_statistic,
                        "p_value": wilcoxon_p,
                    },
                ]
            )
        _add_holm_adjustment(comparison_rows)
        rows.extend(comparison_rows)

        complete_methods = [
            method
            for method in ("Greedy", "ALNS-RW", "DRL-ALNS", "DH", "MIP")
            if method in pivot and pivot[method].notna().all()
        ]
        if len(complete_methods) >= 3 and len(pivot) >= 2:
            samples = [pivot[method].to_numpy(dtype=float) for method in complete_methods]
            if np.all(np.ptp(np.column_stack(samples), axis=1) <= 1e-12):
                statistic, p_value = 0.0, 1.0
            else:
                result = friedmanchisquare(*samples)
                statistic, p_value = float(result.statistic), float(result.pvalue)
            rows.append(
                {
                    **dict(zip(groups, config)),
                    "comparison": ", ".join(complete_methods),
                    "instances": len(pivot),
                    "mean_cmax_difference": np.nan,
                    "mean_improvement_pct": np.nan,
                    "test": "friedman",
                    "statistic": statistic,
                    "p_value": p_value,
                    "p_value_holm": np.nan,
                    "significant_0_05": bool(p_value < 0.05),
                }
            )
    columns = [
        *groups,
        "comparison",
        "instances",
        "mean_cmax_difference",
        "mean_improvement_pct",
        "test",
        "statistic",
        "p_value",
        "p_value_holm",
        "significant_0_05",
    ]
    return pd.DataFrame(rows, columns=columns)


def _summarize_mip(data: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "n_lots",
        "n_machines",
        "n_recipes",
        "mip_rows",
        "mip_objective_rows",
        "mip_optimal",
        "mip_limit_reached",
        "mip_failed",
        "mip_optimal_rate",
        "mean_mip_objective_all",
        "mean_mip_objective_optimal",
        "mean_mip_runtime_s",
        "mean_mip_solver_gap",
        "mean_drl_improvement_vs_mip_incumbent_pct",
        "mean_drl_certified_gap_vs_mip_bound_pct",
    ]
    if "mip_status" not in data:
        return pd.DataFrame(columns=columns)
    groups = ["n_lots", "n_machines", "n_recipes"]
    rows: list[dict[str, object]] = []
    for config, frame in data.groupby(groups, dropna=False, sort=True):
        available = frame[frame["mip_status"].notna()].copy()
        if available.empty:
            continue
        status = available["mip_status"].astype(str).str.strip().str.casefold()
        optimal = status.eq("optimal")
        limited = status.str.contains("limit", regex=False)
        objective = available["mip_cmax"]
        row = {
            **dict(zip(groups, config)),
            "mip_rows": len(available),
            "mip_objective_rows": int(objective.notna().sum()),
            "mip_optimal": int(optimal.sum()),
            "mip_limit_reached": int(limited.sum()),
            "mip_failed": int((~optimal & ~limited).sum()),
            "mip_optimal_rate": float(optimal.mean()),
            "mean_mip_objective_all": float(objective.mean()),
            "mean_mip_objective_optimal": float(objective.where(optimal).mean()),
            "mean_mip_runtime_s": float(available["mip_runtime_s"].mean()),
            "mean_mip_solver_gap": _optional_mean(available, "mip_solver_gap"),
            "mean_drl_improvement_vs_mip_incumbent_pct": _optional_mean(
                available, "drl_improvement_vs_mip_incumbent_pct"
            ),
            "mean_drl_certified_gap_vs_mip_bound_pct": _optional_mean(
                available, "drl_certified_gap_vs_mip_bound_pct"
            ),
        }
        rows.append(row)
    return pd.DataFrame(rows, columns=columns)


def _optional_mean(data: pd.DataFrame, column: str) -> float:
    if column not in data or data[column].notna().sum() == 0:
        return float("nan")
    return float(data[column].mean())


def _build_ablation_results(
    full_results: pd.DataFrame,
    no_sa_inputs: Sequence[str | Path],
    quality_only_inputs: Sequence[str | Path],
    default_recipes: int | None,
) -> pd.DataFrame:
    """Build one paired long-form table for the five ablation variants."""
    columns = [
        "n_lots", "n_machines", "n_recipes", "dataset_group", "source_file",
        "method", "cmax", "runtime_s",
    ]
    if not no_sa_inputs and not quality_only_inputs:
        return pd.DataFrame(columns=columns)

    identity = ["dataset_group", "source_file", *INSTANCE_KEYS]
    loaded_variants: list[tuple[str, pd.DataFrame]] = []
    common_keys: pd.DataFrame | None = None
    for method, inputs in (
        ("DRL-NoSA", no_sa_inputs),
        ("DRL-StateQualityOnly", quality_only_inputs),
    ):
        if not inputs:
            continue
        variant = _load_test_results(_expand_csv_inputs(inputs, method))
        keys = variant[list(INSTANCE_KEYS)].drop_duplicates()
        common_keys = keys if common_keys is None else common_keys.merge(
            keys, on=list(INSTANCE_KEYS), how="inner", validate="one_to_one"
        )
        loaded_variants.append((method, variant))
    if common_keys is None or common_keys.empty:
        return pd.DataFrame(columns=columns)

    scoped_full = full_results.merge(
        common_keys, on=list(INSTANCE_KEYS), how="inner", validate="one_to_one"
    )
    frames: list[pd.DataFrame] = []
    for method, cmax, runtime in (
        ("Greedy", "greedy_cmax", "greedy_runtime_s"),
        ("ALNS-RW", "alns_rw_cmax", "alns_rw_runtime_s"),
        ("DRL-ALNS Full", "alns_drl_cmax", "alns_drl_runtime_s"),
    ):
        frame = scoped_full[[*identity, cmax, runtime]].copy()
        frame = frame.rename(columns={cmax: "cmax", runtime: "runtime_s"})
        frame["method"] = method
        frames.append(frame)

    for method, variant in loaded_variants:
        variant = variant.merge(common_keys, on=list(INSTANCE_KEYS), how="inner", validate="one_to_one")
        frame = variant[[*identity, "alns_drl_cmax", "alns_drl_runtime_s"]].copy()
        frame = frame.rename(columns={"alns_drl_cmax": "cmax", "alns_drl_runtime_s": "runtime_s"})
        frame["method"] = method
        frames.append(frame)

    result = pd.concat(frames, ignore_index=True)
    result = _add_configuration(result, default_recipes)
    return result[columns].sort_values(
        ["n_lots", "n_machines", "n_recipes", "method", "source_file"], kind="stable"
    )


def _summarize_ablation(data: pd.DataFrame) -> pd.DataFrame:
    """Summarize objective and runtime distributions for each ablation method."""
    columns = [
        "n_lots", "n_machines", "n_recipes", "method", "instances",
        "mean_cmax", "sd_cmax", "cmax_ci95", "mean_runtime_s", "sd_runtime_s",
    ]
    if data.empty:
        return pd.DataFrame(columns=columns)
    groups = ["n_lots", "n_machines", "n_recipes", "method"]
    summary = data.groupby(groups, dropna=False).agg(
        instances=("cmax", "count"),
        mean_cmax=("cmax", "mean"),
        sd_cmax=("cmax", "std"),
        mean_runtime_s=("runtime_s", "mean"),
        sd_runtime_s=("runtime_s", "std"),
    ).reset_index()
    summary["cmax_ci95"] = 1.96 * summary["sd_cmax"].fillna(0.0) / np.sqrt(summary["instances"])
    return summary[columns]


def _ablation_statistical_tests(data: pd.DataFrame) -> pd.DataFrame:
    """Run Friedman and Holm-adjusted paired tests for the ablation variants."""
    columns = [
        "n_lots", "n_machines", "n_recipes", "comparison", "instances", "test",
        "statistic", "p_value", "p_value_holm", "significant_0_05",
        "mean_cmax_difference", "mean_improvement_pct", "wins", "ties", "losses",
        "effect_size", "effect_size_name",
    ]
    if data.empty:
        return pd.DataFrame(columns=columns)
    rows: list[dict[str, object]] = []
    groups = ["n_lots", "n_machines", "n_recipes"]
    for config, frame in data.groupby(groups, dropna=False, sort=True):
        pivot = frame.pivot(index=["dataset_group", "source_file"], columns="method", values="cmax")
        complete = pivot.dropna(axis=0, how="any")
        if len(complete) >= 2 and complete.shape[1] >= 3:
            samples = [complete[column].to_numpy(float) for column in complete.columns]
            if np.all(np.ptp(np.column_stack(samples), axis=1) <= 1e-12):
                statistic, p_value = 0.0, 1.0
            else:
                result = friedmanchisquare(*samples)
                statistic, p_value = float(result.statistic), float(result.pvalue)
            kendalls_w = statistic / (len(complete) * (len(complete.columns) - 1))
            rows.append({
                **dict(zip(groups, config)), "comparison": ", ".join(complete.columns),
                "instances": len(complete), "test": "friedman", "statistic": statistic,
                "p_value": p_value, "p_value_holm": np.nan,
                "significant_0_05": bool(p_value < 0.05), "mean_cmax_difference": np.nan,
                "mean_improvement_pct": np.nan, "wins": np.nan, "ties": np.nan, "losses": np.nan,
                "effect_size": kendalls_w, "effect_size_name": "kendalls_w",
            })
        if "DRL-ALNS Full" not in pivot:
            continue
        pairwise: list[dict[str, object]] = []
        for baseline in ("Greedy", "ALNS-RW", "DRL-NoSA", "DRL-StateQualityOnly"):
            if baseline not in pivot:
                continue
            paired = pivot[["DRL-ALNS Full", baseline]].dropna()
            if len(paired) < 2:
                continue
            candidate = paired["DRL-ALNS Full"].to_numpy(float)
            reference = paired[baseline].to_numpy(float)
            difference = candidate - reference
            if np.all(np.abs(difference) <= 1e-12):
                statistic, p_value = 0.0, 1.0
            else:
                test_result = wilcoxon(
                    candidate, reference, alternative="two-sided", zero_method="pratt"
                )
                statistic, p_value = float(test_result.statistic), float(test_result.pvalue)
            pairwise.append({
                **dict(zip(groups, config)), "comparison": f"DRL-ALNS Full vs {baseline}",
                "instances": len(paired), "test": "wilcoxon", "statistic": statistic,
                "p_value": p_value, "mean_cmax_difference": float(difference.mean()),
                "mean_improvement_pct": float(np.mean(100.0 * (reference - candidate) / reference)),
                "wins": int((difference < -1e-9).sum()), "ties": int((np.abs(difference) <= 1e-9).sum()),
                "losses": int((difference > 1e-9).sum()),
                "effect_size": _matched_rank_biserial(candidate, reference),
                "effect_size_name": "matched_rank_biserial",
            })
        _add_holm_adjustment(pairwise)
        rows.extend(pairwise)
    return pd.DataFrame(rows, columns=columns)


def _matched_rank_biserial(candidate: np.ndarray, reference: np.ndarray) -> float:
    """Return signed matched-pairs rank-biserial effect size; negative favors candidate."""
    difference = candidate - reference
    nonzero = difference[np.abs(difference) > 1e-12]
    if len(nonzero) == 0:
        return 0.0
    ranks = rankdata(np.abs(nonzero), method="average")
    denominator = float(ranks.sum())
    return float((ranks[nonzero > 0].sum() - ranks[nonzero < 0].sum()) / denominator)


def _add_holm_adjustment(rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    for test_name in ("paired_t", "wilcoxon"):
        selected = [row for row in rows if row["test"] == test_name]
        ordered = sorted(selected, key=lambda row: float(row["p_value"]))
        running = 0.0
        total = len(ordered)
        for rank, row in enumerate(ordered):
            adjusted = min(1.0, (total - rank) * float(row["p_value"]))
            running = max(running, adjusted)
            row["p_value_holm"] = running
            row["significant_0_05"] = bool(running < 0.05)


def _outcome_counts(
    data: pd.DataFrame,
    groups: Sequence[str],
    outcome_column: str,
    prefix: str,
) -> pd.DataFrame:
    valid = data[data[outcome_column].notna()]
    counts = valid.groupby([*groups, outcome_column], dropna=False).size().unstack(fill_value=0)
    for outcome in ("win", "tie", "loss"):
        if outcome not in counts:
            counts[outcome] = 0
    return counts[["win", "tie", "loss"]].rename(
        columns={
            "win": f"{prefix}_wins",
            "tie": f"{prefix}_ties",
            "loss": f"{prefix}_losses",
        }
    ).reset_index()


def _write_csv(data: pd.DataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(path, index=False, encoding="utf-8-sig")
    return path


def _natural_key(value: str) -> list[object]:
    return [int(part) if part.isdigit() else part.casefold() for part in re.split(r"(\d+)", value)]


if __name__ == "__main__":
    main()
