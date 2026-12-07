"""Post-tuning validation: compare the manuscript setting with irace elites.

irace selects elites on the tuning instances. The elites and the original
setting are then re-run on held-out validation instances with the same seeds,
and the per-instance mean makespans are compared with a paired two-sided
Wilcoxon signed-rank test.

Interpretation: p >= 0.05 only means that the held-out comparison did not
establish an improvement over the original setting; it does not show that the
configurations are equivalent. When several elites are compared with the
baseline, decisions use the Holm-adjusted p-values (``wilcoxon_p_holm``); with
a single pre-specified elite the adjusted and raw p-values coincide.

Every validation directory is bound to one experimental design (algorithm,
iteration budget, policy checkpoint, labelled parameter values, instance files
and seeds), stored in ``validation_design.json``. A run is resumed only when
the requested design is identical, and each run row carries the hash of the
configuration that produced it, so old makespans can never be attributed to
new parameter values. The summary requires every configuration to have run
exactly the designed (instance, seed) pairs.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from statistics import mean
from typing import Callable, Mapping, Optional, Sequence

from alns.acceptance import SACalibration
from alns.roulette import DESTROY_FRACTION
from data.loader import load_instance_from_excel
from tuning.instances import file_sha256
from tuning.irace_target import (
    ActionSelector,
    AlnsConfig,
    DEFAULT_REACTION,
    DrlConfig,
    evaluate_alns,
    evaluate_drl,
)


DESIGN_FILE = "validation_design.json"
RUNS_FILE = "validation_runs.csv"
DESIGN_VERSION = 1
RUN_COLUMNS = (
    "label",
    "config_hash",
    "instance",
    "seed",
    "best_cmax",
    "initial_cmax",
    "runtime_s",
    "iterations",
)
SUMMARY_COLUMNS = (
    "label",
    "instances",
    "seeds",
    "runs",
    "mean_cmax",
    "mean_difference_vs_baseline",
    "mean_rpd_vs_best_pct",
    "wins_vs_baseline",
    "ties_vs_baseline",
    "losses_vs_baseline",
    "wilcoxon_statistic",
    "wilcoxon_p_value",
    "wilcoxon_p_holm",
)
PARAMETER_COLUMNS = ("destroy_fraction", "reaction", "initial_acceptance", "final_acceptance", "delta_ratio")
_TIE = 1e-9


class DesignMismatchError(ValueError):
    """Raised when an output directory belongs to a different validation design."""


@dataclass(frozen=True)
class ValidationRun:
    """One validation search run."""

    label: str
    config_hash: str
    instance: str
    seed: int
    best_cmax: float
    initial_cmax: float
    runtime_s: float
    iterations: int


@dataclass(frozen=True)
class ValidationDesign:
    """Everything that determines the meaning of a validation run log."""

    algorithm: str
    iterations: int
    baseline_label: str
    configurations: dict[str, dict[str, float]]
    instances: tuple[tuple[str, str], ...]  # (instance name, file SHA-256)
    seeds: tuple[int, ...]
    policy_sha256: Optional[str] = None
    version: int = field(default=DESIGN_VERSION)

    def __post_init__(self) -> None:
        """Reject designs that cannot give a paired comparison."""
        if self.baseline_label not in self.configurations:
            raise ValueError(f"Baseline {self.baseline_label!r} is not among the configurations")
        if len(self.configurations) < 2:
            raise ValueError("A validation design needs the baseline and at least one other configuration")
        names = [name for name, _ in self.instances]
        if not names:
            raise ValueError("A validation design needs at least one instance")
        if len(set(names)) != len(names):
            raise ValueError("Instance names in a validation design must be unique")
        if not self.seeds or len(set(self.seeds)) != len(self.seeds):
            raise ValueError("Seeds must be non-empty and unique")
        if self.iterations < 1:
            raise ValueError("iterations must be >= 1")

    @property
    def expected_pairs(self) -> frozenset[tuple[str, int]]:
        """Return the (instance, seed) pairs every configuration must run."""
        return frozenset((name, seed) for name, _ in self.instances for seed in self.seeds)

    def config_hash(self, label: str) -> str:
        """Return the hash that identifies the parameter values of one label."""
        return parameters_hash(self.algorithm, self.configurations[label])

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable representation."""
        return {
            "version": self.version,
            "algorithm": self.algorithm,
            "iterations": self.iterations,
            "baseline_label": self.baseline_label,
            "configurations": {label: dict(values) for label, values in self.configurations.items()},
            "instances": [{"name": name, "sha256": digest} for name, digest in self.instances],
            "seeds": list(self.seeds),
            "policy_sha256": self.policy_sha256,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> "ValidationDesign":
        """Rebuild a design read from ``validation_design.json``."""
        return cls(
            algorithm=str(data["algorithm"]),
            iterations=int(data["iterations"]),
            baseline_label=str(data["baseline_label"]),
            configurations={
                str(label): {str(name): float(value) for name, value in values.items()}
                for label, values in dict(data["configurations"]).items()
            },
            instances=tuple((str(item["name"]), str(item["sha256"])) for item in data["instances"]),
            seeds=tuple(int(seed) for seed in data["seeds"]),
            policy_sha256=None if data.get("policy_sha256") is None else str(data["policy_sha256"]),
            version=int(data.get("version", DESIGN_VERSION)),
        )

    def differences(self, other: "ValidationDesign") -> list[str]:
        """Describe every field in which two designs differ."""
        mine, theirs = self.to_dict(), other.to_dict()
        messages = [f"{key}: stored={theirs[key]!r} requested={mine[key]!r}"
                    for key in mine if key != "configurations" and mine[key] != theirs[key]]
        stored, requested = theirs["configurations"], mine["configurations"]
        for label in sorted(set(stored) | set(requested)):
            if stored.get(label) != requested.get(label):
                messages.append(f"configuration {label}: stored={stored.get(label)} requested={requested.get(label)}")
        return messages


def parameters_hash(algorithm: str, parameters: Mapping[str, float]) -> str:
    """Return a short stable hash of an algorithm and its parameter values."""
    payload = json.dumps({"algorithm": algorithm, "parameters": dict(sorted(parameters.items()))},
                         sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def build_design(
    instance_paths: Sequence[Path],
    configs: Mapping[str, AlnsConfig | DrlConfig],
    algorithm: str,
    seeds: Sequence[int],
    iterations: int,
    baseline_label: str,
    policy_path: Optional[Path] = None,
) -> ValidationDesign:
    """Describe a validation experiment from its inputs (hashes the files)."""
    if algorithm not in ("alns", "drl"):
        raise ValueError(f"Unknown algorithm: {algorithm}")
    expected_type = AlnsConfig if algorithm == "alns" else DrlConfig
    for label, config in configs.items():
        if not isinstance(config, expected_type):
            raise TypeError(f"Configuration {label!r} is not a {expected_type.__name__}")
    instances = tuple(
        (load_instance_from_excel(path).name, file_sha256(path)) for path in instance_paths
    )
    policy_sha256 = None
    if algorithm == "drl":
        if policy_path is None or not Path(policy_path).is_file():
            raise FileNotFoundError(f"Policy checkpoint not found: {policy_path}")
        policy_sha256 = file_sha256(policy_path)
    return ValidationDesign(
        algorithm=algorithm,
        iterations=iterations,
        baseline_label=baseline_label,
        configurations={label: config.as_dict() for label, config in configs.items()},
        instances=instances,
        seeds=tuple(int(seed) for seed in seeds),
        policy_sha256=policy_sha256,
    )


def prepare_output_dir(output_dir: str | Path, design: ValidationDesign) -> list[ValidationRun]:
    """Bind an output directory to a design and return its valid existing runs.

    A new directory gets ``validation_design.json``. An existing directory is
    accepted only if its stored design is identical; its run log is checked
    row by row against the design.
    """
    root = Path(output_dir)
    design_path, runs_path = root / DESIGN_FILE, root / RUNS_FILE
    if design_path.is_file():
        stored = ValidationDesign.from_dict(json.loads(design_path.read_text(encoding="utf-8")))
        differences = design.differences(stored)
        if differences:
            raise DesignMismatchError(
                f"{root} holds runs of a different validation design; use a new --output-dir.\n  "
                + "\n  ".join(differences)
            )
    elif runs_path.is_file():
        raise DesignMismatchError(f"{runs_path} exists without {DESIGN_FILE}; its provenance is unknown")
    else:
        root.mkdir(parents=True, exist_ok=True)
        design_path.write_text(json.dumps(design.to_dict(), indent=2) + "\n", encoding="utf-8")

    runs = read_runs(runs_path) if runs_path.is_file() else []
    check_runs(runs, design, require_complete=False)
    return runs


def check_runs(runs: Sequence[ValidationRun], design: ValidationDesign, require_complete: bool) -> None:
    """Verify that runs belong to the design (and cover it, if required)."""
    expected = design.expected_pairs
    seen: dict[str, set[tuple[str, int]]] = {label: set() for label in design.configurations}
    for run in runs:
        if run.label not in design.configurations:
            raise DesignMismatchError(f"Run for unknown configuration {run.label!r}")
        if run.config_hash != design.config_hash(run.label):
            raise DesignMismatchError(
                f"Run {run.label}/{run.instance}/seed {run.seed} was produced by different parameter values"
            )
        pair = (run.instance, run.seed)
        if pair not in expected:
            raise DesignMismatchError(f"Run {run.label}/{run.instance}/seed {run.seed} is outside the design")
        if pair in seen[run.label]:
            raise DesignMismatchError(f"Duplicate run {run.label}/{run.instance}/seed {run.seed}")
        if run.iterations > design.iterations:
            raise DesignMismatchError(f"Run {run.label}/{run.instance}/seed {run.seed} exceeds the iteration budget")
        seen[run.label].add(pair)
    if require_complete:
        incomplete = {label: sorted(expected - pairs) for label, pairs in seen.items() if pairs != expected}
        if incomplete:
            details = "; ".join(f"{label} missing {len(missing)} run(s), e.g. {missing[:3]}"
                                for label, missing in incomplete.items())
            raise ValueError(f"Validation is incomplete: {details}")


def config_from_row(row: Mapping[str, str], algorithm: str) -> AlnsConfig | DrlConfig:
    """Build a configuration from one exported irace elite row.

    Parameters missing from the row (or recorded as NA) keep their default.
    """
    default_sa = SACalibration()

    def value(name: str, default: float) -> float:
        text = str(row.get(name, "")).strip()
        return default if text in ("", "NA", "nan", "None") else float(text)

    sa = SACalibration(
        initial_acceptance=value("initial_acceptance", default_sa.initial_acceptance),
        final_acceptance=value("final_acceptance", default_sa.final_acceptance),
        delta_ratio=value("delta_ratio", default_sa.delta_ratio),
    )
    if algorithm == "alns":
        return AlnsConfig(
            destroy_fraction=value("destroy_fraction", DESTROY_FRACTION),
            reaction=value("reaction", DEFAULT_REACTION),
            sa=sa,
        )
    if algorithm == "drl":
        return DrlConfig(sa=sa, destroy_fraction=value("destroy_fraction", DESTROY_FRACTION))
    raise ValueError(f"Unknown algorithm: {algorithm}")


def read_elites(path: str | Path, algorithm: str, top: int) -> dict[str, AlnsConfig | DrlConfig]:
    """Read the first ``top`` elites from the CSV written by ``report.R``."""
    if top < 1:
        raise ValueError("top must be >= 1")
    with Path(path).open(newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        raise ValueError(f"No elite configurations in {path}")
    elites: dict[str, AlnsConfig | DrlConfig] = {}
    for row in rows[:top]:
        identifier = str(row.get(".ID.") or row.get("id") or len(elites) + 1).strip()
        elites[f"elite_{identifier}"] = config_from_row(row, algorithm)
    return elites


def run_validation(
    instance_paths: Sequence[Path],
    configs: Mapping[str, AlnsConfig | DrlConfig],
    algorithm: str,
    seeds: Sequence[int],
    output_dir: str | Path,
    baseline_label: str,
    iterations: int = 200,
    select_action: Optional[ActionSelector] = None,
    progress: Callable[[str], None] = print,
    workers: int = 1,
    policy_path: Optional[Path] = None,
    device: str = "cpu",
) -> tuple[ValidationDesign, list[ValidationRun]]:
    """Run the designed (configuration, instance, seed) triples, resuming safely.

    With ``workers > 1`` the runs are distributed over processes; only the
    parent process writes the run log. Makespans do not depend on wall-clock
    contention, so parallel runs are valid here (unlike the equal-time
    experiments). Parallel DRL runs load the policy from ``policy_path`` once
    per worker.
    """
    if workers < 1:
        raise ValueError("workers must be >= 1")
    if algorithm == "drl" and policy_path is None:
        raise ValueError("DRL validation requires the policy checkpoint path (it is part of the design)")
    design = build_design(instance_paths, configs, algorithm, seeds, iterations, baseline_label, policy_path)
    runs = prepare_output_dir(output_dir, design)
    runs_path = Path(output_dir) / RUNS_FILE
    done = {(run.label, run.instance, run.seed) for run in runs}
    names = {path: name for path, (name, _) in zip(instance_paths, design.instances)}
    tasks = [
        (label, path, seed)
        for path in instance_paths
        for label in configs
        for seed in design.seeds
        if (label, names[path], seed) not in done
    ]
    total = len(configs) * len(design.expected_pairs)

    def record(run: ValidationRun) -> None:
        runs.append(run)
        done.add((run.label, run.instance, run.seed))
        append_run(runs_path, run)
        progress(
            f"[validate] {len(done)}/{total} {run.label} {run.instance} seed={run.seed} "
            f"cmax={run.best_cmax:.1f} runtime_s={run.runtime_s:.1f}"
        )

    hashes = {label: design.config_hash(label) for label in configs}
    if workers == 1:
        selector = select_action
        if algorithm == "drl" and selector is None:
            from tuning.irace_target import make_policy_selector

            selector = make_policy_selector(policy_path, device)
        for label, path, seed in tasks:
            record(_evaluate_task(label, hashes[label], path, configs[label], algorithm, seed, iterations, selector))
    else:
        from concurrent.futures import ProcessPoolExecutor, as_completed

        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_initialize_worker,
            initargs=(algorithm, str(policy_path) if policy_path else None, device),
        ) as executor:
            futures = [
                executor.submit(_evaluate_in_worker, label, hashes[label], path, configs[label],
                                algorithm, seed, iterations)
                for label, path, seed in tasks
            ]
            for future in as_completed(futures):
                record(future.result())
    check_runs(runs, design, require_complete=True)
    return design, runs


_WORKER_SELECTOR: Optional[ActionSelector] = None


def _initialize_worker(algorithm: str, policy_path: Optional[str], device: str) -> None:
    global _WORKER_SELECTOR
    if algorithm == "drl":
        from tuning.irace_target import make_policy_selector

        _WORKER_SELECTOR = make_policy_selector(policy_path, device)


def _evaluate_in_worker(
    label: str,
    config_hash: str,
    path: Path,
    config: AlnsConfig | DrlConfig,
    algorithm: str,
    seed: int,
    iterations: int,
) -> ValidationRun:
    return _evaluate_task(label, config_hash, path, config, algorithm, seed, iterations, _WORKER_SELECTOR)


def _evaluate_task(
    label: str,
    config_hash: str,
    path: Path,
    config: AlnsConfig | DrlConfig,
    algorithm: str,
    seed: int,
    iterations: int,
    select_action: Optional[ActionSelector],
) -> ValidationRun:
    instance = load_instance_from_excel(path)
    if algorithm == "alns":
        assert isinstance(config, AlnsConfig)
        evaluation = evaluate_alns(instance, config, seed, iterations=iterations)
    else:
        assert isinstance(config, DrlConfig) and select_action is not None
        evaluation = evaluate_drl(instance, config, seed, select_action, iterations=iterations)
    return ValidationRun(
        label=label,
        config_hash=config_hash,
        instance=instance.name,
        seed=seed,
        best_cmax=evaluation.best_cmax,
        initial_cmax=evaluation.initial_cmax,
        runtime_s=evaluation.runtime_s,
        iterations=evaluation.iterations,
    )


def summarize_runs(runs: Sequence[ValidationRun], design: ValidationDesign) -> list[dict[str, object]]:
    """Compare every configuration with the baseline on per-instance mean makespans.

    Raises ``ValueError`` unless every configuration ran exactly the designed
    (instance, seed) pairs with its designed parameter values, so all means
    and paired differences are taken over identical seeds.
    """
    check_runs(runs, design, require_complete=True)
    instances = [name for name, _ in design.instances]
    cmax: dict[str, dict[str, list[float]]] = {label: {name: [] for name in instances} for label in design.configurations}
    for run in runs:
        cmax[run.label][run.instance].append(run.best_cmax)
    means = {label: {name: mean(values[name]) for name in instances} for label, values in cmax.items()}
    best = {name: min(means[label][name] for label in means) for name in instances}
    baseline = means[design.baseline_label]

    rows: list[dict[str, object]] = []
    ordered = [design.baseline_label] + [label for label in design.configurations if label != design.baseline_label]
    for label in ordered:
        values = means[label]
        differences = [values[name] - baseline[name] for name in instances]
        statistic, p_value = _wilcoxon(differences) if label != design.baseline_label else (math.nan, math.nan)
        rows.append(
            {
                "label": label,
                "instances": len(instances),
                "seeds": len(design.seeds),
                "runs": len(instances) * len(design.seeds),
                "mean_cmax": mean(values.values()),
                "mean_difference_vs_baseline": mean(differences),
                "mean_rpd_vs_best_pct": mean(
                    100.0 * (values[name] - best[name]) / max(best[name], _TIE) for name in instances
                ),
                "wins_vs_baseline": sum(difference < -_TIE for difference in differences),
                "ties_vs_baseline": sum(abs(difference) <= _TIE for difference in differences),
                "losses_vs_baseline": sum(difference > _TIE for difference in differences),
                "wilcoxon_statistic": statistic,
                "wilcoxon_p_value": p_value,
            }
        )
    compared = [row for row in rows if row["label"] != design.baseline_label]
    adjusted = holm_adjust([float(row["wilcoxon_p_value"]) for row in compared])
    for row, value in zip(compared, adjusted):
        row["wilcoxon_p_holm"] = value
    rows[0]["wilcoxon_p_holm"] = math.nan
    return rows


def holm_adjust(p_values: Sequence[float]) -> list[float]:
    """Return Holm step-down adjusted p-values (family-wise error control)."""
    count = len(p_values)
    order = sorted(range(count), key=lambda index: p_values[index])
    adjusted = [0.0] * count
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (count - rank) * p_values[index]))
        adjusted[index] = running
    return adjusted


def write_rows(rows: Sequence[Mapping[str, object]], path: str | Path, columns: Sequence[str]) -> Path:
    """Write dictionaries to CSV with a fixed column order."""
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(columns))
        writer.writeheader()
        writer.writerows(rows)
    return output


def write_config_table(design: ValidationDesign, path: str | Path) -> Path:
    """Write the compared parameter values as stored in the design."""
    rows = [
        {"label": label, "config_hash": design.config_hash(label),
         **{name: parameters.get(name, "") for name in PARAMETER_COLUMNS}}
        for label, parameters in design.configurations.items()
    ]
    return write_rows(rows, path, ("label", "config_hash", *PARAMETER_COLUMNS))


def append_run(path: Path, run: ValidationRun) -> None:
    """Append one run to the resumable run log."""
    path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not path.is_file()
    with path.open("a", newline="", encoding="utf-8-sig" if new_file else "utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=RUN_COLUMNS)
        if new_file:
            writer.writeheader()
        writer.writerow(run.__dict__)


def read_runs(path: Path) -> list[ValidationRun]:
    """Read a run log written by ``append_run``."""
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        missing = set(RUN_COLUMNS) - set(reader.fieldnames or ())
        if missing:
            raise DesignMismatchError(f"{path} lacks columns {sorted(missing)}; it was written by an older version")
        return [
            ValidationRun(
                label=row["label"],
                config_hash=row["config_hash"],
                instance=row["instance"],
                seed=int(row["seed"]),
                best_cmax=float(row["best_cmax"]),
                initial_cmax=float(row["initial_cmax"]),
                runtime_s=float(row["runtime_s"]),
                iterations=int(row["iterations"]),
            )
            for row in reader
        ]


def _wilcoxon(differences: Sequence[float]) -> tuple[float, float]:
    """Two-sided paired Wilcoxon test; identical samples give p = 1."""
    nonzero = [value for value in differences if abs(value) > _TIE]
    if not nonzero:
        return 0.0, 1.0
    from scipy.stats import wilcoxon

    result = wilcoxon(nonzero, alternative="two-sided")
    return float(result.statistic), float(result.pvalue)
