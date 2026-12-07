"""Resumable E1/E2 orchestration for BPM stochastic robustness experiments."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import platform
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Mapping, Optional, Sequence

import numpy as np
import torch

from agent.policy import ActorCritic
from alns.baseline import search_alns_rw
from alns.search_result import SearchOutcome, SearchStep
from data.instance import Instance
from data.loader import load_instance_from_excel
from env.bpm_env import BPMALNSEnv
from env.state import N_ACTIONS, STATE_DIM
from utils import resolve_torch_device, set_seed


METHOD_DRL = "DRL-ALNS"
METHOD_RW = "ALNS-RW"
METHODS = (METHOD_DRL, METHOD_RW)
EXPECTED_SIZES = (100, 200, 300)


@dataclass(frozen=True)
class Representative:
    """One preregistered scalability instance."""

    relative_path: str
    n_lots: int
    n_machines: int
    n_recipes: int
    run: int
    difficulty_group: str
    selection_rationale: str
    instance_id: str
    configuration: str
    instance_seed: int
    instance_sha256: str


@dataclass(frozen=True)
class RunSpec:
    """A single method-instance-algorithm-seed experiment unit."""

    experiment: str
    representative: Representative
    algorithm_seed: int
    method: str
    order_position: int

    @property
    def key(self) -> str:
        payload = (
            f"{self.experiment}|{self.representative.instance_id}|"
            f"{self.algorithm_seed}|{self.method}"
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:20]


def parse_seed_values(values: Sequence[str | int]) -> list[int]:
    """Parse integers, comma lists, or PowerShell-friendly inclusive ``A..B`` ranges."""
    seeds: list[int] = []
    for raw in values:
        for token in str(raw).split(","):
            token = token.strip()
            if not token:
                continue
            if ".." in token:
                start_text, end_text = token.split("..", maxsplit=1)
                start, end = int(start_text), int(end_text)
                step = 1 if end >= start else -1
                seeds.extend(range(start, end + step, step))
            else:
                seeds.append(int(token))
    if not seeds:
        raise ValueError("At least one algorithm seed is required")
    if len(set(seeds)) != len(seeds):
        raise ValueError("Algorithm seeds must be unique")
    return seeds


def parse_time_limits(values: Sequence[str | float | int]) -> dict[int, float]:
    """Parse one shared budget or explicit ``SIZE:SECONDS`` budgets."""
    tokens = [str(value).strip() for value in values if str(value).strip()]
    if len(tokens) == 1 and ":" not in tokens[0]:
        budget = float(tokens[0])
        budgets = {size: budget for size in EXPECTED_SIZES}
    else:
        budgets: dict[int, float] = {}
        for token in tokens:
            size_text, seconds_text = token.split(":", maxsplit=1)
            size = int(size_text)
            if size not in EXPECTED_SIZES or size in budgets:
                raise ValueError("Time-limit sizes must be unique members of 100, 200, 300")
            budgets[size] = float(seconds_text)
        if set(budgets) != set(EXPECTED_SIZES):
            raise ValueError("Provide time limits for all sizes: 100, 200, and 300")
    if any(not math.isfinite(value) or value <= 0 for value in budgets.values()):
        raise ValueError("E2 time limits must be finite and > 0")
    return budgets


def load_representatives(
    path: str | Path,
    expected_per_size: int = 5,
) -> list[Representative]:
    """Load and validate a fixed representative-instance manifest."""
    manifest_path = Path(path)
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Representative manifest not found: {manifest_path}")
    dataset_seed_map = _load_instance_seed_map(manifest_path)
    representatives: list[Representative] = []
    with manifest_path.open(newline="", encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            instance_path = Path(row["relative_path"])
            if not instance_path.is_absolute():
                candidates = (
                    Path.cwd() / instance_path,
                    manifest_path.resolve().parent / instance_path,
                    manifest_path.resolve().parent.parent / instance_path,
                )
                instance_path = next((candidate for candidate in candidates if candidate.is_file()), candidates[0])
            instance_path = instance_path.resolve()
            if not instance_path.is_file():
                raise FileNotFoundError(f"Representative instance not found: {instance_path}")
            relative_key = _scalability_relative_key(instance_path)
            n_lots = int(row["n_lots"])
            n_machines = int(row["n_machines"])
            n_recipes = int(row["n_recipes"])
            run = int(row["run"])
            instance_id = instance_path.stem
            representatives.append(
                Representative(
                    relative_path=str(instance_path),
                    n_lots=n_lots,
                    n_machines=n_machines,
                    n_recipes=n_recipes,
                    run=run,
                    difficulty_group=row["difficulty_group"].strip(),
                    selection_rationale=row.get("selection_rationale", "").strip(),
                    instance_id=instance_id,
                    configuration=f"n{n_lots}_m{n_machines}_e{n_recipes}",
                    instance_seed=int(dataset_seed_map[relative_key]),
                    instance_sha256=file_sha256(instance_path),
                )
            )
    _validate_representatives(representatives, expected_per_size)
    return representatives


def build_run_specs(
    experiment: str,
    representatives: Sequence[Representative],
    seeds: Sequence[int],
) -> list[RunSpec]:
    """Return the full Cartesian plan with deterministic AB/BA counterbalancing."""
    if experiment not in {"e1", "e2"}:
        raise ValueError("experiment must be 'e1' or 'e2'")
    specs: list[RunSpec] = []
    for instance_index, representative in enumerate(representatives):
        for algorithm_seed in seeds:
            method_order = METHODS if (instance_index + algorithm_seed) % 2 == 0 else METHODS[::-1]
            for order_position, method in enumerate(method_order, start=1):
                specs.append(
                    RunSpec(
                        experiment=experiment,
                        representative=representative,
                        algorithm_seed=int(algorithm_seed),
                        method=method,
                        order_position=order_position,
                    )
                )
    keys = [spec.key for spec in specs]
    if len(keys) != len(set(keys)):
        raise RuntimeError("Run plan contains duplicate experiment keys")
    return specs


def phase_for_action(action_ordinal: int, horizon: int) -> str:
    """Assign a zero-based action ordinal to fixed 0-30/30-70/70-100 phases."""
    if horizon < 1:
        raise ValueError("horizon must be >= 1")
    progress = action_ordinal / horizon
    if progress < 0.30:
        return "early"
    if progress < 0.70:
        return "middle"
    return "late"


def load_frozen_policy(
    checkpoint_path: str | Path,
    device: str,
) -> tuple[ActorCritic, torch.device, str, dict[str, object]]:
    """Load and validate the explicit 40-state/9-action Policy-100 checkpoint."""
    path = Path(checkpoint_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Policy checkpoint not found: {path}")
    provenance = _load_policy100_provenance(path)
    torch_device = resolve_torch_device(device)
    state_dict = torch.load(path, map_location=torch_device)
    actor_weight = state_dict.get("actor.weight")
    input_weight = state_dict.get("network.0.weight")
    if actor_weight is None or tuple(actor_weight.shape)[0] != N_ACTIONS:
        raise ValueError(f"Checkpoint must have {N_ACTIONS} policy actions")
    if input_weight is None or tuple(input_weight.shape)[1] != STATE_DIM:
        raise ValueError(f"Checkpoint must accept {STATE_DIM} state features")
    policy = ActorCritic(STATE_DIM, N_ACTIONS).to(torch_device)
    policy.load_state_dict(state_dict)
    policy.eval()
    for parameter in policy.parameters():
        parameter.requires_grad_(False)
    return policy, torch_device, file_sha256(path), provenance


def search_alns_drl_traced(
    instance: Instance,
    policy: ActorCritic,
    max_iterations: int,
    seed: int,
    device: torch.device,
    deterministic: bool = True,
    time_limit_s: Optional[float] = None,
    search_horizon: int = 200,
    clock: Callable[[], float] = time.perf_counter,
) -> tuple[SearchOutcome, list[dict[str, object]]]:
    """Run frozen-policy ALNS with auditable states, probabilities, and deadline scoring."""
    if max_iterations < 1 or search_horizon < 1:
        raise ValueError("max_iterations and search_horizon must be >= 1")
    if time_limit_s is not None and (not math.isfinite(time_limit_s) or time_limit_s < 0):
        raise ValueError("time_limit_s must be finite and >= 0")

    set_seed(seed)
    initialization_start = clock()
    env = BPMALNSEnv(
        instance=instance,
        max_iterations=max_iterations,
        search_horizon=search_horizon,
        seed=seed,
    )
    observation, initial_info = env.reset(seed=seed)
    initialization_runtime_s = max(clock() - initialization_start, 0.0)
    initial_cmax = float(initial_info["best_makespan"])
    scored_best = initial_cmax
    traces: list[dict[str, object]] = [
        _initial_trace(initial_cmax)
    ]

    active_search_s = 0.0
    completed_iterations = 0
    iterations_within_budget = 0
    stop_reason = "max_iterations"

    for iteration in range(1, max_iterations + 1):
        if time_limit_s is not None and active_search_s >= time_limit_s:
            stop_reason = "time_limit"
            break
        iteration_start = clock()
        state_before = np.asarray(observation, dtype=np.float32)
        with torch.no_grad():
            tensor = torch.as_tensor(state_before, dtype=torch.float32, device=device).unsqueeze(0)
            logits = policy.actor(policy.network(tensor))
            probabilities = torch.softmax(logits, dim=1)
            if deterministic:
                action_tensor = torch.argmax(probabilities, dim=1)
            else:
                action_tensor = torch.multinomial(probabilities, num_samples=1).squeeze(1)
        action = int(action_tensor.item())
        result = env.step(action)
        observation = result.observation
        active_search_s += max(clock() - iteration_start, 0.0)
        elapsed_search_s = active_search_s
        within_budget = time_limit_s is None or elapsed_search_s <= time_limit_s
        candidate_best = float(result.info["best_makespan"])
        if within_budget:
            scored_best = min(scored_best, candidate_best)
            iterations_within_budget += 1
        completed_iterations = iteration
        action_probabilities = probabilities.squeeze(0).detach().cpu().numpy()
        traces.append(
            _drl_trace_row(
                iteration,
                elapsed_search_s,
                result.info,
                scored_best,
                action,
                state_before,
                action_probabilities,
                search_horizon,
                within_budget,
            )
        )
        if not within_budget:
            stop_reason = "time_limit"
            break
        if result.terminated or result.truncated:
            stop_reason = "max_iterations"
            break

    runtime_s = active_search_s
    overshoot_s = max(runtime_s - time_limit_s, 0.0) if time_limit_s is not None else 0.0
    return (
        SearchOutcome(
            best_cmax=scored_best,
            initial_cmax=initial_cmax,
            runtime_s=runtime_s,
            initialization_runtime_s=initialization_runtime_s,
            iterations=completed_iterations,
            iterations_within_budget=iterations_within_budget,
            stop_reason=stop_reason,
            overshoot_s=overshoot_s,
        ),
        traces,
    )


def run_experiment(
    experiment: str,
    representatives_path: str | Path,
    policy_path: str | Path,
    seeds: Sequence[int],
    iterations: int,
    output_dir: str | Path,
    device: str,
    time_limit_s: Optional[float] = None,
    iteration_cap: int = 1_000_000,
    deterministic: bool = True,
) -> Path:
    """Execute or resume E1/E2, persisting every run atomically."""
    if experiment == "e2" and time_limit_s is None:
        raise ValueError("E2 requires --time-limit-s chosen from a disjoint pilot")
    if experiment == "e1" and time_limit_s is not None:
        raise ValueError("E1 uses an iteration budget and must not set time_limit_s")
    if experiment == "e2" and len(seeds) != 1:
        raise ValueError("E2 uses exactly one fixed algorithm seed per instance")
    representatives = load_representatives(
        representatives_path,
        expected_per_size=5 if experiment == "e1" else 10,
    )
    budgets = (
        None
        if time_limit_s is None
        else (
            {size: float(time_limit_s) for size in EXPECTED_SIZES}
            if isinstance(time_limit_s, (int, float))
            else {int(size): float(value) for size, value in time_limit_s.items()}
        )
    )
    if budgets is not None and set(budgets) != set(EXPECTED_SIZES):
        raise ValueError("E2 time-limit mapping must contain sizes 100, 200, and 300")
    specs = build_run_specs(experiment, representatives, seeds)
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    policy, torch_device, checkpoint_hash, checkpoint_provenance = load_frozen_policy(
        policy_path, device
    )
    config = _experiment_config(
        experiment,
        representatives_path,
        policy_path,
        checkpoint_hash,
        seeds,
        iterations,
        budgets,
        iteration_cap,
        deterministic,
        torch_device,
        representatives,
        checkpoint_provenance,
    )
    config_hash = _lock_experiment_config(output, config)
    instance_cache: dict[str, Instance] = {}
    session_start = time.perf_counter()
    completed_before = sum(_is_valid_complete(output, spec, config_hash, iterations) for spec in specs)
    completed_session = 0

    for plan_index, spec in enumerate(specs, start=1):
        if _is_valid_complete(output, spec, config_hash, iterations):
            continue
        run_dir = _run_dir(output, spec)
        run_dir.mkdir(parents=True, exist_ok=True)
        try:
            run_budget_s = None if budgets is None else budgets[spec.representative.n_lots]
            instance = instance_cache.get(spec.representative.instance_id)
            if instance is None:
                current_hash = file_sha256(spec.representative.relative_path)
                if current_hash != spec.representative.instance_sha256:
                    raise ValueError(
                        f"Instance changed after plan lock: {spec.representative.relative_path}"
                    )
                instance = load_instance_from_excel(spec.representative.relative_path)
                _validate_loaded_instance(instance, spec.representative)
                instance_cache[spec.representative.instance_id] = instance
            if spec.method == METHOD_DRL:
                max_iterations = iterations if experiment == "e1" else iteration_cap
                outcome, trace_rows = search_alns_drl_traced(
                    instance,
                    policy,
                    max_iterations=max_iterations,
                    seed=spec.algorithm_seed,
                    device=torch_device,
                    deterministic=deterministic,
                    time_limit_s=run_budget_s,
                    search_horizon=iterations,
                )
            else:
                rw_steps: list[SearchStep] = []
                max_iterations = iterations if experiment == "e1" else iteration_cap
                outcome = search_alns_rw(
                    instance,
                    max_iterations=max_iterations,
                    seed=spec.algorithm_seed,
                    time_limit_s=run_budget_s,
                    search_horizon=iterations,
                    on_step=rw_steps.append,
                )
                trace_rows = [_initial_trace(outcome.initial_cmax)] + [
                    _rw_trace_row(step, iterations) for step in rw_steps
                ]
            trace_rows = [
                _add_trace_identity(
                    {
                        **row,
                        "initial_cmax": outcome.initial_cmax,
                        "budget_s": "" if run_budget_s is None else run_budget_s,
                    },
                    spec,
                )
                for row in trace_rows
            ]
            result = _result_record(
                spec,
                outcome,
                checkpoint_hash,
                str(Path(policy_path).resolve()),
                deterministic,
                str(torch_device),
                run_budget_s,
                iterations,
                checkpoint_provenance,
                config_hash,
            )
            _commit_run(run_dir, result, trace_rows, config_hash)
            completed_session += 1
            _consolidate_results(output)
            elapsed = time.perf_counter() - session_start
            rate = elapsed / max(completed_session, 1)
            remaining = len(specs) - completed_before - completed_session
            print(
                f"[{experiment}] completed={completed_before + completed_session}/{len(specs)} "
                f"plan={plan_index} size={spec.representative.n_lots} "
                f"instance={spec.representative.instance_id} seed={spec.algorithm_seed} "
                f"method={spec.method} cmax={outcome.best_cmax:.6g} "
                f"search_s={outcome.runtime_s:.3f} eta_s={rate * max(remaining, 0):.0f}",
                flush=True,
            )
        except Exception as exc:
            _write_json_atomic(
                {
                    "status": "failed",
                    "run_key": spec.key,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "config_hash": config_hash,
                },
                run_dir / "failed.json",
            )
            raise

    return _consolidate_results(output)


def collect_trace_rows(output_dir: str | Path) -> list[dict[str, str]]:
    """Load only hash-committed trace files for downstream analysis."""
    output = Path(output_dir)
    config_hash = _read_locked_config_hash(output)
    rows: list[dict[str, str]] = []
    seen: set[str] = set()
    for marker_path in sorted(output.rglob("complete.json")):
        run_dir = marker_path.parent
        marker = json.loads(marker_path.read_text(encoding="utf-8"))
        trace_path = run_dir / "trace.csv"
        result_path = run_dir / "result.json"
        if marker.get("config_hash") != config_hash:
            continue
        if not result_path.is_file() or file_sha256(result_path) != marker.get("result_sha256"):
            continue
        result = json.loads(result_path.read_text(encoding="utf-8"))
        run_key = str(result.get("run_key", ""))
        if not run_key or run_key != marker.get("run_key"):
            continue
        if run_key in seen:
            raise ValueError(f"Duplicate committed run key: {run_key}")
        if trace_path.is_file() and file_sha256(trace_path) == marker.get("trace_sha256"):
            seen.add(run_key)
            with trace_path.open(newline="", encoding="utf-8-sig") as file:
                rows.extend(csv.DictReader(file))
    return rows


def experiment_completeness(
    output_dir: str | Path,
    experiment: str,
    representatives: Sequence[Representative],
    seeds: Sequence[int],
) -> dict[str, object]:
    """Audit committed results against the exact preregistered run plan."""
    expected_specs = build_run_specs(experiment, representatives, seeds)
    expected = {spec.key for spec in expected_specs}
    observed: list[str] = []
    results_path = _consolidate_results(Path(output_dir))
    if results_path.is_file():
        with results_path.open(newline="", encoding="utf-8-sig") as file:
            observed = [str(row["run_key"]) for row in csv.DictReader(file)]
    observed_set = set(observed)
    failures = list(Path(output_dir).rglob("failed.json"))
    return {
        "complete": observed_set == expected and len(observed) == len(observed_set),
        "requested_runs": len(expected),
        "completed_runs": len(observed_set & expected),
        "missing_runs": len(expected - observed_set),
        "unexpected_runs": len(observed_set - expected),
        "duplicate_run_keys": len(observed) - len(observed_set),
        "failure_records": len(failures),
    }


def file_sha256(path: str | Path) -> str:
    """Return a streaming SHA-256 digest for one artifact."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_instance_seed_map(manifest_path: Path) -> dict[str, int]:
    candidates = [
        Path.cwd() / "dataset" / "generated_scalability" / "manifest.csv",
        manifest_path.parent.parent / "dataset" / "generated_scalability" / "manifest.csv",
    ]
    dataset_manifest = next((path for path in candidates if path.is_file()), None)
    if dataset_manifest is None:
        raise FileNotFoundError("dataset/generated_scalability/manifest.csv is required for instance seeds")
    with dataset_manifest.open(newline="", encoding="utf-8-sig") as file:
        return {row["relative_path"].replace("\\", "/"): int(row["seed"]) for row in csv.DictReader(file)}


def _load_policy100_provenance(checkpoint_path: Path) -> dict[str, object]:
    config_path = checkpoint_path.parent / "run_config.json"
    if not config_path.is_file():
        raise FileNotFoundError(
            f"Policy-100 companion run_config.json not found beside {checkpoint_path}"
        )
    config = json.loads(config_path.read_text(encoding="utf-8"))
    cli = config.get("cli", {})
    environment = config.get("environment", {})
    requirements = {
        "profile": cli.get("profile") == "lot100",
        "data_source": cli.get("data_source") == "generated",
        "cli_max_iterations": int(cli.get("max_iterations", -1)) == 200,
        "state_dim": int(environment.get("state_dim", -1)) == STATE_DIM,
        "action_dim": int(environment.get("action_dim", -1)) == N_ACTIONS,
        "environment_max_iterations": int(environment.get("max_iterations", -1)) == 200,
        "best_checkpoint": checkpoint_path.name == "checkpoint-best.pt",
        "configured_checkpoint": Path(str(cli.get("save_path", ""))).name
        == checkpoint_path.name,
    }
    failed = [name for name, valid in requirements.items() if not valid]
    if failed:
        raise ValueError(
            "Checkpoint is not the recorded 100-lot best-validation policy; "
            f"failed provenance checks: {', '.join(failed)}"
        )
    return {
        "run_config_path": str(config_path.resolve()),
        "run_config_sha256": file_sha256(config_path),
        "training_profile": cli["profile"],
        "training_data_source": cli["data_source"],
        "training_seed": int(cli.get("seed", -1)),
        "training_max_iterations": int(cli["max_iterations"]),
        "validation_seed": int(cli.get("validation_seed", -1)),
        "validation_instances": int(cli.get("validation_instances", -1)),
        "state_dim": int(environment["state_dim"]),
        "action_dim": int(environment["action_dim"]),
    }


def _scalability_relative_key(path: Path) -> str:
    parts = list(path.parts)
    indices = [index for index, part in enumerate(parts) if part == "generated_scalability"]
    if not indices:
        raise ValueError(f"Path is not under generated_scalability: {path}")
    return Path(*parts[indices[-1] + 1 :]).as_posix()


def _validate_representatives(
    representatives: Sequence[Representative],
    expected_per_size: int,
) -> None:
    if expected_per_size < 1:
        raise ValueError("expected_per_size must be >= 1")
    expected_total = len(EXPECTED_SIZES) * expected_per_size
    if len(representatives) != expected_total:
        raise ValueError(
            f"Representative manifest must contain exactly {expected_total} rows"
        )
    if len({item.relative_path for item in representatives}) != len(representatives):
        raise ValueError("Representative paths must be unique")
    for item in representatives:
        expected_difficulty = "difficult" if item.n_machines == 10 else "easy"
        if item.difficulty_group != expected_difficulty:
            raise ValueError(
                f"Difficulty label mismatch for {item.instance_id}: expected "
                f"{expected_difficulty} for {item.n_machines} machines"
            )
    for size in EXPECTED_SIZES:
        selected = [item for item in representatives if item.n_lots == size]
        if len(selected) != expected_per_size:
            raise ValueError(
                f"Expected exactly {expected_per_size} representatives for {size} lots"
            )
        configurations = {(item.n_machines, item.n_recipes) for item in selected}
        if len(configurations) != 4:
            raise ValueError(f"Expected all four configurations for {size} lots")
        if expected_per_size == 10:
            difficulty_counts = {
                label: sum(item.difficulty_group == label for item in selected)
                for label in ("difficult", "easy")
            }
            if difficulty_counts != {"difficult": 5, "easy": 5}:
                raise ValueError(
                    f"E2 requires 5 difficult and 5 easy instances for {size} lots"
                )


def _validate_loaded_instance(instance: Instance, representative: Representative) -> None:
    actual = (instance.n_lots, instance.n_machines, instance.n_recipes)
    expected = (
        representative.n_lots,
        representative.n_machines,
        representative.n_recipes,
    )
    if actual != expected:
        raise ValueError(
            f"Representative metadata mismatch for {representative.instance_id}: "
            f"expected N/M/E={expected}, loaded {actual}"
        )
    if Path(instance.name).name != representative.instance_id:
        raise ValueError(
            f"Representative identity mismatch: manifest={representative.instance_id}, "
            f"loaded={instance.name}"
        )


def _initial_trace(initial_cmax: float) -> dict[str, object]:
    return {
        "iteration": 0,
        "action_ordinal": "",
        "elapsed_search_s": 0.0,
        "current_cmax": initial_cmax,
        "candidate_cmax": "",
        "best_cmax": initial_cmax,
        "action": "",
        "operator_name": "initial_greedy",
        "destroy_fraction": "",
        "accepted": "",
        "candidate_feasible": "",
        "improved_best": "",
        "temperature": "",
        "phase": "initial",
        "progress": 0.0,
        "within_budget": True,
    }


def _rw_trace_row(step: SearchStep, horizon: int) -> dict[str, object]:
    return {
        **asdict(step),
        "action_ordinal": step.iteration - 1,
        "phase": phase_for_action(step.iteration - 1, horizon),
        "progress": min((step.iteration - 1) / horizon, 1.0),
    }


def _drl_trace_row(
    iteration: int,
    elapsed_search_s: float,
    info: dict[str, object],
    scored_best: float,
    action: int,
    state: np.ndarray,
    probabilities: np.ndarray,
    horizon: int,
    within_budget: bool,
) -> dict[str, object]:
    row: dict[str, object] = {
        "iteration": iteration,
        "action_ordinal": iteration - 1,
        "elapsed_search_s": elapsed_search_s,
        "current_cmax": float(info["current_makespan"]),
        "candidate_cmax": float(info["candidate_makespan"]),
        "best_cmax": scored_best,
        "action": action,
        "operator_name": str(info["operator_name"]),
        "destroy_fraction": float(info["destroy_fraction"]),
        "accepted": bool(info["accepted"]),
        "candidate_feasible": bool(info["candidate_feasible"]),
        "improved_best": bool(info["improved_best"]) and within_budget,
        "temperature": float(info["temperature"]),
        "phase": phase_for_action(iteration - 1, horizon),
        "progress": min((iteration - 1) / horizon, 1.0),
        "within_budget": within_budget,
        "selected_action_probability": float(probabilities[action]),
        "policy_entropy": float(-np.sum(probabilities * np.log(np.maximum(probabilities, 1e-12)))),
    }
    row.update({f"state_{index}": float(value) for index, value in enumerate(state)})
    row.update({f"action_probability_{index}": float(value) for index, value in enumerate(probabilities)})
    return row


def _add_trace_identity(row: dict[str, object], spec: RunSpec) -> dict[str, object]:
    rep = spec.representative
    return {
        "experiment": spec.experiment,
        "size": rep.n_lots,
        "instance_id": rep.instance_id,
        "configuration": rep.configuration,
        "difficulty_group": rep.difficulty_group,
        "method": spec.method,
        "algorithm_seed": spec.algorithm_seed,
        "run_key": spec.key,
        **row,
    }


def _result_record(
    spec: RunSpec,
    outcome: SearchOutcome,
    checkpoint_hash: str,
    checkpoint_path: str,
    deterministic: bool,
    device: str,
    budget_s: Optional[float],
    search_horizon: int,
    checkpoint_provenance: Mapping[str, object],
    config_hash: str,
) -> dict[str, object]:
    rep = spec.representative
    return {
        "status": "complete",
        "config_sha256": config_hash,
        "experiment": spec.experiment,
        "run_key": spec.key,
        "size": rep.n_lots,
        "instance_id": rep.instance_id,
        "instance_path": rep.relative_path,
        "instance_seed": rep.instance_seed,
        "instance_sha256": rep.instance_sha256,
        "configuration": rep.configuration,
        "n_machines": rep.n_machines,
        "n_recipes": rep.n_recipes,
        "difficulty_group": rep.difficulty_group,
        "method": spec.method,
        "algorithm_seed": spec.algorithm_seed,
        "order_position": spec.order_position,
        "initial_cmax": outcome.initial_cmax,
        "best_cmax": outcome.best_cmax,
        "initialization_runtime_s": outcome.initialization_runtime_s,
        "search_runtime_s": outcome.runtime_s,
        "total_runtime_s": outcome.initialization_runtime_s + outcome.runtime_s,
        "iterations": outcome.iterations,
        "iterations_within_budget": outcome.iterations_within_budget,
        "stop_reason": outcome.stop_reason,
        "budget_s": "" if budget_s is None else budget_s,
        "overshoot_s": outcome.overshoot_s,
        "search_horizon": search_horizon,
        "horizon_ood": outcome.iterations_within_budget > search_horizon,
        "policy_mode": "deterministic_argmax" if deterministic else "stochastic_sample",
        "checkpoint_path": checkpoint_path,
        "checkpoint_sha256": checkpoint_hash,
        "checkpoint_run_config_path": checkpoint_provenance["run_config_path"],
        "checkpoint_run_config_sha256": checkpoint_provenance["run_config_sha256"],
        "device": device,
    }


def _experiment_config(
    experiment: str,
    representatives_path: str | Path,
    policy_path: str | Path,
    checkpoint_hash: str,
    seeds: Sequence[int],
    iterations: int,
    time_limit_s: Optional[Mapping[int, float]],
    iteration_cap: int,
    deterministic: bool,
    device: torch.device,
    representatives: Sequence[Representative],
    checkpoint_provenance: Mapping[str, object],
) -> dict[str, object]:
    repository_root = Path(__file__).resolve().parent.parent
    source_paths = (
        "agent/policy.py",
        "alns/acceptance.py",
        "alns/baseline.py",
        "alns/destroy.py",
        "alns/greedy_init.py",
        "alns/repair.py",
        "alns/roulette.py",
        "alns/search_result.py",
        "alns/solution.py",
        "data/instance.py",
        "data/loader.py",
        "env/bpm_env.py",
        "env/reward.py",
        "env/state.py",
        "experiments/robustness_runner.py",
        "utils/utils.py",
    )
    return {
        "experiment": experiment,
        "representatives_path": str(Path(representatives_path).resolve()),
        "representatives_sha256": file_sha256(representatives_path),
        "representative_instances": {
            item.instance_id: {
                "sha256": item.instance_sha256,
                "instance_seed": item.instance_seed,
                "size": item.n_lots,
                "configuration": item.configuration,
            }
            for item in representatives
        },
        "policy_path": str(Path(policy_path).resolve()),
        "checkpoint_sha256": checkpoint_hash,
        "checkpoint_provenance": dict(checkpoint_provenance),
        "algorithm_seeds": list(seeds),
        "search_horizon": iterations,
        "time_limit_s_by_size": time_limit_s,
        "iteration_cap": iterations if experiment == "e1" else iteration_cap,
        "policy_mode": "deterministic_argmax" if deterministic else "stochastic_sample",
        "destroy_fraction": 0.4,
        "device": str(device),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "platform": platform.platform(),
        "source_files_sha256": {
            relative_path: file_sha256(repository_root / relative_path)
            for relative_path in source_paths
        },
    }


def _lock_experiment_config(output: Path, config: dict[str, object]) -> str:
    canonical = json.dumps(config, sort_keys=True, separators=(",", ":"))
    config_hash = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    path = output / "experiment_config.json"
    payload = {**config, "config_sha256": config_hash}
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if existing.get("config_sha256") != config_hash:
            raise ValueError(
                f"Experiment config differs from existing output {path}; use a new output directory"
            )
    else:
        _write_json_atomic(payload, path)
    return config_hash


def _run_dir(output: Path, spec: RunSpec) -> Path:
    method_slug = spec.method.lower().replace("-", "_")
    return (
        output
        / "runs"
        / f"n{spec.representative.n_lots}"
        / spec.representative.instance_id
        / f"seed_{spec.algorithm_seed}"
        / method_slug
    )


def _commit_run(
    run_dir: Path,
    result: dict[str, object],
    trace_rows: list[dict[str, object]],
    config_hash: str,
) -> None:
    trace_path = run_dir / "trace.csv"
    result_path = run_dir / "result.json"
    _write_csv_atomic(trace_rows, trace_path)
    _write_json_atomic(result, result_path)
    marker = {
        "run_key": result["run_key"],
        "config_hash": config_hash,
        "trace_sha256": file_sha256(trace_path),
        "result_sha256": file_sha256(result_path),
    }
    _write_json_atomic(marker, run_dir / "complete.json")


def _is_valid_complete(output: Path, spec: RunSpec, config_hash: str, e1_iterations: int) -> bool:
    run_dir = _run_dir(output, spec)
    marker_path = run_dir / "complete.json"
    result_path = run_dir / "result.json"
    trace_path = run_dir / "trace.csv"
    if not all(path.is_file() for path in (marker_path, result_path, trace_path)):
        return False
    try:
        marker = json.loads(marker_path.read_text(encoding="utf-8"))
        result = json.loads(result_path.read_text(encoding="utf-8"))
        if marker.get("run_key") != spec.key or marker.get("config_hash") != config_hash:
            return False
        if result.get("status") != "complete" or result.get("run_key") != spec.key:
            return False
        if result.get("instance_sha256") != spec.representative.instance_sha256:
            return False
        if int(result.get("algorithm_seed")) != spec.algorithm_seed:
            return False
        if result.get("method") != spec.method:
            return False
        if marker.get("trace_sha256") != file_sha256(trace_path):
            return False
        if marker.get("result_sha256") != file_sha256(result_path):
            return False
        with trace_path.open(newline="", encoding="utf-8-sig") as file:
            rows = list(csv.DictReader(file))
        if not rows or int(rows[0]["iteration"]) != 0:
            return False
        elapsed = [float(row["elapsed_search_s"]) for row in rows]
        best = [float(row["best_cmax"]) for row in rows]
        if any(right < left for left, right in zip(elapsed, elapsed[1:])):
            return False
        if any(right > left + 1e-9 for left, right in zip(best, best[1:])):
            return False
        if spec.experiment == "e1" and len(rows) != e1_iterations + 1:
            return False
        return True
    except (OSError, ValueError, KeyError, json.JSONDecodeError):
        return False


def _consolidate_results(output: Path) -> Path:
    config_hash = _read_locked_config_hash(output)
    records: list[dict[str, object]] = []
    seen: set[str] = set()
    for marker_path in sorted(output.rglob("complete.json")):
        run_dir = marker_path.parent
        marker = json.loads(marker_path.read_text(encoding="utf-8"))
        result_path = run_dir / "result.json"
        trace_path = run_dir / "trace.csv"
        if marker.get("config_hash") != config_hash:
            continue
        if not trace_path.is_file() or file_sha256(trace_path) != marker.get("trace_sha256"):
            continue
        if result_path.is_file() and file_sha256(result_path) == marker.get("result_sha256"):
            record = json.loads(result_path.read_text(encoding="utf-8"))
            run_key = str(record.get("run_key", ""))
            if not run_key or run_key != marker.get("run_key"):
                continue
            if run_key in seen:
                raise ValueError(f"Duplicate committed run key: {run_key}")
            seen.add(run_key)
            records.append(record)
    records.sort(key=lambda row: (int(row["size"]), str(row["instance_id"]), int(row["algorithm_seed"]), str(row["method"])))
    path = output / "run_results.csv"
    if records:
        _write_csv_atomic(records, path)
    return path


def _read_locked_config_hash(output: Path) -> str:
    path = output / "experiment_config.json"
    if not path.is_file():
        raise FileNotFoundError(f"Experiment config not found: {path}")
    config = json.loads(path.read_text(encoding="utf-8"))
    value = str(config.get("config_sha256", ""))
    if not value:
        raise ValueError(f"Experiment config has no config_sha256: {path}")
    return value


def _write_csv_atomic(rows: Sequence[dict[str, object]], path: Path) -> None:
    if not rows:
        raise ValueError("Cannot write an empty CSV artifact")
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    temporary = path.with_suffix(path.suffix + ".tmp")
    path.parent.mkdir(parents=True, exist_ok=True)
    with temporary.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def _write_json_atomic(payload: dict[str, object], path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    temporary.replace(path)
