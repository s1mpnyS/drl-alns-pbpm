"""Target-runner logic that lets irace evaluate ALNS and DRL-ALNS configurations.

irace calls the target runner once per (configuration, instance, seed) and reads
a single cost value from the last line of standard output. This module keeps
that contract separate from the search code:

* ``AlnsConfig`` / ``DrlConfig`` hold the tunable parameters and validate them.
* ``evaluate_alns`` / ``evaluate_drl`` run one search with a configuration.
* ``parse_target_args`` understands the irace calling convention
  ``<config-id> <instance-id> <seed> <instance> [bound] [--param value ...]``.
* ``run_target`` glues these together, writes an audit record and returns the
  line irace must read.

The ALNS path does not import PyTorch, so ALNS tuning runs on machines without
a GPU stack. The DRL path loads the frozen policy lazily.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import random
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Optional, Sequence

import numpy as np

from alns.acceptance import SACalibration
from alns.baseline import search_alns_rw
from alns.roulette import DESTROY_FRACTION
from data.instance import Instance
from data.loader import load_instance_from_excel
from env.bpm_env import BPMALNSEnv


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_POLICY_PATH = Path("results/train_lot100_9action_rewardv2_full/checkpoint-best.pt")
DEFAULT_ITERATIONS = 200
DEFAULT_REACTION = 0.2
ALGORITHMS = ("alns", "drl")

ActionSelector = Callable[[np.ndarray], int]


@dataclass(frozen=True)
class AlnsConfig:
    """Tunable parameters of roulette-wheel ALNS (defaults = manuscript Table 6)."""

    destroy_fraction: float = DESTROY_FRACTION
    reaction: float = DEFAULT_REACTION
    sa: SACalibration = field(default_factory=SACalibration)

    def __post_init__(self) -> None:
        """Reject values outside the domains the search code supports."""
        _check_unit_interval("destroy_fraction", self.destroy_fraction)
        _check_unit_interval("reaction", self.reaction)

    def as_dict(self) -> dict[str, float]:
        """Return a flat parameter record for logs and reports."""
        return {
            "destroy_fraction": self.destroy_fraction,
            "reaction": self.reaction,
            **asdict(self.sa),
        }


@dataclass(frozen=True)
class DrlConfig:
    """Tunable parameters of DRL-ALNS with a frozen PPO policy.

    The policy was trained with ``destroy_fraction = 0.4``; any other value
    changes the neighbourhoods the policy was trained on, so it is fixed by
    default (see ``parse_target_args``).
    """

    sa: SACalibration = field(default_factory=SACalibration)
    destroy_fraction: float = DESTROY_FRACTION

    def __post_init__(self) -> None:
        """Reject values outside the domains the search code supports."""
        _check_unit_interval("destroy_fraction", self.destroy_fraction)

    def as_dict(self) -> dict[str, float]:
        """Return a flat parameter record for logs and reports."""
        return {"destroy_fraction": self.destroy_fraction, **asdict(self.sa)}


@dataclass(frozen=True)
class TargetEvaluation:
    """Result of one target-runner call."""

    algorithm: str
    instance: str
    seed: int
    best_cmax: float
    initial_cmax: float
    runtime_s: float
    iterations: int

    @property
    def cost(self) -> float:
        """Return the value minimized by irace (best makespan of the run)."""
        return self.best_cmax


@dataclass(frozen=True)
class TargetRequest:
    """Parsed target-runner call."""

    algorithm: str
    configuration_id: str
    instance_id: str
    seed: int
    instance_path: Path
    iterations: int
    search_horizon: int
    config: AlnsConfig | DrlConfig
    policy_path: Path
    device: str
    log_dir: Optional[Path]
    report_time: bool


def evaluate_alns(
    instance: Instance,
    config: AlnsConfig,
    seed: int,
    iterations: int = DEFAULT_ITERATIONS,
    search_horizon: Optional[int] = None,
) -> TargetEvaluation:
    """Run roulette-wheel ALNS once with a configuration."""
    outcome = search_alns_rw(
        instance,
        max_iterations=iterations,
        seed=seed,
        search_horizon=search_horizon or iterations,
        destroy_fraction=config.destroy_fraction,
        reaction=config.reaction,
        sa_calibration=config.sa,
    )
    return TargetEvaluation(
        algorithm="alns",
        instance=instance.name,
        seed=seed,
        best_cmax=outcome.best_cmax,
        initial_cmax=outcome.initial_cmax,
        runtime_s=outcome.runtime_s,
        iterations=outcome.iterations,
    )


def evaluate_drl(
    instance: Instance,
    config: DrlConfig,
    seed: int,
    select_action: ActionSelector,
    iterations: int = DEFAULT_ITERATIONS,
    search_horizon: Optional[int] = None,
) -> TargetEvaluation:
    """Run DRL-ALNS once with a frozen action selector.

    The environment is seeded exactly as in the E1 runner
    (``search_alns_drl_traced``), so the default configuration reproduces the
    reported search trajectory for the same instance and seed.
    """
    _seed_global_generators(seed)
    env = BPMALNSEnv(
        instance=instance,
        max_iterations=iterations,
        search_horizon=search_horizon or iterations,
        seed=seed,
        sa_calibration=config.sa,
        destroy_fraction=config.destroy_fraction,
    )
    observation, info = env.reset(seed=seed)
    initial_cmax = float(info["best_makespan"])
    search_start = time.perf_counter()
    completed = 0
    for completed in range(1, iterations + 1):
        action = int(select_action(np.asarray(observation, dtype=np.float32)))
        result = env.step(action)
        observation = result.observation
        if result.terminated or result.truncated:
            break
    runtime_s = time.perf_counter() - search_start
    best_cmax = float(env.best_solution.makespan) if env.best_solution is not None else math.inf
    return TargetEvaluation(
        algorithm="drl",
        instance=instance.name,
        seed=seed,
        best_cmax=best_cmax,
        initial_cmax=initial_cmax,
        runtime_s=runtime_s,
        iterations=completed,
    )


def make_policy_selector(policy_path: str | Path, device: str = "cpu") -> ActionSelector:
    """Load the frozen Policy-100 checkpoint and return a deterministic argmax selector."""
    import torch

    from experiments.robustness_runner import load_frozen_policy

    policy, torch_device, _, _ = load_frozen_policy(policy_path, device)

    def select_action(observation: np.ndarray) -> int:
        with torch.no_grad():
            tensor = torch.as_tensor(observation, dtype=torch.float32, device=torch_device).unsqueeze(0)
            logits = policy.actor(policy.network(tensor))
            return int(torch.argmax(logits, dim=1).item())

    return select_action


def build_parser() -> argparse.ArgumentParser:
    """Return the argument parser for the irace calling convention."""
    parser = argparse.ArgumentParser(
        description="irace target runner for BPM ALNS / DRL-ALNS",
        allow_abbrev=False,
    )
    parser.add_argument("configuration_id")
    parser.add_argument("instance_id")
    parser.add_argument("seed", type=int)
    parser.add_argument("instance")
    parser.add_argument("bound", nargs="?", type=float, default=None,
                        help="Ignored; irace only passes it when capping is enabled")
    parser.add_argument("--algorithm", choices=ALGORITHMS, required=True)
    parser.add_argument("--iterations", type=int, default=DEFAULT_ITERATIONS)
    parser.add_argument("--search-horizon", type=int, default=None)
    parser.add_argument("--policy-path", default=str(DEFAULT_POLICY_PATH))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--log-dir", default=None)
    parser.add_argument("--report-time", action="store_true",
                        help="Print '<cost> <time>' (only needed when the scenario uses maxTime)")
    parser.add_argument("--allow-policy-shift", action="store_true",
                        help="Allow a DRL destroy fraction different from the training value 0.4")
    tunable = parser.add_argument_group("tunable parameters (omitted = manuscript default)")
    tunable.add_argument("--destroy-fraction", type=float, default=None)
    tunable.add_argument("--reaction", type=float, default=None)
    tunable.add_argument("--initial-acceptance", type=float, default=None)
    tunable.add_argument("--final-acceptance", type=float, default=None)
    tunable.add_argument("--delta-ratio", type=float, default=None)
    return parser


def parse_target_args(argv: Sequence[str]) -> TargetRequest:
    """Parse one target-runner call and build a validated configuration."""
    parser = build_parser()
    args = parser.parse_args(list(argv))
    if args.iterations < 1:
        parser.error("--iterations must be >= 1")
    if args.search_horizon is not None and args.search_horizon < 1:
        parser.error("--search-horizon must be >= 1")

    default_sa = SACalibration()
    try:
        sa = SACalibration(
            initial_acceptance=_or_default(args.initial_acceptance, default_sa.initial_acceptance),
            final_acceptance=_or_default(args.final_acceptance, default_sa.final_acceptance),
            delta_ratio=_or_default(args.delta_ratio, default_sa.delta_ratio),
        )
        destroy_fraction = _or_default(args.destroy_fraction, DESTROY_FRACTION)
        if args.algorithm == "alns":
            config: AlnsConfig | DrlConfig = AlnsConfig(
                destroy_fraction=destroy_fraction,
                reaction=_or_default(args.reaction, DEFAULT_REACTION),
                sa=sa,
            )
        else:
            if args.reaction is not None:
                raise ValueError("--reaction is a roulette-wheel parameter and does not apply to DRL-ALNS")
            if not math.isclose(destroy_fraction, DESTROY_FRACTION) and not args.allow_policy_shift:
                raise ValueError(
                    "The PPO policy was trained with destroy_fraction=0.4; "
                    "pass --allow-policy-shift to evaluate a different value"
                )
            config = DrlConfig(sa=sa, destroy_fraction=destroy_fraction)
    except ValueError as exc:
        parser.error(str(exc))

    return TargetRequest(
        algorithm=args.algorithm,
        configuration_id=args.configuration_id,
        instance_id=args.instance_id,
        seed=args.seed,
        instance_path=resolve_repo_path(args.instance),
        iterations=args.iterations,
        search_horizon=args.search_horizon or args.iterations,
        config=config,
        policy_path=resolve_repo_path(args.policy_path),
        device=args.device,
        log_dir=resolve_repo_path(args.log_dir) if args.log_dir else None,
        report_time=args.report_time,
    )


def run_target(
    request: TargetRequest,
    select_action: Optional[ActionSelector] = None,
) -> tuple[TargetEvaluation, str]:
    """Evaluate one request, write its audit record, and return the irace output line."""
    if not request.instance_path.is_file():
        raise FileNotFoundError(f"Instance file not found: {request.instance_path}")
    instance = load_instance_from_excel(request.instance_path)
    if request.algorithm == "alns":
        assert isinstance(request.config, AlnsConfig)
        evaluation = evaluate_alns(
            instance,
            request.config,
            request.seed,
            iterations=request.iterations,
            search_horizon=request.search_horizon,
        )
    else:
        assert isinstance(request.config, DrlConfig)
        selector = select_action or make_policy_selector(request.policy_path, request.device)
        evaluation = evaluate_drl(
            instance,
            request.config,
            request.seed,
            selector,
            iterations=request.iterations,
            search_horizon=request.search_horizon,
        )
    if not math.isfinite(evaluation.cost):
        raise RuntimeError(f"Non-finite cost for {request.instance_path}")
    if request.log_dir is not None:
        write_evaluation_record(request, evaluation)
    return evaluation, format_irace_output(evaluation, request.report_time)


def format_irace_output(evaluation: TargetEvaluation, report_time: bool = False) -> str:
    """Return the single line irace parses: the cost, optionally followed by time."""
    cost = repr(float(evaluation.cost))
    if report_time:
        return f"{cost} {evaluation.runtime_s:.6f}"
    return cost


def write_evaluation_record(request: TargetRequest, evaluation: TargetEvaluation) -> Path:
    """Write one JSON audit record per call (atomic, safe under parallel irace runs)."""
    assert request.log_dir is not None
    request.log_dir.mkdir(parents=True, exist_ok=True)
    name = f"{request.algorithm}_c{_safe(request.configuration_id)}_i{_safe(request.instance_id)}_s{request.seed}.json"
    path = request.log_dir / name
    record = {
        "algorithm": request.algorithm,
        "configuration_id": request.configuration_id,
        "instance_id": request.instance_id,
        "instance_path": _display_path(request.instance_path),
        "seed": request.seed,
        "iterations": request.iterations,
        "search_horizon": request.search_horizon,
        "parameters": request.config.as_dict(),
        "best_cmax": evaluation.best_cmax,
        "initial_cmax": evaluation.initial_cmax,
        "runtime_s": evaluation.runtime_s,
        "completed_iterations": evaluation.iterations,
        "python": platform.python_version(),
        "platform": platform.platform(),
    }
    descriptor, temporary = tempfile.mkstemp(dir=request.log_dir, suffix=".tmp")
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as file:
            json.dump(record, file, indent=2)
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise
    return path


def resolve_repo_path(value: str | Path) -> Path:
    """Resolve a path as given, falling back to the repository root.

    irace runs the target from its execution directory, so instance and
    checkpoint paths written relative to the repository root still resolve.
    """
    path = Path(value)
    if path.is_absolute() or path.exists():
        return path.resolve()
    return (REPO_ROOT / path).resolve()


def _seed_global_generators(seed: int) -> None:
    """Mirror ``utils.set_seed`` without importing PyTorch when it is absent."""
    random.seed(seed)
    np.random.seed(seed % (2**32))
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _check_unit_interval(name: str, value: float) -> None:
    if not math.isfinite(value) or not 0 < value <= 1:
        raise ValueError(f"{name} must be in (0, 1], got {value}")


def _or_default(value: Optional[float], default: float) -> float:
    return default if value is None else float(value)


def _safe(value: str) -> str:
    return "".join(character if character.isalnum() or character in "-_" else "_" for character in value)


def _display_path(path: Path) -> str:
    try:
        return path.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(path)
