"""Evaluate greedy, roulette-wheel ALNS, and PPO-guided ALNS baselines."""

from __future__ import annotations

import argparse
import csv
import re
import time
from pathlib import Path
from typing import Callable, TypeVar

import torch

from agent.policy import ActorCritic
from alns.baseline import run_alns_rw
from alns.greedy_init import GreedyInitializer
from data.generator import PROFILE_GROUPS
from data.instance import Instance
from data.loader import load_dataset
from env.bpm_env import BPMALNSEnv
from utils import make_profile_training_instance_factory, resolve_torch_device, set_seed


EvaluationRow = dict[str, float | int | str]
ResultT = TypeVar("ResultT")

RESULT_COLUMNS = (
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
)


def evaluate_instance(
    instance: Instance,
    iterations: int,
    seed: int,
    policy_path: str = "",
    device: str = "cuda",
    deterministic: bool = True,
) -> EvaluationRow:
    """Evaluate one instance with greedy, ALNS-RW, and optional DRL policy."""
    dataset_group, source_file = _instance_source(instance.name)
    problem_code, run = parse_instance_identity(instance.name)
    greedy, greedy_runtime = _timed(lambda: GreedyInitializer(instance).solve())
    alns_rw, alns_rw_runtime = _timed(lambda: run_alns_rw(instance, iterations, seed))
    row: EvaluationRow = {
        "dataset_group": dataset_group,
        "problem_code": problem_code,
        "run": run,
        "source_file": source_file,
        "greedy_cmax": greedy.makespan,
        "greedy_runtime_s": greedy_runtime,
        "alns_rw_cmax": alns_rw,
        "alns_rw_runtime_s": alns_rw_runtime,
        "alns_drl_cmax": "",
        "alns_drl_runtime_s": "",
    }
    if policy_path:
        alns_drl, alns_drl_runtime = _timed(
            lambda: run_alns_drl(instance, policy_path, iterations, seed, device, deterministic)
        )
        row["alns_drl_cmax"] = alns_drl
        row["alns_drl_runtime_s"] = alns_drl_runtime
    return row


def parse_instance_identity(instance_name: str) -> tuple[str, int]:
    """Extract benchmark code and numeric run from standard or shortened file names."""
    normalized = instance_name.replace("\\", "/")
    parts = normalized.rsplit("/", 1)
    parent = parts[0].rsplit("/", 1)[-1] if len(parts) == 2 else "generated"
    stem = parts[-1]

    standard = re.search(
        r"(?P<code>r\d+r\d+s\d+)[\s_-]+(?P<run>\d+)(?=[\s_-]|$)",
        stem,
        flags=re.IGNORECASE,
    )
    if standard:
        return standard.group("code"), int(standard.group("run"))

    code_match = re.search(r"r\d+r\d+s\d+", normalized, flags=re.IGNORECASE)
    number_only = re.match(r"\s*(\d+)(?=[\s_-]|$)", stem)
    if number_only:
        problem_code = code_match.group(0) if code_match else parent
        return problem_code, int(number_only.group(1))

    generated = re.match(r"(?P<code>.+?)[\s_-]+(?P<run>\d+)$", stem)
    if generated:
        return generated.group("code"), int(generated.group("run"))

    raise ValueError(
        f"Cannot determine run number from instance name {instance_name!r}; "
        "expected '<code>-<run>-...' or a file name beginning with the run number"
    )


def save_evaluation_results(rows: list[EvaluationRow], output_path: str | Path) -> Path:
    """Write naturally ordered per-instance evaluation results to CSV."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=RESULT_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return path


def print_evaluation_table(rows: list[EvaluationRow]) -> None:
    """Print a compact per-instance result table to the terminal."""
    print(
        f"{'Group':<20} {'Code':<10} {'Run':>3} "
        f"{'Greedy Cmax':>12} {'Time(s)':>9} "
        f"{'RW Cmax':>9} {'Time(s)':>9} "
        f"{'DRL Cmax':>10} {'Time(s)':>9}"
    )
    for row in rows:
        print(
            f"{str(row['dataset_group']):<20} {str(row['problem_code']):<10} "
            f"{int(row['run']):>3} {_format_value(row['greedy_cmax']):>12} "
            f"{_format_runtime(row['greedy_runtime_s']):>9} "
            f"{_format_value(row['alns_rw_cmax']):>9} "
            f"{_format_runtime(row['alns_rw_runtime_s']):>9} "
            f"{_format_value(row['alns_drl_cmax']):>10} "
            f"{_format_runtime(row['alns_drl_runtime_s']):>9}"
        )


def run_alns_drl(
    instance: Instance,
    policy_path: str,
    iterations: int,
    seed: int,
    device: str = "cuda",
    deterministic: bool = True,
) -> float:
    """Run PPO-guided ALNS and return best makespan."""
    torch_device = resolve_torch_device(device)
    env = BPMALNSEnv(instance=instance, max_iterations=iterations, seed=seed)
    obs, _ = env.reset(seed=seed)
    policy = ActorCritic(obs.shape[0], env.action_space_size).to(torch_device)
    policy.load_state_dict(torch.load(policy_path, map_location=torch_device))
    policy.eval()

    done = False
    while not done:
        with torch.no_grad():
            obs_tensor = torch.tensor(obs, dtype=torch.float32, device=torch_device).unsqueeze(0)
            if deterministic:
                action = torch.argmax(policy.actor(policy.network(obs_tensor)), dim=1)
            else:
                action, _, _, _ = policy.get_action_and_value(obs_tensor)
        result = env.step(int(action.item()))
        obs = result.observation
        done = result.terminated or result.truncated

    if env.best_solution is None:
        raise RuntimeError("Environment finished without a best solution")
    return env.best_solution.makespan


def parse_args() -> argparse.Namespace:
    """Parse command-line evaluation arguments."""
    parser = argparse.ArgumentParser(description="Evaluate BPM ALNS baselines")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--instances", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--policy-path", type=str, default="")
    parser.add_argument("--device", type=str, default="cuda", help="Torch device for PPO policy evaluation")
    parser.add_argument("--data-source", choices=("dataset", "generated"), default="dataset")
    parser.add_argument(
        "--dataset-dir",
        nargs="+",
        default=["dataset"],
        help="One or more dataset folders; machine counts are inferred when multiple folders are used",
    )
    parser.add_argument("--dataset-default-machines", type=int, default=10)
    parser.add_argument("--profile", choices=tuple(PROFILE_GROUPS), default="mixed")
    parser.add_argument("--stochastic-policy", action="store_true", help="Sample PPO actions instead of argmax")
    parser.add_argument("--output-path", type=str, default="test_results/test_results.csv")
    return parser.parse_args()


def main() -> None:
    """Run evaluation and print per-instance metrics."""
    args = parse_args()
    set_seed(args.seed)
    instances = sorted(_load_instances(args), key=_instance_sort_key)
    rows: list[EvaluationRow] = []
    output_path = Path(args.output_path)
    for idx, instance in enumerate(instances):
        rows.append(
            evaluate_instance(
                instance,
                args.iterations,
                args.seed + idx,
                args.policy_path,
                args.device,
                deterministic=not args.stochastic_policy,
            )
        )
        save_evaluation_results(rows, output_path)
        print(f"[test] completed={idx + 1}/{len(instances)} instance={instance.name}", flush=True)
    print_evaluation_table(rows)
    print(f"[test] results={output_path.resolve()}")


def _load_instances(args: argparse.Namespace) -> list[Instance]:
    """Load evaluation instances from dataset or synthetic generator."""
    if args.data_source == "dataset":
        dataset_dirs = args.dataset_dir if isinstance(args.dataset_dir, (list, tuple)) else [args.dataset_dir]
        instances: list[Instance] = []
        for dataset_dir in dataset_dirs:
            remaining = max(args.instances - len(instances), 0)
            if remaining == 0:
                break
            default_machines = args.dataset_default_machines if len(dataset_dirs) == 1 else None
            instances.extend(
                load_dataset(
                    dataset_dir,
                    default_n_machines=default_machines,
                    limit=remaining,
                )
            )
        return instances
    factory = make_profile_training_instance_factory(args.profile, args.seed)
    return [factory() for _ in range(args.instances)]


def _instance_source(instance_name: str) -> tuple[str, str]:
    normalized = instance_name.replace("\\", "/")
    parts = normalized.rsplit("/", 1)
    if len(parts) == 1:
        return "generated", parts[0]
    return parts[0].rsplit("/", 1)[-1], parts[1]


def _instance_sort_key(instance: Instance) -> tuple[str, str, int, str]:
    dataset_group, source_file = _instance_source(instance.name)
    problem_code, run = parse_instance_identity(instance.name)
    return dataset_group.casefold(), problem_code.casefold(), run, source_file.casefold()


def _timed(operation: Callable[[], ResultT]) -> tuple[ResultT, float]:
    start = time.perf_counter()
    result = operation()
    return result, time.perf_counter() - start


def _format_value(value: float | int | str) -> str:
    if value == "":
        return "-"
    numeric = float(value)
    return str(int(numeric)) if numeric.is_integer() else f"{numeric:.3f}"


def _format_runtime(value: float | int | str) -> str:
    return "-" if value == "" else f"{float(value):.4f}"


if __name__ == "__main__":
    main()
