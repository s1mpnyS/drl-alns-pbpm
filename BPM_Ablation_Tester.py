"""Evaluate QualityOnly or NoSA PPO ablations on fixed BPM datasets."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Type

import torch

import BPM_Tester as full_tester
from agent.policy import ActorCritic
from data.generator import PROFILE_GROUPS
from data.instance import Instance
from env.bpm_env import BPMALNSEnv
from BPM_Trainer_NoSA import NoSABPMALNSEnv
from BPM_Trainer_QualityOnly import QualityOnlyBPMALNSEnv
from utils import resolve_torch_device, set_seed


ABLATION_ENVS: dict[str, Type[BPMALNSEnv]] = {
    "quality-only": QualityOnlyBPMALNSEnv,
    "no-sa": NoSABPMALNSEnv,
}


def parse_args() -> argparse.Namespace:
    """Parse standalone ablation evaluation arguments."""
    parser = argparse.ArgumentParser(description="Evaluate a BPM PPO ablation")
    parser.add_argument("--ablation", choices=tuple(ABLATION_ENVS), required=True)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--instances", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--policy-path", type=str, required=True)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--data-source", choices=("dataset", "generated"), default="dataset")
    parser.add_argument(
        "--dataset-dir",
        nargs="+",
        default=["dataset"],
        help="One or more dataset folders; machine counts are inferred for multiple folders",
    )
    parser.add_argument("--dataset-default-machines", type=int, default=10)
    parser.add_argument("--profile", choices=tuple(PROFILE_GROUPS), default="mixed")
    parser.add_argument("--stochastic-policy", action="store_true")
    parser.add_argument(
        "--output-path",
        type=str,
        default="test_results/ablation_results/test_ablation.csv",
    )
    return parser.parse_args()


def main() -> None:
    """Evaluate the selected ablation and incrementally save its CSV rows."""
    args = parse_args()
    set_seed(args.seed)
    instances = sorted(full_tester._load_instances(args), key=full_tester._instance_sort_key)
    rows: list[full_tester.EvaluationRow] = []
    output_path = Path(args.output_path)
    for index, instance in enumerate(instances):
        row = full_tester.evaluate_instance(
            instance,
            args.iterations,
            args.seed + index,
        )
        drl_cmax, drl_runtime = full_tester._timed(
            lambda current=instance, current_seed=args.seed + index: run_alns_ablation(
                current,
                args.policy_path,
                args.ablation,
                args.iterations,
                current_seed,
                args.device,
                deterministic=not args.stochastic_policy,
            )
        )
        row["alns_drl_cmax"] = drl_cmax
        row["alns_drl_runtime_s"] = drl_runtime
        rows.append(row)
        full_tester.save_evaluation_results(rows, output_path)
        print(
            f"[ablation-test] variant={args.ablation} "
            f"completed={index + 1}/{len(instances)} instance={instance.name}",
            flush=True,
        )
    full_tester.print_evaluation_table(rows)
    print(f"[ablation-test] variant={args.ablation} results={output_path.resolve()}")


def run_alns_ablation(
    instance: Instance,
    policy_path: str | Path,
    ablation: str,
    iterations: int,
    seed: int,
    device: str = "cuda",
    deterministic: bool = True,
) -> float:
    """Run one trained ablation policy and return its best makespan."""
    if ablation not in ABLATION_ENVS:
        raise ValueError(f"Unknown ablation {ablation!r}; expected one of {tuple(ABLATION_ENVS)}")
    checkpoint = Path(policy_path)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Policy checkpoint not found: {checkpoint}")

    torch_device = resolve_torch_device(device)
    env = ABLATION_ENVS[ablation](instance=instance, max_iterations=iterations, seed=seed)
    observation, _ = env.reset(seed=seed)
    policy = ActorCritic(observation.shape[0], env.action_space_size).to(torch_device)
    policy.load_state_dict(torch.load(checkpoint, map_location=torch_device))
    policy.eval()

    done = False
    while not done:
        with torch.no_grad():
            obs_tensor = torch.tensor(
                observation,
                dtype=torch.float32,
                device=torch_device,
            ).unsqueeze(0)
            if deterministic:
                action = torch.argmax(policy.actor(policy.network(obs_tensor)), dim=1)
            else:
                action, _, _, _ = policy.get_action_and_value(obs_tensor)
        result = env.step(int(action.item()))
        observation = result.observation
        done = result.terminated or result.truncated

    if env.best_solution is None:
        raise RuntimeError("Ablation environment finished without a best solution")
    return env.best_solution.makespan


if __name__ == "__main__":
    main()
