"""Train a PPO policy for DRL-guided ALNS on generated BPM instances."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from typing import Callable
import torch

from agent.ppo import PPOConfig, PPOTrainer
from alns.baseline import run_alns_rw
from alns.roulette import DESTROY_FRACTION
from data.generator import PROFILE_GROUPS
from data.instance import Instance
from env.bpm_env import BPMALNSEnv
from env.state import STATE_DIM
from utils import (
    ensure_parent_dir,
    make_dataset_instance_factory,
    make_profile_training_instance_factory,
    save_run_config,
    save_training_metric_artifacts,
    save_validation_results,
    set_seed,
)


def parse_args() -> argparse.Namespace:
    """Parse command-line training arguments."""
    parser = argparse.ArgumentParser(description="Train PPO for BPM DRL-ALNS")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--total-timesteps", type=int, default=10_000)
    parser.add_argument("--num-steps", type=int, default=128)
    parser.add_argument("--max-iterations", type=int, default=200)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--ent-coef", type=float, default=0.03)
    parser.add_argument("--save-path", type=str, default="checkpoints/bpm_ppo.pt")
    parser.add_argument("--device", type=str, default="cuda", help="Torch device, e.g. cuda, cuda:0, cpu, or auto")
    parser.add_argument("--log-interval", type=int, default=1, help="Print training metrics every N PPO updates")
    parser.add_argument("--validation-instances", type=int, default=32, help="Fixed generated instances for validation")
    parser.add_argument("--validation-interval", type=int, default=200, help="Validate every N PPO updates")
    parser.add_argument("--validation-iterations", type=int, default=None, help="ALNS iterations per validation instance")
    parser.add_argument("--validation-seed", type=int, default=1_000_004, help="Fixed validation-instance seed shared by all training seeds")
    parser.add_argument("--validation-baseline-seed", type=int, default=1, help="Fixed ALNS-RW seed shared by all training seeds")
    parser.add_argument("--hide-instance-log", action="store_true", help="Do not print instance lots/machines on reset")
    parser.add_argument("--data-source", choices=("dataset", "generated"), default="generated")
    parser.add_argument(
        "--profile",
        choices=tuple(PROFILE_GROUPS),
        default="mixed",
        help="Generated training profile group",
    )
    parser.add_argument("--dataset-dir", type=str, default="dataset")
    parser.add_argument("--dataset-default-machines", type=int, default=10)
    return parser.parse_args()


def main() -> None:
    """Run PPO training and save the learned policy."""
    args = parse_args()
    set_seed(args.seed)
    trainer = PPOTrainer(_build_env(args), _build_config(args))
    save_path = ensure_parent_dir(args.save_path)
    last_checkpoint_path = save_path.with_name("checkpoint-last.pt")
    validation_instances = _build_validation_instances(args)
    validation_iterations = args.validation_iterations or args.max_iterations
    validation_baselines = _build_validation_baselines(
        validation_instances,
        validation_iterations,
        args.validation_baseline_seed,
    )
    config_path = save_run_config(
        _run_config(args, trainer, validation_iterations),
        save_path.parent,
    )
    metrics = trainer.train(
        validation_instances=validation_instances,
        validation_iterations=validation_iterations,
        validation_baselines=validation_baselines,
        checkpoint_path=save_path,
        last_checkpoint_path=last_checkpoint_path,
    )
    artifacts = save_training_metric_artifacts(trainer.metric_history, save_path.parent)
    validation_path = save_validation_results(trainer.validation_history, save_path.parent)
    print({
        **metrics,
        "device": str(trainer.device),
        "cuda_available": torch.cuda.is_available(),
        "best_checkpoint_path": str(save_path),
        "last_checkpoint_path": str(last_checkpoint_path),
        "config_path": config_path,
        "validation_results": validation_path,
        **artifacts,
    })


def _build_env(args: argparse.Namespace) -> BPMALNSEnv:
    """Build the BPM ALNS environment from CLI arguments."""
    return BPMALNSEnv(
        instance_factory=_build_instance_factory(args),
        max_iterations=args.max_iterations,
        seed=args.seed,
        log_resets=not args.hide_instance_log,
    )


def _build_instance_factory(args: argparse.Namespace) -> Callable[[], Instance]:
    """Build the train instance factory from CLI arguments."""
    if args.data_source == "dataset":
        return make_dataset_instance_factory(
            args.dataset_dir,
            args.seed,
            default_n_machines=args.dataset_default_machines,
        )
    return make_profile_training_instance_factory(args.profile, args.seed)


def _build_config(args: argparse.Namespace) -> PPOConfig:
    """Build PPO config from CLI arguments."""
    return PPOConfig(
        total_timesteps=args.total_timesteps,
        num_steps=args.num_steps,
        learning_rate=args.learning_rate,
        ent_coef=args.ent_coef,
        seed=args.seed,
        device=args.device,
        log_interval=args.log_interval,
        validation_interval=args.validation_interval,
    )


def _build_validation_instances(args: argparse.Namespace) -> list[Instance]:
    """Generate a fixed held-out validation set from the selected profile."""
    if args.validation_instances < 0:
        raise ValueError("validation_instances must be >= 0")
    if args.validation_instances == 0:
        return []
    factory = make_profile_training_instance_factory(args.profile, args.validation_seed)
    return [factory() for _ in range(args.validation_instances)]


def _build_validation_baselines(
    instances: list[Instance],
    iterations: int,
    seed: int,
) -> list[float]:
    """Precompute fixed ALNS-RW validation costs once per training run."""
    baselines: list[float] = []
    for index, instance in enumerate(instances):
        print(
            f"[validation-baseline] instance={index + 1}/{len(instances)} name={instance.name}",
            flush=True,
        )
        baselines.append(run_alns_rw(instance, iterations, seed + index))
    return baselines


def _run_config(
    args: argparse.Namespace,
    trainer: PPOTrainer,
    validation_iterations: int,
) -> dict[str, object]:
    """Return the complete reproducible configuration for one training run."""
    return {
        "cli": vars(args),
        "ppo": asdict(trainer.config),
        "reward": asdict(trainer.env.reward_calculator),
        "environment": {
            "state_dim": STATE_DIM,
            "action_dim": trainer.action_dim,
            "max_iterations": trainer.env.max_iterations,
            "destroy_fraction": DESTROY_FRACTION,
            "action_map": [
                {
                    "action": index,
                    "name": pair.name,
                    "destroy_fraction": pair.destroy_fraction,
                }
                for index, pair in enumerate(trainer.env.selector.operator_pairs)
            ],
            "validation_iterations": validation_iterations,
            "validation_objective": "mean_gap_vs_alns_rw_pct",
        },
    }


if __name__ == "__main__":
    main()
