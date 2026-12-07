"""Train the DRL-NoSA ablation without changing the full trainer."""

from __future__ import annotations

from argparse import Namespace
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import torch

import agent.ppo as ppo_module
import BPM_Trainer as full_trainer
from agent.ppo import PPOTrainer
from alns.acceptance import SimulatedAnnealingAcceptance
from alns.solution import Solution
from data.instance import Instance
from env.bpm_env import BPMALNSEnv
from utils import (
    ensure_parent_dir,
    save_run_config,
    save_training_metric_artifacts,
    save_validation_results,
    set_seed,
)


DEFAULT_SAVE_PATH = "results/ablation_no_sa/checkpoint-best.pt"


class NonWorseningAcceptance(SimulatedAnnealingAcceptance):
    """Accept improving or equal candidates and reject every worsening candidate."""

    def accept(self, current: Solution, candidate: Solution) -> bool:
        """Apply deterministic non-worsening acceptance and advance the same schedule."""
        if candidate.makespan < current.makespan:
            accepted = True
        else:
            self.rng.random()
            accepted = candidate.makespan == current.makespan
        self.temperature *= self.alpha
        return accepted


class NoSABPMALNSEnv(BPMALNSEnv):
    """BPM environment that disables only simulated-annealing worsening moves."""

    def reset(
        self,
        seed: Optional[int] = None,
        instance: Optional[Instance] = None,
    ) -> tuple[np.ndarray, dict[str, object]]:
        """Reset normally, then replace SA with deterministic non-worsening acceptance."""
        observation, info = super().reset(seed=seed, instance=instance)
        if self.acceptance is None:
            raise RuntimeError("Base environment did not initialize acceptance")
        self.acceptance = NonWorseningAcceptance(
            self.acceptance.temperature,
            self.acceptance.alpha,
            self.rng,
        )
        self.acceptance_initial_temperature = self.acceptance.temperature
        return observation, info


class NoSAPPOTrainer(PPOTrainer):
    """PPO trainer that validates policies with simulated annealing disabled."""

    def evaluate(
        self,
        instances: Sequence[Instance],
        max_iterations: int,
        baseline_makespans: Optional[Sequence[float]] = None,
    ) -> float:
        """Evaluate with the same deterministic acceptance used during training."""
        standard_env = ppo_module.BPMALNSEnv
        ppo_module.BPMALNSEnv = NoSABPMALNSEnv
        try:
            return super().evaluate(instances, max_iterations, baseline_makespans)
        finally:
            ppo_module.BPMALNSEnv = standard_env


def main() -> None:
    """Run the isolated DRL-NoSA ablation training experiment."""
    args = parse_args()

    set_seed(args.seed)
    trainer = NoSAPPOTrainer(_build_env(args), full_trainer._build_config(args))
    save_path = ensure_parent_dir(args.save_path)
    last_checkpoint_path = save_path.with_name("checkpoint-last.pt")
    validation_instances = full_trainer._build_validation_instances(args)
    validation_iterations = args.validation_iterations or args.max_iterations
    validation_baselines = full_trainer._build_validation_baselines(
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
    print(
        {
            **metrics,
            "ablation": "DRL-NoSA",
            "device": str(trainer.device),
            "cuda_available": torch.cuda.is_available(),
            "best_checkpoint_path": str(save_path),
            "last_checkpoint_path": str(last_checkpoint_path),
            "config_path": config_path,
            "validation_results": validation_path,
            **artifacts,
        }
    )


def parse_args() -> Namespace:
    """Parse full-trainer arguments with an isolated NoSA output path."""
    args = full_trainer.parse_args()
    if args.save_path == "checkpoints/bpm_ppo.pt":
        args.save_path = DEFAULT_SAVE_PATH
    _validate_save_path(args.save_path)
    return args


def _build_env(args: Namespace) -> NoSABPMALNSEnv:
    """Build the NoSA environment with the full trainer's data settings."""
    return NoSABPMALNSEnv(
        instance_factory=full_trainer._build_instance_factory(args),
        max_iterations=args.max_iterations,
        seed=args.seed,
        log_resets=not args.hide_instance_log,
    )


def _run_config(
    args: Namespace,
    trainer: NoSAPPOTrainer,
    validation_iterations: int,
) -> dict[str, object]:
    """Return the full reproducibility record plus NoSA metadata."""
    config = full_trainer._run_config(args, trainer, validation_iterations)
    config["ablation"] = {
        "name": "DRL-NoSA",
        "changed_component": "acceptance",
        "acceptance_rule": "candidate_makespan <= current_makespan",
        "temperature_schedule_retained_for_state_control": True,
    }
    return config


def _validate_save_path(path: str | Path) -> None:
    """Reject output paths that could overwrite a full-policy checkpoint."""
    normalized = str(Path(path)).lower().replace("-", "").replace("_", "")
    if "nosa" not in normalized:
        raise ValueError("NoSA checkpoints must use a path containing 'nosa' or 'no_sa'")


if __name__ == "__main__":
    main()
