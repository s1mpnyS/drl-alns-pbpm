"""Train the DRL-QualityOnly ablation without changing the full trainer."""

from __future__ import annotations

from argparse import Namespace
from pathlib import Path
from typing import Callable, Optional, Sequence

import numpy as np
import torch

import agent.ppo as ppo_module
import BPM_Trainer as full_trainer
from agent.ppo import PPOTrainer
from alns.solution import Solution
from data.instance import Instance
from env.bpm_env import BPMALNSEnv
from env.state import STATE_DIM, OperatorStats, StateGenerator
from utils import (
    ensure_parent_dir,
    save_run_config,
    save_training_metric_artifacts,
    save_validation_results,
    set_seed,
)


DEFAULT_SAVE_PATH = "results/ablation_quality_only/checkpoint-best.pt"
N_QUALITY_FEATURES = 5


class QualityOnlyStateGenerator(StateGenerator):
    """Expose only solution-quality signals while preserving the 40-D input shape."""

    def extract(
        self,
        current: Solution,
        best: Solution,
        stagnation_count: int,
        operator_stats: OperatorStats,
        iteration: int = 0,
        temperature: float = 0.0,
        initial_temperature: float = 1.0,
    ) -> np.ndarray:
        """Return five quality features followed by zero-masked ablated features."""
        del operator_stats
        quality = self._quality_features(
            current,
            best,
            stagnation_count,
            iteration,
            temperature,
            initial_temperature,
        )
        state = np.zeros(STATE_DIM, dtype=np.float32)
        state[:N_QUALITY_FEATURES] = quality
        return np.nan_to_num(state, nan=0.0, posinf=1.0, neginf=-1.0)


class QualityOnlyBPMALNSEnv(BPMALNSEnv):
    """BPM environment whose policy observes only objective-quality features."""

    def __init__(
        self,
        instance: Optional[Instance] = None,
        instance_factory: Optional[Callable[[], Instance]] = None,
        max_iterations: int = 200,
        initial_temperature: Optional[float] = None,
        alpha: Optional[float] = None,
        seed: Optional[int] = None,
        log_resets: bool = False,
    ) -> None:
        """Initialize the standard environment and replace only its state generator."""
        super().__init__(
            instance=instance,
            instance_factory=instance_factory,
            max_iterations=max_iterations,
            initial_temperature=initial_temperature,
            alpha=alpha,
            seed=seed,
            log_resets=log_resets,
        )
        self.state_generator = QualityOnlyStateGenerator(max_iterations)


class QualityOnlyPPOTrainer(PPOTrainer):
    """PPO trainer that validates policies in the QualityOnly environment."""

    def evaluate(
        self,
        instances: Sequence[Instance],
        max_iterations: int,
        baseline_makespans: Optional[Sequence[float]] = None,
    ) -> float:
        """Evaluate with the same masked observation used during training."""
        standard_env = ppo_module.BPMALNSEnv
        ppo_module.BPMALNSEnv = QualityOnlyBPMALNSEnv
        try:
            return super().evaluate(instances, max_iterations, baseline_makespans)
        finally:
            ppo_module.BPMALNSEnv = standard_env


def main() -> None:
    """Run the isolated DRL-QualityOnly ablation training experiment."""
    args = parse_args()

    set_seed(args.seed)
    trainer = QualityOnlyPPOTrainer(_build_env(args), full_trainer._build_config(args))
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
            "ablation": "DRL-QualityOnly",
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
    """Parse full-trainer arguments with an isolated QualityOnly output path."""
    args = full_trainer.parse_args()
    if args.save_path == "checkpoints/bpm_ppo.pt":
        args.save_path = DEFAULT_SAVE_PATH
    _validate_save_path(args.save_path)
    return args


def _build_env(args: Namespace) -> QualityOnlyBPMALNSEnv:
    """Build the QualityOnly environment with the full trainer's data settings."""
    return QualityOnlyBPMALNSEnv(
        instance_factory=full_trainer._build_instance_factory(args),
        max_iterations=args.max_iterations,
        seed=args.seed,
        log_resets=not args.hide_instance_log,
    )


def _run_config(
    args: Namespace,
    trainer: QualityOnlyPPOTrainer,
    validation_iterations: int,
) -> dict[str, object]:
    """Return the full reproducibility record plus QualityOnly metadata."""
    config = full_trainer._run_config(args, trainer, validation_iterations)
    config["ablation"] = {
        "name": "DRL-QualityOnly",
        "changed_component": "state_representation",
        "active_features": list(range(N_QUALITY_FEATURES)),
        "masked_features": list(range(N_QUALITY_FEATURES, STATE_DIM)),
        "state_dim": STATE_DIM,
    }
    return config


def _validate_save_path(path: str | Path) -> None:
    """Reject output paths that could overwrite a full-policy checkpoint."""
    normalized = str(Path(path)).lower().replace("-", "").replace("_", "")
    if "qualityonly" not in normalized:
        raise ValueError(
            "QualityOnly checkpoints must use a path containing "
            "'qualityonly' or 'quality_only'"
        )


if __name__ == "__main__":
    main()
