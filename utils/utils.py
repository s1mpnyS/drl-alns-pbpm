"""Shared utilities for BPM DRL-ALNS scripts."""

from __future__ import annotations

import random
import logging
import time
import csv
import json
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import torch

from data.generator import (
    PROFILE_GROUPS,
    TRAINING_PROFILES,
    InstanceGenerator,
    ProfileSpec,
)
from data.instance import Instance
from data.loader import list_dataset_files, load_instance_from_excel


class AverageMeter:
    """Track running average values."""

    def __init__(self) -> None:
        """Initialize an empty meter."""
        self.reset()

    def reset(self) -> None:
        """Reset accumulated statistics."""
        self.sum = 0.0
        self.count = 0
        self.avg = 0.0

    def update(self, value: float, n: int = 1) -> None:
        """Add one value with weight n."""
        self.sum += float(value) * n
        self.count += n
        self.avg = self.sum / max(self.count, 1)


class TimeEstimator:
    """Estimate elapsed and remaining wall-clock time."""

    def __init__(self) -> None:
        """Initialize the estimator."""
        self.start_time = time.time()

    def reset(self) -> None:
        """Reset the timer."""
        self.start_time = time.time()

    def get_est_string(self, current: int, total: int) -> tuple[str, str]:
        """Return formatted elapsed and remaining time strings."""
        elapsed = max(time.time() - self.start_time, 0.0)
        if current <= 0:
            remain = 0.0
        else:
            remain = elapsed / current * max(total - current, 0)
        return _format_seconds(elapsed), _format_seconds(remain)


def get_result_folder(root: str | Path = "results") -> str:
    """Create and return a timestamped result folder."""
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    folder = Path(root) / timestamp
    folder.mkdir(parents=True, exist_ok=True)
    return str(folder)


def create_logger(log_file: dict[str, str]) -> None:
    """Configure root logging to console and a timestamped file."""
    folder = Path(log_file["filepath"])
    folder.mkdir(parents=True, exist_ok=True)
    desc = log_file.get("desc", "run")
    log_path = folder / f"{desc}.log"
    root_logger = logging.getLogger()
    root_logger.handlers.clear()
    root_logger.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    root_logger.addHandler(stream_handler)

    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(formatter)
    root_logger.addHandler(file_handler)


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch random generators."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_torch_device(device: Optional[str] = None) -> torch.device:
    """Resolve a requested torch device and fail clearly when CUDA is unavailable."""
    requested = device or "cuda"
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    if requested.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested, but this PyTorch install cannot use CUDA. "
            "Install a CUDA-enabled PyTorch build or run with --device cpu."
        )
    return torch.device(requested)


def make_small_instance(seed: int, name: str = "train_small") -> Instance:
    """Create a reproducible small benchmark instance."""
    generator = InstanceGenerator(seed=seed)
    return generator.sample_small(name)


def make_training_instance(seed: int, name: str = "train_synthetic") -> Instance:
    """Create a reproducible synthetic training instance from the benchmark mix."""
    generator = InstanceGenerator(seed=seed)
    return generator.sample_training(name)


def make_synthetic_training_instance_factory(seed: int) -> Callable[[], Instance]:
    """Create a factory that generates synthetic instances with empirical profile weights."""
    return _make_profile_bag_factory(TRAINING_PROFILES, seed, "synthetic")


def make_profile_training_instance_factory(profile: str, seed: int) -> Callable[[], Instance]:
    """Create a factory for a fixed training profile group."""
    if profile not in PROFILE_GROUPS:
        raise ValueError(f"Unknown training profile {profile!r}. Valid profiles: {sorted(PROFILE_GROUPS)}")
    return _make_profile_bag_factory(PROFILE_GROUPS[profile], seed, profile)


def _make_profile_bag_factory(profiles: list[ProfileSpec], seed: int, name_prefix: str) -> Callable[[], Instance]:
    """Create a deterministic shuffled profile-bag instance factory."""
    rng = random.Random(seed)
    generator = InstanceGenerator(seed=seed)
    profile_bag = [
        (n_lots, n_machines, n_recipes, family)
        for n_lots, n_machines, n_recipes, family, weight in profiles
        for _ in range(weight)
    ]
    rng.shuffle(profile_bag)
    cursor = {"value": 0}
    sequence = {"value": 0}

    def instance_factory() -> Instance:
        """Generate the next instance from the selected profile group."""
        if cursor["value"] >= len(profile_bag):
            rng.shuffle(profile_bag)
            cursor["value"] = 0
        n_lots, n_machines, n_recipes, family = profile_bag[cursor["value"]]
        cursor["value"] += 1
        sequence["value"] += 1
        name = f"{name_prefix}_{sequence['value']:04d}"
        return generator.generate_training_from_profile(name, n_lots, n_machines, n_recipes, family)

    return instance_factory


def make_dataset_instance_factory(
    dataset_dir: str | Path,
    seed: int,
    default_n_machines: int = 10,
) -> Callable[[], Instance]:
    """Create a deterministic factory that samples the empirical dataset distribution."""
    rng = random.Random(seed)
    files = list_dataset_files(dataset_dir)
    if not files:
        raise ValueError(f"No .xlsx dataset files found under {dataset_dir}")
    rng.shuffle(files)
    cursor = {"value": 0}

    def instance_factory() -> Instance:
        """Load the next dataset instance, reshuffling after one full pass."""
        if cursor["value"] >= len(files):
            rng.shuffle(files)
            cursor["value"] = 0
        path = files[cursor["value"]]
        cursor["value"] += 1
        return load_instance_from_excel(path, default_n_machines=default_n_machines)

    return instance_factory


def ensure_parent_dir(path: str | Path) -> Path:
    """Create a path's parent directory and return the normalized Path."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    return target


def save_run_config(config: dict[str, object], output_dir: str | Path) -> str:
    """Save a reproducible training configuration beside its checkpoint."""
    path = Path(output_dir) / "run_config.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(config, file, indent=2, sort_keys=True)
    return str(path)


def save_validation_results(rows: list[dict[str, float | str]], output_dir: str | Path) -> str:
    """Save per-instance validation comparisons across PPO checkpoints."""
    if not rows:
        return ""
    path = Path(output_dir) / "validation_results.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return str(path)


def save_training_metric_artifacts(
    metrics: list[dict[str, float]],
    output_dir: str | Path,
    style_dir: str | Path = "utils/log_image_style",
) -> dict[str, str]:
    """Save training metrics as CSV plus result/loss plot images."""
    if not metrics:
        return {}

    artifact_dir = Path(output_dir)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    csv_path = artifact_dir / "training_metrics.csv"
    fieldnames = list(metrics[0].keys())
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(metrics)

    image_dir = artifact_dir / "log_image"
    image_dir.mkdir(parents=True, exist_ok=True)
    result_path = image_dir / "train_result.jpg"
    reward_path = image_dir / "train_reward.jpg"
    loss_path = image_dir / "train_loss.jpg"
    policy_path = image_dir / "train_policy.jpg"
    candidate_path = image_dir / "train_candidates.jpg"
    action_path = image_dir / "train_actions.jpg"
    _save_metric_plot(
        metrics,
        result_path,
        ["improvement_pct", "validation_gap_vs_rw_pct", "best_validation_gap_vs_rw_pct"],
        style_dir,
        "style_cvrp.json",
        smooth_window=20,
    )
    _save_metric_plot(metrics, reward_path, ["mean_reward"], style_dir, "style_cvrp.json", smooth_window=20)
    _save_metric_plot(metrics, loss_path, ["total_loss", "policy_loss", "value_loss"], style_dir, "style_loss.json", smooth_window=20)
    _save_metric_plot(
        metrics,
        policy_path,
        ["entropy", "zero_reward_rate", "best_improvement_rate", "accepted_rate"],
        style_dir,
        "style_cvrp.json",
        smooth_window=20,
    )
    _save_metric_plot(
        metrics,
        candidate_path,
        [
            "candidate_improved_rate",
            "candidate_equal_rate",
            "candidate_worsened_rate",
            "candidate_infeasible_rate",
            "rejected_rate",
            "accepted_equal_rate",
        ],
        style_dir,
        "style_cvrp.json",
        smooth_window=20,
    )
    _save_metric_plot(
        metrics,
        action_path,
        sorted(
            (key for key in metrics[0] if key.startswith("action_") and key.endswith("_rate")),
            key=lambda key: int(key.split("_")[1]),
        ),
        style_dir,
        "style_cvrp.json",
        smooth_window=20,
    )
    return {
        "metrics_csv": str(csv_path),
        "result_plot": str(result_path),
        "reward_plot": str(reward_path),
        "loss_plot": str(loss_path),
        "policy_plot": str(policy_path),
        "candidate_plot": str(candidate_path),
        "action_plot": str(action_path),
    }


def _save_metric_plot(
    metrics: list[dict[str, float]],
    output_path: Path,
    labels: list[str],
    style_dir: str | Path,
    style_filename: str,
    smooth_window: int = 1,
) -> None:
    """Render one metric plot using a JSON style file."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    style_path = Path(style_dir) / style_filename
    with style_path.open("r", encoding="utf-8") as file:
        config = json.load(file)

    plt.figure(figsize=(config["figsize"]["x"], config["figsize"]["y"]))
    xs = [int(row["update"]) for row in metrics]
    for label in labels:
        if label in metrics[0]:
            values = [float(row[label]) for row in metrics]
            if smooth_window > 1 and len(values) >= smooth_window:
                plt.plot(xs, values, alpha=0.18, linewidth=0.8, label=f"{label}_raw")
                values = _moving_average(values, smooth_window)
            plt.plot(xs, values, label=label)

    xlim_min = config["xlim"]["min"]
    xlim_max = config["xlim"]["max"]
    ylim_min = config["ylim"]["min"]
    ylim_max = config["ylim"]["max"]
    if xlim_min is not None or xlim_max is not None:
        plt.xlim(xlim_min, xlim_max)
    if ylim_min is not None or ylim_max is not None:
        plt.ylim(ylim_min, ylim_max)
    plt.xlabel("PPO update")
    plt.legend()
    plt.grid(config["grid"])
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def _moving_average(values: list[float], window: int) -> list[float]:
    """Return a trailing finite-value moving average with the same length."""
    averaged: list[float] = []
    running_sum = 0.0
    finite_count = 0
    for idx, value in enumerate(values):
        if np.isfinite(value):
            running_sum += value
            finite_count += 1
        if idx >= window:
            expired = values[idx - window]
            if np.isfinite(expired):
                running_sum -= expired
                finite_count -= 1
        averaged.append(running_sum / finite_count if finite_count else float("nan"))
    return averaged


def load_policy(path: str | Path, obs_dim: int, action_dim: int, device: Optional[str] = None) -> torch.nn.Module:
    """Load an ActorCritic policy from disk."""
    from agent.policy import ActorCritic

    torch_device = resolve_torch_device(device)
    policy = ActorCritic(obs_dim, action_dim)
    policy.load_state_dict(torch.load(Path(path), map_location=torch_device))
    policy.to(torch_device)
    policy.eval()
    return policy


def _format_seconds(seconds: float) -> str:
    minutes, sec = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02d}:{minutes:02d}:{sec:02d}"
