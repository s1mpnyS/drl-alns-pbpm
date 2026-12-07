"""Minimal CleanRL-style PPO trainer for BPMALNSEnv."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import torch
from torch import optim

from agent.policy import ActorCritic
from data.instance import Instance
from env.bpm_env import BPMALNSEnv
from utils import TimeEstimator, resolve_torch_device


@dataclass
class PPOConfig:
    """Hyperparameters for single-environment PPO training."""

    total_timesteps: int = 10_000
    num_steps: int = 128
    learning_rate: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    num_minibatches: int = 4
    update_epochs: int = 4
    clip_coef: float = 0.2
    ent_coef: float = 0.03
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    seed: int = 1
    device: str = "cuda"
    log_interval: int = 1
    validation_interval: int = 200


class PPOTrainer:
    """Train an ActorCritic policy on a BPMALNSEnv using PPO."""

    def __init__(
        self,
        env: BPMALNSEnv,
        config: Optional[PPOConfig] = None,
        policy: Optional[ActorCritic] = None,
    ) -> None:
        """Initialize PPO state, policy, and optimizer."""
        self.env = env
        self.config = config if config is not None else PPOConfig()
        torch.manual_seed(self.config.seed)
        np.random.seed(self.config.seed)
        obs, _ = self.env.reset(seed=self.config.seed)
        self.obs_dim = int(obs.shape[0])
        self.action_dim = self.env.action_space_size
        self.device = resolve_torch_device(self.config.device)
        self.policy = policy if policy is not None else ActorCritic(self.obs_dim, self.action_dim)
        self.policy.to(self.device)
        self.optimizer = optim.Adam(self.policy.parameters(), lr=self.config.learning_rate, eps=1e-5)
        self.next_obs = obs
        self.next_done = False
        self.metric_history: list[dict[str, float]] = []
        self.validation_history: list[dict[str, float | str]] = []
        self._last_validation_rows: list[dict[str, float | str]] = []
        self.best_validation_gap = -float("inf")

    def train(
        self,
        validation_instances: Optional[Sequence[Instance]] = None,
        validation_iterations: Optional[int] = None,
        validation_baselines: Optional[Sequence[float]] = None,
        checkpoint_path: Optional[str | Path] = None,
        last_checkpoint_path: Optional[str | Path] = None,
    ) -> dict[str, float]:
        """Run PPO training and optionally save best-validation and final policies."""
        cfg = self.config
        batch_size = cfg.num_steps
        minibatch_size = max(1, batch_size // cfg.num_minibatches)
        num_updates = max(1, cfg.total_timesteps // cfg.num_steps)
        metrics: dict[str, float] = {}
        time_estimator = TimeEstimator()
        latest_validation_gap = float("nan")
        if validation_instances and validation_baselines is None:
            raise ValueError("validation_baselines are required for RW-relative validation")
        if validation_baselines is not None and len(validation_baselines) != len(validation_instances or ()):
            raise ValueError("validation_baselines must match validation_instances")
        print(self._training_start_message(num_updates), flush=True)

        for update in range(num_updates):
            update_start_time = time.time()
            obs_buf = torch.zeros((batch_size, self.obs_dim), device=self.device)
            actions_buf = torch.zeros(batch_size, device=self.device, dtype=torch.long)
            logprobs_buf = torch.zeros(batch_size, device=self.device)
            rewards_buf = torch.zeros(batch_size, device=self.device)
            dones_buf = torch.zeros(batch_size, device=self.device)
            values_buf = torch.zeros(batch_size, device=self.device)
            accepted_count = 0
            best_improvement_count = 0
            zero_reward_count = 0
            candidate_counts = {
                "improved": 0,
                "equal": 0,
                "worsened": 0,
                "infeasible": 0,
                "rejected": 0,
                "accepted_equal": 0,
            }
            action_counts = np.zeros(self.action_dim, dtype=np.int64)
            completed_episode_improvements: list[float] = []
            latest_improvement = 0.0
            latest_best_makespan = 0.0

            for step in range(batch_size):
                obs_tensor = torch.tensor(self.next_obs, dtype=torch.float32, device=self.device)
                obs_buf[step] = obs_tensor
                dones_buf[step] = float(self.next_done)
                with torch.no_grad():
                    action, logprob, _, value = self.policy.get_action_and_value(obs_tensor.unsqueeze(0))
                result = self.env.step(int(action.item()))
                done = result.terminated or result.truncated
                latest_improvement = float(result.info["improvement_pct"])
                latest_best_makespan = float(result.info["best_makespan"])
                if done:
                    completed_episode_improvements.append(latest_improvement)
                self.next_obs = result.observation
                self.next_done = done
                if done:
                    self.next_obs, _ = self.env.reset()
                    self.next_done = False

                actions_buf[step] = action.squeeze(0)
                logprobs_buf[step] = logprob.squeeze(0)
                values_buf[step] = value.squeeze(0)
                rewards_buf[step] = float(result.reward)
                dones_buf[step] = float(done)
                action_counts[int(action.item())] += 1
                accepted_count += int(bool(result.info["accepted"]))
                best_improvement_count += int(bool(result.info["improved_best"]))
                zero_reward_count += int(abs(result.reward) < 1e-12)
                relation = str(result.info["candidate_relation"])
                candidate_counts[relation] += 1
                candidate_counts["rejected"] += int(bool(result.info["rejected"]))
                candidate_counts["accepted_equal"] += int(bool(result.info["accepted_equal"]))

            with torch.no_grad():
                next_value = self.policy.get_value(
                    torch.tensor(self.next_obs, dtype=torch.float32, device=self.device).unsqueeze(0)
                ).reshape(1)
                advantages = torch.zeros_like(rewards_buf)
                lastgaelam = 0.0
                for t in reversed(range(batch_size)):
                    if t == batch_size - 1:
                        next_non_terminal = 1.0 - dones_buf[t]
                        next_values = next_value.squeeze(0)
                    else:
                        next_non_terminal = 1.0 - dones_buf[t]
                        next_values = values_buf[t + 1]
                    delta = rewards_buf[t] + cfg.gamma * next_values * next_non_terminal - values_buf[t]
                    lastgaelam = delta + cfg.gamma * cfg.gae_lambda * next_non_terminal * lastgaelam
                    advantages[t] = lastgaelam
                returns = advantages + values_buf

            batch_indices = np.arange(batch_size)
            policy_losses: list[float] = []
            value_losses: list[float] = []
            entropy_values: list[float] = []
            total_losses: list[float] = []
            approximate_kls: list[float] = []
            clip_fractions: list[float] = []
            for _ in range(cfg.update_epochs):
                np.random.shuffle(batch_indices)
                for start in range(0, batch_size, minibatch_size):
                    mb_idx = batch_indices[start : start + minibatch_size]
                    _, newlogprob, entropy, newvalue = self.policy.get_action_and_value(
                        obs_buf[mb_idx],
                        actions_buf[mb_idx],
                    )
                    logratio = newlogprob - logprobs_buf[mb_idx]
                    ratio = logratio.exp()
                    mb_advantages = advantages[mb_idx]
                    advantage_std = mb_advantages.std(unbiased=False)
                    if advantage_std > 1e-8:
                        mb_advantages = (mb_advantages - mb_advantages.mean()) / (advantage_std + 1e-8)
                    else:
                        mb_advantages = mb_advantages - mb_advantages.mean()
                    pg_loss1 = -mb_advantages * ratio
                    pg_loss2 = -mb_advantages * torch.clamp(ratio, 1 - cfg.clip_coef, 1 + cfg.clip_coef)
                    pg_loss = torch.max(pg_loss1, pg_loss2).mean()
                    value_loss = 0.5 * ((newvalue - returns[mb_idx]) ** 2).mean()
                    entropy_loss = entropy.mean()
                    loss = pg_loss - cfg.ent_coef * entropy_loss + cfg.vf_coef * value_loss

                    with torch.no_grad():
                        approximate_kl = ((ratio - 1.0) - logratio).mean()
                        clip_fraction = ((ratio - 1.0).abs() > cfg.clip_coef).float().mean()

                    self.optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.policy.parameters(), cfg.max_grad_norm)
                    self.optimizer.step()

                    policy_losses.append(float(pg_loss.item()))
                    value_losses.append(float(value_loss.item()))
                    entropy_values.append(float(entropy_loss.item()))
                    total_losses.append(float(loss.item()))
                    approximate_kls.append(float(approximate_kl.item()))
                    clip_fractions.append(float(clip_fraction.item()))

            metrics = self._build_metrics(
                update + 1,
                rewards_buf,
                policy_losses,
                value_losses,
                entropy_values,
                total_losses,
                approximate_kls,
                clip_fractions,
                accepted_count,
                best_improvement_count,
                zero_reward_count,
                candidate_counts,
                action_counts,
                float(np.mean(completed_episode_improvements))
                if completed_episode_improvements
                else latest_improvement,
                latest_best_makespan,
            )
            should_validate = bool(validation_instances) and (
                (update + 1) % max(cfg.validation_interval, 1) == 0 or update + 1 == num_updates
            )
            is_best_checkpoint = False
            if should_validate:
                latest_validation_gap = self.evaluate(
                    validation_instances or (),
                    validation_iterations or self.env.max_iterations,
                    validation_baselines,
                )
                for row in self._last_validation_rows:
                    self.validation_history.append({"update": float(update + 1), **row})
                if latest_validation_gap > self.best_validation_gap:
                    self.best_validation_gap = latest_validation_gap
                    is_best_checkpoint = True
                    if checkpoint_path is not None:
                        self.save(checkpoint_path)
            metrics["validation_gap_vs_rw_pct"] = latest_validation_gap
            metrics["best_validation_gap_vs_rw_pct"] = (
                self.best_validation_gap
                if np.isfinite(self.best_validation_gap)
                else float("nan")
            )
            metrics["is_best_checkpoint"] = float(is_best_checkpoint)
            self.metric_history.append(metrics.copy())
            if cfg.log_interval > 0 and ((update + 1) % cfg.log_interval == 0 or update + 1 == num_updates):
                self._log_update(update + 1, num_updates, update_start_time, metrics, time_estimator)

        if checkpoint_path is not None and not validation_instances:
            self.save(checkpoint_path)
        if last_checkpoint_path is not None:
            self.save(last_checkpoint_path)
        return metrics

    def _training_start_message(self, num_updates: int) -> str:
        """Return the initial training progress message."""
        cfg = self.config
        return (
            f"[train] device={self.device} total_timesteps={cfg.total_timesteps} "
            f"num_steps={cfg.num_steps} updates={num_updates}"
        )

    def _build_metrics(
        self,
        update: int,
        rewards: torch.Tensor,
        policy_losses: Sequence[float],
        value_losses: Sequence[float],
        entropy_values: Sequence[float],
        total_losses: Sequence[float],
        approximate_kls: Sequence[float],
        clip_fractions: Sequence[float],
        accepted_count: int,
        best_improvement_count: int,
        zero_reward_count: int,
        candidate_counts: dict[str, int],
        action_counts: np.ndarray,
        improvement_pct: float,
        best_makespan: float,
    ) -> dict[str, float]:
        """Build one PPO update metric row."""
        batch_size = max(int(rewards.numel()), 1)
        metrics = {
            "update": float(update),
            "mean_reward": float(rewards.mean().item()),
            "best_makespan": best_makespan,
            "improvement_pct": improvement_pct,
            "policy_loss": float(np.mean(policy_losses)),
            "value_loss": float(np.mean(value_losses)),
            "entropy": float(np.mean(entropy_values)),
            "total_loss": float(np.mean(total_losses)),
            "approx_kl": float(np.mean(approximate_kls)),
            "clip_fraction": float(np.mean(clip_fractions)),
            "accepted_rate": accepted_count / batch_size,
            "best_improvement_rate": best_improvement_count / batch_size,
            "zero_reward_rate": zero_reward_count / batch_size,
            "candidate_improved_rate": candidate_counts["improved"] / batch_size,
            "candidate_equal_rate": candidate_counts["equal"] / batch_size,
            "candidate_worsened_rate": candidate_counts["worsened"] / batch_size,
            "candidate_infeasible_rate": candidate_counts["infeasible"] / batch_size,
            "rejected_rate": candidate_counts["rejected"] / batch_size,
            "accepted_equal_rate": candidate_counts["accepted_equal"] / batch_size,
        }
        for action_idx, count in enumerate(action_counts):
            metrics[f"action_{action_idx}_rate"] = float(count) / batch_size
        metrics["loss"] = metrics["total_loss"]
        return metrics

    def evaluate(
        self,
        instances: Sequence[Instance],
        max_iterations: int,
        baseline_makespans: Optional[Sequence[float]] = None,
    ) -> float:
        """Return mean deterministic-policy gap against fixed baseline costs."""
        if not instances:
            raise ValueError("instances must not be empty")
        if baseline_makespans is not None and len(baseline_makespans) != len(instances):
            raise ValueError("baseline_makespans must match instances")
        was_training = self.policy.training
        self.policy.eval()
        gaps: list[float] = []
        rows: list[dict[str, float | str]] = []
        try:
            for index, instance in enumerate(instances):
                env = BPMALNSEnv(instance=instance, max_iterations=max_iterations, seed=self.config.seed + index)
                observation, _ = env.reset(seed=self.config.seed + index)
                while env.iteration < max_iterations:
                    with torch.no_grad():
                        obs_tensor = torch.tensor(observation, dtype=torch.float32, device=self.device).unsqueeze(0)
                        features = self.policy.network(obs_tensor)
                        action = int(torch.argmax(self.policy.actor(features), dim=1).item())
                    result = env.step(action)
                    observation = result.observation
                reference = max(env.reference_makespan, 1e-9)
                best = env.best_solution.makespan if env.best_solution is not None else reference
                baseline = float(baseline_makespans[index]) if baseline_makespans is not None else reference
                gap = 100.0 * (baseline - best) / max(baseline, 1e-9)
                gaps.append(gap)
                rows.append(
                    {
                        "instance": instance.name,
                        "greedy_makespan": reference,
                        "alns_rw_makespan": baseline,
                        "alns_drl_makespan": best,
                        "gap_vs_rw_pct": gap,
                    }
                )
        finally:
            self.policy.train(was_training)
        self._last_validation_rows = rows
        return float(np.mean(gaps))

    def _log_update(
        self,
        update: int,
        num_updates: int,
        update_start_time: float,
        metrics: dict[str, float],
        time_estimator: TimeEstimator,
    ) -> None:
        """Print one PPO progress row."""
        cfg = self.config
        elapsed_text, remain_text = time_estimator.get_est_string(update, num_updates)
        instance = self.env.instance
        instance_profile = (
            f"instance={instance.name} lots={instance.n_lots} "
            f"machines={instance.n_machines} recipes={instance.n_recipes}"
            if instance is not None
            else "instance=None"
        )
        print(
            "[train] "
            f"update={update}/{num_updates} "
            f"timesteps={update * cfg.num_steps}/{cfg.total_timesteps} "
            f"update_time={time.time() - update_start_time:.2f}s "
            f"elapsed={elapsed_text} "
            f"remain={remain_text} "
            f"{instance_profile} "
            f"mean_reward={metrics['mean_reward']:.6f} "
            f"improvement={metrics['improvement_pct']:.3f}% "
            f"validation_gap_rw={metrics['validation_gap_vs_rw_pct']:.3f}% "
            f"zero_reward={metrics['zero_reward_rate']:.3f} "
            f"accepted={metrics['accepted_rate']:.3f} "
            f"total_loss={metrics['total_loss']:.6f} "
            f"policy_loss={metrics['policy_loss']:.6f} "
            f"value_loss={metrics['value_loss']:.6f} "
            f"entropy={metrics['entropy']:.6f}",
            flush=True,
        )

    def save(self, path: str | Path) -> None:
        """Save the trained policy weights."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.policy.state_dict(), target)
