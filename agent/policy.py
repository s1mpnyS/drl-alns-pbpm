"""Actor-critic neural policy for discrete DRL-ALNS actions."""

from __future__ import annotations

import torch
from torch import nn
from torch.distributions import Categorical


class ActorCritic(nn.Module):
    """MLP actor-critic network for PPO with a categorical action head."""

    def __init__(self, obs_dim: int, action_dim: int, hidden_dim: int = 128) -> None:
        """Create shared feature layers plus actor and critic heads."""
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
        )
        self.actor = nn.Linear(hidden_dim, action_dim)
        self.critic = nn.Linear(hidden_dim, 1)

    def get_value(self, obs: torch.Tensor) -> torch.Tensor:
        """Return state-value estimates for observations."""
        features = self.network(obs)
        return self.critic(features).squeeze(-1)

    def get_action_and_value(
        self,
        obs: torch.Tensor,
        action: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample or evaluate actions and return action, log-probability, entropy, and value."""
        features = self.network(obs)
        logits = self.actor(features)
        distribution = Categorical(logits=logits)
        if action is None:
            action = distribution.sample()
        log_prob = distribution.log_prob(action)
        entropy = distribution.entropy()
        value = self.critic(features).squeeze(-1)
        return action, log_prob, entropy, value

