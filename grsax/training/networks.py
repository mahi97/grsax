"""Neural network architectures for RL training — pure Flax/JAX."""

from __future__ import annotations

from typing import Sequence
import jax
import jax.numpy as jnp
import flax.linen as nn
import distrax


class MLP(nn.Module):
    """Simple MLP with layer norm and ReLU."""
    features: Sequence[int]
    activate_final: bool = False

    @nn.compact
    def __call__(self, x):
        for i, feat in enumerate(self.features):
            x = nn.Dense(feat)(x)
            if i < len(self.features) - 1 or self.activate_final:
                x = nn.LayerNorm()(x)
                x = nn.relu(x)
        return x


class Actor(nn.Module):
    """Gaussian policy — outputs mean and log_std for continuous actions."""
    hidden_dims: Sequence[int] = (256, 256)
    action_dim: int = 1
    log_std_min: float = -5.0
    log_std_max: float = 2.0

    @nn.compact
    def __call__(self, obs):
        x = MLP(self.hidden_dims, activate_final=True)(obs)
        mean = nn.Dense(self.action_dim)(x)
        log_std = nn.Dense(self.action_dim)(x)
        log_std = jnp.clip(log_std, self.log_std_min, self.log_std_max)
        return mean, log_std

    def get_dist(self, obs):
        mean, log_std = self(obs)
        return distrax.MultivariateNormalDiag(mean, jnp.exp(log_std))


class Critic(nn.Module):
    """Value function V(s) or Q(s,a)."""
    hidden_dims: Sequence[int] = (256, 256)

    @nn.compact
    def __call__(self, x):
        x = MLP(self.hidden_dims, activate_final=True)(x)
        return nn.Dense(1)(x).squeeze(-1)


class DoubleCritic(nn.Module):
    """Twin Q-networks for SAC."""
    hidden_dims: Sequence[int] = (256, 256)

    @nn.compact
    def __call__(self, obs, action):
        x = jnp.concatenate([obs, action], axis=-1)
        q1 = Critic(self.hidden_dims)(x)
        q2 = Critic(self.hidden_dims)(x)
        return q1, q2
