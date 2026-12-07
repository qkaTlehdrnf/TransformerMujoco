"""Autoencoder curiosity: reward the robot for reaching states it has not adapted to.

The idea (the "newborn foal" loop):
  1. the robot moves,
  2. if the state it reaches is one the autoencoder can already reconstruct well
     (low loss = "I have adapted to this"), there is little reward,
  3. so the policy is pushed to try a different movement,
  4. while a small task reward (stand up / walk) slowly takes over, so that the
     exploration ends up at the behaviour we want.

The autoencoder is trained online on the states the robot visits. Its
reconstruction error on the next state is added to the environment reward:

    r_total = r_env + weight(t) * clip(error / running_mean_error, 0, clip)

Dividing by the running mean keeps the bonus around 1 however small the absolute
loss becomes. weight(t) decays linearly from `start_weight` to `end_weight` over
`decay_updates` gradient updates, so novelty dominates early and the task later.
"""
from typing import Any, Dict, Optional, Sequence, Union

import numpy as np
import torch
from torch import nn

from tianshou.data import Batch, ReplayBuffer, to_numpy
from tianshou.policy import BasePolicy


class RunningNorm:
    """Running mean/std of the autoencoder input, so all features have similar scale."""

    def __init__(self, dim: int, eps: float = 1e-4):
        self.mean = np.zeros(dim)
        self.var = np.ones(dim)
        self.count = eps

    def update(self, x: np.ndarray) -> None:
        b_mean, b_var, b_count = x.mean(0), x.var(0), x.shape[0]
        delta = b_mean - self.mean
        tot = self.count + b_count
        self.mean = self.mean + delta * b_count / tot
        m2 = self.var * self.count + b_var * b_count + delta ** 2 * self.count * b_count / tot
        self.var = m2 / tot
        self.count = tot

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return np.clip((x - self.mean) / np.sqrt(self.var + 1e-8), -5, 5)


class StateAutoencoder(nn.Module):
    """Small MLP autoencoder. The narrow bottleneck stops it from memorising every
    state, so only states it has seen often are reconstructed well."""

    def __init__(self, in_dim: int, hidden: int = 128, latent: int = 8):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, latent),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, in_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


class AutoencoderCuriosityPolicy(BasePolicy):
    """Wraps any off-policy tianshou policy (SAC, DDPG, ...) and adds the
    autoencoder novelty bonus to the reward it learns from."""

    def __init__(
        self,
        policy: BasePolicy,
        obs_slice: Optional[Sequence[int]] = None,
        latent: int = 8,
        hidden: int = 128,
        lr: float = 1e-3,
        start_weight: float = 1.0,
        end_weight: float = 0.1,
        decay_updates: int = 300_000,
        clip: float = 5.0,
        device: Union[str, torch.device] = "cpu",
        obs_dim: Optional[int] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(action_space=policy.action_space, **kwargs)
        self.policy = policy
        self.obs_slice = None if obs_slice is None else slice(*obs_slice)
        dim = obs_dim if self.obs_slice is None else len(range(obs_dim)[self.obs_slice])
        self.ae = StateAutoencoder(dim, hidden, latent).to(device)
        self.ae_optim = torch.optim.Adam(self.ae.parameters(), lr=lr)
        self.norm = RunningNorm(dim)
        self.err_mean = 1.0
        self.start_weight, self.end_weight = start_weight, end_weight
        self.decay_updates, self.clip = decay_updates, clip
        self.device = device
        self.n_updates = 0

    # --- delegate acting to the wrapped policy -------------------------------
    def train(self, mode: bool = True) -> "AutoencoderCuriosityPolicy":
        self.policy.train(mode)
        self.ae.train(mode)
        self.training = mode
        return self

    def forward(self, batch: Batch, state: Optional[Union[dict, Batch, np.ndarray]] = None,
                **kwargs: Any) -> Batch:
        return self.policy.forward(batch, state, **kwargs)

    def exploration_noise(self, act: Union[np.ndarray, Batch], batch: Batch):
        return self.policy.exploration_noise(act, batch)

    # --- curiosity ----------------------------------------------------------
    def weight(self) -> float:
        frac = min(1.0, self.n_updates / max(1, self.decay_updates))
        return self.start_weight + frac * (self.end_weight - self.start_weight)

    def _features(self, obs: np.ndarray) -> np.ndarray:
        obs = np.asarray(obs, dtype=np.float64)
        return obs if self.obs_slice is None else obs[:, self.obs_slice]

    def recon_error(self, obs: np.ndarray) -> torch.Tensor:
        x = torch.as_tensor(self.norm(self._features(obs)), dtype=torch.float32,
                            device=self.device)
        return ((self.ae(x) - x) ** 2).mean(dim=1)

    def novelty(self, obs: np.ndarray) -> np.ndarray:
        """Novelty bonus of each state (about 1 on average, 0 when fully adapted)."""
        with torch.no_grad():
            err = to_numpy(self.recon_error(obs))
        return np.clip(err / (self.err_mean + 1e-8), 0.0, self.clip)

    def process_fn(self, batch: Batch, buffer: ReplayBuffer, indices: np.ndarray) -> Batch:
        bonus = self.weight() * self.novelty(batch.obs_next)
        # tianshou's n-step return reads rewards straight from the buffer, so the
        # bonus is written there for this update and removed in post_process_fn.
        self._saved = (indices, buffer.rew[indices].copy())
        buffer.rew[indices] += bonus
        batch.policy = Batch(orig_rew=batch.rew.copy(), novelty=bonus)
        batch.rew = batch.rew + bonus
        return self.policy.process_fn(batch, buffer, indices)

    def post_process_fn(self, batch: Batch, buffer: ReplayBuffer, indices: np.ndarray) -> None:
        idx, orig = self._saved
        buffer.rew[idx] = orig
        self.policy.post_process_fn(batch, buffer, indices)
        batch.rew = batch.policy.orig_rew

    def learn(self, batch: Batch, **kwargs: Any) -> Dict[str, float]:
        res = self.policy.learn(batch, **kwargs)
        # Train the autoencoder on the states just visited: what it learns to
        # reconstruct stops being rewarding ("adapted"), pushing the robot onward.
        feats = self._features(batch.obs_next)
        self.norm.update(feats)
        err = self.recon_error(batch.obs_next)
        loss = err.mean()
        self.ae_optim.zero_grad()
        loss.backward()
        self.ae_optim.step()
        self.err_mean = 0.99 * self.err_mean + 0.01 * loss.item()
        self.n_updates += 1
        res.update({
            "loss/autoencoder": loss.item(),
            "curiosity/bonus": float(np.mean(batch.policy.novelty)),
            "curiosity/weight": self.weight(),
        })
        return res
