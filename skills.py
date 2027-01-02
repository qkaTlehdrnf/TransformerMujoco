"""Skill discovery (DIAYN): discrete skills that the robot invents itself.

A discriminator q(z | s) learns to guess the skill number z from the state
the robot reaches. The policy, which sees z, is paid

    r_skill = weight * (log q(z | s') + log K)      (K = number of skills)

on top of the env reward. That is high only when s' gives away which skill is
running, so different z are pushed into states that are easy to tell apart:
different body shapes and different ways of moving. Nothing says what those
should be; with a movement reward in the env they become different ways to
travel (crawling, walking, rolling, ...), whatever the robot finds.

Works like curiosity.AutoencoderCuriosityPolicy: wraps an off-policy tianshou
policy (possibly the curiosity wrapper), writes the bonus into the sampled
rewards for one update and trains the discriminator on the sampled states, so
old transitions are always judged by the current discriminator.
"""
from typing import Any, Dict, Optional, Sequence

import numpy as np
import torch
from torch import nn

from tianshou.data import Batch, ReplayBuffer, to_numpy
from tianshou.policy import BasePolicy

from curiosity import RunningNorm


class SkillDiscriminatorPolicy(BasePolicy):
    def __init__(self, policy: BasePolicy, n_skills: int, feat_slice: Sequence[int],
                 weight: float = 1.0, hidden: int = 128, lr: float = 3e-4,
                 input_noise: float = 0.2,
                 clip: float = 2.0, device: str = "cpu", **kwargs: Any) -> None:
        super().__init__(action_space=policy.action_space, **kwargs)
        self.policy, self.n_skills = policy, n_skills
        if isinstance(feat_slice, (list, np.ndarray)):   # explicit feature indices
            self.feat, dim = np.asarray(feat_slice), len(feat_slice)
        else:                                           # (start, stop)
            self.feat, dim = slice(*feat_slice), feat_slice[1] - feat_slice[0]
        self.disc = nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(),
                                  nn.Linear(hidden, hidden), nn.ReLU(),
                                  nn.Linear(hidden, n_skills)).to(device)
        self.disc_optim = torch.optim.Adam(self.disc.parameters(), lr=lr)
        self.norm = RunningNorm(dim)
        self.weight, self.clip, self.device = weight, clip, device
        self.acc = 1.0 / n_skills
        self.input_noise = input_noise   # in std units: blurs single trajectories

    def train(self, mode: bool = True) -> "SkillDiscriminatorPolicy":
        self.policy.train(mode)
        self.disc.train(mode)
        self.training = mode
        return self

    def forward(self, batch: Batch, state: Optional[Any] = None, **kwargs: Any) -> Batch:
        return self.policy.forward(batch, state, **kwargs)

    def exploration_noise(self, act, batch: Batch):
        return self.policy.exploration_noise(act, batch)

    # ---------------------------------------------------------------- skills
    def _split(self, obs: np.ndarray):
        obs = np.asarray(obs, dtype=np.float64)
        return obs[:, self.feat], obs[:, -self.n_skills:].argmax(1)

    def logits(self, feats: np.ndarray) -> torch.Tensor:
        x = torch.as_tensor(self.norm(feats), dtype=torch.float32, device=self.device)
        return self.disc(x)

    def skill_reward(self, obs: np.ndarray) -> np.ndarray:
        feats, z = self._split(obs)
        with torch.no_grad():
            logp = torch.log_softmax(self.logits(feats), 1)[np.arange(len(z)), z]
        r = to_numpy(logp) + np.log(self.n_skills)
        return self.weight * np.clip(r, -self.clip * np.log(self.n_skills), np.log(self.n_skills))

    def predict(self, obs: np.ndarray) -> np.ndarray:
        feats, _ = self._split(obs)
        with torch.no_grad():
            return to_numpy(torch.softmax(self.logits(feats), 1))

    def process_fn(self, batch: Batch, buffer: ReplayBuffer, indices: np.ndarray) -> Batch:
        bonus = self.skill_reward(batch.obs_next)
        self._saved = (indices, buffer.rew[indices].copy())
        buffer.rew[indices] += bonus
        self._orig_rew = batch.rew.copy()
        self._bonus = bonus
        batch.rew = batch.rew + bonus
        return self.policy.process_fn(batch, buffer, indices)

    def post_process_fn(self, batch: Batch, buffer: ReplayBuffer, indices: np.ndarray) -> None:
        self.policy.post_process_fn(batch, buffer, indices)
        idx, orig = self._saved
        buffer.rew[idx] = orig
        batch.rew = self._orig_rew

    def learn(self, batch: Batch, **kwargs: Any) -> Dict[str, float]:
        res = self.policy.learn(batch, **kwargs)
        feats, z = self._split(batch.obs_next)
        self.norm.update(feats)
        noisy = self.norm(feats) + self.input_noise * np.random.randn(*feats.shape)
        logits = self.disc(torch.as_tensor(noisy, dtype=torch.float32, device=self.device))
        target = torch.as_tensor(z, device=self.device)
        loss = nn.functional.cross_entropy(logits, target)
        self.disc_optim.zero_grad()
        loss.backward()
        self.disc_optim.step()
        acc = float((logits.argmax(1) == target).float().mean())
        self.acc = 0.99 * self.acc + 0.01 * acc
        res.update({"loss/discriminator": loss.item(), "skill/accuracy": self.acc,
                    "skill/bonus": float(np.mean(self._bonus))})
        return res

    def extra_state(self) -> dict:
        return dict(disc=self.disc.state_dict(), mean=self.norm.mean, var=self.norm.var,
                    count=self.norm.count, acc=self.acc)

    def load_extra_state(self, s: dict) -> None:
        self.disc.load_state_dict(s["disc"])
        self.norm.mean, self.norm.var, self.norm.count, self.acc = s["mean"], s["var"], s["count"], s["acc"]


class SkillMetraPolicy(SkillDiscriminatorPolicy):
    """METRA (Park et al. 2024) with discrete skills: skills that reach *far-apart* states.

    A map phi(s) -> R^K is trained so that one step never moves it by more than 1
    (||phi(s') - phi(s)|| <= 1, enforced with a Lagrange multiplier), while
    (phi(s') - phi(s)) . z is as large as possible, z being the centred one-hot of the
    skill. The policy is paid that same projection, so each skill is pushed to keep
    moving phi in its own direction. Because a step is worth at most 1, phi measures
    how many steps apart states are: skills are rewarded for reaching states that
    take long to reach (e.g. getting the torso high, or travelling), not merely
    states that look different, which DIAYN settles for (it is happy once the skills
    differ in which side is up).
    """

    def __init__(self, policy: BasePolicy, n_skills: int, feat_slice: Sequence[int],
                 weight: float = 1.0, hidden: int = 128, lr: float = 1e-3, eps: float = 1e-3,
                 lam: float = 30.0, lam_lr: float = 1e-4, device: str = "cpu", **kwargs: Any) -> None:
        super().__init__(policy, n_skills, feat_slice, weight=weight, hidden=hidden, lr=lr,
                         input_noise=0.0, device=device, **kwargs)
        self.log_lam = torch.tensor(np.log(lam), dtype=torch.float32, requires_grad=True)
        self.lam_optim = torch.optim.Adam([self.log_lam], lr=lam_lr)
        self.eps = eps
        self.acc = 0.0   # here: mean projected step (phi' - phi) . z

    def _z(self, z: np.ndarray) -> torch.Tensor:
        v = np.eye(self.n_skills)[z] - 1.0 / self.n_skills
        return torch.as_tensor(v, dtype=torch.float32, device=self.device)

    def _step(self, obs, obs_next):
        f, z = self._split(obs)
        f2, _ = self._split(obs_next)
        d = self.logits(f2) - self.logits(f)
        return d, self._z(z)

    def skill_reward_pair(self, obs, obs_next) -> np.ndarray:
        with torch.no_grad():
            d, z = self._step(obs, obs_next)
            return self.weight * to_numpy((d * z).sum(1))

    def process_fn(self, batch: Batch, buffer: ReplayBuffer, indices: np.ndarray) -> Batch:
        bonus = self.skill_reward_pair(batch.obs, batch.obs_next)
        self._saved = (indices, buffer.rew[indices].copy())
        buffer.rew[indices] += bonus
        self._orig_rew = batch.rew.copy()
        self._bonus = bonus
        batch.rew = batch.rew + bonus
        return self.policy.process_fn(batch, buffer, indices)

    def learn(self, batch: Batch, **kwargs: Any) -> Dict[str, float]:
        res = self.policy.learn(batch, **kwargs)
        f, _ = self._split(batch.obs)
        f2, _ = self._split(batch.obs_next)
        self.norm.update(np.concatenate([f, f2]))
        d, z = self._step(batch.obs, batch.obs_next)
        gain = (d * z).sum(1)
        slack = torch.clamp(1.0 - (d ** 2).sum(1), max=self.eps)
        lam = self.log_lam.exp()
        loss = -(gain + lam.detach() * slack).mean()
        self.disc_optim.zero_grad()
        loss.backward()
        self.disc_optim.step()
        lam_loss = (self.log_lam.exp() * slack.detach()).mean()
        self.lam_optim.zero_grad()
        lam_loss.backward()
        self.lam_optim.step()
        self.acc = 0.99 * self.acc + 0.01 * float(gain.mean())
        res.update({"loss/phi": loss.item(), "skill/accuracy": self.acc,
                    "skill/lambda": float(lam), "skill/bonus": float(np.mean(self._bonus))})
        return res

    def extra_state(self) -> dict:
        s = super().extra_state()
        s["log_lam"] = float(self.log_lam)
        return s

    def load_extra_state(self, s: dict) -> None:
        super().load_extra_state(s)
        with torch.no_grad():
            self.log_lam.fill_(s.get("log_lam", float(self.log_lam)))
