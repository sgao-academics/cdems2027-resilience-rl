# -*- coding: utf-8 -*-
"""ppo.py — a compact PPO (continuous actions) for the resilience env."""
import os
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal

torch.set_num_threads(4)


class ActorCritic(nn.Module):
    def __init__(self, obs_dim=7, act_dim=2, hidden=64):
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, act_dim),
        )
        self.log_std = nn.Parameter(torch.zeros(act_dim) - 0.5)
        self.critic = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, 1),
        )

    def dist(self, obs):
        mu = self.actor(obs)
        std = torch.exp(self.log_std).clamp(1e-3, 2.0)
        return Normal(mu, std)

    def value(self, obs):
        return self.critic(obs).squeeze(-1)


def to_action(a_raw, qmax):
    """a_raw in [-1,1]^2  ->  (Q, alpha)"""
    a = np.clip(a_raw, -1.0, 1.0)
    Q = (a[0] + 1.0) * 0.5 * qmax
    alpha = (a[1] + 1.0) * 0.5
    return float(Q), float(alpha)


class PPOAgent:
    def __init__(self, obs_dim=7, act_dim=2, qmax=250.0, lr=3e-4, device="cpu", seed=0,
                 hidden=64, init_bias=None):
        torch.manual_seed(seed)
        self.net = ActorCritic(obs_dim, act_dim, hidden).to(device)
        if init_bias is not None:
            with torch.no_grad():
                last = self.net.actor[-1]
                last.weight.mul_(0.01)
                last.bias.copy_(torch.tensor(init_bias, dtype=torch.float32))
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr, eps=1e-5)
        self.qmax = qmax
        self.device = device

    def act(self, obs, deterministic=False):
        o = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            d = self.net.dist(o)
            a = d.mean if deterministic else d.sample()
            a = a.clamp(-1, 1).squeeze(0).cpu().numpy()
        return to_action(a, self.qmax), a

    def value(self, obs):
        o = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            return float(self.net.value(o).cpu().numpy()[0])

    def policy_action(self, obs, deterministic=True, qmax=None, nip=None):
        """Target-IP parameterisation (must match train_ppo)."""
        qmax = qmax or self.qmax
        if nip is None:
            from env import P
            nip = P.nip
        o = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            d = self.net.dist(o)
            a = (d.mean if deterministic else d.sample()).clamp(-1, 1).squeeze(0).cpu().numpy()
        ip_now = float(obs[7]) * nip
        tgt = (a[0] + 1.0) * 0.5 * 1300.0
        Q = float(np.clip(tgt - ip_now, 0.0, qmax))
        alpha = float((a[1] + 1.0) * 0.5)
        return Q, alpha
