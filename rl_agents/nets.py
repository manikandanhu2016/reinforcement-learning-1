# ==========================================================
# rl_agents/nets.py
# ----------------------------------------------------------
# Description:
#   Shared network building blocks for every agent in the
#   revision R2 experiments, so all methods use the same
#   capacity:
#     * mlp()            : MLP with optional LayerNorm.
#     * TwinCritic       : two Q-networks (3 x 256, LayerNorm,
#                          Mish), used by ALL off-policy agents
#                          (DQL-E, Vanilla DQL, DACER, QVPO, SAC,
#                          TD3) for a fair comparison.
#     * Diffusion        : conditional DDPM policy with the
#                          variance-preserving (VP) beta schedule
#                          and epsilon prediction, as in
#                          Diffusion-QL (Wang et al., 2023;
#                          original code (c) 2022 Twitter, Inc and
#                          Zhendong Wang, Apache-2.0). Sampling
#                          keeps the autograd graph so policy
#                          gradients can flow through the reverse
#                          chain; wrap calls in torch.no_grad()
#                          when no gradient is needed.
#
#   Actions live in [-1, 1]^3 for every agent; the training
#   harness maps them to CARLA's throttle/steer/brake.
# ==========================================================
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def mlp(in_dim, out_dim, hidden=256, layers=3, act=nn.Mish, layer_norm=False):
    mods, d = [], in_dim
    for _ in range(layers):
        mods.append(nn.Linear(d, hidden))
        if layer_norm:
            mods.append(nn.LayerNorm(hidden))
        mods.append(act())
        d = hidden
    mods.append(nn.Linear(d, out_dim))
    return nn.Sequential(*mods)


class TwinCritic(nn.Module):
    """Q1, Q2 : (s, a) -> R. 3 x 256 hidden, LayerNorm, Mish."""

    def __init__(self, obs_dim, act_dim, hidden=256, layers=3):
        super().__init__()
        self.q1 = mlp(obs_dim + act_dim, 1, hidden, layers, layer_norm=True)
        self.q2 = mlp(obs_dim + act_dim, 1, hidden, layers, layer_norm=True)

    def forward(self, s, a):
        x = torch.cat([s, a], dim=-1)
        return self.q1(x), self.q2(x)

    def q_min(self, s, a):
        q1, q2 = self.forward(s, a)
        return torch.min(q1, q2)


def soft_update(target, source, tau):
    with torch.no_grad():
        for tp, p in zip(target.parameters(), source.parameters()):
            tp.data.mul_(1.0 - tau).add_(tau * p.data)


# ----------------------------------------------------------
# Diffusion policy
# ----------------------------------------------------------
class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        half = self.dim // 2
        f = math.log(10000) / (half - 1)
        f = torch.exp(torch.arange(half, device=t.device) * -f)
        e = t.float()[:, None] * f[None, :]
        return torch.cat([e.sin(), e.cos()], dim=-1)


class NoiseModel(nn.Module):
    """epsilon_theta(a_k, k, s): 3 x 256 Mish, time embedding 16."""

    def __init__(self, obs_dim, act_dim, hidden=256, t_dim=16):
        super().__init__()
        self.time_mlp = nn.Sequential(SinusoidalPosEmb(t_dim), nn.Linear(t_dim, t_dim * 2),
                                      nn.Mish(), nn.Linear(t_dim * 2, t_dim))
        self.net = mlp(obs_dim + act_dim + t_dim, act_dim, hidden, layers=3)

    def forward(self, x, t, s):
        return self.net(torch.cat([x, self.time_mlp(t), s], dim=-1))


def vp_beta_schedule(T):
    t = np.arange(1, T + 1)
    b_max, b_min = 10.0, 0.1
    alpha = np.exp(-b_min / T - 0.5 * (b_max - b_min) * (2 * t - 1) / T ** 2)
    return torch.tensor(1.0 - alpha, dtype=torch.float32)


class Diffusion(nn.Module):
    """Conditional DDPM over actions in [-1, 1]^act_dim."""

    def __init__(self, obs_dim, act_dim, n_timesteps=5, hidden=256):
        super().__init__()
        self.act_dim = act_dim
        self.T = int(n_timesteps)
        self.model = NoiseModel(obs_dim, act_dim, hidden)
        betas = vp_beta_schedule(self.T)
        alphas = 1.0 - betas
        acp = torch.cumprod(alphas, dim=0)
        acp_prev = torch.cat([torch.ones(1), acp[:-1]])
        self.register_buffer("sqrt_acp", acp.sqrt())
        self.register_buffer("sqrt_1macp", (1 - acp).sqrt())
        self.register_buffer("sqrt_recip_acp", (1.0 / acp).sqrt())
        self.register_buffer("sqrt_recipm1_acp", (1.0 / acp - 1).sqrt())
        post_var = betas * (1 - acp_prev) / (1 - acp)
        self.register_buffer("post_logvar", torch.log(post_var.clamp(min=1e-20)))
        self.register_buffer("post_c1", betas * acp_prev.sqrt() / (1 - acp))
        self.register_buffer("post_c2", (1 - acp_prev) * alphas.sqrt() / (1 - acp))

    @staticmethod
    def _x(v, t):
        return v[t].unsqueeze(-1)

    def sample(self, s):
        """One action per state row. Keeps the graph (no no_grad)."""
        B = s.shape[0]
        x = torch.randn(B, self.act_dim, device=s.device)
        for i in reversed(range(self.T)):
            t = torch.full((B,), i, device=s.device, dtype=torch.long)
            eps = self.model(x, t, s)
            x0 = (self._x(self.sqrt_recip_acp, t) * x
                  - self._x(self.sqrt_recipm1_acp, t) * eps).clamp(-1.0, 1.0)
            mean = self._x(self.post_c1, t) * x0 + self._x(self.post_c2, t) * x
            if i > 0:
                x = mean + (0.5 * self._x(self.post_logvar, t)).exp() * torch.randn_like(x)
            else:
                x = mean
        return x.clamp(-1.0, 1.0)

    def loss(self, a0, s, weights=None):
        """Epsilon-prediction loss; optional per-sample weights (B,)."""
        B = a0.shape[0]
        t = torch.randint(0, self.T, (B,), device=a0.device)
        noise = torch.randn_like(a0)
        xt = self._x(self.sqrt_acp, t) * a0 + self._x(self.sqrt_1macp, t) * noise
        per = F.mse_loss(self.model(xt, t, s), noise, reduction="none").mean(-1)
        if weights is None:
            return per.mean()
        return (per * weights).sum() / weights.sum().clamp(min=1e-6)


def repeat_states(s, k):
    """(B, D) -> (B*k, D), each row repeated k times consecutively."""
    return s.repeat_interleave(k, dim=0)
