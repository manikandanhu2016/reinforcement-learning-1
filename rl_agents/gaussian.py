# ==========================================================
# rl_agents/gaussian.py
# ----------------------------------------------------------
# Description:
#   Unimodal baselines sharing the TwinCritic:
#     * SAC (Haarnoja et al., 2018): tanh-Gaussian actor,
#       automatic entropy temperature (target = -act_dim),
#       log_alpha registered as a parameter (restored in place).
#     * TD3 (Fujimoto et al., 2018): deterministic actor,
#       target policy smoothing, delayed actor updates
#       (policy_freq), Gaussian exploration noise.
#   Both actors: 3 x 256 Mish MLP, same as the critic width.
# ==========================================================
import copy

import numpy as np
import torch
import torch.nn.functional as F

from rl_agents.base import BaseAgent
from rl_agents.nets import TwinCritic, mlp, soft_update

LOG_STD_MIN, LOG_STD_MAX = -5.0, 2.0

SAC_DEFAULTS = dict(gamma=0.99, tau=0.005, lr_actor=3e-4, lr_critic=3e-4, lr_alpha=3e-4,
                    batch_size=256, grad_clip=1.0, alpha_init=0.2, target_entropy=None,
                    reward_scale=1.0)
TD3_DEFAULTS = dict(gamma=0.99, tau=0.005, lr_actor=3e-4, lr_critic=3e-4, batch_size=256,
                    grad_clip=1.0, policy_freq=2, expl_noise=0.1, target_noise=0.2,
                    noise_clip=0.5, reward_scale=1.0)


class GaussianActor(torch.nn.Module):
    def __init__(self, obs_dim, act_dim):
        super().__init__()
        self.net = mlp(obs_dim, 2 * act_dim)

    def forward(self, s, deterministic=False):
        mu, log_std = self.net(s).chunk(2, dim=-1)
        log_std = log_std.clamp(LOG_STD_MIN, LOG_STD_MAX)
        if deterministic:
            return torch.tanh(mu), None
        std = log_std.exp()
        u = mu + std * torch.randn_like(mu)
        a = torch.tanh(u)
        logp = (-0.5 * ((u - mu) / std) ** 2 - log_std - 0.5 * np.log(2 * np.pi)).sum(-1, keepdim=True)
        logp = logp - torch.log(1 - a.pow(2) + 1e-6).sum(-1, keepdim=True)
        return a, logp


class SAC(BaseAgent):
    name = "sac"

    def __init__(self, obs_dim, act_dim, device, cfg=None):
        c = dict(SAC_DEFAULTS)
        c.update(cfg or {})
        if c["target_entropy"] is None:
            c["target_entropy"] = -float(act_dim)
        super().__init__(obs_dim, act_dim, device, c)
        self.actor = GaussianActor(obs_dim, act_dim).to(self.device)
        self.critic = TwinCritic(obs_dim, act_dim).to(self.device)
        self.critic_t = copy.deepcopy(self.critic).requires_grad_(False)
        self.log_alpha = torch.nn.Parameter(
            torch.tensor(np.log(c["alpha_init"]), dtype=torch.float32, device=self.device))
        self.nets = {"actor": self.actor, "critic": self.critic, "critic_t": self.critic_t}
        self.params = {"log_alpha": self.log_alpha}
        self.optims = {"actor": torch.optim.Adam(self.actor.parameters(), lr=c["lr_actor"]),
                       "critic": torch.optim.Adam(self.critic.parameters(), lr=c["lr_critic"]),
                       "alpha": torch.optim.Adam([self.log_alpha], lr=c["lr_alpha"])}

    @torch.no_grad()
    def act(self, obs, deterministic=False):
        a, _ = self.actor(self._t(obs).reshape(1, -1), deterministic)
        return a[0].cpu().numpy()

    def update(self, buffer):
        c = self.cfg
        s, a, r, s2, term = buffer.sample(c["batch_size"], self.device)
        alpha = self.log_alpha.exp().detach()
        with torch.no_grad():
            a2, logp2 = self.actor(s2)
            y = c["reward_scale"] * r + (1 - term) * c["gamma"] * (
                self.critic_t.q_min(s2, a2) - alpha * logp2)
        q1, q2 = self.critic(s, a)
        lc = F.mse_loss(q1, y) + F.mse_loss(q2, y)
        self.optims["critic"].zero_grad()
        lc.backward()
        self._clip_step(self.optims["critic"], self.critic.parameters(), c["grad_clip"])

        an, logp = self.actor(s)
        la = (alpha * logp - self.critic.q_min(s, an)).mean()
        self.optims["actor"].zero_grad()
        la.backward()
        self._clip_step(self.optims["actor"], self.actor.parameters(), c["grad_clip"])

        lt = -(self.log_alpha.exp() * (logp.detach() + c["target_entropy"])).mean()
        self.optims["alpha"].zero_grad()
        lt.backward()
        self.optims["alpha"].step()

        soft_update(self.critic_t, self.critic, c["tau"])
        self.counters["updates"] += 1
        return {"critic_loss": lc.item(), "actor_loss": la.item(), "q_mean": q1.mean().item(),
                "alpha": self.log_alpha.exp().item(), "entropy": -logp.mean().item()}


class TD3(BaseAgent):
    name = "td3"

    def __init__(self, obs_dim, act_dim, device, cfg=None):
        c = dict(TD3_DEFAULTS)
        c.update(cfg or {})
        super().__init__(obs_dim, act_dim, device, c)
        self.actor = torch.nn.Sequential(mlp(obs_dim, act_dim), torch.nn.Tanh()).to(self.device)
        self.actor_t = copy.deepcopy(self.actor).requires_grad_(False)
        self.critic = TwinCritic(obs_dim, act_dim).to(self.device)
        self.critic_t = copy.deepcopy(self.critic).requires_grad_(False)
        self.nets = {"actor": self.actor, "actor_t": self.actor_t,
                     "critic": self.critic, "critic_t": self.critic_t}
        self.optims = {"actor": torch.optim.Adam(self.actor.parameters(), lr=c["lr_actor"]),
                       "critic": torch.optim.Adam(self.critic.parameters(), lr=c["lr_critic"])}
        self._rng = np.random.default_rng()

    @torch.no_grad()
    def act(self, obs, deterministic=False):
        a = self.actor(self._t(obs).reshape(1, -1))[0].cpu().numpy()
        if not deterministic:
            a = a + self.cfg["expl_noise"] * self._rng.standard_normal(a.shape)
        return np.clip(a, -1.0, 1.0).astype(np.float32)

    def update(self, buffer):
        c = self.cfg
        s, a, r, s2, term = buffer.sample(c["batch_size"], self.device)
        with torch.no_grad():
            n = (torch.randn_like(a) * c["target_noise"]).clamp(-c["noise_clip"], c["noise_clip"])
            a2 = (self.actor_t(s2) + n).clamp(-1, 1)
            y = c["reward_scale"] * r + (1 - term) * c["gamma"] * self.critic_t.q_min(s2, a2)
        q1, q2 = self.critic(s, a)
        lc = F.mse_loss(q1, y) + F.mse_loss(q2, y)
        self.optims["critic"].zero_grad()
        lc.backward()
        self._clip_step(self.optims["critic"], self.critic.parameters(), c["grad_clip"])
        self.counters["updates"] += 1
        m = {"critic_loss": lc.item(), "q_mean": q1.mean().item()}
        if self.counters["updates"] % c["policy_freq"] == 0:
            la = -self.critic.q1(torch.cat([s, self.actor(s)], -1)).mean()
            self.optims["actor"].zero_grad()
            la.backward()
            self._clip_step(self.optims["actor"], self.actor.parameters(), c["grad_clip"])
            soft_update(self.actor_t, self.actor, c["tau"])
            soft_update(self.critic_t, self.critic, c["tau"])
            m["actor_loss"] = la.item()
        return m
