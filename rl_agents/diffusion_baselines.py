# ==========================================================
# rl_agents/diffusion_baselines.py
# ----------------------------------------------------------
# Description:
#   Recent online diffusion-policy baselines, re-implemented
#   on the shared Diffusion actor and TwinCritic so that only
#   the policy-improvement rule differs from DQL-E:
#
#   DACER (Wang et al., NeurIPS 2024, "Diffusion Actor-Critic
#   with Entropy Regulator"):
#     * actor loss = -min Q(s, a_theta(s)), gradient through
#       the full reverse chain (no BC term);
#     * policy entropy estimated every `ent_every` updates by
#       fitting a K-component diagonal Gaussian mixture to
#       `ent_samples` actor samples per state (small numpy EM)
#       and taking the Monte-Carlo entropy of that mixture;
#     * alpha updated at each estimate by the paper's rule
#       alpha <- alpha - lr_alpha * (H - target_entropy);
#     * hyper-parameters from the paper's Table 3 (alpha_0 0.27,
#       lambda 0.1, lr 1e-4, alpha lr 3e-2, entropy every 10k
#       updates, 200 samples, K = 3, reward scale 0.2), except
#       T = 5 diffusion steps (same for every diffusion method);
#     * exploration: a + noise_scale * alpha * N(0, I).
#     Deviation (disclosed): the original uses a distributional
#     critic (DSAC); here the shared clipped double-Q critic is
#     used for all methods.
#
#   QVPO (Ding et al., NeurIPS 2024, "Diffusion-based
#   Reinforcement Learning via Q-weighted Variational Policy
#   Optimization"):
#     * for each state draw N actor samples, score with min-Q,
#       weight w = max(Q - mean_N Q, 0) (advantage weights);
#     * actor loss = weighted diffusion loss on those samples
#       + ent_coef * diffusion loss on uniform random actions
#       (the paper's entropy regulariser);
#     * behaviour policy: argmax-Q over K samples (training
#       adds small Gaussian noise), evaluation: argmax.
# ==========================================================
import copy

import numpy as np
import torch
import torch.nn.functional as F

from rl_agents.base import BaseAgent
from rl_agents.nets import Diffusion, TwinCritic, repeat_states, soft_update

DACER_DEFAULTS = dict(  # values from the DACER paper (NeurIPS 2024), Table 3
    gamma=0.99, tau=0.005, lr_actor=1e-4, lr_critic=1e-4, lr_alpha=3e-2,
    T=5,                    # paper: 20; 5 for all diffusion methods here (disclosed)
    batch_size=256, grad_clip=1.0, alpha_init=0.27, alpha_max=10.0,
    target_entropy=None,    # -0.9 * dim(A)
    noise_scale=0.1,        # lambda
    ent_every=10_000, ent_states=64, ent_samples=200, gmm_k=3, policy_delay=2,
    reward_scale=0.2)
QVPO_DEFAULTS = dict(gamma=0.99, tau=0.005, lr_actor=3e-4, lr_critic=3e-4, T=5,
                     batch_size=256, grad_clip=1.0, n_train_samples=8, n_candidates=32,
                     ent_coef=0.05, expl_noise=0.05, reward_scale=1.0)


# ----------------------------------------------------------
def gmm_entropy(x, k=3, iters=30, n_mc=500, rng=None):
    """Fit a diagonal GMM to x (N, D) by EM; return its MC entropy."""
    rng = rng or np.random.default_rng(0)
    N, D = x.shape
    mu = x[rng.choice(N, k, replace=False)]
    var = np.tile(x.var(0) + 1e-4, (k, 1))
    pi = np.full(k, 1.0 / k)

    def log_comp(z):
        return (-0.5 * (((z[:, None, :] - mu[None]) ** 2) / var[None]
                        + np.log(2 * np.pi * var[None])).sum(-1) + np.log(pi[None] + 1e-12))

    for _ in range(iters):
        lc = log_comp(x)
        lse = np.logaddexp.reduce(lc, axis=1, keepdims=True)
        r = np.exp(lc - lse)
        nk = r.sum(0) + 1e-8
        pi = nk / N
        mu = (r.T @ x) / nk[:, None]
        var = (r.T @ (x ** 2)) / nk[:, None] - mu ** 2 + 1e-4
    comp = rng.choice(k, size=n_mc, p=pi / pi.sum())
    z = mu[comp] + np.sqrt(var[comp]) * rng.standard_normal((n_mc, D))
    return float(-np.logaddexp.reduce(log_comp(z), axis=1).mean())


class DACER(BaseAgent):
    name = "dacer"

    def __init__(self, obs_dim, act_dim, device, cfg=None):
        c = dict(DACER_DEFAULTS)
        c.update(cfg or {})
        if c["target_entropy"] is None:
            c["target_entropy"] = -0.9 * float(act_dim)
        super().__init__(obs_dim, act_dim, device, c)
        self.actor = Diffusion(obs_dim, act_dim, c["T"]).to(self.device)
        self.actor_t = copy.deepcopy(self.actor).requires_grad_(False)
        self.critic = TwinCritic(obs_dim, act_dim).to(self.device)
        self.critic_t = copy.deepcopy(self.critic).requires_grad_(False)
        # alpha is a plain parameter updated by the paper's rule
        #   alpha <- alpha - lr_alpha * (H_est - H_target)
        # once per entropy estimate (every ent_every updates)
        self.alpha_p = torch.nn.Parameter(
            torch.tensor(float(c["alpha_init"]), dtype=torch.float32, device=self.device),
            requires_grad=False)
        self.nets = {"actor": self.actor, "actor_t": self.actor_t,
                     "critic": self.critic, "critic_t": self.critic_t}
        self.params = {"alpha": self.alpha_p}
        self.optims = {"actor": torch.optim.Adam(self.actor.parameters(), lr=c["lr_actor"]),
                       "critic": torch.optim.Adam(self.critic.parameters(), lr=c["lr_critic"])}
        self.counters.update({"entropy": float("nan")})
        self._rng = np.random.default_rng()

    @property
    def alpha(self):
        return float(self.alpha_p)

    @torch.no_grad()
    def act(self, obs, deterministic=False):
        a = self.actor.sample(self._t(obs).reshape(1, -1))[0].cpu().numpy()
        if not deterministic:
            a = a + self.cfg["noise_scale"] * self.alpha * self._rng.standard_normal(a.shape)
        return np.clip(a, -1.0, 1.0).astype(np.float32)

    @torch.no_grad()
    def _estimate_entropy(self, s):
        c = self.cfg
        s = s[: c["ent_states"]]
        a = self.actor.sample(repeat_states(s, c["ent_samples"])).view(s.shape[0], c["ent_samples"], -1)
        a = a.cpu().numpy().astype(np.float64)
        return float(np.mean([gmm_entropy(a[i], c["gmm_k"], rng=self._rng) for i in range(a.shape[0])]))

    def update(self, buffer):
        c = self.cfg
        s, a, r, s2, term = buffer.sample(c["batch_size"], self.device)
        with torch.no_grad():
            a2 = self.actor_t.sample(s2)
            y = c["reward_scale"] * r + (1 - term) * c["gamma"] * self.critic_t.q_min(s2, a2)
        q1, q2 = self.critic(s, a)
        lc = F.mse_loss(q1, y) + F.mse_loss(q2, y)
        self.optims["critic"].zero_grad()
        lc.backward()
        self._clip_step(self.optims["critic"], self.critic.parameters(), c["grad_clip"])
        self.counters["updates"] += 1
        m = {"critic_loss": lc.item(), "q_mean": q1.mean().item(), "alpha": self.alpha}

        if self.counters["updates"] % c["policy_delay"] == 0:
            la = -self.critic.q_min(s, self.actor.sample(s)).mean()
            self.optims["actor"].zero_grad()
            la.backward()
            self._clip_step(self.optims["actor"], self.actor.parameters(), c["grad_clip"])
            soft_update(self.actor_t, self.actor, c["tau"])
            m["actor_loss"] = la.item()
        soft_update(self.critic_t, self.critic, c["tau"])

        # entropy is estimated every ent_every updates (GMM fit) and alpha
        # follows the paper's update rule at the same moments
        if self.counters["updates"] % c["ent_every"] == 0:
            H = self._estimate_entropy(s)
            self.counters["entropy"] = H
            with torch.no_grad():
                self.alpha_p.sub_(c["lr_alpha"] * (H - c["target_entropy"]))
                self.alpha_p.clamp_(0.0, c["alpha_max"])
            m["entropy"] = H
        return m


class QVPO(BaseAgent):
    name = "qvpo"

    def __init__(self, obs_dim, act_dim, device, cfg=None):
        c = dict(QVPO_DEFAULTS)
        c.update(cfg or {})
        super().__init__(obs_dim, act_dim, device, c)
        self.actor = Diffusion(obs_dim, act_dim, c["T"]).to(self.device)
        self.actor_t = copy.deepcopy(self.actor).requires_grad_(False)
        self.critic = TwinCritic(obs_dim, act_dim).to(self.device)
        self.critic_t = copy.deepcopy(self.critic).requires_grad_(False)
        self.nets = {"actor": self.actor, "actor_t": self.actor_t,
                     "critic": self.critic, "critic_t": self.critic_t}
        self.optims = {"actor": torch.optim.Adam(self.actor.parameters(), lr=c["lr_actor"]),
                       "critic": torch.optim.Adam(self.critic.parameters(), lr=c["lr_critic"])}
        self._rng = np.random.default_rng()

    @torch.no_grad()
    def _best_of(self, s, K, net):
        B = s.shape[0]
        sk = repeat_states(s, K)
        cand = net.sample(sk)
        q = self.critic_t.q_min(sk, cand).view(B, K)
        return cand.view(B, K, -1)[torch.arange(B), q.argmax(1)]

    @torch.no_grad()
    def act(self, obs, deterministic=False):
        a = self._best_of(self._t(obs).reshape(1, -1), self.cfg["n_candidates"], self.actor)[0]
        a = a.cpu().numpy()
        if not deterministic:
            a = a + self.cfg["expl_noise"] * self._rng.standard_normal(a.shape)
        return np.clip(a, -1.0, 1.0).astype(np.float32)

    def update(self, buffer):
        c = self.cfg
        s, a, r, s2, term = buffer.sample(c["batch_size"], self.device)
        with torch.no_grad():
            a2 = self._best_of(s2, 4, self.actor_t)
            y = c["reward_scale"] * r + (1 - term) * c["gamma"] * self.critic_t.q_min(s2, a2)
        q1, q2 = self.critic(s, a)
        lc = F.mse_loss(q1, y) + F.mse_loss(q2, y)
        self.optims["critic"].zero_grad()
        lc.backward()
        self._clip_step(self.optims["critic"], self.critic.parameters(), c["grad_clip"])

        B, N = s.shape[0], c["n_train_samples"]
        with torch.no_grad():
            sn = repeat_states(s, N)
            an = self.actor.sample(sn)
            q = self.critic.q_min(sn, an).view(B, N)
            w = (q - q.mean(1, keepdim=True)).clamp(min=0)
            w = (w / (w.mean() + 1e-6)).view(-1)
            au = torch.rand(B, self.act_dim, device=self.device) * 2 - 1
        la = self.actor.loss(an, sn, w) + c["ent_coef"] * self.actor.loss(au, s)
        self.optims["actor"].zero_grad()
        la.backward()
        self._clip_step(self.optims["actor"], self.actor.parameters(), c["grad_clip"])
        soft_update(self.critic_t, self.critic, c["tau"])
        soft_update(self.actor_t, self.actor, c["tau"])
        self.counters["updates"] += 1
        return {"critic_loss": lc.item(), "actor_loss": la.item(), "q_mean": q1.mean().item(),
                "w_nonzero": float((w > 0).float().mean())}
