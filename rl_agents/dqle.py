# ==========================================================
# rl_agents/dqle.py
# ----------------------------------------------------------
# Description:
#   DQL-E (ours) and Vanilla Diffusion-QL, online.
#
#   Shared machinery (both):
#     * diffusion actor (VP schedule, T steps) + EMA copy,
#       TwinCritic (shared class), clipped double-Q TD target
#       with the next action sampled from the EMA actor;
#     * actor loss  = L_BC + eta * L_Q, with
#       L_Q = -Q1(s, a_theta(s)) / mean|Q1|  (scale-free);
#     * eta ramps 0 -> eta_end over eta_ramp updates after
#       the critic pre-training phase;
#     * critic pre-training: the first `pretrain_updates`
#       updates train only the critic;
#     * action selection: K candidates from the actor, scored
#       by min-Q. Training: Boltzmann sampling over the scores
#       (temperature relative to the score spread). Evaluation:
#       argmax (greedy).
#
#   DQL-E additions (each can be switched off for ablations):
#     1. Q-selected distillation (distill=True): the BC target
#        is the highest-min-Q action among K_d actor samples
#        plus the replay action, instead of the raw replay
#        action. With no expert data, plain BC only imitates
#        the agent's own past behaviour; distilling the best
#        candidate turns the BC term into a policy-improvement
#        step.
#     2. Dispersion regulariser with automatic temperature
#        (use_alpha=True): D = mean per-dimension std of M
#        actor samples per state; actor loss -= alpha * D;
#        alpha is tuned so D tracks d_target:
#            L(alpha) = alpha * (D - d_target)
#        (alpha rises when D < d_target), with a hard floor
#        alpha >= alpha_min (entropy floor). log_alpha is a
#        registered parameter, restored in place on resume.
#
#   Vanilla DQL = distill False, use_alpha False.
#
#   Development-pilot changes (seed 99, disclosed): critic
#   pre-training 20k -> 5k updates (a long pre-training phase
#   evaluates the untrained actor's actions in the TD target);
#   dispersion target 0.25 -> 0.10 (0.25 kept steering noisy,
#   mean |d steer| 0.30 vs 0.11 for QVPO); Q-loss ramp 50k ->
#   15k updates (with 50k the Q term reached full weight only at
#   the end of a 100k-step pilot).
# ==========================================================
import copy

import numpy as np
import torch
import torch.nn.functional as F

from rl_agents.base import BaseAgent
from rl_agents.nets import Diffusion, TwinCritic, repeat_states, soft_update

DQLE_DEFAULTS = dict(
    gamma=0.99, tau=0.005, lr_actor=3e-4, lr_critic=3e-4, lr_alpha=3e-4,
    T=5, batch_size=256, grad_clip=1.0,
    eta_end=1.0, eta_ramp=15_000, pretrain_updates=5_000,
    ema_decay=0.995, ema_every=5, ema_start=1000,
    n_candidates=50, select_temp=0.25,
    distill=True, distill_k=8,
    use_alpha=True, alpha_init=0.1, alpha_min=0.02, d_target=0.10, disp_samples=4,
    reward_scale=1.0,
)


class DQLE(BaseAgent):
    name = "dqle"

    def __init__(self, obs_dim, act_dim, device, cfg=None):
        c = dict(DQLE_DEFAULTS)
        c.update(cfg or {})
        super().__init__(obs_dim, act_dim, device, c)
        self.actor = Diffusion(obs_dim, act_dim, c["T"]).to(self.device)
        self.actor_ema = copy.deepcopy(self.actor).requires_grad_(False)
        self.critic = TwinCritic(obs_dim, act_dim).to(self.device)
        self.critic_t = copy.deepcopy(self.critic).requires_grad_(False)
        self.nets = {"actor": self.actor, "actor_ema": self.actor_ema,
                     "critic": self.critic, "critic_t": self.critic_t}
        self.optims = {"actor": torch.optim.Adam(self.actor.parameters(), lr=c["lr_actor"]),
                       "critic": torch.optim.Adam(self.critic.parameters(), lr=c["lr_critic"])}
        if c["use_alpha"]:
            self.log_alpha = torch.nn.Parameter(
                torch.tensor(np.log(c["alpha_init"]), dtype=torch.float32, device=self.device))
            self.params["log_alpha"] = self.log_alpha
            self.optims["alpha"] = torch.optim.Adam([self.log_alpha], lr=c["lr_alpha"])
        self.counters.update({"actor_updates": 0})

    # ------------------------------------------------------
    @property
    def alpha(self):
        return self.log_alpha.exp().item() if self.cfg["use_alpha"] else 0.0

    def eta(self):
        k = self.counters["updates"] - self.cfg["pretrain_updates"]
        if k <= 0:
            return 0.0
        return self.cfg["eta_end"] * min(1.0, k / max(self.cfg["eta_ramp"], 1))

    @torch.no_grad()
    def act(self, obs, deterministic=False):
        K = self.cfg["n_candidates"]
        s = self._t(obs).reshape(1, -1)
        sk = repeat_states(s, K)
        cand = self.actor.sample(sk)                              # (K, A)
        if K == 1:
            return cand[0].cpu().numpy()
        q = self.critic.q_min(sk, cand).squeeze(-1)               # (K,)
        if deterministic:
            i = int(torch.argmax(q))
        else:
            z = (q - q.max()) / (self.cfg["select_temp"] * (q.std() + 1e-6))
            i = int(torch.multinomial(F.softmax(z, dim=0), 1))
        return cand[i].cpu().numpy()

    # ------------------------------------------------------
    def update(self, buffer):
        c = self.cfg
        s, a, r, s2, term = buffer.sample(c["batch_size"], self.device)
        m = {}

        # ---- critic ----
        with torch.no_grad():
            a2 = self.actor_ema.sample(s2)
            y = c["reward_scale"] * r + (1.0 - term) * c["gamma"] * self.critic_t.q_min(s2, a2)
        q1, q2 = self.critic(s, a)
        lc = F.mse_loss(q1, y) + F.mse_loss(q2, y)
        self.optims["critic"].zero_grad()
        lc.backward()
        self._clip_step(self.optims["critic"], self.critic.parameters(), c["grad_clip"])
        m["critic_loss"] = lc.item()
        m["q_mean"] = q1.mean().item()

        self.counters["updates"] += 1
        if self.counters["updates"] <= c["pretrain_updates"]:
            soft_update(self.critic_t, self.critic, c["tau"])
            return m

        # ---- actor ----
        B = s.shape[0]
        if c["distill"]:
            with torch.no_grad():
                Kd = c["distill_k"]
                cand = self.actor.sample(repeat_states(s, Kd)).view(B, Kd, -1)
                cand = torch.cat([cand, a.unsqueeze(1)], dim=1)          # + replay action
                qc = self.critic.q_min(repeat_states(s, Kd + 1),
                                       cand.reshape(B * (Kd + 1), -1)).view(B, Kd + 1)
                a_bc = cand[torch.arange(B), qc.argmax(1)]
                m["distill_replay_frac"] = float((qc.argmax(1) == Kd).float().mean())
        else:
            a_bc = a
        l_bc = self.actor.loss(a_bc, s)

        eta = self.eta()
        M = c["disp_samples"] if c["use_alpha"] else 1
        a_new = self.actor.sample(repeat_states(s, M)).view(B, M, -1)
        q_new = self.critic.q1(torch.cat([s, a_new[:, 0]], dim=-1))
        l_q = -q_new.mean() / q_new.abs().mean().detach().clamp(min=1e-6)
        loss = l_bc + eta * l_q
        if c["use_alpha"]:
            disp = a_new.std(dim=1).mean()
            loss = loss - self.log_alpha.exp().detach() * disp
        self.optims["actor"].zero_grad()
        loss.backward()
        self._clip_step(self.optims["actor"], self.actor.parameters(), c["grad_clip"])
        self.counters["actor_updates"] += 1

        if c["use_alpha"]:
            la = self.log_alpha.exp() * (disp.detach() - c["d_target"])
            self.optims["alpha"].zero_grad()
            la.backward()
            self.optims["alpha"].step()
            with torch.no_grad():
                self.log_alpha.clamp_(min=float(np.log(c["alpha_min"])))
            m["alpha"] = self.alpha
            m["dispersion"] = disp.item()

        soft_update(self.critic_t, self.critic, c["tau"])
        n = self.counters["actor_updates"]
        if n >= c["ema_start"] and n % c["ema_every"] == 0:
            soft_update(self.actor_ema, self.actor, 1.0 - c["ema_decay"])
        elif n < c["ema_start"]:
            self.actor_ema.load_state_dict(self.actor.state_dict())
        m.update({"bc_loss": l_bc.item(), "q_loss": l_q.item(), "eta": eta})
        return m


class VanillaDQL(DQLE):
    """Diffusion-QL (Wang et al., 2023) run online: plain BC on
    replay actions + eta * Q loss, no distillation, no alpha."""
    name = "dqlv"

    def __init__(self, obs_dim, act_dim, device, cfg=None):
        c = dict(cfg or {})
        c.update(distill=False, use_alpha=False)
        super().__init__(obs_dim, act_dim, device, c)
