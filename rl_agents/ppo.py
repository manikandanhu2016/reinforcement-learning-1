# ==========================================================
# rl_agents/ppo.py
# ----------------------------------------------------------
# Description:
#   PPO (Schulman et al., 2017), clipped objective, GAE.
#   * Gaussian policy with state-independent log-std; the
#     unclipped sample is stored for the likelihood ratio and
#     the clipped one is sent to the environment.
#   * Separate value network (3 x 256 Mish).
#   * Time-limit truncation bootstraps with V(s_{t+1}); true
#     termination does not.
#   * The partially filled rollout is part of state_dict(), so
#     a stop/resume mid-rollout loses nothing.
#
#   Harness interface (on_policy = True):
#     act_train(obs) -> (env_action, store_info)
#     observe(obs, raw_action, info, r, next_obs, term, trunc)
#     ready() -> rollout full ; update() -> metrics
# ==========================================================
import numpy as np
import torch

from rl_agents.base import BaseAgent
from rl_agents.nets import mlp

PPO_DEFAULTS = dict(gamma=0.99, lam=0.95, lr=3e-4, rollout=2048, epochs=10, minibatch=64,
                    clip=0.2, ent_coef=0.0, vf_coef=0.5, grad_clip=0.5, log_std_init=-0.5,
                    reward_scale=1.0)


class PPO(BaseAgent):
    name = "ppo"
    on_policy = True

    def __init__(self, obs_dim, act_dim, device, cfg=None):
        c = dict(PPO_DEFAULTS)
        c.update(cfg or {})
        super().__init__(obs_dim, act_dim, device, c)
        self.pi = mlp(obs_dim, act_dim).to(self.device)
        self.vf = mlp(obs_dim, 1).to(self.device)
        self.log_std = torch.nn.Parameter(torch.full((act_dim,), c["log_std_init"], device=self.device))
        self.nets = {"pi": self.pi, "vf": self.vf}
        self.params = {"log_std": self.log_std}
        self.optims = {"opt": torch.optim.Adam(list(self.pi.parameters()) + list(self.vf.parameters())
                                               + [self.log_std], lr=c["lr"])}
        self._reset_rollout()

    def _reset_rollout(self):
        self.ro = {k: [] for k in ("obs", "act", "logp", "val", "rew", "term", "trunc", "next_val")}

    def _dist(self, s):
        return torch.distributions.Normal(self.pi(s), self.log_std.exp())

    @torch.no_grad()
    def act(self, obs, deterministic=False):
        s = self._t(obs).reshape(1, -1)
        a = self.pi(s) if deterministic else self._dist(s).sample()
        return np.clip(a[0].cpu().numpy(), -1, 1).astype(np.float32)

    @torch.no_grad()
    def act_train(self, obs):
        s = self._t(obs).reshape(1, -1)
        d = self._dist(s)
        a = d.sample()
        info = {"raw": a[0].cpu().numpy(), "logp": float(d.log_prob(a).sum()),
                "val": float(self.vf(s))}
        return np.clip(info["raw"], -1, 1).astype(np.float32), info

    @torch.no_grad()
    def observe(self, obs, info, r, next_obs, term, trunc):
        ro = self.ro
        ro["obs"].append(np.asarray(obs, np.float32))
        ro["act"].append(info["raw"])
        ro["logp"].append(info["logp"])
        ro["val"].append(info["val"])
        ro["rew"].append(float(r) * self.cfg["reward_scale"])
        ro["term"].append(float(term))
        ro["trunc"].append(float(trunc))
        # value of next state, used at truncations and at rollout end
        ro["next_val"].append(float(self.vf(self._t(next_obs).reshape(1, -1))))

    def ready(self):
        return len(self.ro["rew"]) >= self.cfg["rollout"]

    def update(self, buffer=None):
        c, ro = self.cfg, self.ro
        n = len(ro["rew"])
        rew, val = np.array(ro["rew"]), np.array(ro["val"])
        term, trunc, nv = np.array(ro["term"]), np.array(ro["trunc"]), np.array(ro["next_val"])
        adv = np.zeros(n, np.float32)
        last = 0.0
        for t in reversed(range(n)):
            end = term[t] or trunc[t] or t == n - 1
            boot = 0.0 if term[t] else nv[t]
            nxt_val = boot if end else val[t + 1]
            delta = rew[t] + c["gamma"] * nxt_val - val[t]
            last = delta + (0.0 if end else c["gamma"] * c["lam"] * last)
            adv[t] = last
        ret = adv + val
        S = self._t(np.stack(ro["obs"]))
        A = self._t(np.stack(ro["act"]))
        LP = self._t(np.array(ro["logp"]))
        ADV = self._t(adv)
        ADV = (ADV - ADV.mean()) / (ADV.std() + 1e-8)
        RET = self._t(ret)
        m = {}
        for _ in range(c["epochs"]):
            perm = torch.randperm(n, device=self.device)
            for i in range(0, n, c["minibatch"]):
                b = perm[i:i + c["minibatch"]]
                d = self._dist(S[b])
                lp = d.log_prob(A[b]).sum(-1)
                ratio = (lp - LP[b]).exp()
                lpi = -torch.min(ratio * ADV[b],
                                 ratio.clamp(1 - c["clip"], 1 + c["clip"]) * ADV[b]).mean()
                lv = (self.vf(S[b]).squeeze(-1) - RET[b]).pow(2).mean()
                ent = d.entropy().sum(-1).mean()
                loss = lpi + c["vf_coef"] * lv - c["ent_coef"] * ent
                self.optims["opt"].zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(list(self.pi.parameters()) + list(self.vf.parameters())
                                               + [self.log_std], c["grad_clip"])
                self.optims["opt"].step()
        self.counters["updates"] += 1
        self._reset_rollout()
        m.update({"policy_loss": lpi.item(), "value_loss": lv.item(), "entropy": ent.item(),
                  "std": self.log_std.exp().mean().item()})
        return m

    def state_dict(self):
        sd = super().state_dict()
        sd["rollout"] = {k: list(v) for k, v in self.ro.items()}
        return sd

    def load_state_dict(self, sd):
        super().load_state_dict(sd)
        self._reset_rollout()
        for k, v in sd.get("rollout", {}).items():
            self.ro[k] = list(v)
