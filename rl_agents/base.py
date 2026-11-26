# ==========================================================
# rl_agents/base.py
# ----------------------------------------------------------
# Description:
#   Common interface and full-state checkpointing for all
#   agents.
#
#   Every agent registers
#     self.nets    : name -> nn.Module   (incl. target / EMA nets)
#     self.optims  : name -> Optimizer
#     self.params  : name -> nn.Parameter outside modules
#                    (e.g. log_alpha)
#     self.counters: name -> int/float scalars (update counts...)
#   and state_dict()/load_state_dict() save and restore ALL of
#   them. Parameters are restored IN PLACE (copy_), so
#   optimisers keep pointing at the same tensors. The first
#   submission replaced log_alpha with a freshly loaded tensor
#   on resume; its optimiser kept updating the old tensor and
#   the temperature froze. That cannot happen here.
#
#   Interface used by the training harness:
#     act(obs, deterministic) -> np.ndarray in [-1, 1]^act_dim
#     update(buffer)          -> dict of scalar metrics
#     on_policy               -> False (PPO overrides)
#     weights_state_dict()    -> networks only (evaluation snapshots)
# ==========================================================
import numpy as np
import torch


class BaseAgent:
    on_policy = False
    name = "base"

    def __init__(self, obs_dim, act_dim, device, cfg):
        self.obs_dim, self.act_dim = obs_dim, act_dim
        self.device = torch.device(device)
        self.cfg = dict(cfg)
        self.nets, self.optims, self.params, self.counters = {}, {}, {}, {"updates": 0}

    # ------------------------------------------------------
    def _t(self, x):
        return torch.as_tensor(np.asarray(x), dtype=torch.float32, device=self.device)

    def act(self, obs, deterministic=False):
        raise NotImplementedError

    def update(self, buffer):
        raise NotImplementedError

    # ------------------------------------------------------
    def state_dict(self):
        return {
            "nets": {k: v.state_dict() for k, v in self.nets.items()},
            "optims": {k: v.state_dict() for k, v in self.optims.items()},
            "params": {k: v.detach().cpu().clone() for k, v in self.params.items()},
            "counters": dict(self.counters),
            "cfg": dict(self.cfg),
        }

    def load_state_dict(self, sd):
        for k, v in sd["nets"].items():
            self.nets[k].load_state_dict(v)
        for k, v in sd["params"].items():
            with torch.no_grad():
                self.params[k].copy_(v.to(self.device))
        for k, v in sd["optims"].items():
            self.optims[k].load_state_dict(v)
        self.counters.update(sd["counters"])

    def weights_state_dict(self):
        return {k: v.state_dict() for k, v in self.nets.items()}

    def load_weights(self, sd):
        for k, v in sd.items():
            self.nets[k].load_state_dict(v)

    @staticmethod
    def _clip_step(opt, params, max_norm):
        if max_norm and max_norm > 0:
            torch.nn.utils.clip_grad_norm_(params, max_norm)
        opt.step()
