# ==========================================================
# rl_agents/__init__.py
# ----------------------------------------------------------
# Description:
#   Agent registry for the revision R2 experiments. Renamed
#   from `agents/` so it no longer shadows CARLA's own
#   `agents` package (GlobalRoutePlanner).
#
#   Ablations of DQL-E are registered as separate names so
#   each gets its own run folder:
#     dqle_nodistill : no Q-selected distillation
#     dqle_noalpha   : no dispersion regulariser / alpha
#     dqle_greedy    : argmax selection during training too
#                      (select_temp -> 1e-3)
#     dqle_k1        : single candidate (no selection)
# ==========================================================
from rl_agents.diffusion_baselines import DACER, QVPO
from rl_agents.dqle import DQLE, VanillaDQL
from rl_agents.gaussian import SAC, TD3
from rl_agents.ppo import PPO

AGENTS = {"dqle": DQLE, "dqlv": VanillaDQL, "sac": SAC, "td3": TD3, "ppo": PPO,
          "dacer": DACER, "qvpo": QVPO}

ABLATIONS = {
    "dqle_nodistill": ("dqle", {"distill": False}),
    "dqle_noalpha": ("dqle", {"use_alpha": False}),
    "dqle_greedy": ("dqle", {"select_temp": 1e-3}),
    "dqle_k1": ("dqle", {"n_candidates": 1}),
}


def make_agent(name, obs_dim, act_dim, device, overrides=None):
    overrides = dict(overrides or {})
    if name in ABLATIONS:
        base, extra = ABLATIONS[name]
        cfg = dict(extra)
        cfg.update(overrides)
        agent = AGENTS[base](obs_dim, act_dim, device, cfg)
        agent.name = name
        return agent
    if name not in AGENTS:
        raise KeyError(f"unknown agent '{name}'. choices: {sorted(AGENTS) + sorted(ABLATIONS)}")
    return AGENTS[name](obs_dim, act_dim, device, overrides)
