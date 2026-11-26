# ==========================================================
# rlcarla/__init__.py
# ----------------------------------------------------------
# Description:
#   Registers the RLCarla environments with Gymnasium.
#   RLCarla-v1 : revision R2 route-following environment
#                (600-D observation). The time limit is handled
#                inside the environment (route-length based), so
#                no TimeLimit wrapper is added here.
# ==========================================================
from gymnasium.envs.registration import register

register(
    id="RLCarla-v1",
    entry_point="rlcarla.envs.carla_env:CarlaEnv",
)
