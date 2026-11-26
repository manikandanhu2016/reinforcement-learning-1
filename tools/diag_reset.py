# ==========================================================
# tools/diag_reset.py
# ----------------------------------------------------------
# Description:
#   Diagnostic for episodes that end after 1 step with
#   "off_route" (seen in the smoke test). For a list of episode
#   seeds (computed exactly as train.py does) it resets the
#   environment, then applies a few braking steps and prints:
#     route name/length, distance from the spawn point to the
#     first route point, tracker nearest_dist / lateral / s /
#     index right after reset and after each step, and the
#     termination reason if the episode ends.
#   Rows where something looks wrong are marked with "<<<".
#
#   Usage (CARLA running):
#     python tools/diag_reset.py --seed 99 --episodes 40
#     python tools/diag_reset.py --seed 99 --only 4 --traffic light
#     python tools/diag_reset.py --eval        (fixed routes R1-R3)
# ==========================================================
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rlcarla.envs.carla_env import CarlaEnv, EnvConfig  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=99)
    p.add_argument("--episodes", type=int, default=40, help="episodes 1..N")
    p.add_argument("--only", type=int, nargs="*", default=None, help="specific episode numbers")
    p.add_argument("--traffic", default="empty")
    p.add_argument("--lights", default="off")
    p.add_argument("--steps", type=int, default=5)
    p.add_argument("--eval", action="store_true", help="check the fixed routes R1-R3 instead")
    a = p.parse_args()

    env = CarlaEnv(EnvConfig())
    eps = ["R1", "R2", "R3"] if a.eval else (a.only or list(range(1, a.episodes + 1)))
    bad = 0
    try:
        for k in eps:
            ep_seed = 0 if a.eval else int(a.seed * 1_000_003 + (k - 1)) % (2 ** 31)
            opts = {"traffic": a.traffic, "lights": a.lights}
            if a.eval:
                opts["route"] = k
            env.reset(seed=ep_seed, options=opts)
            plan, tr = env._plan, env._tracker
            loc = env.vehicle.get_transform().location
            sp = np.array([loc.x, loc.y])
            d0 = float(np.linalg.norm(plan.points[0] - sp))
            flag = d0 > 4.0 or tr.nearest_dist > 4.0 or tr.idx > 5
            print(f"ep{k!s:>3} {plan.name:14s} len={plan.length:6.1f} spawn->route0={d0:5.2f} "
                  f"reset: near={tr.nearest_dist:5.2f} lat={tr.lateral:6.2f} s={tr.s:6.1f} "
                  f"idx={tr.idx:4d}/{len(plan)} {'<<<' if flag else ''}")
            for t in range(a.steps):
                _, _, term, trunc, info = env.step(np.array([0.0, 0.0, 1.0], np.float32))
                loc = env.vehicle.get_transform().location
                f2 = tr.nearest_dist > 4.0 or term
                if f2 or flag:
                    print(f"      step{t + 1}: near={tr.nearest_dist:5.2f} lat={tr.lateral:6.2f} "
                          f"s={tr.s:6.1f} idx={tr.idx:4d} ego=({loc.x:.1f},{loc.y:.1f}) "
                          f"route[idx]=({plan.points[tr.idx][0]:.1f},{plan.points[tr.idx][1]:.1f})"
                          f"{' TERM ' + info['episode']['term_reason'] if term else ''}"
                          f"{' <<<' if f2 else ''}")
                if term or trunc:
                    bad += int(term)
                    break
    finally:
        env.close()
    print(f"\n{bad} episode(s) terminated while braking at the start")


if __name__ == "__main__":
    main()
