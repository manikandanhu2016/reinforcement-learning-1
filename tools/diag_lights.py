# ==========================================================
# tools/diag_lights.py
# ----------------------------------------------------------
# Description:
#   Checks that every traffic light on a route is matched to
#   its stop line. For each route (training routes from a
#   seed, or the fixed routes R1-R3) it lists:
#     * the matched stop lines (route s, light id, and which
#       matcher found it: lane / geo / both);
#     * every junction the route enters that has a traffic
#       light within 40 m of the entry but NO matched stop line
#       in the 25 m before the entry  -> "<<< MISSED".
#   With --near X Y it also prints every light whose stop
#   waypoints lie within 40 m of (X, Y), with their lanes and
#   headings (to inspect a specific junction from the
#   dashboard's "pos").
#
#   Usage (CARLA running, nothing else training):
#     python tools/diag_lights.py --seed 99 --routes 60
#     python tools/diag_lights.py --eval
#     python tools/diag_lights.py --seed 99 --routes 0 --near -73.2 17.8
# ==========================================================
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rlcarla.envs.carla_env import CarlaEnv, EnvConfig  # noqa: E402


def junction_entries(plan):
    """route indices where the route enters a junction"""
    out, prev = [], False
    for i, wp in enumerate(plan.waypoints):
        j = bool(wp is not None and wp.is_junction)
        if j and not prev:
            out.append(i)
        prev = j
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=99)
    p.add_argument("--routes", type=int, default=60)
    p.add_argument("--eval", action="store_true")
    p.add_argument("--near", type=float, nargs=2, default=None)
    a = p.parse_args()

    env = CarlaEnv(EnvConfig())
    try:
        if a.near:
            x, y = a.near
            print(f"lights with stop waypoints within 40 m of ({x}, {y}):")
            for tl in env.world.get_actors().filter("traffic.traffic_light*"):
                for swp in tl.get_stop_waypoints():
                    l = swp.transform.location
                    d = np.hypot(l.x - x, l.y - y)
                    if d < 40:
                        print(f"  tl {tl.id:4d}  stop ({l.x:7.1f},{l.y:7.1f}) d={d:5.1f} "
                              f"road {swp.road_id} lane {swp.lane_id} yaw {swp.transform.rotation.yaw:6.1f}")
        keys = ["R1", "R2", "R3"] if a.eval else list(range(1, a.routes + 1))
        n_missed = n_entries = 0
        for k in keys:
            opts = {"traffic": "empty", "lights": "on"}
            if a.eval:
                opts["route"] = k
                seed = 0
            else:
                seed = int(a.seed * 1_000_003 + (k - 1)) % (2 ** 31)
            env.reset(seed=seed, options=opts)
            plan, tls = env._plan, env._tls
            info = sorted(tls.match_info)
            how = {}
            for _, _, h in info:
                how[h] = how.get(h, 0) + 1
            print(f"\n{plan.name:14s} len {plan.length:5.0f} m  stops {len(info)} {how}")
            for s_, tid, h in info:
                print(f"    s={s_:6.1f}  tl {tid:4d}  {h}")
            stop_s = np.array([s_ for s_, _, _ in info]) if info else np.array([])
            lights = [(tl, tl.get_location()) for tl in env.world.get_actors().filter("traffic.traffic_light*")]
            for i in junction_entries(plan):
                s_in = plan.cum[i]
                px, py = plan.points[i]
                near = [tl.id for tl, l in lights if np.hypot(l.x - px, l.y - py) < 40]
                if not near:
                    continue
                n_entries += 1
                ok = stop_s.size and np.any((stop_s <= s_in + 2) & (stop_s >= s_in - 25))
                if not ok:
                    n_missed += 1
                    print(f"    <<< MISSED: junction entry at s={s_in:6.1f} ({px:.1f},{py:.1f}), "
                          f"lights nearby {near}")
        print(f"\nsignalised junction entries: {n_entries}, without matched stop line: {n_missed}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
