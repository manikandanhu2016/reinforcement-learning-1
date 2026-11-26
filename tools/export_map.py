# ==========================================================
# tools/export_map.py
# ----------------------------------------------------------
# Description:
#   Exports what the paper's path figures need from CARLA, so
#   the figures can be drawn offline without the simulator:
#     * lane centre lines of the map (one polyline per lane
#       segment of the road topology, 1 m spacing)
#     * traffic-light positions and their stop-line points
#     * the reference routes driven in evaluation:
#         Town03: R1-R5 (fixed spawn/destination pairs)
#         Town05: the 10 seeded random routes of the town05
#                 suite (2 traffic levels x 5 episodes), with
#                 the same seeds evaluate.py uses
#   Output: results/maps/<Town>.json (CARLA world coordinates,
#   metres; plot with the y axis inverted to match the CARLA
#   top view, as in the original figures).
#
#   Needs one CARLA server running (it switches maps itself).
#   Usage:
#     python tools/export_map.py                  (Town03 and Town05)
#     python tools/export_map.py --towns Town03 --port 2000
# ==========================================================
import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))

import carla  # noqa: E402
from rlcarla.core.route_planner import EVAL_ROUTES, RoutePlanner  # noqa: E402
from rlcarla.envs.carla_env import EnvConfig  # noqa: E402
from evaluate import EP_SEED_BASE  # noqa: E402


def lane_polylines(carla_map, step=1.0):
    lines = []
    for w0, w1 in carla_map.get_topology():
        end = w1.transform.location
        seg, w = [w0], w0
        while w.transform.location.distance(end) > step and len(seg) < 3000:
            nxt = w.next(step)
            if not nxt:
                break
            w = nxt[0]
            seg.append(w)
        seg.append(w1)
        lines.append([[round(p.transform.location.x, 2), round(p.transform.location.y, 2)] for p in seg])
    return lines


def lights(world):
    out = []
    for tl in world.get_actors().filter("traffic.traffic_light"):
        loc = tl.get_location()
        try:
            stops = [[round(w.transform.location.x, 2), round(w.transform.location.y, 2)]
                     for w in tl.get_stop_waypoints()]
        except Exception:
            stops = []
        out.append({"id": tl.id, "x": round(loc.x, 2), "y": round(loc.y, 2), "stops": stops})
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--towns", nargs="+", default=["Town03", "Town05"])
    p.add_argument("--host", default="localhost")
    p.add_argument("--port", type=int, default=2000)
    p.add_argument("--out", default="results/maps")
    a = p.parse_args()
    client = carla.Client(a.host, a.port)
    client.set_timeout(120.0)
    os.makedirs(a.out, exist_ok=True)
    cfg = EnvConfig()
    for town in a.towns:
        world = client.get_world()
        if world.get_map().name.split("/")[-1] != town:
            print(f"[map] loading {town} ...")
            world = client.load_world(town)
        cmap = world.get_map()
        planner = RoutePlanner(cmap, cfg.ROUTE_RESOLUTION)
        routes = {}
        if town == "Town03":
            for k in EVAL_ROUTES:
                plan, start = planner.plan_eval_route(k)
                routes[k] = np.round(plan.points, 2).tolist()
        elif town == "Town05":
            # same seeds as evaluate.py: condition index 0 = empty, 1 = medium
            for ci, traffic in enumerate(["empty", "medium"]):
                for e in range(5):
                    rng = np.random.default_rng(EP_SEED_BASE + 100 * ci + e)
                    plan, start = planner.plan_random_route(rng, cfg.ROUTE_MIN, cfg.ROUTE_MAX)
                    routes[f"T05_{traffic}_e{e}"] = np.round(plan.points, 2).tolist()
        data = {"town": town, "lanes": lane_polylines(cmap), "lights": lights(world), "routes": routes}
        path = os.path.join(a.out, f"{town}.json")
        with open(path, "w") as f:
            json.dump(data, f)
        print(f"[map] {town}: {len(data['lanes'])} lane segments, {len(data['lights'])} lights, "
              f"{len(routes)} routes -> {path}")


if __name__ == "__main__":
    main()
