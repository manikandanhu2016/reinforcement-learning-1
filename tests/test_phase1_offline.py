# ==========================================================
# tests/test_phase1_offline.py
# ----------------------------------------------------------
# Description:
#   Offline unit tests for the revision R2 environment pieces
#   that do not need a running simulator. A minimal stub of
#   the `carla` module is installed when the real one is not
#   importable, so these tests run on any machine.
#
#   Covers: RouteTracker (progress, lateral sign, heading,
#   commands, future points, goal), target_speed (lights,
#   lead vehicle, turns), compute_reward (groups, no
#   clipping, events), LiDAR histogram (ground and ego-body
#   filtering, binning), observation layout constants.
#
#   Run:  python -m pytest -q tests/test_phase1_offline.py
#     or: python tests/test_phase1_offline.py
# ==========================================================
import math
import os
import sys
import types

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    import carla  # noqa: F401
except ImportError:                       # minimal stub
    carla = types.ModuleType("carla")

    class _TLS:
        Red, Yellow, Green, Off, Unknown = range(5)

    class _LT:
        Driving = 1
    carla.TrafficLightState = _TLS
    carla.LaneType = _LT
    sys.modules["carla"] = carla

from rlcarla.core.route_planner import (CMD_FOLLOW, CMD_LEFT, RoutePlan,  # noqa: E402
                                        RouteTracker, road_option_to_cmd)
from rlcarla.core import obs_builder as ob  # noqa: E402
from rlcarla.sensors.lidar import LidarSensor  # noqa: E402
from rlcarla.utils.reward import compute_reward, target_speed, W  # noqa: E402


def _straight_then_left(n_straight=100, radius=10.0):
    """x-axis straight for n_straight m, then a 90 deg arc
    turning towards -y (a LEFT turn in CARLA's frame)."""
    pts = [(float(i), 0.0) for i in range(n_straight + 1)]
    cx, cy = float(n_straight), -radius
    for k in range(1, 16):
        th = math.pi / 2 - k * (math.pi / 2) / 15
        pts.append((cx + radius * math.cos(th), cy + radius * math.sin(th)))
    yaws = [0.0] * len(pts)
    cmds = [CMD_FOLLOW] * len(pts)
    for i in range(n_straight - 5, len(pts)):
        cmds[i] = CMD_LEFT
    return RoutePlan(pts, yaws, [None] * len(pts), cmds, name="test")


def test_route_tracker_progress_lateral_heading():
    plan = _straight_then_left()
    tr = RouteTracker()
    tr.reset(plan, (0.0, 0.0))
    ds = tr.update((10.0, 0.5), 0.0)
    assert abs(tr.s - 10.0) < 1e-6 and abs(ds - 10.0) < 1e-6
    # +y is to the RIGHT of +x travel in CARLA (left-handed)
    assert abs(tr.lateral - 0.5) < 1e-6
    tr.update((20.0, -0.7), 30.0)
    assert abs(tr.lateral + 0.7) < 1e-6
    assert abs(tr.heading_err - 30.0) < 1e-6


def test_route_tracker_commands_and_goal():
    plan = _straight_then_left()
    tr = RouteTracker(plan)
    tr.update((50.0, 0.0), 0.0)
    cmd, d = tr.next_command()
    assert cmd == CMD_FOLLOW and d is None          # turn is 45 m away (> 30 m)
    tr.update((80.0, 0.0), 0.0)
    cmd, d = tr.next_command()
    assert cmd == CMD_LEFT and abs(d - 15.0) < 1e-6
    end = plan.points[-1]
    tr.update((end[0], end[1]), -90.0)
    for _ in range(3):
        tr.update((end[0], end[1]), -90.0)
    assert tr.goal_reached and tr.completion > 0.99


def test_future_points_ego_frame():
    plan = _straight_then_left()
    tr = RouteTracker(plan)
    tr.update((10.0, 0.0), 0.0)
    pts = tr.future_points_ego((10.0, 0.0), 0.0, 17, 3.0)
    assert pts.shape == (17, 2)
    assert np.allclose(pts[:5, 0], [3, 6, 9, 12, 15]) and np.allclose(pts[:5, 1], 0)
    # facing +y (yaw 90): a point ahead on +x is to the LEFT (y<0)
    pts2 = tr.future_points_ego((10.0, 0.0), 90.0, 3, 3.0)
    assert np.allclose(pts2[:, 0], 0, atol=1e-9) and np.all(pts2[:, 1] < 0)


def test_road_option_mapping():
    assert road_option_to_cmd(1) == 1 and road_option_to_cmd(2) == 2
    assert road_option_to_cmd(3) == 3 and road_option_to_cmd(4) == 0
    assert road_option_to_cmd(5) == 0 and road_option_to_cmd(-1) == 0


def test_target_speed():
    assert abs(target_speed(30 / 3.6, False, None, None, None) - 30 / 3.6) < 1e-9
    assert target_speed(60 / 3.6, False, None, None, None) == 11.1   # 40 km/h cap
    assert target_speed(30 / 3.6, True, 2.0, None, None) == 0.0      # at the stop line
    v = target_speed(30 / 3.6, True, 12.0, None, None)               # braking profile
    assert abs(v - math.sqrt(2 * 2.5 * 10.0)) < 1e-9
    assert target_speed(30 / 3.6, False, None, 5.0, None) == 0.0     # car ahead
    assert target_speed(30 / 3.6, False, None, None, 10.0) == 5.5    # turn ahead
    assert target_speed(30 / 3.6, False, 10.0, None, None) > 8.0     # green: no effect


def test_reward_groups_and_events():
    lidar = np.ones(72, dtype=np.float32)
    r, t = compute_reward(0.4, 8.0, 8.0, 0.0, 0.0, [0.5, 0.0, 0.0], [0.5, 0.0, 0.0],
                          lidar, {})
    assert abs(t["progress"] - W["w1_progress"] * 0.4) < 1e-9 and t["speed"] == 0.0
    assert t["lane"] == 0 and t["comfort"] == 0 and t["interaction"] == 0 and t["event"] == 0
    assert abs(r - W["w1_progress"] * 0.4) < 1e-9
    r2, t2 = compute_reward(0.0, 0.0, 0.0, 0.0, 0.0, [0, 0, 1], [0, 0, 1], lidar, {})
    assert r2 == 0.0                              # waiting at a red light: neutral
    _, t2b = compute_reward(0.0, 0.0, 8.33, 0.0, 0.0, [0, 0, 1], [0, 0, 1], lidar, {})
    assert abs(t2b["speed"] + 0.5) < 1e-9         # standing when it should drive: penalised
    r3, t3 = compute_reward(0.4, 8.0, 8.0, 0.0, 0.0, [0.5, 0, 0], [0.5, 0, 0], lidar,
                            {"collision": True})
    assert abs(t3["event"] + W["w6_event"]) < 1e-9 and r3 < -9.0    # not clipped
    lid = lidar.copy()
    lid[0] = 0.15
    _, t4 = compute_reward(0, 0, 0, 0, 0, [0, 0, 0], [0, 0, 0], lid, {})
    assert abs(t4["interaction"] + 0.5) < 1e-6
    _, t5 = compute_reward(0, 0, 0, 0, 0, [0, 0, 0], [0, 0, 0], lidar, {"goal": True})
    assert abs(t5["event"] - W["w6_event"]) < 1e-9
    _, t6 = compute_reward(0, 0, 8.33, 0, 0, [0, 0, 0], [0, 0, 0], lidar, {"stuck": True})
    assert abs(t6["event"] + W["w6_event"]) < 1e-9      # stuck is a penalised event


def test_lidar_histogram_filters():
    pts = np.array([
        [10.0, 0.0, -1.79, 1.0],   # ground return ahead -> dropped
        [1.0, 0.2, -0.5, 1.0],     # ego body -> dropped
        [15.0, 0.0, -0.8, 1.0],    # obstacle ahead, 15 m
        [0.0, 6.0, 0.0, 1.0],      # obstacle to the right, 6 m (bin 18)
    ], dtype=np.float32)
    h = LidarSensor.histogram_from_points(pts)
    assert h.shape == (72,)
    assert abs(h[0] - 0.5) < 1e-6
    assert abs(h[18] - 0.2) < 1e-6
    assert np.sum(h < 1.0) == 2


def test_obs_layout():
    assert ob.SINGLE_OBS_DIM == 150 and ob.OBS_DIM == 600
    assert ob.SL_LIDAR == slice(24, 96) and ob.SL_WP.stop == 150
    x = np.arange(600, dtype=np.float32)
    assert ob.newest_frame(x)[0] == 450


if __name__ == "__main__":
    fns = [v for k, v in dict(globals()).items() if k.startswith("test_") and callable(v)]
    for f in fns:
        f()
        print(f"ok  {f.__name__}")
    print(f"{len(fns)} tests passed")
