# ==========================================================
# rlcarla/core/route_planner.py
# ----------------------------------------------------------
# Description:
#   Route planning and route tracking for waypoint-based
#   navigation (revision R2).
#
#   * load_global_route_planner()
#       Imports CARLA's GlobalRoutePlanner robustly. The repo
#       has (or had) its own top-level `agents/` package,
#       which shadows CARLA's `agents` package; the loader
#       points the package path at CARLA's real directories
#       so the shadowing cannot break the import.
#
#   * RoutePlan
#       A dense route (default 1 m spacing) between a start
#       and a goal, traced with GlobalRoutePlanner. Stores
#       points, headings, cumulative arc length, CARLA
#       waypoints and the high-level command (RoadOption) of
#       every point.
#
#   * RouteTracker
#       Per-episode progress along a RoutePlan: arc-length
#       progress, signed lateral deviation, heading error,
#       next manoeuvre command and its distance, distance to
#       goal, ego-frame future waypoints, goal / off-route /
#       wrong-way detection. Pure numpy apart from reading
#       the ego transform, so it is unit-testable offline.
#
#   * Fixed evaluation routes (Town03 spawn-point indices),
#     identical to the first submission's R1/R2/R3:
#       R1 roundabout 123 -> 41, R2 curve 170 -> 45,
#       R3 straight 249 -> 21.
#
# CARLA 0.9.16 | Python 3.10
# ==========================================================
import math
import os
import sys
import types

import numpy as np

# ----------------------------------------------------------
# Fixed evaluation routes (spawn index -> destination index
# into carla_map.get_spawn_points(), Town03).
# ----------------------------------------------------------
EVAL_ROUTES = {
    "R1": {"name": "route_1_roundabout", "spawn": 123, "dest": 41},
    "R2": {"name": "route_2_curve",      "spawn": 170, "dest": 45},
    "R3": {"name": "route_3_straight",   "spawn": 249, "dest": 21},
    # signalised corridors (added in revision R2; R1-R3 contain no traffic
    # lights). Chosen from routes whose every stop line was matched:
    "R4": {"name": "route_4_signal_corridor", "spawn": 103, "dest": 217},   # 340 m, 4 lights
    "R5": {"name": "route_5_signal_corridor", "spawn": 136, "dest": 135},   # 382 m, 4 lights
}

# High-level command encoding used in the observation.
# Index into a 4-way one-hot: FOLLOW, LEFT, RIGHT, STRAIGHT.
CMD_FOLLOW, CMD_LEFT, CMD_RIGHT, CMD_STRAIGHT = 0, 1, 2, 3
N_COMMANDS = 4

# CARLA RoadOption integer values (agents.navigation.local_planner)
_RO_LEFT, _RO_RIGHT, _RO_STRAIGHT = 1, 2, 3
_RO_LANEFOLLOW, _RO_CHG_LEFT, _RO_CHG_RIGHT = 4, 5, 6


def road_option_to_cmd(ro_value):
    """Map a CARLA RoadOption value to the 4-way command."""
    if ro_value == _RO_LEFT:
        return CMD_LEFT
    if ro_value == _RO_RIGHT:
        return CMD_RIGHT
    if ro_value == _RO_STRAIGHT:
        return CMD_STRAIGHT
    # LANEFOLLOW, lane changes and VOID: the waypoints already
    # carry the lateral shift, so these are "follow".
    return CMD_FOLLOW


def wrap_deg(a):
    """Wrap an angle in degrees to [-180, 180)."""
    return (a + 180.0) % 360.0 - 180.0


# ==========================================================
# GlobalRoutePlanner loader
# ==========================================================
_GRP_CLASS = None


def _carla_pythonapi_dir():
    cands = [
        os.environ.get("CARLA_ROOT", ""),
        "~/Carla", "~/carla", "~/CARLA_0.9.16", "/opt/carla-simulator",
    ]
    for c in cands:
        if not c:
            continue
        p = os.path.join(os.path.expanduser(c), "PythonAPI", "carla")
        if os.path.isdir(os.path.join(p, "agents", "navigation")):
            return p
    return None


def load_global_route_planner():
    """Return CARLA's GlobalRoutePlanner class (cached)."""
    global _GRP_CLASS
    if _GRP_CLASS is not None:
        return _GRP_CLASS
    api = _carla_pythonapi_dir()
    if api is None:
        raise ImportError(
            "Cannot find CARLA PythonAPI/carla/agents/navigation. "
            "Set CARLA_ROOT to the CARLA install folder, e.g. "
            "export CARLA_ROOT=~/Carla")
    if api not in sys.path:
        sys.path.append(api)
    agents_root = os.path.join(api, "agents")
    nav_root = os.path.join(agents_root, "navigation")
    # Force `agents` / `agents.navigation` to resolve to CARLA's
    # files even if a local `agents/` package exists.
    pkg = types.ModuleType("agents")
    pkg.__path__ = [agents_root]
    sys.modules["agents"] = pkg
    nav = types.ModuleType("agents.navigation")
    nav.__path__ = [nav_root]
    sys.modules["agents.navigation"] = nav
    from agents.navigation.global_route_planner import GlobalRoutePlanner
    _GRP_CLASS = GlobalRoutePlanner
    return _GRP_CLASS


# ==========================================================
# RoutePlan
# ==========================================================
class RoutePlan:
    """Dense route between two locations."""

    def __init__(self, points, yaws, waypoints, commands, name=""):
        self.points = np.asarray(points, dtype=np.float64)      # (N,2)
        self.yaws = np.asarray(yaws, dtype=np.float64)          # (N,) deg
        self.waypoints = list(waypoints)                        # carla.Waypoint or None
        self.commands = np.asarray(commands, dtype=np.int64)    # (N,) CMD_*
        self.name = name
        seg = np.linalg.norm(np.diff(self.points, axis=0), axis=1)
        self.cum = np.concatenate([[0.0], np.cumsum(seg)])      # (N,)
        self.length = float(self.cum[-1])

    def __len__(self):
        return len(self.points)

    # ------------------------------------------------------
    @classmethod
    def from_trace(cls, trace, name=""):
        """Build from GlobalRoutePlanner.trace_route() output."""
        pts, yaws, wps, cmds = [], [], [], []
        last = None
        for wp, ro in trace:
            loc = wp.transform.location
            p = (loc.x, loc.y)
            # drop exact duplicates (GRP repeats junction points)
            if last is not None and math.hypot(p[0] - last[0], p[1] - last[1]) < 0.05:
                continue
            pts.append(p)
            yaws.append(wp.transform.rotation.yaw)
            wps.append(wp)
            cmds.append(road_option_to_cmd(int(getattr(ro, "value", ro))))
            last = p
        if len(pts) < 2:
            raise ValueError("Route has fewer than 2 distinct points.")
        return cls(pts, yaws, wps, cmds, name=name)


class RoutePlanner:
    """Wraps GlobalRoutePlanner for one map."""

    def __init__(self, carla_map, resolution=1.0):
        GRP = load_global_route_planner()
        self.map = carla_map
        self.resolution = resolution
        self.grp = GRP(carla_map, resolution)
        self.spawn_points = carla_map.get_spawn_points()

    def plan(self, start_loc, goal_loc, name=""):
        trace = self.grp.trace_route(start_loc, goal_loc)
        return RoutePlan.from_trace(trace, name=name)

    def plan_eval_route(self, key):
        """Plan one of EVAL_ROUTES ('R1'..'R5', Town03 spawn indices).
        Returns (RoutePlan, start carla.Transform)."""
        spec = EVAL_ROUTES[key]
        start = self.spawn_points[spec["spawn"]]
        goal = self.spawn_points[spec["dest"]]
        return self.plan(start.location, goal.location, name=key), start

    @staticmethod
    def start_offset(plan, start_tf):
        """Distance (m) from the start transform to the first route point."""
        loc = start_tf.location
        return float(np.hypot(plan.points[0][0] - loc.x, plan.points[0][1] - loc.y))

    def plan_random_route(self, rng, min_len=150.0, max_len=500.0,
                          tries=100, exclude_idx=(), max_start_offset=1.5):
        """Random start/goal pair whose route length lies in
        [min_len, max_len]. Returns (RoutePlan, start Transform).
        rng: numpy Generator (reproducible per seed)."""
        n = len(self.spawn_points)
        best = None
        for _ in range(tries):
            i, j = rng.integers(0, n, size=2)
            if i == j or i in exclude_idx:
                continue
            s, g = self.spawn_points[i], self.spawn_points[j]
            if s.location.distance(g.location) < 0.4 * min_len:
                continue
            try:
                plan = self.plan(s.location, g.location, name=f"rand_{i}_{j}")
            except Exception:
                continue
            # GlobalRoutePlanner sometimes starts the trace on a different
            # lane/road 10-20 m from the spawn point (seen for ~10% of
            # Town03 pairs). Such routes ended after 1 step as "off_route";
            # reject them.
            if self.start_offset(plan, s) > max_start_offset:
                continue
            if min_len <= plan.length <= max_len:
                return plan, s
            if best is None or abs(plan.length - min_len) < abs(best[0].length - min_len):
                best = (plan, s)
        if best is None:
            raise RuntimeError("Could not plan any random route.")
        return best


# ==========================================================
# RouteTracker
# ==========================================================
class RouteTracker:
    """Tracks the ego vehicle along a RoutePlan."""

    SEARCH_BACK = 5          # points searched behind current index
    SEARCH_AHEAD = 60        # points searched ahead (~60 m at 1 m)
    CMD_LOOKAHEAD = 30.0     # m: announce a manoeuvre this far ahead
    GOAL_RADIUS = 3.0        # m of arc length left = goal reached

    def __init__(self, plan=None):
        self.plan = None
        if plan is not None:
            self.reset(plan)

    def reset(self, plan, ego_xy=None):
        self.plan = plan
        self.idx = 0
        self.s = 0.0
        self.prev_s = 0.0
        self.lateral = 0.0
        self.heading_err = 0.0
        self.nearest_dist = 0.0
        if ego_xy is not None:
            # search only the start of the route: the ego is spawned at
            # the route start. A global search matched a later part of
            # routes that pass back near the start (free progress).
            self._locate(np.asarray(ego_xy, dtype=np.float64), start_search=True)
            self.prev_s = self.s

    # ------------------------------------------------------
    def _locate(self, e, global_search=False, start_search=False):
        P = self.plan.points
        n = len(P)
        if global_search:
            lo, hi = 0, n - 1
        elif start_search:
            lo, hi = 0, min(n - 1, self.SEARCH_AHEAD)
        else:
            lo = max(0, self.idx - self.SEARCH_BACK)
            hi = min(n - 1, self.idx + self.SEARCH_AHEAD)
        seg_a = P[lo:hi]
        seg_b = P[lo + 1:hi + 1]
        if len(seg_a) == 0:          # degenerate: at the last point
            seg_a, seg_b, lo = P[n - 2:n - 1], P[n - 1:n], n - 2
        d = seg_b - seg_a
        L2 = np.maximum((d * d).sum(1), 1e-9)
        t = np.clip(((e - seg_a) * d).sum(1) / L2, 0.0, 1.0)
        proj = seg_a + t[:, None] * d
        dist = np.linalg.norm(e - proj, axis=1)
        k = int(np.argmin(dist))
        i = lo + k
        self.idx = i
        seglen = math.sqrt(L2[k])
        self.s = float(self.plan.cum[i] + t[k] * seglen)
        self.nearest_dist = float(dist[k])
        # route heading of this segment, right-hand normal in
        # CARLA's frame matches the lane "right" vector
        # (cos(yaw+90), sin(yaw+90)) used elsewhere.
        hx, hy = d[k] / seglen
        rx, ry = -hy, hx
        self.lateral = float((e - proj[k]) @ np.array([rx, ry]))
        # Reference heading = CARLA lane heading of the nearest route
        # waypoint (interpolated along the segment). The segment
        # direction is only a fallback: GlobalRoutePlanner points jump
        # at junction entries, which made a segment-based heading noisy.
        if self.plan.waypoints and self.plan.waypoints[i] is not None:
            y0 = self.plan.yaws[i]
            y1 = self.plan.yaws[min(i + 1, n - 1)]
            self.route_yaw = y0 + t[k] * wrap_deg(y1 - y0)
        else:
            self.route_yaw = math.degrees(math.atan2(hy, hx))

    def update(self, ego_xy, ego_yaw_deg):
        """Advance the tracker. Returns progress delta (m)."""
        self.prev_s = self.s
        self._locate(np.asarray(ego_xy, dtype=np.float64))
        self.heading_err = wrap_deg(ego_yaw_deg - self.route_yaw)
        return self.s - self.prev_s

    # ------------------------------------------------------
    @property
    def completion(self):
        return float(np.clip(self.s / max(self.plan.length, 1e-6), 0.0, 1.0))

    @property
    def dist_to_goal(self):
        return max(self.plan.length - self.s, 0.0)

    @property
    def goal_reached(self):
        return self.dist_to_goal <= self.GOAL_RADIUS

    def next_command(self):
        """(command, distance_m) of the next non-FOLLOW manoeuvre
        within CMD_LOOKAHEAD; (CMD_FOLLOW, None) if none."""
        cum, cmds = self.plan.cum, self.plan.commands
        j = self.idx
        n = len(cmds)
        while j < n and cum[j] - self.s <= self.CMD_LOOKAHEAD:
            if cmds[j] != CMD_FOLLOW:
                return int(cmds[j]), max(float(cum[j] - self.s), 0.0)
            j += 1
        return CMD_FOLLOW, None

    def future_points_ego(self, ego_xy, ego_yaw_deg, n, spacing):
        """n route points every `spacing` m ahead of the current
        progress, in the ego frame (x forward, y right).
        Beyond the goal the last heading is extrapolated."""
        cum, P = self.plan.cum, self.plan.points
        targets = self.s + spacing * np.arange(1, n + 1)
        out = np.empty((n, 2))
        last_dir = P[-1] - P[-2]
        last_dir = last_dir / max(np.linalg.norm(last_dir), 1e-9)
        for k, st in enumerate(targets):
            if st >= cum[-1]:
                out[k] = P[-1] + last_dir * (st - cum[-1])
            else:
                j = int(np.searchsorted(cum, st, side="right")) - 1
                j = min(max(j, 0), len(P) - 2)
                seg = cum[j + 1] - cum[j]
                t = (st - cum[j]) / seg if seg > 1e-9 else 0.0
                out[k] = P[j] + t * (P[j + 1] - P[j])
        c, s = math.cos(math.radians(ego_yaw_deg)), math.sin(math.radians(ego_yaw_deg))
        d = out - np.asarray(ego_xy, dtype=np.float64)
        rel_x = c * d[:, 0] + s * d[:, 1]
        rel_y = -s * d[:, 0] + c * d[:, 1]
        return np.stack([rel_x, rel_y], axis=1)

    def in_junction(self):
        wp = self.plan.waypoints[self.idx] if self.plan.waypoints else None
        return bool(getattr(wp, "is_junction", False))
