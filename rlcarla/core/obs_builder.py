# ==========================================================
# rlcarla/core/obs_builder.py
# ----------------------------------------------------------
# Description:
#   Observation vector for revision R2 (route-conditioned).
#
#   Per frame: 150 values, all normalised to about [-1, 1].
#   Four frames are stacked oldest -> newest: 4 x 150 = 600.
#
#   Block            idx (per frame)  size  content
#   ---------------  ---------------  ----  -----------------------------------
#   ego              0   - 8            9   speed, v_long, v_lat, yaw rate,
#                                           applied steer/throttle/brake,
#                                           a_long, a_lat
#   route/lane       9   - 12           4   lateral deviation from route,
#                                           heading error to route, lane width,
#                                           in-junction flag
#   navigation       13  - 18           6   next command one-hot
#                                           [follow, left, right, straight],
#                                           distance to that manoeuvre,
#                                           distance to goal
#   traffic          19  - 23           5   light ahead one-hot [red, yellow,
#                                           green] (all 0 = none), distance to
#                                           its stop line, speed limit
#   lidar            24  - 95          72   ground-filtered polar histogram
#   nearby actors    96  - 115         20   4 closest vehicles/walkers x
#                                           (rel_x, rel_y, rel_vx, rel_vy, dist)
#   route waypoints  116 - 149         34   17 route points every 3 m (ego frame)
#
#   Changes from the first submission (141 x 4 = 564):
#     - waypoints come from the PLANNED ROUTE, not from the
#       first map branch at each junction (the agent is now
#       told where to go);
#     - lane offset / heading are measured to the route;
#     - navigation command and distance-to-goal added;
#     - traffic block carries red/yellow/green and the stop-
#       line distance instead of a single is_red bit;
#     - walkers are included in the nearby-actor block;
#     - LiDAR is ground-filtered and frame-synchronous.
#
# CARLA 0.9.16 | Python 3.10
# ==========================================================
import math
from collections import deque

import carla
import numpy as np

from rlcarla.core.route_planner import N_COMMANDS, wrap_deg
from rlcarla.core.traffic_lights import TL_RED, TL_YELLOW, TL_GREEN

# ---- dimensions ------------------------------------------------
N_EGO, N_LANE, N_NAV, N_TL, N_LIDAR = 9, 4, 6, 5, 72
N_NEARBY, NEARBY_FEATS = 4, 5
N_WAYPOINTS, WP_SPACING = 17, 3.0

SINGLE_OBS_DIM = (N_EGO + N_LANE + N_NAV + N_TL + N_LIDAR
                  + N_NEARBY * NEARBY_FEATS + N_WAYPOINTS * 2)   # 150
N_STACK = 4
OBS_DIM = SINGLE_OBS_DIM * N_STACK                                 # 600

# block slices within ONE frame
SL_EGO = slice(0, 9)
SL_LANE = slice(9, 13)
SL_NAV = slice(13, 19)
SL_TL = slice(19, 24)
SL_LIDAR = slice(24, 96)
SL_NEARBY = slice(96, 116)
SL_WP = slice(116, 150)
assert SL_WP.stop == SINGLE_OBS_DIM


def newest_frame(stacked_obs):
    """The most recent frame of a stacked observation."""
    return stacked_obs[-SINGLE_OBS_DIM:]


# ---- normalisation constants ------------------------------------
MAX_SPEED = 15.0
MAX_ACCEL = 5.0
MAX_YAW_RATE = 90.0
MAX_LATERAL = 3.0
MAX_LANE_WIDTH = 5.0
MAX_CMD_DIST = 30.0
MAX_GOAL_DIST = 500.0
MAX_STOP_DIST = 50.0
MAX_SPEED_LIMIT = 20.0
MAX_REL_POS = 50.0
MAX_REL_VEL = 15.0
MAX_WP_DIST = 50.0


def _n(v, m):
    return float(np.clip(v / m, -1.0, 1.0))


class FrameStack:
    """Rolling buffer of N_STACK frames, oldest first."""

    def __init__(self, n_stack=N_STACK, obs_dim=SINGLE_OBS_DIM):
        self.n_stack = n_stack
        self.obs_dim = obs_dim
        self._frames = deque(maxlen=n_stack)

    def reset(self, first_obs):
        self._frames.clear()
        for _ in range(self.n_stack):
            self._frames.append(first_obs.copy())
        return self._get()

    def step(self, obs):
        self._frames.append(obs.copy())
        return self._get()

    def _get(self):
        return np.concatenate(list(self._frames), axis=0).astype(np.float32)


class ObservationBuilder:
    """Builds one 150-D frame."""

    def __init__(self, dt=0.05):
        self._dt = dt
        self._prev_vel = None
        self._prev_yaw = 0.0

    def reset(self, vehicle):
        self._prev_vel = vehicle.get_velocity()
        self._prev_yaw = vehicle.get_transform().rotation.yaw

    def build(self, vehicle, carla_map, lidar_hist, nearby, tracker,
              tl_state, tl_dist):
        """
        vehicle    : carla.Vehicle (ego)
        carla_map  : carla.Map
        lidar_hist : (72,) histogram for the CURRENT tick
        nearby     : list of dicts from TrafficManager.get_nearby_actors
        tracker    : RouteTracker, already updated this tick
        tl_state   : TL_NONE/RED/YELLOW/GREEN of the next stop line
        tl_dist    : metres to that stop line, or None
        """
        obs = np.zeros(SINGLE_OBS_DIM, dtype=np.float32)
        tf = vehicle.get_transform()
        vel = vehicle.get_velocity()
        ctrl = vehicle.get_control()
        loc, yaw = tf.location, tf.rotation.yaw

        # ---- ego (9) ---------------------------------------------
        speed = math.sqrt(vel.x ** 2 + vel.y ** 2 + vel.z ** 2)
        c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
        v_lon = c * vel.x + s * vel.y
        v_lat = -s * vel.x + c * vel.y
        yaw_rate = wrap_deg(yaw - self._prev_yaw) / self._dt
        pv = self._prev_vel if self._prev_vel is not None else vel
        ax_w, ay_w = (vel.x - pv.x) / self._dt, (vel.y - pv.y) / self._dt
        a_lon = c * ax_w + s * ay_w
        a_lat = -s * ax_w + c * ay_w
        obs[0:9] = [_n(speed, MAX_SPEED), _n(v_lon, MAX_SPEED), _n(v_lat, MAX_SPEED),
                    _n(yaw_rate, MAX_YAW_RATE), float(ctrl.steer), float(ctrl.throttle),
                    float(ctrl.brake), _n(a_lon, MAX_ACCEL), _n(a_lat, MAX_ACCEL)]
        self._prev_vel, self._prev_yaw = vel, yaw

        # ---- route / lane (4) --------------------------------------
        wp = carla_map.get_waypoint(loc, project_to_road=True,
                                    lane_type=carla.LaneType.Driving)
        lane_w = wp.lane_width if wp is not None else 3.5
        obs[9:13] = [_n(tracker.lateral, MAX_LATERAL),
                     float(np.clip(tracker.heading_err / 90.0, -1.0, 1.0)),
                     _n(lane_w, MAX_LANE_WIDTH),
                     float(tracker.in_junction() or (wp is not None and wp.is_junction))]

        # ---- navigation (6) ----------------------------------------
        cmd, cmd_d = tracker.next_command()
        nav = np.zeros(6, dtype=np.float32)
        nav[cmd] = 1.0
        nav[N_COMMANDS] = 1.0 if cmd_d is None else _n(cmd_d, MAX_CMD_DIST)
        nav[N_COMMANDS + 1] = _n(tracker.dist_to_goal, MAX_GOAL_DIST)
        obs[13:19] = nav

        # ---- traffic (5) -------------------------------------------
        tl = np.zeros(5, dtype=np.float32)
        if tl_state == TL_RED:
            tl[0] = 1.0
        elif tl_state == TL_YELLOW:
            tl[1] = 1.0
        elif tl_state == TL_GREEN:
            tl[2] = 1.0
        tl[3] = 1.0 if tl_dist is None else _n(tl_dist, MAX_STOP_DIST)
        tl[4] = _n(vehicle.get_speed_limit() / 3.6, MAX_SPEED_LIMIT)
        obs[19:24] = tl

        # ---- lidar (72) --------------------------------------------
        obs[24:96] = lidar_hist

        # ---- nearby actors (20) -------------------------------------
        for i in range(N_NEARBY):
            b = 96 + i * NEARBY_FEATS
            if i < len(nearby):
                d = nearby[i]
                obs[b:b + 5] = [_n(d["rel_x"], MAX_REL_POS), _n(d["rel_y"], MAX_REL_POS),
                                _n(d["rel_vx"], MAX_REL_VEL), _n(d["rel_vy"], MAX_REL_VEL),
                                _n(d["dist"], MAX_REL_POS)]
            else:
                obs[b + 4] = 1.0          # "nothing nearby" = max distance

        # ---- route waypoints (34) -----------------------------------
        pts = tracker.future_points_ego((loc.x, loc.y), yaw, N_WAYPOINTS, WP_SPACING)
        obs[116:150] = np.clip(pts / MAX_WP_DIST, -1.0, 1.0).reshape(-1)
        return obs
