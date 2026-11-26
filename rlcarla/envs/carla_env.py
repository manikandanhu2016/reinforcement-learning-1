# ==========================================================
# rlcarla/envs/carla_env.py
# ----------------------------------------------------------
# Description:
#   RLCarla environment v6 (revision R2): route-following
#   urban driving with traffic-light compliance in CARLA.
#
#   Episode:
#     training : random start/goal pair on Town03 (route length
#                ROUTE_MIN..ROUTE_MAX m), planned with CARLA's
#                GlobalRoutePlanner.
#     evaluation: a fixed route, options={"route": "R1"|"R2"|"R3"}
#                (identical spawn/destination indices to the
#                first submission).
#   The agent observes the planned route (17 waypoints), the
#   next navigation command, the light state and stop-line
#   distance ahead, LiDAR and nearby actors (600-D stacked).
#
#   Termination (terminated=True, no bootstrap):
#     goal reached, collision, off-road, off-route (lateral
#     deviation > OFF_ROUTE_DIST for OFF_ROUTE_STEPS steps),
#     wrong-way, red-light violation (training only by default),
#     stuck (slow for STUCK_LIMIT steps when NOT legitimately
#     stopped).
#   Truncation (truncated=True, bootstrap):
#     time limit = route length / MIN_AVG_SPEED + slack.
#     The first submission returned truncated=False always, so
#     agents treated time-outs as terminal states.
#
#   Legitimate stops: when the target speed v* is ~0 (red or
#   yellow light ahead, vehicle ahead), standing still is not
#   counted as "stuck" and earns the full speed-tracking reward.
#   The first submission penalised -5 per slow step and ended the
#   episode after 4 s, which punished waiting at red lights.
#
#   Headless mode (HEADLESS=True, default for training): no RGB
#   camera, no spectator updates, no debug drawing. The first
#   submission rendered an 800x450 camera every tick and capped
#   the loop at 20 FPS in the training scripts.
#
#   info at every step: speed, target speed, progress, lateral,
#   route completion, reward terms, events. At episode end:
#   info["episode"] with summed reward terms and metrics (the
#   first submission logged only the last step's terms).
#
# CARLA 0.9.16 | Gymnasium 1.x | Python 3.10
# ==========================================================
import logging
import math
import time

import carla
import gymnasium as gym
import numpy as np
from gymnasium import spaces

from rlcarla.core.obs_builder import (FrameStack, ObservationBuilder, OBS_DIM,
                                      SINGLE_OBS_DIM)
from rlcarla.core.route_planner import (CMD_LEFT, CMD_RIGHT, RoutePlanner,
                                        RouteTracker)
from rlcarla.core.traffic_lights import (TL_NONE, TL_RED, TL_YELLOW,
                                         RouteTrafficLights, set_light_timings)
from rlcarla.sensors.camera import CameraManager
from rlcarla.sensors.lidar import LidarSensor
from rlcarla.utils.reward import compute_reward, target_speed
from rlcarla.utils.traffic_manager import TrafficManager

logger = logging.getLogger(__name__)


class EnvConfig:
    """All environment parameters in one place (saved with every run)."""
    HOST = "localhost"
    PORT = 2000
    TM_PORT = 8000
    TIMEOUT = 30.0
    FIXED_DT = 0.05
    MAP = "Town03"
    HEADLESS = True              # no camera / spectator / debug drawing
    NO_RENDERING_MODE = False    # CARLA no-render mode (test before enabling)
    SPECTATOR_MODE = "none"      # "follow" | "top" | "none" (ignored if HEADLESS)
    CAM_WIDTH, CAM_HEIGHT, CAM_FOV = 800, 450, 100

    ROUTE_MIN = 150.0            # m, training routes
    ROUTE_MAX = 500.0
    ROUTE_RESOLUTION = 1.0       # m between route points
    MIN_AVG_SPEED = 2.0          # m/s used for the time limit
    TIME_SLACK_S = 30.0          # s extra (red lights)

    TRAFFIC_PRESET = "empty"     # empty | light | medium | heavy
    TRAFFIC_LIGHTS = "off"       # "off" (frozen green) | "on"
    TL_TIMINGS = (8.0, 3.0, 2.0) # green, yellow, red seconds when "on"
                                 # yellow 3 s >= ITE minimum 1 + v/(2a) = 2.85 s
                                 # at 40 km/h, a = 3 m/s^2 (2 s left a
                                 # "dilemma zone" with unavoidable violations)
    SAFE_SPAWN_DIST = 20.0

    SPEED_CAP_MS = 11.1          # 40 km/h hard cap (as in the first submission)
    OFF_ROUTE_DIST = 4.0         # m
    OFF_ROUTE_STEPS = 10
    OFF_ROUTE_HARD = 10.0        # m: immediate off-route
    WRONG_WAY_DEG = 100.0
    WRONG_WAY_STEPS = 10
    STUCK_SPEED = 0.3
    STUCK_LIMIT = 100            # steps (5 s) slow while v* > STUCK_VSTAR
    STUCK_VSTAR = 1.0
    STUCK_FRONT_M = 10.0         # obstacle closer than this ahead -> not stuck
    STUCK_REAL_OBSTACLES = False # evaluation: only real reasons excuse a stop (see step)
    LIDAR_LEAD_M = 15.0          # lidar obstacle within this (front +-15 deg) acts as lead
    LIDAR_TO_BUMPER_M = 2.3      # lidar origin to front bumper

    COLLISION_DONE = True
    OFFROAD_DONE = True
    OFF_ROUTE_DONE = True
    WRONG_WAY_DONE = True
    RED_VIOLATION_DONE = True    # set False for evaluation (count, continue)

    def to_dict(self):
        return {k: getattr(self, k) for k in dir(self)
                if k.isupper() and not k.startswith("_")}


class CarlaEnv(gym.Env):
    metadata = {"render_modes": ["human"]}

    def __init__(self, config=None):
        super().__init__()
        self.cfg = config or EnvConfig()
        self.observation_space = spaces.Box(-1.0, 1.0, shape=(OBS_DIM,), dtype=np.float32)
        self.action_space = spaces.Box(
            low=np.array([0.0, -1.0, 0.0], dtype=np.float32),
            high=np.array([1.0, 1.0, 1.0], dtype=np.float32), dtype=np.float32)

        self.vehicle = None
        self.actor_list = []
        self._lidar = self._camera = self._collision_sensor = None
        self._collision_flag = False
        self._collision_with = None
        self._collision_info = {}
        self._traffic = None
        self._obs_builder = ObservationBuilder(dt=self.cfg.FIXED_DT)
        self._frame_stack = FrameStack()
        self._tracker = RouteTracker()
        self._tls = RouteTrafficLights()
        self._planner = None
        self._traffic_preset = self.cfg.TRAFFIC_PRESET
        self._episode = 0
        self._connect()

    # ======================================================
    # connection / map
    # ======================================================
    def _connect(self):
        self.client = carla.Client(self.cfg.HOST, self.cfg.PORT)
        self.client.set_timeout(self.cfg.TIMEOUT)
        self.world = self.client.get_world()
        if self.world.get_map().name.split("/")[-1] != self.cfg.MAP:
            logger.info(f"[Env] Loading {self.cfg.MAP}")
            self.world = self.client.load_world(self.cfg.MAP)
            time.sleep(3.0)
        self.carla_map = self.world.get_map()
        self._apply_sync_settings()
        self._planner = RoutePlanner(self.carla_map, self.cfg.ROUTE_RESOLUTION)
        logger.info(f"[Env] Connected: {self.carla_map.name}")

    def _apply_sync_settings(self):
        st = self.world.get_settings()
        st.synchronous_mode = True
        st.fixed_delta_seconds = self.cfg.FIXED_DT
        st.no_rendering_mode = bool(self.cfg.NO_RENDERING_MODE)
        self.world.apply_settings(st)

    # ======================================================
    # traffic lights
    # ======================================================
    def _configure_traffic_lights(self, mode):
        """
        "off": every light forced GREEN and the whole scene frozen.
               Note: TrafficLight.freeze() freezes ALL lights in the
               scene at their current state, so all lights are set
               green first (with a very long green time as a second
               guard) and only then frozen once.
        "on" : lights unfrozen and cycling with TL_TIMINGS.
        """
        actors = list(self.world.get_actors().filter("traffic.traffic_light*"))
        self.world.freeze_all_traffic_lights(False)
        if mode == "off":
            for a in actors:
                a.set_green_time(1.0e5)
                a.set_state(carla.TrafficLightState.Green)
            self.world.tick()
            for a in actors:
                a.set_state(carla.TrafficLightState.Green)
            self.world.freeze_all_traffic_lights(True)
        else:
            if self.cfg.TL_TIMINGS:
                set_light_timings(self.world, *self.cfg.TL_TIMINGS)
            for a in actors:
                a.reset_group()
        self._lights_mode = mode

    # ======================================================
    # spawning
    # ======================================================
    def _spawn_ego(self, start_tf):
        bp = self.world.get_blueprint_library().find("vehicle.tesla.model3")
        if bp.has_attribute("color"):
            bp.set_attribute("color", "0,120,255")
        bp.set_attribute("role_name", "hero")
        for dz in (0.3, 0.6, 1.0, 1.5):
            tf = carla.Transform(carla.Location(start_tf.location.x, start_tf.location.y,
                                                start_tf.location.z + dz), start_tf.rotation)
            v = self.world.try_spawn_actor(bp, tf)
            if v is not None:
                self.vehicle = v
                self.actor_list.append(v)
                return True
        return False

    def _attach_sensors(self):
        self._lidar = LidarSensor(self.vehicle, self.world)
        self.actor_list.append(self._lidar._sensor)
        if not self.cfg.HEADLESS:
            self._camera = CameraManager(self.vehicle, self.world, width=self.cfg.CAM_WIDTH,
                                         height=self.cfg.CAM_HEIGHT, fov=self.cfg.CAM_FOV)
            self.actor_list.append(self._camera._sensor)
        col_bp = self.world.get_blueprint_library().find("sensor.other.collision")
        self._collision_sensor = self.world.spawn_actor(col_bp, carla.Transform(),
                                                        attach_to=self.vehicle)
        self._collision_sensor.listen(self._on_collision)
        self.actor_list.append(self._collision_sensor)

    def _on_collision(self, event):
        first = not getattr(self, "_collision_flag", False)
        self._collision_flag = True
        try:
            self._collision_with = event.other_actor.type_id
        except Exception:
            self._collision_with = "unknown"
        if first and not getattr(self, "_collision_info", None):
            self._collision_info = self._classify_collision(event)

    def _classify_collision(self, event):
        """Who caused it? Geometry at the moment of contact, used only for
        reporting (training never sees it):
          ego   - static object, or the other actor is ahead (|bearing| <= 45 deg)
          npc   - ego was standing (< 0.5 m/s), or hit from behind (|bearing| >= 135 deg)
          side  - side contact while moving (merges, roundabouts): right of way
                  is not decidable from geometry, so it is kept separate
        bearing = direction of the other actor's centre in the ego frame
        (0 = straight ahead, +-180 = behind)."""
        info = {"collision_fault": "unknown", "collision_bearing_deg": "",
                "collision_ego_speed": "", "collision_other_speed": ""}
        try:
            other = event.other_actor
            tid = other.type_id
            tf = self.vehicle.get_transform()
            v = self.vehicle.get_velocity()
            ego_speed = math.hypot(v.x, v.y)
            ov = other.get_velocity()
            other_speed = math.hypot(ov.x, ov.y)
            ol = other.get_location()
            dx, dy = ol.x - tf.location.x, ol.y - tf.location.y
            yaw = math.radians(tf.rotation.yaw)
            fx = dx * math.cos(yaw) + dy * math.sin(yaw)
            fy = -dx * math.sin(yaw) + dy * math.cos(yaw)
            bearing = math.degrees(math.atan2(fy, fx))
            if not (tid.startswith("vehicle.") or tid.startswith("walker.")):
                fault = "ego"
            elif ego_speed < 0.5 or abs(bearing) >= 135.0:
                fault = "npc"
            elif abs(bearing) <= 45.0:
                fault = "ego"
            else:
                fault = "side"
            info.update(collision_fault=fault, collision_bearing_deg=round(bearing, 1),
                        collision_ego_speed=round(ego_speed, 2),
                        collision_other_speed=round(other_speed, 2))
        except Exception:
            pass
        return info

    # ======================================================
    # reset
    # ======================================================
    def reset(self, seed=None, options=None):
        """
        options:
          route          : "R1" | "R2" | "R3" | None (random training route)
          traffic        : preset name (overrides current preset)
          lights         : "off" | "on" (overrides config)
          traffic_seed   : int, NPC placement seed (evaluation)
        """
        super().reset(seed=seed)
        opts = options or {}
        if "traffic" in opts:
            self._traffic_preset = opts["traffic"]
        lights = opts.get("lights", self.cfg.TRAFFIC_LIGHTS)
        route_key = opts.get("route")
        self._episode += 1
        self._cleanup()

        # ---- route + ego ----------------------------------------
        for attempt in range(10):
            if route_key:
                plan, start_tf = self._planner.plan_eval_route(route_key)
            else:
                plan, start_tf = self._planner.plan_random_route(
                    self.np_random, self.cfg.ROUTE_MIN, self.cfg.ROUTE_MAX)
            if self._spawn_ego(start_tf):
                break
            if route_key:
                raise RuntimeError(f"Could not spawn ego at route {route_key} start.")
        else:
            raise RuntimeError("Could not spawn ego vehicle.")
        self._plan = plan

        self.world.tick()
        self._attach_sensors()
        self._configure_traffic_lights(lights)

        # ---- traffic (seeded) --------------------------------------
        tseed = opts.get("traffic_seed")
        if tseed is None:
            tseed = int(self.np_random.integers(0, 2 ** 31 - 1))
        self._traffic = TrafficManager(self.client, self.world, tm_port=self.cfg.TM_PORT)
        self._traffic.spawn(preset=self._traffic_preset, ego_vehicle=self.vehicle,
                            safe_radius=self.cfg.SAFE_SPAWN_DIST, random_seed=tseed)

        # settle physics with zero control
        for _ in range(10):
            self.vehicle.apply_control(carla.VehicleControl(throttle=0.0, brake=0.0))
            frame = self.world.tick()
        self._lidar.flush()

        # ---- episode state ------------------------------------------
        self._collision_flag = False
        self._collision_with = None
        self._collision_info = {}
        self._step_count = 0
        self._off_route_count = 0
        self._wrong_way_count = 0
        self._stuck_count = 0
        self._tl_diag = {"last_state": TL_NONE, "red_steps": 0, "yellow_dist": -1.0,
                         "yellow_speed": -1.0}
        self._prev_action = np.zeros(3, dtype=np.float32)
        self._max_steps = int((plan.length / self.cfg.MIN_AVG_SPEED + self.cfg.TIME_SLACK_S)
                              / self.cfg.FIXED_DT)
        self._ep = {"return": 0.0, "terms": {}, "red_violations": 0, "collisions": 0,
                    "dist": 0.0, "speed_sum": 0.0, "abs_lat_sum": 0.0,
                    "steer_osc_sum": 0.0, "prev_steer": 0.0}

        tf = self.vehicle.get_transform()
        self._tracker.reset(plan, (tf.location.x, tf.location.y))
        self._tls.reset(self.world, plan)
        self._obs_builder.reset(self.vehicle)

        frame = self.world.tick()
        obs_frame, _ = self._observe(frame)
        obs = self._frame_stack.reset(obs_frame)
        self._update_view()
        info = {"route": plan.name, "route_length": plan.length,
                "traffic": self._traffic_preset, "lights": lights,
                "traffic_seed": tseed, "max_steps": self._max_steps}
        return obs, info

    # ======================================================
    # observation helper
    # ======================================================
    def _observe(self, frame):
        lidar_hist = self._lidar.get_histogram(frame)
        tf = self.vehicle.get_transform()
        tl_state, tl_dist = self._tls.lookahead(self._tracker.s, self.vehicle,
                                                force_green=(self._lights_mode == "off"))
        nearby = (self._traffic.get_nearby_actors(self.vehicle)
                  if self._traffic is not None else [])
        frame_obs = self._obs_builder.build(self.vehicle, self.carla_map, lidar_hist, nearby,
                                            self._tracker, tl_state, tl_dist)
        ctx = {"lidar": lidar_hist, "tl_state": tl_state, "tl_dist": tl_dist,
               "nearby": nearby, "tf": tf}
        return frame_obs, ctx

    @staticmethod
    def _lead_gap(nearby):
        """Gap (m) to the closest actor ahead in the ego lane."""
        gaps = [d["rel_x"] - 4.5 for d in nearby
                if d["rel_x"] > 0.0 and abs(d["rel_y"]) < 1.8]
        return max(min(gaps), 0.0) if gaps else None

    # ======================================================
    # step
    # ======================================================
    def step(self, action):
        self._step_count += 1
        throttle = float(np.clip(action[0], 0.0, 1.0))
        steer = float(np.clip(action[1], -1.0, 1.0))
        brake = float(np.clip(action[2], 0.0, 1.0))
        if self._speed() > self.cfg.SPEED_CAP_MS:      # hard 40 km/h cap
            throttle, brake = 0.0, min(1.0, brake + 0.3)
        applied = np.array([throttle, steer, brake], dtype=np.float32)
        self.vehicle.apply_control(carla.VehicleControl(throttle=throttle, steer=steer,
                                                        brake=brake))
        frame = self.world.tick()

        # ---- route progress / lights ---------------------------------
        tf = self.vehicle.get_transform()
        prev_s = self._tracker.s
        progress = self._tracker.update((tf.location.x, tf.location.y), tf.rotation.yaw)
        red_violation = (self._lights_mode == "on"
                         and self._tls.check_violation(prev_s, self._tracker.s))
        if red_violation:   # diagnostics: how did the agent get here?
            d = self._tl_diag
            self._ep["viol"] = {"viol_speed": round(self._speed(), 2),
                                "viol_red_steps": d["red_steps"],
                                "viol_yellow_dist": round(d["yellow_dist"], 1),
                                "viol_yellow_speed": round(d["yellow_speed"], 2)}

        obs_frame, ctx = self._observe(frame)
        # light state seen ahead (for the violation diagnostics)
        d, st = self._tl_diag, ctx["tl_state"]
        if st == TL_YELLOW and d["last_state"] != TL_YELLOW and ctx["tl_dist"] is not None:
            d["yellow_dist"], d["yellow_speed"] = float(ctx["tl_dist"]), float(self._speed())
        d["red_steps"] = d["red_steps"] + 1 if st == TL_RED else 0
        if st not in (TL_RED, TL_YELLOW):
            d["yellow_dist"], d["yellow_speed"] = -1.0, -1.0
        d["last_state"] = st
        obs = self._frame_stack.step(obs_frame)
        self._update_view()

        # ---- target speed --------------------------------------------
        speed = self._speed()
        cmd, cmd_d = self._tracker.next_command()
        turn_d = cmd_d if cmd in (CMD_LEFT, CMD_RIGHT) else None
        lead_gap = self._lead_gap(ctx["nearby"])
        # lidar fallback for the lead gap: the nearby-actor check only
        # counts actors within 1.8 m laterally in the ego frame and misses
        # queued cars in curves / junction approaches. Without this, a car
        # correctly waiting in a queue kept v* > 0, was charged the speed
        # penalty every step and learned to push through the red light.
        front_m = float(np.min(np.asarray(ctx["lidar"])[[0, 1, 2, 69, 70, 71]])) * LidarSensor.RANGE
        if front_m < self.cfg.LIDAR_LEAD_M:
            lidar_gap = max(front_m - self.cfg.LIDAR_TO_BUMPER_M, 0.0)
            lead_gap = lidar_gap if lead_gap is None else min(lead_gap, lidar_gap)
        v_star = target_speed(self.vehicle.get_speed_limit() / 3.6,
                              ctx["tl_state"] in (TL_RED, TL_YELLOW), ctx["tl_dist"],
                              lead_gap, turn_d)

        # ---- flags -----------------------------------------------------
        loc = tf.location
        offroad = self._is_offroad(loc)
        lat = self._tracker.lateral
        self._off_route_count = self._off_route_count + 1 if abs(lat) > self.cfg.OFF_ROUTE_DIST else 0
        off_route = (self._off_route_count >= self.cfg.OFF_ROUTE_STEPS
                     or self._tracker.nearest_dist > self.cfg.OFF_ROUTE_HARD)
        ww = abs(self._tracker.heading_err) > self.cfg.WRONG_WAY_DEG and not self._tracker.in_junction()
        self._wrong_way_count = self._wrong_way_count + 1 if ww else 0
        wrong_way = self._wrong_way_count >= self.cfg.WRONG_WAY_STEPS
        # a stop is legitimate if v* says so, OR something is directly
        # ahead (lidar front sector < STUCK_FRONT_M; lead-vehicle
        # detection from nearby actors misses queued cars that are
        # laterally offset, e.g. in curves and junction queues), OR a
        # red/yellow light is ahead on the route
        light_stop = ctx["tl_state"] in (TL_RED, TL_YELLOW) and ctx["tl_dist"] is not None
        if not self.cfg.STUCK_REAL_OBSTACLES:
            legit_stop = (v_star < self.cfg.STUCK_VSTAR
                          or front_m < self.cfg.STUCK_FRONT_M
                          or light_stop)
        else:
            # Evaluation: the lidar front sector also returns the rising
            # road surface on steep uphill approaches (the ground filter
            # assumes flat ground), which made a stop in front of an empty
            # junction look legitimate until the time limit. Here a stop
            # is excused only by a red/yellow light, by a real actor ahead
            # (wider lateral window than the lead-gap check, to cover
            # queues in curves), or by a target speed computed from real
            # actors, lights and turns without the lidar fallback.
            real_ahead = any(0.0 < d["rel_x"] < self.cfg.STUCK_FRONT_M + 4.5 and abs(d["rel_y"]) < 3.5
                             for d in ctx["nearby"])
            v_real = target_speed(self.vehicle.get_speed_limit() / 3.6,
                                  ctx["tl_state"] in (TL_RED, TL_YELLOW), ctx["tl_dist"],
                                  self._lead_gap(ctx["nearby"]), turn_d)
            legit_stop = v_real < self.cfg.STUCK_VSTAR or real_ahead or light_stop
        self._stuck_count = (self._stuck_count + 1
                             if speed < self.cfg.STUCK_SPEED and not legit_stop else 0)
        stuck = self._stuck_count >= self.cfg.STUCK_LIMIT
        if stuck:   # diagnostics: was the stop actually legitimate?
            lid = np.asarray(ctx["lidar"], dtype=np.float32)
            self._ep["stuck_diag"] = {
                "stuck_vstar": round(float(v_star), 2),
                "stuck_lead_gap": round(float(lead_gap), 1) if lead_gap is not None else -1.0,
                "stuck_tl": int(ctx["tl_state"]),
                "stuck_tl_dist": round(float(ctx["tl_dist"]), 1) if ctx["tl_dist"] is not None else -1.0,
                "stuck_front_lidar": round(float(lid[[0, 1, 2, 69, 70, 71]].min()), 3)}
        goal = self._tracker.goal_reached
        collision = self._collision_flag
        self._collision_flag = False

        events = {"collision": collision, "offroad": offroad, "off_route": off_route,
                  "wrong_way": wrong_way, "red_violation": red_violation, "goal": goal,
                  "stuck": stuck}
        reward, terms = compute_reward(progress, speed, v_star, lat, self._tracker.heading_err,
                                       applied, self._prev_action, ctx["lidar"], events)

        # ---- termination -----------------------------------------------
        cfg = self.cfg
        reason = None
        if goal:
            reason = "goal"
        elif collision and cfg.COLLISION_DONE:
            reason = "collision"
        elif offroad and cfg.OFFROAD_DONE:
            reason = "offroad"
        elif off_route and cfg.OFF_ROUTE_DONE:
            reason = "off_route"
        elif wrong_way and cfg.WRONG_WAY_DONE:
            reason = "wrong_way"
        elif red_violation and cfg.RED_VIOLATION_DONE:
            reason = "red_violation"
        elif stuck:
            reason = "stuck"
        terminated = reason is not None
        truncated = (not terminated) and self._step_count >= self._max_steps
        if truncated:
            reason = "timeout"

        # ---- episode accumulators ----------------------------------------
        ep = self._ep
        ep["return"] += reward
        for k, v in terms.items():
            ep["terms"][k] = ep["terms"].get(k, 0.0) + v
        ep["red_violations"] += int(red_violation)
        ep["collisions"] += int(collision)
        ep["dist"] += max(progress, 0.0)
        ep["speed_sum"] += speed
        ep["abs_lat_sum"] += abs(lat)
        ep["steer_osc_sum"] += abs(steer - ep["prev_steer"])
        ep["prev_steer"] = steer
        self._prev_action = applied

        info = {"step": self._step_count, "speed": speed, "target_speed": v_star,
                "progress": progress, "lateral": lat,
                "heading_err": self._tracker.heading_err,
                "completion": self._tracker.completion, "tl_state": ctx["tl_state"],
                "tl_dist": ctx["tl_dist"], "applied_action": applied,
                "reward_terms": terms, "events": events, "term_reason": reason,
                "collision_with": self._collision_with if collision else None,
                "command": cmd, "command_dist": cmd_d, "route": self._plan.name,
                "route_length": self._plan.length, "max_steps": self._max_steps}
        if terminated or truncated:
            n = max(self._step_count, 1)
            info["episode"] = {
                "return": ep["return"], "length": self._step_count, "term_reason": reason,
                "success": int(goal), "route": self._plan.name,
                "route_length": self._plan.length, "completion": self._tracker.completion,
                "distance": ep["dist"], "collisions": ep["collisions"],
                "red_violations": ep["red_violations"], "mean_speed": ep["speed_sum"] / n,
                "mean_abs_lateral": ep["abs_lat_sum"] / n,
                "steer_oscillation": ep["steer_osc_sum"] / n,
                "terms": dict(ep["terms"]), "traffic": self._traffic_preset,
                "lights": self._lights_mode,
                "collision_with": self._collision_with if reason == "collision" else "",
                **(self._collision_info if ep["collisions"] else {}),
                **ep.get("viol", {}),
                **ep.get("stuck_diag", {}),
            }
        return obs, reward, terminated, truncated, info

    # ======================================================
    # helpers
    # ======================================================
    def _speed(self):
        if self.vehicle is None:
            return 0.0
        v = self.vehicle.get_velocity()
        return math.sqrt(v.x ** 2 + v.y ** 2 + v.z ** 2)

    def _is_offroad(self, loc):
        raw = self.carla_map.get_waypoint(loc, project_to_road=False)
        if raw is not None:
            return False
        road = self.carla_map.get_waypoint(loc, project_to_road=True,
                                           lane_type=carla.LaneType.Driving)
        # CARLA can return None inside junctions on valid road
        return not (road is not None and road.is_junction)

    def _update_view(self):
        if self.cfg.HEADLESS or self.cfg.SPECTATOR_MODE == "none" or self.vehicle is None:
            return
        sp = self.world.get_spectator()
        tf = self.vehicle.get_transform()
        if self.cfg.SPECTATOR_MODE == "follow":
            sp.set_transform(carla.Transform(tf.transform(carla.Location(x=-6.0, z=3.0)),
                                             carla.Rotation(pitch=-10, yaw=tf.rotation.yaw)))
        else:
            sp.set_transform(carla.Transform(tf.location + carla.Location(z=40),
                                             carla.Rotation(pitch=-90)))

    def draw_route(self, life_time=60.0):
        """Draw the current route in the CARLA window (debug)."""
        for i in range(0, len(self._plan.points), 3):
            x, y = self._plan.points[i]
            self.world.debug.draw_point(carla.Location(x, y, 0.5), size=0.08,
                                        color=carla.Color(0, 200, 0), life_time=life_time)
        for s_stop, tl in self._tls.stops:
            j = int(np.searchsorted(self._plan.cum, s_stop))
            x, y = self._plan.points[min(j, len(self._plan.points) - 1)]
            self.world.debug.draw_string(carla.Location(x, y, 2.0), "STOP",
                                         color=carla.Color(255, 0, 0), life_time=life_time)

    # camera passthroughs (HUD / recording when HEADLESS=False)
    def get_camera_frame(self):
        return self._camera.get_frame() if self._camera is not None else None

    def get_camera_intrinsic(self):
        return self._camera.intrinsic if self._camera is not None else None

    def get_camera_transform(self):
        return self._camera.get_transform() if self._camera is not None else None

    def set_camera_view(self, view):
        if self._camera is not None:
            self._camera.set_view(view)

    def set_traffic_preset(self, preset):
        self._traffic_preset = preset

    # ======================================================
    # cleanup
    # ======================================================
    def _cleanup(self):
        for s in (self._lidar, self._camera):
            if s is not None:
                s.destroy()
        self._lidar = self._camera = None
        if self._collision_sensor is not None:
            try:
                self._collision_sensor.stop()
                self._collision_sensor.destroy()
            except Exception:
                pass
            self._collision_sensor = None
        if self._traffic is not None:
            self._traffic.destroy()
            self._traffic = None
        if self.actor_list:
            self.client.apply_batch([carla.command.DestroyActor(a) for a in self.actor_list
                                     if a is not None])
            self.actor_list = []
        self.vehicle = None

    def close(self):
        self._cleanup()
        try:
            st = self.world.get_settings()
            st.synchronous_mode = False
            st.fixed_delta_seconds = None
            st.no_rendering_mode = False
            self.world.apply_settings(st)
            self.client.get_trafficmanager(self.cfg.TM_PORT).set_synchronous_mode(False)
        except Exception:
            pass
