# ==========================================================
# tools/fake_env.py
# ----------------------------------------------------------
# Description:
#   FakeRouteEnv: a CARLA-free stand-in with exactly the same
#   interface as rlcarla.envs.carla_env.CarlaEnv
#   (600-D observation in [-1, 1], action box
#   throttle [0,1] / steer [-1,1] / brake [0,1], Gymnasium
#   5-tuple step, reset(seed, options), info["episode"] at the
#   end with the same keys).
#
#   It is a 1-D point-mass "car" on a straight road with a
#   lateral drift, so learning curves are meaningful enough to
#   catch broken agents: reward = progress - lateral penalty,
#   terminate off-road (|lat| > 3 m) or at the goal, truncate
#   at the time limit.
#
#   Used only for offline tests of the training harness, the
#   agents and the run queue (no simulator needed).
#
#   Fault injection (for queue tests), via environment vars:
#     FAKE_ENV_CRASH_AT=<global step>   raise RuntimeError once
#                                       the run's env step
#                                       counter passes this
#     FAKE_ENV_CRASH_FLAG=<path>        crash only if this file
#                                       does NOT exist; create
#                                       it when crashing (so the
#                                       crash happens once)
#     FAKE_ENV_SLEEP=<seconds>          per-step delay
# ==========================================================
import os
import time

import gymnasium as gym
import numpy as np
from gymnasium import spaces

OBS_DIM = 600


class FakeRouteEnv(gym.Env):
    def __init__(self, config=None):
        super().__init__()
        self.observation_space = spaces.Box(-1.0, 1.0, shape=(OBS_DIM,), dtype=np.float32)
        self.action_space = spaces.Box(np.array([0, -1, 0], np.float32),
                                       np.array([1, 1, 1], np.float32), dtype=np.float32)
        self.length = 150.0
        self.total_steps = 0
        self._sleep = float(os.environ.get("FAKE_ENV_SLEEP", "0"))

    def set_step_offset(self, n):
        """Harness tells the env the global step count (for crash injection)."""
        self.total_steps = int(n)

    def _obs(self):
        o = np.zeros(OBS_DIM, np.float32)
        base = np.array([self.v / 11.1, self.lat / 3.0, self.drift, self.s / self.length,
                         self.prev[0], self.prev[1]], np.float32)
        for k in range(4):
            o[k * 150:k * 150 + 6] = base
        o[6:150] = self.np_random.uniform(-0.05, 0.05, 144)
        return np.clip(o, -1, 1)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        opts = options or {}
        self.traffic = opts.get("traffic", "empty")
        self.lights = opts.get("lights", "off")
        self.route = opts.get("route") or "random"
        self.s, self.v, self.lat = 0.0, 0.0, float(self.np_random.uniform(-0.5, 0.5))
        self.drift = float(self.np_random.uniform(-0.3, 0.3))
        self.prev = np.zeros(3, np.float32)
        self.t = 0
        self.limit = int(self.length / 2.0 / 0.05) + 200
        self.ep = {"return": 0.0, "speed": 0.0, "lat": 0.0, "osc": 0.0}
        return self._obs(), {}

    def step(self, action):
        crash_at = os.environ.get("FAKE_ENV_CRASH_AT")
        if crash_at is not None and self.total_steps >= int(crash_at):
            flag = os.environ.get("FAKE_ENV_CRASH_FLAG")
            if flag is None or not os.path.exists(flag):
                if flag:
                    open(flag, "w").close()
                raise RuntimeError("fake CARLA crash (injected)")
        if self._sleep:
            time.sleep(self._sleep)
        a = np.asarray(action, np.float32)
        thr, steer, brk = float(a[0]), float(a[1]), float(a[2])
        self.v = float(np.clip(self.v + 0.05 * (4.0 * thr - 6.0 * brk - 0.3), 0.0, 11.1))
        self.lat += 0.05 * self.v * (0.3 * steer + 0.1 * self.drift)
        ds = self.v * 0.05
        self.s += ds
        self.t += 1
        self.total_steps += 1
        osc = abs(steer - self.prev[1])
        r_terms = {"r_progress": ds, "r_speed": -min(abs(self.v - 8.0) / 8.33, 1.0) * 0.5,
                   "r_lane": -min(abs(self.lat) / 1.5, 2.0) * 0.5, "r_comfort": -0.2 * osc,
                   "r_interaction": 0.0, "r_event": 0.0}
        goal = self.s >= self.length
        off = abs(self.lat) > 3.0
        if goal:
            r_terms["r_event"] = 10.0
        if off:
            r_terms["r_event"] = -10.0
        r = float(sum(r_terms.values()))
        self.prev = a
        terminated = bool(goal or off)
        truncated = bool(not terminated and self.t >= self.limit)
        self.ep["return"] += r
        self.ep["speed"] += self.v
        self.ep["lat"] += abs(self.lat)
        self.ep["osc"] += osc
        info = {"reward_terms": r_terms, "completion": min(self.s / self.length, 1.0)}
        if terminated or truncated:
            n = max(self.t, 1)
            info["episode"] = {
                "return": self.ep["return"], "length": self.t,
                "term_reason": "goal" if goal else ("offroad" if off else "timeout"),
                "success": int(goal), "route": self.route, "route_length": self.length,
                "completion": min(self.s / self.length, 1.0), "distance": self.s,
                "collisions": 0, "red_violations": 0, "mean_speed": self.ep["speed"] / n,
                "mean_abs_lateral": self.ep["lat"] / n, "steer_oscillation": self.ep["osc"] / n,
                "terms": {}, "traffic": self.traffic, "lights": self.lights}
        return self._obs(), r, terminated, truncated, info

    def close(self):
        pass
