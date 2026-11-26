# ==========================================================
# train.py
# ----------------------------------------------------------
# Description:
#   Single training harness for every method in the revision
#   R2 experiments (DQL-E, Vanilla DQL, DACER, QVPO, SAC, TD3,
#   PPO and the DQL-E ablations). All methods share:
#     * the same environment, curriculum, step budget,
#       random warm-up and update ratio (1 gradient update per
#       `update_every` env steps for off-policy agents);
#     * the same replay buffer size and critic architecture.
#
#   Usage:
#     python train.py --agent dqle --seed 0 --steps 1000000
#     python train.py --agent sac  --seed 1 --steps 1000000 --set lr_actor=1e-4
#     python train.py --agent dqle --seed 0 --steps 3000 --fake-env   (offline test)
#
#   Running the same command again RESUMES from the last
#   checkpoint in runs/<agent>_s<seed>/ckpt/.
#
#   Checkpoints (atomic: written to ckpt_tmp/, then swapped):
#     * every --ckpt-every env steps (at the next episode end),
#     * immediately on Ctrl-C / SIGTERM, a STOP file
#       (runs/<run>/STOP or runs/STOP_ALL), loss of AC power,
#       or a simulator crash.
#   Contents: agent networks + target/EMA nets + optimisers +
#   alpha/log-std parameters + counters, the replay buffer
#   (or PPO rollout), env-step/episode counters, curriculum
#   state and all RNG states (python, numpy, torch, CUDA,
#   harness, agent, buffer).
#   On resume: TensorBoard events after the checkpoint are
#   purged (purge_step) and episodes.csv rows after the
#   checkpoint are dropped, so logs have no duplicates.
#   The episode that was running when a run stopped is
#   discarded from the logs (its transitions stay in the
#   buffer); training restarts with a new episode.
#
#   Exit codes (used by tools/run_queue.py):
#     0 finished   2 stopped by user (STOP/Ctrl-C)
#     3 simulator error (state saved; restart CARLA, rerun)
#     4 on battery power (state saved; rerun when on AC)
#
#   Curriculum (fraction of the step budget):
#     0-5%   empty traffic, lights off
#     5-15%  light traffic, lights off
#     15-30% light traffic, lights on
#     30-50% light/medium (random per episode), lights on
#     50-100% light/medium/heavy (random per episode), lights on
#
#   Run folder runs/<agent>_s<seed>/:
#     config.json   full configuration (agent, env, harness)
#     progress.json live counters and status
#     episodes.csv  one row per finished episode
#     tb/           TensorBoard
#     snapshots/    weights every --snapshot-every steps + final.pt
#     ckpt/         resumable state
#     train.log     text log
# ==========================================================
import argparse
import csv
import glob
import json
import logging
import os
import random
import shutil
import signal
import sys
import time

import numpy as np
import torch

from rl_agents import make_agent
from rl_agents.buffer import ReplayBuffer

EXIT_DONE, EXIT_STOPPED, EXIT_SIM_ERROR, EXIT_POWER = 0, 2, 3, 4

CURRICULUM = [  # (end fraction, traffic choices, lights)
    (0.05, ["empty"], "off"),
    (0.15, ["light"], "off"),
    (0.30, ["light"], "on"),
    (0.50, ["light", "medium"], "on"),
    (1.00, ["light", "medium", "heavy"], "on"),
]

EP_FIELDS = ["episode", "env_steps", "return", "length", "term_reason", "success", "completion",
             "distance", "collisions", "red_violations", "mean_speed", "mean_abs_lateral",
             "steer_oscillation", "traffic", "lights", "route_length", "wall_time",
             "collision_with", "viol_speed", "viol_red_steps", "viol_yellow_dist",
             "viol_yellow_speed", "stuck_vstar", "stuck_lead_gap", "stuck_tl",
             "stuck_tl_dist", "stuck_front_lidar",
             "t_progress", "t_speed", "t_lane", "t_comfort", "t_interaction", "t_event"]


# ----------------------------------------------------------
# helpers
# ----------------------------------------------------------
def parse_kv(items):
    out = {}
    for it in items or []:
        k, v = it.split("=", 1)
        for cast in (int, float):
            try:
                v = cast(v)
                break
            except ValueError:
                pass
        else:
            if v.lower() in ("true", "false"):
                v = v.lower() == "true"
        out[k] = v
    return out


def on_ac_power():
    """True if on mains power, or if this cannot be determined (desktop)."""
    supplies = glob.glob("/sys/class/power_supply/*")
    mains = []
    for p in supplies:
        try:
            with open(os.path.join(p, "type")) as f:
                if f.read().strip() == "Mains":
                    with open(os.path.join(p, "online")) as g:
                        mains.append(g.read().strip() == "1")
        except OSError:
            pass
    return any(mains) if mains else True


# Action mappings (policy space is always [-1, 1]^d):
#   split3 : d=3, throttle = (a0+1)/2, steer = a1, brake = (a2+1)/2
#            (as in the first submission; a policy centred at 0
#            applies throttle 0.5 AND brake 0.5 at the same time)
#   acc2   : d=2, a0 = longitudinal command, throttle = max(a0, 0),
#            brake = max(-a0, 0), steer = a1 (no simultaneous
#            throttle and brake)
ACTION_DIMS = {"split3": 3, "acc2": 2}


def to_env_action(a, mapping="split3"):
    """Policy action -> CARLA (throttle, steer, brake)."""
    a = np.clip(np.asarray(a, np.float32), -1.0, 1.0)
    if mapping == "acc2":
        return np.array([max(a[0], 0.0), a[1], max(-a[0], 0.0)], np.float32)
    return np.array([(a[0] + 1) / 2, a[1], (a[2] + 1) / 2], np.float32)


def warmup_action(rng, mapping="split3"):
    """Biased random action for the warm-up phase (policy space):
    throttle U(0.3, 0.9), steer N(0, 0.1) clipped to +-0.3, no brake.
    (Uniform +-0.3 steering left the route within ~25 m.)"""
    thr = rng.uniform(0.3, 0.9)
    steer = float(np.clip(rng.normal(0.0, 0.1), -0.3, 0.3))
    if mapping == "acc2":
        return np.array([thr, steer], np.float32)
    return np.array([2 * thr - 1, steer, -1.0], np.float32)


def curriculum(frac, rng):
    for end, traffic, lights in CURRICULUM:
        if frac < end:
            return traffic[int(rng.integers(len(traffic)))], lights
    return CURRICULUM[-1][1][int(rng.integers(len(CURRICULUM[-1][1])))], CURRICULUM[-1][2]


def _py(x):
    """numpy / nested -> plain JSON types."""
    if isinstance(x, dict):
        return {str(k): _py(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [_py(v) for v in np.asarray(x).tolist()] if isinstance(x, np.ndarray) else [_py(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return float(x)
    if isinstance(x, (np.integer, int, bool, np.bool_)):
        return x.item() if hasattr(x, "item") else x
    return x if x is None or isinstance(x, str) else str(x)


def atomic_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, default=str)
    os.replace(tmp, path)


class Stopper:
    """Turns SIGINT/SIGTERM into a flag so the loop can save and exit."""

    def __init__(self):
        self.reason = None
        signal.signal(signal.SIGINT, self._h)
        signal.signal(signal.SIGTERM, self._h)

    def _h(self, signum, frame):
        if self.reason is not None:      # second Ctrl-C: hard exit
            raise KeyboardInterrupt
        self.reason = "signal"
        print("\n[train] stop requested - saving checkpoint, please wait...", flush=True)


# ----------------------------------------------------------
# trainer
# ----------------------------------------------------------
class Trainer:
    def __init__(self, args):
        self.args = args
        self.run_name = args.name or f"{args.agent}_s{args.seed}"
        self.run_dir = os.path.join(args.runs, self.run_name)
        os.makedirs(os.path.join(self.run_dir, "snapshots"), exist_ok=True)
        self.ckpt_dir = os.path.join(self.run_dir, "ckpt")
        self._setup_logging()

        self.device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" \
            else args.device
        self.overrides = parse_kv(args.set)
        self.env_overrides = parse_kv(args.env_set)

        # seeds (overwritten by checkpoint RNG states on resume)
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        self.rng = np.random.default_rng(args.seed)

        self.env = self._make_env()
        self.obs_dim = self.env.observation_space.shape[0]
        self.act_dim = ACTION_DIMS[args.action_map]
        self.agent = make_agent(args.agent, self.obs_dim, self.act_dim, self.device, self.overrides)
        self._seed_agent_rngs(args.seed)
        self.buffer = None
        if not self.agent.on_policy:
            self.buffer = ReplayBuffer(self.obs_dim, self.act_dim, args.buffer)
            self.buffer.rng = np.random.default_rng(args.seed + 1)

        self.state = {"env_steps": 0, "episodes": 0, "wall_time": 0.0, "last_ckpt_step": 0,
                      "last_snapshot_step": 0, "status": "running"}
        self.resumed = self._try_resume()
        self._write_config()

        from torch.utils.tensorboard import SummaryWriter
        self.tb = SummaryWriter(os.path.join(self.run_dir, "tb"),
                                purge_step=self.state["env_steps"] if self.resumed else None)
        self._open_episode_csv()
        self.stopper = Stopper()
        self.metrics_acc = {}

    # ---------------- setup ----------------
    def _setup_logging(self):
        self.log = logging.getLogger("train")
        self.log.setLevel(logging.INFO)
        self.log.handlers.clear()
        fmt = logging.Formatter("%(asctime)s %(message)s", "%Y-%m-%d %H:%M:%S")
        for h in (logging.StreamHandler(sys.stdout),
                  logging.FileHandler(os.path.join(self.run_dir, "train.log"))):
            h.setFormatter(fmt)
            self.log.addHandler(h)

    def _make_env(self):
        if self.args.fake_env:
            sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "tools"))
            from fake_env import FakeRouteEnv
            return FakeRouteEnv()
        from rlcarla.envs.carla_env import CarlaEnv, EnvConfig
        cfg = EnvConfig()
        for k, v in self.env_overrides.items():
            if not hasattr(cfg, k):
                raise KeyError(f"unknown env setting {k}")
            setattr(cfg, k, v)
        return CarlaEnv(cfg)

    def _seed_agent_rngs(self, seed):
        if hasattr(self.agent, "_rng"):
            self.agent._rng = np.random.default_rng(seed + 2)

    def _env_config(self):
        if self.args.fake_env:
            return {"fake_env": True}
        return self.env.cfg.to_dict()

    def _write_config(self):
        a = self.args
        import platform
        hw = {"gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
              "cpu": platform.processor() or platform.machine(), "torch": torch.__version__,
              "python": platform.python_version()}
        cfg = {"agent": a.agent, "seed": a.seed, "steps": a.steps, "device": self.device,
               "hardware": hw,
               "agent_cfg": self.agent.cfg, "env_cfg": self._env_config(),
               "harness": {"action_map": a.action_map, "warmup": a.warmup, "update_every": a.update_every,
                           "buffer": a.buffer, "ckpt_every": a.ckpt_every,
                           "snapshot_every": a.snapshot_every, "curriculum": CURRICULUM,
                           "fake_env": a.fake_env},
               "command": " ".join(sys.argv)}
        path = os.path.join(self.run_dir, "config.json")
        if os.path.exists(path):
            with open(path) as f:
                old = json.load(f)
            if old.get("agent_cfg") != json.loads(json.dumps(cfg["agent_cfg"], default=str)):
                self.log.info("[warn] agent config differs from the original run's config.json")
            if old.get("steps") != a.steps:
                self.log.info(f"[info] step budget changed {old.get('steps')} -> {a.steps}")
        atomic_json(path, cfg)

    # ---------------- checkpointing ----------------
    def _rng_states(self):
        st = {"python": random.getstate(), "numpy": np.random.get_state(),
              "torch": torch.get_rng_state(), "harness": self.rng.bit_generator.state}
        if torch.cuda.is_available():
            st["cuda"] = torch.cuda.get_rng_state_all()
        if hasattr(self.agent, "_rng"):
            st["agent"] = self.agent._rng.bit_generator.state
        return st

    def _set_rng_states(self, st):
        random.setstate(st["python"])
        np.random.set_state(st["numpy"])
        torch.set_rng_state(st["torch"].cpu())
        self.rng.bit_generator.state = st["harness"]
        if "cuda" in st and torch.cuda.is_available():
            try:
                torch.cuda.set_rng_state_all([s.cpu() for s in st["cuda"]])
            except RuntimeError:
                pass
        if "agent" in st and hasattr(self.agent, "_rng"):
            self.agent._rng.bit_generator.state = st["agent"]

    def save_checkpoint(self, why):
        t0 = time.time()
        tmp = os.path.join(self.run_dir, "ckpt_tmp")
        old = os.path.join(self.run_dir, "ckpt_old")
        shutil.rmtree(tmp, ignore_errors=True)
        os.makedirs(tmp)
        self.state["last_ckpt_step"] = self.state["env_steps"]
        torch.save({"agent": self.agent.state_dict(), "state": dict(self.state),
                    "rng": self._rng_states(), "agent_name": self.args.agent,
                    "obs_dim": self.obs_dim, "act_dim": self.act_dim},
                   os.path.join(tmp, "agent.pt"))
        if self.buffer is not None:
            self.buffer.save(os.path.join(tmp, "buffer"))
        with open(os.path.join(tmp, "COMPLETE"), "w") as f:
            f.write(str(self.state["env_steps"]))
        # atomic swap: ckpt -> ckpt_old, tmp -> ckpt, drop old
        shutil.rmtree(old, ignore_errors=True)
        if os.path.exists(self.ckpt_dir):
            os.replace(self.ckpt_dir, old)
        os.replace(tmp, self.ckpt_dir)
        shutil.rmtree(old, ignore_errors=True)
        self.log.info(f"[ckpt] saved at {self.state['env_steps']} steps ({why}, "
                      f"{time.time() - t0:.1f}s)")

    def _try_resume(self):
        cand = [d for d in (self.ckpt_dir, os.path.join(self.run_dir, "ckpt_old"))
                if os.path.exists(os.path.join(d, "COMPLETE"))]
        if not cand:
            if os.path.exists(os.path.join(self.run_dir, "episodes.csv")):
                self.log.info("[warn] run folder has logs but no checkpoint - starting from 0 "
                              "and overwriting logs")
                for f in ("episodes.csv",):
                    os.remove(os.path.join(self.run_dir, f))
                shutil.rmtree(os.path.join(self.run_dir, "tb"), ignore_errors=True)
            return False
        d = cand[0]
        ck = torch.load(os.path.join(d, "agent.pt"), map_location=self.device, weights_only=False)
        if ck["agent_name"] != self.args.agent:
            raise RuntimeError(f"checkpoint is for agent {ck['agent_name']}, not {self.args.agent}")
        if ck["act_dim"] != self.act_dim:
            raise RuntimeError(f"checkpoint action dim {ck['act_dim']} != {self.act_dim} "
                               f"(was the run started with a different --action-map?)")
        self.agent.load_state_dict(ck["agent"])
        self.state.update(ck["state"])
        self.state["status"] = "running"
        self._set_rng_states(ck["rng"])
        if self.buffer is not None and os.path.exists(os.path.join(d, "buffer", "meta.json")):
            self.buffer.load(os.path.join(d, "buffer"))
        elif self.buffer is not None and ck["state"].get("status") != "finished":
            raise RuntimeError(f"checkpoint {d} has no replay buffer")
        if self.agent.on_policy and self.agent.ro["rew"]:
            # the interrupted episode will not continue: cut GAE there
            self.agent.ro["trunc"][-1] = 1.0
        self.log.info(f"[resume] from {d}: env_steps={self.state['env_steps']} "
                      f"episodes={self.state['episodes']} "
                      f"buffer={len(self.buffer) if self.buffer is not None else '-'}")
        return True

    def save_snapshot(self, tag):
        path = os.path.join(self.run_dir, "snapshots", f"{tag}.pt")
        torch.save({"weights": self.agent.weights_state_dict(), "agent": self.args.agent,
                    "agent_cfg": self.agent.cfg, "env_steps": self.state["env_steps"],
                    "obs_dim": self.obs_dim, "act_dim": self.act_dim}, path + ".tmp")
        os.replace(path + ".tmp", path)

    # ---------------- logging ----------------
    def _open_episode_csv(self):
        path = os.path.join(self.run_dir, "episodes.csv")
        rows = []
        if self.resumed and os.path.exists(path):
            with open(path) as f:
                rows = [r for r in csv.DictReader(f)
                        if int(r["episode"]) <= self.state["episodes"]]
        self.csv_f = open(path, "w", newline="")
        self.csv_w = csv.DictWriter(self.csv_f, fieldnames=EP_FIELDS)
        self.csv_w.writeheader()
        for r in rows:
            self.csv_w.writerow(r)
        self.csv_f.flush()

    def _log_episode(self, ep):
        s = self.state
        row = {k: ep.get(k, "") for k in EP_FIELDS}
        row.update(episode=s["episodes"], env_steps=s["env_steps"], wall_time=round(s["wall_time"], 1))
        for k, v in (ep.get("terms") or {}).items():      # weighted reward terms, summed
            if f"t_{k}" in row:
                row[f"t_{k}"] = round(float(v), 3)
        self.csv_w.writerow(row)
        self.csv_f.flush()
        st = s["env_steps"]
        self.tb.add_scalar("episode/return", ep["return"], st)
        self.tb.add_scalar("episode/length", ep["length"], st)
        self.tb.add_scalar("episode/success", ep["success"], st)
        self.tb.add_scalar("episode/completion", ep["completion"], st)
        self.tb.add_scalar("episode/mean_speed", ep["mean_speed"], st)
        self.tb.add_scalar("episode/collisions", ep["collisions"], st)
        self.tb.add_scalar("episode/red_violations", ep["red_violations"], st)
        for k, v in (ep.get("terms") or {}).items():
            self.tb.add_scalar(f"terms/{k}", v, st)

    def _acc_metrics(self, m):
        for k, v in m.items():
            a = self.metrics_acc.setdefault(k, [0.0, 0])
            a[0] += float(v)
            a[1] += 1

    def _flush_metrics(self, sps):
        st = self.state["env_steps"]
        for k, (tot, n) in self.metrics_acc.items():
            self.tb.add_scalar(f"train/{k}", tot / max(n, 1), st)
        self.tb.add_scalar("perf/steps_per_sec", sps, st)
        self.metrics_acc = {}

    def _progress(self, sps):
        s = self.state
        atomic_json(os.path.join(self.run_dir, "progress.json"), {
            "agent": self.args.agent, "seed": self.args.seed, "env_steps": s["env_steps"],
            "target_steps": self.args.steps, "episodes": s["episodes"],
            "updates": self.agent.counters.get("updates", 0), "status": s["status"],
            "wall_time_h": round(s["wall_time"] / 3600, 3), "steps_per_sec": round(sps, 1),
            "last_ckpt_step": s["last_ckpt_step"], "updated": time.strftime("%Y-%m-%d %H:%M:%S")})

    def _write_live(self, act, r, ep_ret, info, traffic, lights):
        """Small JSON for tools/live_viewer.py (a few writes per second)."""
        s = self.state
        keep = {k: v for k, v in info.items() if k != "episode"}
        live = {"time": time.time(), "agent": self.args.agent, "run": self.run_name,
                "env_steps": s["env_steps"], "target_steps": self.args.steps,
                "episode": s["episodes"] + 1, "warmup": (not self.agent.on_policy
                                                          and s["env_steps"] < self.args.warmup),
                "policy_action": act, "action_map": self.args.action_map, "reward": r,
                "episode_return": ep_ret, "traffic": traffic, "lights": lights,
                "alpha": getattr(self.agent, "alpha", None), "info": keep}
        try:
            atomic_json(os.path.join(self.run_dir, "live.json"), _py(live))
        except OSError:
            pass

    # ---------------- main loop ----------------
    def _stop_reason(self):
        if self.stopper.reason:
            return "signal"
        if os.path.exists(os.path.join(self.run_dir, "STOP")) or \
                os.path.exists(os.path.join(self.args.runs, "STOP_ALL")):
            return "stopfile"
        return None

    def _reset_env(self):
        s = self.state
        frac = s["env_steps"] / max(self.args.steps, 1)
        traffic, lights = curriculum(frac, self.rng)
        ep_seed = int(self.args.seed * 1_000_003 + s["episodes"]) % (2 ** 31)
        if hasattr(self.env, "set_step_offset"):
            self.env.set_step_offset(s["env_steps"])
        obs, _ = self.env.reset(seed=ep_seed, options={"traffic": traffic, "lights": lights})
        return obs, traffic, lights

    def run(self):
        a, s = self.args, self.state
        if s["env_steps"] >= a.steps:
            self.log.info("[done] run already finished")
            self.finish()
            return EXIT_DONE
        self.log.info(f"[start] {self.run_name} device={self.device} "
                      f"steps {s['env_steps']}/{a.steps}")
        code = EXIT_DONE
        t_last, steps_last, sps = time.time(), s["env_steps"], 0.0
        t_wall = time.time()
        try:
            obs, traffic, lights = self._reset_env()
            ep_ret = 0.0
            while s["env_steps"] < a.steps:
                # ---- act ----
                info_ppo = None
                if self.agent.on_policy:
                    act, info_ppo = self.agent.act_train(obs)
                elif s["env_steps"] < a.warmup:
                    act = warmup_action(self.rng, a.action_map)
                else:
                    act = self.agent.act(obs, deterministic=False)
                obs2, r, term, trunc, info = self.env.step(to_env_action(act, a.action_map))
                s["env_steps"] += 1

                # ---- store / learn ----
                if self.agent.on_policy:
                    self.agent.observe(obs, info_ppo, r, obs2, term, trunc)
                    if self.agent.ready():
                        self._acc_metrics(self.agent.update())
                else:
                    self.buffer.add(obs, act, r, obs2, term)
                    if s["env_steps"] >= a.warmup and s["env_steps"] % a.update_every == 0 \
                            and len(self.buffer) >= self.agent.cfg.get("batch_size", 256):
                        self._acc_metrics(self.agent.update(self.buffer))
                obs = obs2
                ep_ret += r
                if a.live_every and s["env_steps"] % a.live_every == 0:
                    self._write_live(act, r, ep_ret, info, traffic, lights)

                # ---- periodic bookkeeping ----
                if s["env_steps"] % 1000 == 0:
                    now = time.time()
                    sps = (s["env_steps"] - steps_last) / max(now - t_last, 1e-6)
                    t_last, steps_last = now, s["env_steps"]
                    s["wall_time"] += now - t_wall
                    t_wall = now
                    self._flush_metrics(sps)
                    self._progress(sps)
                    if s["env_steps"] % 10_000 == 0:
                        self.log.info(f"[{self.run_name}] {s['env_steps']}/{a.steps} "
                                      f"ep={s['episodes']} {sps:.1f} steps/s "
                                      f"traffic={traffic} lights={lights}")
                    if not a.no_ac_check and not on_ac_power():
                        self.log.info("[power] on battery - saving and exiting")
                        s["status"] = "paused_power"
                        code = EXIT_POWER
                        break
                if s["env_steps"] - s["last_snapshot_step"] >= a.snapshot_every:
                    s["last_snapshot_step"] = s["env_steps"]
                    self.save_snapshot(f"step_{s['env_steps']:07d}")
                why = self._stop_reason()
                if why:
                    self.log.info(f"[stop] {why}")
                    s["status"] = "stopped"
                    code = EXIT_STOPPED
                    break

                # ---- episode end ----
                if term or trunc:
                    s["episodes"] += 1
                    s["wall_time"] += time.time() - t_wall
                    t_wall = time.time()
                    if "episode" in info:
                        self._log_episode(info["episode"])
                    if s["env_steps"] - s["last_ckpt_step"] >= a.ckpt_every:
                        self.save_checkpoint("periodic")
                    obs, traffic, lights = self._reset_env()
                    ep_ret = 0.0
        except KeyboardInterrupt:
            self.log.info("[stop] hard interrupt - saving")
            s["status"] = "stopped"
            code = EXIT_STOPPED
        except Exception as e:  # simulator / connection errors
            self.log.exception(f"[error] {type(e).__name__}: {e}")
            s["status"] = "sim_error"
            code = EXIT_SIM_ERROR
        s["wall_time"] += time.time() - t_wall
        if code == EXIT_DONE:
            s["status"] = "finished"
        try:
            self.save_checkpoint(s["status"])
        except Exception as e:
            self.log.exception(f"[error] checkpoint failed: {e}")
        self._progress(sps)
        if code == EXIT_DONE:
            self.finish()
        self.close()
        return code

    def finish(self):
        self.save_snapshot("final")
        # the replay buffer (~1.2 GB for 500k steps) is only needed to resume;
        # drop it once the run is finished (agent.pt in ckpt/ is kept)
        if not self.args.keep_buffer:
            shutil.rmtree(os.path.join(self.ckpt_dir, "buffer"), ignore_errors=True)
        self.log.info(f"[done] {self.run_name}: {self.state['env_steps']} steps, "
                      f"{self.state['episodes']} episodes, "
                      f"{self.state['wall_time'] / 3600:.2f} h")

    def close(self):
        try:
            self.csv_f.close()
            self.tb.close()
        finally:
            try:
                self.env.close()
            except Exception:
                pass


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--agent", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=1_000_000, help="env-step budget")
    p.add_argument("--name", default=None, help="run folder name (default <agent>_s<seed>)")
    p.add_argument("--runs", default="runs")
    p.add_argument("--set", nargs="*", default=[], help="agent overrides key=value")
    p.add_argument("--env-set", nargs="*", default=[], help="EnvConfig overrides KEY=value")
    p.add_argument("--device", default="auto")
    p.add_argument("--warmup", type=int, default=10_000, help="random-action steps (off-policy)")
    p.add_argument("--update-every", type=int, default=2)
    p.add_argument("--buffer", type=int, default=500_000)
    p.add_argument("--ckpt-every", type=int, default=20_000)
    p.add_argument("--snapshot-every", type=int, default=100_000)
    p.add_argument("--action-map", default="split3", choices=list(ACTION_DIMS),
                   help="policy-to-CARLA action mapping (see ACTION_DIMS)")
    p.add_argument("--live-every", type=int, default=5,
                   help="write runs/<run>/live.json every N steps for the live viewer (0 = off)")
    p.add_argument("--keep-buffer", action="store_true",
                   help="keep the replay buffer in ckpt/ after the run finishes")
    p.add_argument("--fake-env", action="store_true", help="CARLA-free test environment")
    p.add_argument("--no-ac-check", action="store_true")
    args = p.parse_args()
    if not args.no_ac_check and not on_ac_power():
        print("[train] laptop is on battery - plug in AC power (or pass --no-ac-check)")
        sys.exit(EXIT_POWER)
    sys.exit(Trainer(args).run())


if __name__ == "__main__":
    main()
