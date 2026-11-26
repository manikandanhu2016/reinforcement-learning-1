# ==========================================================
# tools/evaluate.py
# ----------------------------------------------------------
# Description:
#   Evaluation of trained policies (revision R2). Every method
#   is evaluated identically: greedy (deterministic) actions
#   with each method's own action rule, the same routes, the
#   same traffic seeds and the same episode counts.
#
#   Suites
#     main   : fixed waypoint routes R1-R5 (Town03) x traffic
#              densities. R1-R3 test route following (no traffic
#              lights on them), R4-R5 are signalised corridors.
#     noise  : Gaussian noise added to the NORMALISED observation
#              (all 600 features, clipped to [-1, 1]) on R1 and R3.
#     town05 : unseen map, fixed random routes (same for every
#              method, chosen by the episode seed).
#
#   Evaluation-only environment changes (same for all methods):
#     red-light violations are counted, not terminal, so
#     compliance over a whole corridor can be measured; all
#     other terminations are as in training.
#
#   Outputs (results/eval/<suite>/<model>/):
#     episodes.csv   one row per episode (outcome, completion,
#                    distance, per-km rates, speed vs target speed,
#                    lateral error = ATE w.r.t. the planned route,
#                    smoothness, stops at red, endpoint, latency)
#     candidates.csv decision-level candidate analysis every
#                    --cand-every steps (multimodality evidence):
#                    for stochastic / multi-candidate policies, K
#                    action samples at the current state, their
#                    spread, whether both braking and accelerating
#                    options are present, a bimodality test (1- vs
#                    2-component mixture, BIC + Ashman's D > 2, so a
#                    wide single peak does NOT count), the critic's
#                    spread over them, and the "mode-averaging gap"
#                    Q(s, chosen) - Q(s, mean of candidates)
#     traj/*.npz     per-step trajectory and controls (path and
#                    control-signal figures)
#   Re-running skips episodes already in episodes.csv.
#
#   Time limit: route length / 2 m/s + 120 s (training used
#   + 30 s). The routes R4/R5 have four signalised junctions;
#   with the training slack a car that waits at every red light
#   could run out of time while a car that runs the lights would
#   not, so evaluation gives enough time to obey every light.
#   Cars that stop without reason are still ended as "stuck".
#
#   Stuck rule in evaluation: a stop longer than 5 s is excused
#   only by a red/yellow light ahead or a real actor ahead. In
#   training the lidar front sector could also excuse it, and on
#   steep uphill approaches lidar returns from the rising road
#   surface made an empty junction look blocked, so a car frozen
#   on a green light ran into the time limit instead of being
#   recorded as stuck. The policies' observations are unchanged.
#
#   Collisions carry a fault class from the environment
#   (collision_fault: ego / npc / side, plus bearing and both
#   speeds at contact), so NPC-caused crashes can be reported
#   separately; every collision still ends the episode.
#
#   Evaluation-time variants (no retraining):
#     --set key=value   overrides the agent's config for acting,
#                       e.g. n_candidates=1 evaluates a trained
#                       DQL-E with a single candidate (K-sweep)
#     --tag NAME        results go to <model>@NAME and the method
#                       label becomes <method>@NAME, so variants sit
#                       next to the original in the same summary
#     --speed-cap-kmh X environment speed limiter for every method
#                       (speed-matched comparison); use with
#                       --suite-name, e.g. main_cap25
#     --models accepts shell patterns, e.g. 'dqle_eta*'
#
#   Usage (CARLA running, NOTHING else training on it):
#     python tools/evaluate.py --suite main --models all --episodes 5
#     python tools/evaluate.py --suite main --models dqle_s0 sac_s0 --routes R1 R4
#     python tools/evaluate.py --suite noise --models all --episodes 5
#     python tools/evaluate.py --suite town05 --models all --episodes 5
#     python tools/evaluate.py --suite main --models dqle_s0 --set n_candidates=1 --tag K1
#     python tools/evaluate.py --suite main --models all --speed-cap-kmh 25 --suite-name main_cap25
#     python tools/evaluate.py --suite main --models all --fake-env   (offline test)
# ==========================================================
import argparse
import csv
import fnmatch
import glob
import json
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
from rl_agents import make_agent  # noqa: E402
from rl_agents.nets import repeat_states  # noqa: E402
from train import to_env_action  # noqa: E402

TRAFFIC_SEED_BASE = 10_000          # traffic seed = base + 100 * condition + episode
EP_SEED_BASE = 20_000
TL_RED, TL_YELLOW, TL_GREEN = 1, 2, 3
DT = 0.05

EP_FIELDS = [
    "suite", "model", "method", "seed", "variant", "n_candidates", "speed_cap_kmh",
    "route", "traffic", "noise", "episode", "traffic_seed",
    "success", "term_reason", "completion", "route_length", "distance_m", "steps", "time_s",
    "collisions", "collision_with", "collision_fault", "collision_bearing_deg",
    "collision_ego_speed", "collision_other_speed", "red_violations", "red_lights_seen", "stops_at_red",
    "mean_stop_gap_m", "timeouts", "collisions_per_km", "red_violations_per_km",
    "mean_speed", "mean_speed_moving", "mean_target_speed", "speed_ratio", "time_below_target",
    "ate_mean", "ate_max", "heading_err_mean", "steer_osc", "jerk_mean", "accel_abs_mean",
    "end_x", "end_y", "goal_dist_end", "return",
    "lat_mean_ms", "lat_p50_ms", "lat_p95_ms", "lat_p99_ms",
]
CAND_FIELDS = ["suite", "model", "method", "route", "traffic", "noise", "episode", "step",
               "speed", "target_speed", "tl_state", "tl_dist", "command", "k",
               "std_long", "std_steer", "frac_brake", "frac_throttle", "both_modes",
               "bimodal_long", "sep_long", "bic_gain_long", "bimodal_steer", "sep_steer",
               "bic_gain_steer",
               "q_spread", "q_chosen", "q_meanaction", "mode_avg_gap",
               "chosen_long", "chosen_steer", "mean_long", "mean_steer"]


# ----------------------------------------------------------
def find_models(runs, names, snapshot):
    out = []
    dirs = sorted(d for d in glob.glob(os.path.join(runs, "*")) if os.path.isdir(d))
    for d in dirs:
        name = os.path.basename(d)
        if names != ["all"] and not any(fnmatch.fnmatchcase(name, n) for n in names):
            continue
        snap = os.path.join(d, "snapshots", f"{snapshot}.pt")
        if os.path.exists(snap):
            out.append((name, d, snap))
        elif names != ["all"] and name in names:
            print(f"[warn] {name}: no snapshots/{snapshot}.pt - skipped")
    return out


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
        if v in ("True", "False"):
            v = v == "True"
        out[k] = v
    return out


def load_policy(run_dir, snap_path, device, overrides=None):
    ck = torch.load(snap_path, map_location=device, weights_only=False)
    with open(os.path.join(run_dir, "config.json")) as f:
        cfg = json.load(f)
    name = os.path.basename(run_dir)
    method = name.rsplit("_s", 1)[0]
    agent_name = cfg["agent"]
    acfg = dict(ck["agent_cfg"])
    for k, v in (overrides or {}).items():
        if k not in acfg:
            raise SystemExit(f"--set {k}: not a config key of {agent_name} ({name})")
        acfg[k] = v
    agent = make_agent(agent_name, ck["obs_dim"], ck["act_dim"], device, acfg)
    agent.load_weights(ck["weights"])
    for net in agent.nets.values():
        net.eval()
    return agent, cfg, method, int(cfg["seed"])


def sync(device):
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()


# ----------------------------------------------------------
def bimodality(x, iters=60):
    """Is a 1-D sample genuinely two-peaked?

    Fits 1- and 2-component Gaussian mixtures (EM) and returns
    (is_bimodal, separation, bic_gain). Bimodal means: the
    2-component model has the lower BIC by > 10 AND the two means
    are separated by more than 2 x the larger component SD
    (Ashman's D > 2), each component holding >= 10% of samples,
    and both means inside (-0.75, 0.75) (saturation at the action
    limits is not counted as a mode).
    A wide single-peaked distribution (e.g. a broad Gaussian)
    fails the separation test."""
    x = np.asarray(x, np.float64)
    n = len(x)
    if n < 10 or x.std() < 1e-6:
        return 0, 0.0, 0.0
    ll1 = np.sum(-0.5 * ((x - x.mean()) / x.std()) ** 2 - np.log(x.std() * np.sqrt(2 * np.pi)))
    bic1 = -2 * ll1 + 2 * np.log(n)
    mu = np.percentile(x, [25, 75]).astype(np.float64)
    sd = np.full(2, x.std() / 2 + 1e-3)
    pi = np.array([0.5, 0.5])
    for _ in range(iters):
        lp = -0.5 * ((x[:, None] - mu) / sd) ** 2 - np.log(sd * np.sqrt(2 * np.pi)) + np.log(pi + 1e-12)
        mx = lp.max(1, keepdims=True)
        r = np.exp(lp - mx); r /= r.sum(1, keepdims=True)
        nk = r.sum(0) + 1e-9
        pi = nk / n
        mu = (r * x[:, None]).sum(0) / nk
        sd = np.sqrt((r * (x[:, None] - mu) ** 2).sum(0) / nk) + 1e-3
    lp = -0.5 * ((x[:, None] - mu) / sd) ** 2 - np.log(sd * np.sqrt(2 * np.pi)) + np.log(pi + 1e-12)
    mx = lp.max(1)
    ll2 = np.sum(mx + np.log(np.exp(lp - mx[:, None]).sum(1)))
    bic2 = -2 * ll2 + 5 * np.log(n)
    sep = abs(mu[0] - mu[1]) / max(sd.max(), 1e-6)
    ashman = np.sqrt(2) * abs(mu[0] - mu[1]) / np.sqrt(sd[0] ** 2 + sd[1] ** 2)
    # a "mode" made of samples piled up at the action limit (tanh /
    # clamp saturation) is not a decision mode: both means must be
    # inside (-0.75, 0.75)
    interior = bool(np.all(np.abs(mu) < 0.75))
    ok = (bic1 - bic2 > 10) and ashman > 2 and pi.min() >= 0.1 and interior
    return int(ok), float(sep), float(bic1 - bic2)


@torch.no_grad()
def candidate_analysis(agent, obs, chosen, K=50):
    """Sample K actions the policy could take in this state.

    Diffusion methods: K reverse-diffusion samples (this is the
    candidate set DQL-E / QVPO select from). SAC / PPO: K samples
    from the Gaussian. TD3: deterministic -> skipped.
    Returns a dict or None."""
    s = agent._t(obs).reshape(1, -1)
    sk = repeat_states(s, K)
    if hasattr(agent, "actor") and hasattr(agent.actor, "sample"):        # diffusion
        cand = agent.actor.sample(sk)
    elif agent.name in ("sac",) or getattr(agent, "name", "") == "sac":
        cand, _ = agent.actor(sk)
    elif getattr(agent, "on_policy", False):                             # PPO
        cand = agent._dist(sk).sample().clamp(-1, 1)
    else:
        return None
    c = cand.cpu().numpy()
    out = {"k": K, "std_long": float(c[:, 0].std()),
           "std_steer": float(c[:, 1].std()) if c.shape[1] > 1 else 0.0,
           "frac_brake": float((c[:, 0] < -0.1).mean()),
           "frac_throttle": float((c[:, 0] > 0.1).mean()),
           "mean_long": float(c[:, 0].mean()),
           "mean_steer": float(c[:, 1].mean()) if c.shape[1] > 1 else 0.0,
           "chosen_long": float(chosen[0]),
           "chosen_steer": float(chosen[1]) if len(chosen) > 1 else 0.0}
    out["both_modes"] = int(out["frac_brake"] >= 0.1 and out["frac_throttle"] >= 0.1)
    bl, sl, gl = bimodality(c[:, 0])
    bs, ss, gs = bimodality(c[:, 1]) if c.shape[1] > 1 else (0, 0.0, 0.0)
    out.update(bimodal_long=bl, sep_long=sl, bic_gain_long=gl,
               bimodal_steer=bs, sep_steer=ss, bic_gain_steer=gs)
    critic = getattr(agent, "critic", None)
    if critic is not None:
        q = critic.q_min(sk, cand).squeeze(-1).cpu().numpy()
        a_sel = torch.as_tensor(np.asarray(chosen, np.float32), device=s.device).reshape(1, -1)
        a_mean = cand.mean(0, keepdim=True)
        q_sel = float(critic.q_min(s, a_sel))
        q_mean = float(critic.q_min(s, a_mean))
        out.update(q_spread=float(q.max() - q.min()), q_chosen=q_sel, q_meanaction=q_mean,
                   mode_avg_gap=q_sel - q_mean)
    return out


def make_env(args):
    if args.fake_env:
        from fake_env import FakeRouteEnv
        return FakeRouteEnv()
    from rlcarla.envs.carla_env import CarlaEnv, EnvConfig
    cfg = EnvConfig()
    cfg.PORT = args.port
    cfg.TM_PORT = args.tm_port
    cfg.RED_VIOLATION_DONE = False            # count violations, keep driving
    cfg.TIME_SLACK_S = args.time_slack        # waiting at red lights must not cause timeouts
    cfg.STUCK_REAL_OBSTACLES = True           # a stop is excused only by lights or real actors
    if args.suite == "town05":
        cfg.MAP = "Town05"
    if args.speed_cap_kmh:
        cfg.SPEED_CAP_MS = args.speed_cap_kmh / 3.6
    return CarlaEnv(cfg)


def conditions(args):
    if args.suite == "main":
        for r in args.routes:
            for t in args.traffic:
                yield r, t, 0.0
    elif args.suite == "noise":
        for r in (args.routes if args.routes != ["R1", "R2", "R3", "R4", "R5"] else ["R1", "R3"]):
            for sig in args.noise:
                for t in (args.traffic if args.traffic != ["empty", "light", "medium", "heavy"]
                          else ["medium"]):
                    yield r, t, sig
    elif args.suite == "town05":
        for t in (args.traffic if args.traffic != ["empty", "light", "medium", "heavy"]
                  else ["empty", "medium"]):
            yield "T05", t, 0.0


def done_keys(path):
    if not os.path.exists(path):
        return set()
    with open(path) as f:
        return {(r["route"], r["traffic"], r["noise"], r["episode"]) for r in csv.DictReader(f)}


def xy(env):
    v = getattr(env, "vehicle", None)
    if v is not None:
        loc = v.get_location()
        return float(loc.x), float(loc.y)
    return float(getattr(env, "s", 0.0)), float(getattr(env, "lat", 0.0))


# ----------------------------------------------------------
def run_episode(env, agent, cfg, rng, route, traffic, noise, ep_idx, cond_idx, args, cand_w,
                meta):
    action_map = cfg.get("harness", {}).get("action_map", "split3")
    tseed = TRAFFIC_SEED_BASE + 100 * cond_idx + ep_idx
    ep_seed = EP_SEED_BASE + 100 * cond_idx + ep_idx
    opts = {"traffic": traffic, "lights": "on", "traffic_seed": tseed}
    if route != "T05":
        opts["route"] = route
    obs, _ = env.reset(seed=ep_seed, options=opts)
    plan = getattr(env, "_plan", None)
    goal = plan.points[-1] if plan is not None else None

    T = {k: [] for k in ("x", "y", "speed", "vstar", "steer", "throttle", "brake", "lat",
                         "hdg", "tl", "tl_dist", "cmd", "pol_long", "pol_steer")}
    lat_ms, ret, steps = [], 0.0, 0
    stops_at_red, stop_gaps, prev_tl, red_seen = 0, [], 0, 0
    stopped_flag = False
    info, term, trunc = {}, False, False
    while True:
        o = obs
        if noise > 0:
            o = np.clip(obs + rng.normal(0.0, noise, size=obs.shape), -1.0, 1.0).astype(np.float32)
        sync(agent.device)
        t0 = time.perf_counter()
        a = agent.act(o, deterministic=True)
        sync(agent.device)
        lat_ms.append((time.perf_counter() - t0) * 1000.0)
        if args.cand_every and steps % args.cand_every == 0 and cand_w is not None:
            ca = candidate_analysis(agent, o, a, args.cand_k)
            if ca is not None:
                row = dict(meta, route=route, traffic=traffic, noise=noise, episode=ep_idx,
                           step=steps, speed=round(info.get("speed", 0.0), 3),
                           target_speed=round(info.get("target_speed", 0.0), 3),
                           tl_state=info.get("tl_state", 0), tl_dist=info.get("tl_dist"),
                           command=info.get("command"))
                row.update({k: (round(v, 5) if isinstance(v, float) else v) for k, v in ca.items()})
                cand_w.writerow({k: row.get(k, "") for k in CAND_FIELDS})
        obs, r, term, trunc, info = env.step(to_env_action(a, action_map))
        ret += r
        steps += 1
        x, y = xy(env)
        app = info.get("applied_action", to_env_action(a, action_map))
        tl, tld = int(info.get("tl_state", 0) or 0), info.get("tl_dist")
        v = float(info.get("speed", 0.0))
        T["x"].append(x); T["y"].append(y); T["speed"].append(v)
        T["vstar"].append(float(info.get("target_speed", 0.0)))
        T["throttle"].append(float(app[0])); T["steer"].append(float(app[1]))
        T["brake"].append(float(app[2]))
        T["lat"].append(float(info.get("lateral", 0.0)))
        T["hdg"].append(float(info.get("heading_err", 0.0)))
        T["tl"].append(tl); T["tl_dist"].append(-1.0 if tld is None else float(tld))
        T["cmd"].append(int(info.get("command", 0) or 0))
        T["pol_long"].append(float(a[0])); T["pol_steer"].append(float(a[1]))
        # stops at red: car comes to rest with a red light within 15 m ahead
        if tl == TL_RED and tld is not None and tld < 15.0 and v < 0.3:
            if not stopped_flag:
                stops_at_red += 1
                stop_gaps.append(float(tld))
                stopped_flag = True
        elif v > 1.0:
            stopped_flag = False
        if tl in (TL_RED, TL_YELLOW) and prev_tl not in (TL_RED, TL_YELLOW):
            red_seen += 1
        prev_tl = tl
        if term or trunc:
            break

    ep = info.get("episode", {})
    S = {k: np.asarray(vv, dtype=np.float32) for k, vv in T.items()}
    dist = float(ep.get("distance", 0.0))
    km = max(dist / 1000.0, 1e-6)
    moving = S["speed"] > 0.5
    tgt = S["vstar"] > 1.0
    speed_ratio = float(np.mean(S["speed"][tgt] / S["vstar"][tgt])) if tgt.any() else float("nan")
    below = float(np.mean(S["speed"][tgt] < 0.8 * S["vstar"][tgt])) if tgt.any() else float("nan")
    acc = np.diff(S["speed"]) / DT if len(S["speed"]) > 1 else np.zeros(1)
    jerk = np.abs(np.diff(acc)) / DT if len(acc) > 1 else np.zeros(1)
    lat = np.asarray(lat_ms)
    end_x, end_y = (S["x"][-1], S["y"][-1]) if steps else (0.0, 0.0)
    goal_d = float(np.hypot(goal[0] - end_x, goal[1] - end_y)) if goal is not None else float("nan")
    reason = ep.get("term_reason", "timeout" if trunc else "")
    rec = dict(meta, route=route, traffic=traffic, noise=noise, episode=ep_idx, traffic_seed=tseed,
               success=int(ep.get("success", 0)), term_reason=reason,
               completion=ep.get("completion", ""), route_length=ep.get("route_length", ""),
               distance_m=round(dist, 2), steps=steps, time_s=round(steps * DT, 2),
               collisions=int(ep.get("collisions", 0)), collision_with=ep.get("collision_with", ""),
               collision_fault=ep.get("collision_fault", ""),
               collision_bearing_deg=ep.get("collision_bearing_deg", ""),
               collision_ego_speed=ep.get("collision_ego_speed", ""),
               collision_other_speed=ep.get("collision_other_speed", ""),
               red_violations=int(ep.get("red_violations", 0)), red_lights_seen=red_seen,
               stops_at_red=stops_at_red,
               mean_stop_gap_m=round(float(np.mean(stop_gaps)), 2) if stop_gaps else "",
               timeouts=int(reason == "timeout"),
               collisions_per_km=round(int(ep.get("collisions", 0)) / km, 4) if dist > 1 else "",
               red_violations_per_km=round(int(ep.get("red_violations", 0)) / km, 4) if dist > 1 else "",
               mean_speed=round(float(S["speed"].mean()), 3) if steps else 0.0,
               mean_speed_moving=round(float(S["speed"][moving].mean()), 3) if moving.any() else 0.0,
               mean_target_speed=round(float(S["vstar"].mean()), 3) if steps else 0.0,
               speed_ratio=round(speed_ratio, 4), time_below_target=round(below, 4),
               ate_mean=round(float(np.abs(S["lat"]).mean()), 4) if steps else 0.0,
               ate_max=round(float(np.abs(S["lat"]).max()), 4) if steps else 0.0,
               heading_err_mean=round(float(np.abs(S["hdg"]).mean()), 3) if steps else 0.0,
               steer_osc=round(float(np.abs(np.diff(S["steer"])).mean()), 5) if steps > 1 else 0.0,
               jerk_mean=round(float(jerk.mean()), 4), accel_abs_mean=round(float(np.abs(acc).mean()), 4),
               end_x=round(float(end_x), 2), end_y=round(float(end_y), 2),
               goal_dist_end=round(goal_d, 2), **{"return": round(float(ret), 3)},
               lat_mean_ms=round(float(lat.mean()), 4), lat_p50_ms=round(float(np.percentile(lat, 50)), 4),
               lat_p95_ms=round(float(np.percentile(lat, 95)), 4),
               lat_p99_ms=round(float(np.percentile(lat, 99)), 4))
    return rec, S


# ----------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--suite", choices=["main", "noise", "town05"], default="main")
    p.add_argument("--runs", default="runs")
    p.add_argument("--models", nargs="+", default=["all"], help="run folder names or 'all'")
    p.add_argument("--snapshot", default="final", help="final | step_0100000 ...")
    p.add_argument("--routes", nargs="+", default=["R1", "R2", "R3", "R4", "R5"])
    p.add_argument("--traffic", nargs="+", default=["empty", "light", "medium", "heavy"])
    p.add_argument("--noise", nargs="+", type=float, default=[0.05, 0.10, 0.20])
    p.add_argument("--episodes", type=int, default=5)
    p.add_argument("--cand-every", type=int, default=10, help="candidate analysis every N steps (0=off)")
    p.add_argument("--cand-k", type=int, default=50)
    p.add_argument("--out", default="results/eval")
    p.add_argument("--port", type=int, default=2000)
    p.add_argument("--tm-port", type=int, default=8000)
    p.add_argument("--device", default="auto")
    p.add_argument("--no-traj", action="store_true", help="do not save per-step trajectories")
    p.add_argument("--set", nargs="*", default=[], help="agent config overrides for acting, key=value")
    p.add_argument("--tag", default="", help="variant label: output <model>@TAG, method <method>@TAG")
    p.add_argument("--speed-cap-kmh", type=float, default=0.0, help="environment speed limiter (0 = default 40)")
    p.add_argument("--time-slack", type=float, default=120.0,
                   help="time limit = route length / 2 m/s + this many seconds (training: 30)")
    p.add_argument("--suite-name", default="", help="output folder name for the suite (default = --suite)")
    p.add_argument("--fake-env", action="store_true")
    args = p.parse_args()
    overrides = parse_kv(args.set)
    if overrides and not args.tag:
        raise SystemExit("--set changes the policy: give it a --tag so results are not mixed")
    suite_name = args.suite_name or args.suite
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device

    models = find_models(args.runs, args.models, args.snapshot)
    if not models:
        print("no models found"); return
    conds = list(conditions(args))
    print(f"[eval] suite={args.suite} models={len(models)} conditions={len(conds)} "
          f"episodes={args.episodes} -> {len(models) * len(conds) * args.episodes} episodes")
    env = make_env(args)
    try:
        for mi, (name, run_dir, snap) in enumerate(models):
            agent, cfg, method, seed = load_policy(run_dir, snap, device, overrides)
            label = f"{name}@{args.tag}" if args.tag else name
            if args.tag:
                method = f"{method}@{args.tag}"
            out_dir = os.path.join(args.out, suite_name, label)
            os.makedirs(os.path.join(out_dir, "traj"), exist_ok=True)
            ep_path = os.path.join(out_dir, "episodes.csv")
            cand_path = os.path.join(out_dir, "candidates.csv")
            done = done_keys(ep_path)
            new_ep = not os.path.exists(ep_path)
            new_c = not os.path.exists(cand_path)
            fe = open(ep_path, "a", newline="")
            fc = open(cand_path, "a", newline="")
            we = csv.DictWriter(fe, fieldnames=EP_FIELDS)
            wc = csv.DictWriter(fc, fieldnames=CAND_FIELDS)
            if new_ep:
                we.writeheader()
            if new_c:
                wc.writeheader()
            meta = {"suite": suite_name, "model": label, "method": method, "seed": seed}
            extra = {"variant": args.tag or "", "speed_cap_kmh": args.speed_cap_kmh or 40.0,
                     "n_candidates": getattr(agent, "cfg", {}).get("n_candidates", "")}
            rng = np.random.default_rng(12345)
            t_model = time.time()
            for ci, (route, traffic, noise) in enumerate(conds):
                for e in range(args.episodes):
                    key = (route, traffic, str(noise), str(e))
                    if key in done:
                        continue
                    rng = np.random.default_rng(1000 * ci + e)       # same noise draws per method
                    rec, S = run_episode(env, agent, cfg, rng, route, traffic, noise, e, ci, args,
                                         wc, {k: meta[k] for k in ("suite", "model", "method")})
                    rec.update(seed=seed, **extra)
                    we.writerow({k: rec.get(k, "") for k in EP_FIELDS})
                    fe.flush(); fc.flush()
                    if not args.no_traj:
                        np.savez_compressed(os.path.join(
                            out_dir, "traj", f"{route}_{traffic}_n{noise}_e{e}.npz"), **S)
                    print(f"[{mi + 1}/{len(models)} {label}] {route} {traffic:6s} noise={noise} "
                          f"ep{e}: {rec['term_reason']:14s} comp={float(rec['completion'] or 0):.2f} "
                          f"viol={rec['red_violations']} coll={rec['collisions']} "
                          f"{rec['steps']} steps", flush=True)
            fe.close(); fc.close()
            print(f"[eval] {label} done in {(time.time() - t_model) / 60:.1f} min")
    finally:
        try:
            env.close()
        except Exception:
            pass


if __name__ == "__main__":
    main()
