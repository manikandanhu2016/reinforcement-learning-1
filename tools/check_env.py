# ==========================================================
# tools/check_env.py
# ----------------------------------------------------------
# Description:
#   End-to-end check of the revision R2 environment with a
#   scripted (non-learning) controller, run with CARLA open.
#
#   The controller follows the planned route with pure
#   pursuit on the observation's route waypoints and holds
#   the environment's target speed v* with a P controller.
#   Because v* already includes red-light stopping and car
#   following, a correct environment lets this controller
#   finish routes, stop at red lights and avoid most rear-end
#   collisions. Failures here point at environment bugs, not
#   at RL.
#
#   Checks and prints, per episode:
#     route name/length, number of stop lines matched,
#     termination reason, completion, red-light violations,
#     collisions, mean speed, return and summed reward terms.
#   And overall:
#     observation shape / NaN / range checks,
#     simulator throughput (steps per second) -> used to fix
#     the training step budget.
#
#   Usage (from the repo root, CARLA running):
#     python tools/check_env.py --episodes 3                  # random routes
#     python tools/check_env.py --route R1 --traffic light --lights on
#     python tools/check_env.py --route R3 --show --realtime  # watch it at real speed
#     python tools/check_env.py --episodes 4 --lights on --min-stops 2
#                               (random routes with >= 2 traffic lights)
# ==========================================================
import argparse
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rlcarla.core import obs_builder as ob                # noqa: E402
from rlcarla.envs.carla_env import CarlaEnv, EnvConfig    # noqa: E402


def scripted_action(obs, v_star, speed):
    """Pure pursuit on the newest frame's route waypoints + P speed."""
    f = ob.newest_frame(obs)
    wp = f[ob.SL_WP].reshape(-1, 2) * ob.MAX_WP_DIST      # ego frame, metres
    look = max(4.0, 0.9 * speed + 3.0)
    d = np.linalg.norm(wp, axis=1)
    k = int(np.argmax(d >= look)) if np.any(d >= look) else len(wp) - 1
    x, y = wp[k]
    curvature = 2.0 * y / max(x * x + y * y, 1e-3)
    steer = float(np.clip(math.atan(2.87 * curvature) / math.radians(70.0), -1.0, 1.0))
    err = v_star - speed
    if err >= 0:
        throttle, brake = float(np.clip(0.35 * err + 0.25, 0.0, 0.8)), 0.0
    else:
        throttle, brake = 0.0, float(np.clip(-0.4 * err, 0.0, 1.0))
    if v_star < 0.3 and speed < 0.5:
        throttle, brake = 0.0, 1.0
    return np.array([throttle, steer, brake], dtype=np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--route", default=None, help="R1 | R2 | R3 (default: random)")
    ap.add_argument("--traffic", default="empty")
    ap.add_argument("--lights", default="off")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--show", action="store_true", help="spectator follows the ego")
    ap.add_argument("--no-render", action="store_true", help="CARLA no_rendering_mode")
    ap.add_argument("--realtime", action="store_true", help="slow to 20 steps/s for watching")
    ap.add_argument("--min-stops", type=int, default=0,
                    help="random routes: resample until >= this many stop lines")
    args = ap.parse_args()

    cfg = EnvConfig()
    cfg.TRAFFIC_LIGHTS = args.lights
    cfg.RED_VIOLATION_DONE = False          # count violations, keep driving
    if args.show:
        cfg.HEADLESS = False
        cfg.SPECTATOR_MODE = "follow"
    cfg.NO_RENDERING_MODE = args.no_render
    env = CarlaEnv(cfg)

    total_steps, t_sim = 0, 0.0
    bad = []
    try:
        for ep in range(args.episodes):
            tries, seed = 0, args.seed + 1000 * ep
            while True:
                obs, info = env.reset(seed=seed,
                                      options={"route": args.route, "traffic": args.traffic,
                                               "lights": args.lights})
                if args.route or len(env._tls.stops) >= args.min_stops or tries >= 30:
                    break
                tries, seed = tries + 1, seed + 1
            print(f"\n[ep {ep}] route={info['route']} length={info['route_length']:.0f} m "
                  f"stop_lines={len(env._tls.stops)} traffic={info['traffic']} "
                  f"lights={info['lights']} max_steps={info['max_steps']}")
            cmds = np.bincount(env._plan.commands, minlength=4)
            print(f"   route points per command [follow,left,right,straight] = {cmds.tolist()}"
                  f" | stop lines at s = {[round(x, 1) for x, _ in env._tls.stops]}")
            if args.show:
                env.draw_route(life_time=120.0)
            assert obs.shape == (ob.OBS_DIM,), obs.shape
            v_star, speed, done = 11.1, 0.0, False
            t0 = t_step = time.time()
            diag = []    # per-step lane diagnostics
            while not done:
                a = scripted_action(obs, v_star, speed)
                obs, r, term, trunc, info = env.step(a)
                done = term or trunc
                v_star, speed = info["target_speed"], info["speed"]
                tr = env._tracker
                diag.append((info["step"], tr.s, info["lateral"], info["heading_err"], speed,
                             int(env._plan.commands[tr.idx]), int(tr.in_junction()),
                             info["reward_terms"]["lane"], tr.nearest_dist))
                if args.realtime:
                    time.sleep(max(0.0, env.cfg.FIXED_DT - (time.time() - t_step)))
                t_step = time.time()
                if not np.all(np.isfinite(obs)):
                    bad.append(f"ep{ep} step{info['step']}: non-finite obs")
                if np.max(np.abs(obs)) > 1.0 + 1e-5:
                    bad.append(f"ep{ep} step{info['step']}: |obs|>1 at {int(np.argmax(np.abs(obs)))}")
                if info["step"] % 200 == 0:
                    print(f"   step {info['step']:5d} v={speed:5.2f} v*={v_star:5.2f} "
                          f"lat={info['lateral']:+.2f} hdg={info['heading_err']:+6.1f} done={100*info['completion']:5.1f}% "
                          f"tl={info['tl_state']} tl_d={info['tl_dist']}")
            dt = time.time() - t0
            total_steps += info["step"]
            t_sim += dt
            e = info["episode"]
            print(f"   -> {e['term_reason']} | success={e['success']} "
                  f"completion={100*e['completion']:.1f}% red_viol={e['red_violations']} "
                  f"collisions={e['collisions']} mean_v={e['mean_speed']:.2f} m/s "
                  f"return={e['return']:.1f} steps={e['length']} ({e['length']/dt:.1f} steps/s)")
            print("      terms: " + ", ".join(f"{k}={v:.1f}" for k, v in e["terms"].items()))
            D = np.array(diag)
            lane = D[:, 7]
            groups = {
                "stopped (v<0.3)": D[:, 4] < 0.3,
                "moving, follow": (D[:, 4] >= 0.3) & (D[:, 5] == 0) & (D[:, 6] == 0),
                "moving, turn/straight cmd": (D[:, 4] >= 0.3) & (D[:, 5] != 0),
                "moving, in junction": (D[:, 4] >= 0.3) & (D[:, 6] == 1),
            }
            print("      lane-term breakdown:")
            for name, m in groups.items():
                if m.any():
                    print(f"        {name:28s} steps={int(m.sum()):5d} sum={lane[m].sum():8.1f} "
                          f"mean|lat|={np.abs(D[m, 2]).mean():.2f} m "
                          f"mean|hdg|={np.abs(D[m, 3]).mean():5.1f} deg")
            worst = np.argsort(lane)[:5]
            print("      worst 5 steps (step, s, lat, hdg, v, cmd, junction, nearest_dist):")
            for w in worst:
                st, sv, la, hd, vv, cm, ju, _, nd = D[w]
                print(f"        {int(st):5d} s={sv:6.1f} lat={la:+.2f} hdg={hd:+6.1f} v={vv:4.1f} "
                      f"cmd={int(cm)} junc={int(ju)} nd={nd:.2f}")
    finally:
        env.close()

    print("\n=========== summary ===========")
    print(f"throughput: {total_steps / max(t_sim, 1e-9):.1f} env steps/s "
          f"(no learning; training adds network updates)")
    if bad:
        print(f"{len(bad)} observation problems, first 10:")
        for b in bad[:10]:
            print("  " + b)
    else:
        print("observation checks: OK (shape 600, finite, within [-1, 1])")


if __name__ == "__main__":
    main()
