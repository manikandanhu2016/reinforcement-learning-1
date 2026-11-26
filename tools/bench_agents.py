# ==========================================================
# tools/bench_agents.py
# ----------------------------------------------------------
# Description:
#   Compute benchmark for every agent, no CARLA needed.
#     * act latency  : one greedy action for one 600-D
#                      observation (batch 1), as used when
#                      driving; reported as mean / p50 / p95 /
#                      p99 in milliseconds after warm-up.
#                      CUDA timings are synchronised.
#     * update time  : one gradient update with batch 256 from
#                      a filled random buffer (ms).
#     * training cost: estimated ms per env step for training
#                      = act(train mode) + update / update_every.
#   The act-latency numbers feed the latency table requested by
#   the reviewers (inference cost per control step); report the
#   GPU/CPU model with them. The training-cost numbers are used
#   to set the step budget.
#
#   --from-runs: time the trained final snapshots instead
#     (real observation/action sizes and agent settings, as
#     evaluated). One seed per method is enough: latency does not
#     depend on the weights. DQL-E is also timed with K = 1, 5, 10
#     candidates (the evaluation-time K-sweep). Act latency only.
#
#   Usage:
#     python tools/bench_agents.py --from-runs runs --csv results/latency_trained.csv
#     python tools/bench_agents.py                 (all agents, auto device)
#     python tools/bench_agents.py --device cpu --agents dqle sac
#     python tools/bench_agents.py --csv results/latency_bench.csv
# ==========================================================
import argparse
import csv
import os
import platform
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rl_agents import AGENTS, make_agent  # noqa: E402
from rl_agents.buffer import ReplayBuffer  # noqa: E402

OBS, ACT = 600, 3


def sync(dev):
    if dev.startswith("cuda"):
        torch.cuda.synchronize()


def time_fn(fn, dev, n, warm):
    for _ in range(warm):
        fn()
    sync(dev)
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        sync(dev)
        ts.append((time.perf_counter() - t0) * 1000)
    return np.array(ts)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--agents", nargs="*", default=list(AGENTS))
    p.add_argument("--device", default="auto")
    p.add_argument("--n-act", type=int, default=500)
    p.add_argument("--n-update", type=int, default=100)
    p.add_argument("--update-every", type=int, default=2)
    p.add_argument("--csv", default=None)
    p.add_argument("--from-runs", default=None, help="runs folder: time trained final snapshots")
    p.add_argument("--models", nargs="*",
                   default=["dqle_s0", "dqlv_s0", "dacer_s0", "qvpo_s0", "sac_s0", "td3_s0", "ppo_s0"])
    a = p.parse_args()
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    hw = torch.cuda.get_device_name(0) if dev.startswith("cuda") else platform.processor() or "cpu"
    print(f"device: {dev} ({hw}), torch {torch.__version__}")
    if a.from_runs:
        return bench_trained(a, dev, hw)

    buf = ReplayBuffer(OBS, ACT, 20_000)
    rng = np.random.default_rng(0)
    for _ in range(20_000):
        buf.add(rng.uniform(-1, 1, OBS), rng.uniform(-1, 1, ACT), rng.normal(), rng.uniform(-1, 1, OBS),
                False)
    obs = rng.uniform(-1, 1, OBS).astype(np.float32)

    rows = []
    print(f"{'agent':8s} {'act ms mean':>11s} {'p50':>7s} {'p95':>7s} {'p99':>7s} "
          f"{'train-act':>9s} {'update ms':>9s} {'train ms/step':>13s}")
    for name in a.agents:
        cfg = {"pretrain_updates": 0} if name in ("dqle", "dqlv") else {}
        ag = make_agent(name, OBS, ACT, dev, cfg)
        greedy = time_fn(lambda: ag.act(obs, deterministic=True), dev, a.n_act, 50)
        if ag.on_policy:
            tr_act = time_fn(lambda: ag.act_train(obs), dev, a.n_act, 50)
            upd = np.array([np.nan])
            per_step = tr_act.mean()
        else:
            tr_act = time_fn(lambda: ag.act(obs, deterministic=False), dev, a.n_act, 50)
            upd = time_fn(lambda: ag.update(buf), dev, a.n_update, 10)
            per_step = tr_act.mean() + upd.mean() / a.update_every
        r = {"agent": name, "device": hw, "act_mean_ms": greedy.mean(),
             "act_p50_ms": np.percentile(greedy, 50), "act_p95_ms": np.percentile(greedy, 95),
             "act_p99_ms": np.percentile(greedy, 99), "train_act_ms": tr_act.mean(),
             "update_ms": upd.mean(), "train_ms_per_step": per_step}
        rows.append(r)
        print(f"{name:8s} {r['act_mean_ms']:11.2f} {r['act_p50_ms']:7.2f} {r['act_p95_ms']:7.2f} "
              f"{r['act_p99_ms']:7.2f} {r['train_act_ms']:9.2f} {r['update_ms']:9.2f} "
              f"{r['train_ms_per_step']:13.2f}")
    print("\ncontrol period at 20 Hz = 50 ms. PPO update cost is per rollout (not per step).")
    if a.csv:
        os.makedirs(os.path.dirname(a.csv) or ".", exist_ok=True)
        with open(a.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"saved {a.csv}")


def bench_trained(a, dev, hw):
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
    from evaluate import load_policy  # noqa: E402
    jobs = [(m, None) for m in a.models]
    if "dqle_s0" in a.models:
        jobs += [("dqle_s0", k) for k in (1, 5, 10)]
    rows = []
    print(f"{'model':16s} {'K':>3s} {'act ms mean':>11s} {'p50':>7s} {'p95':>7s} {'p99':>7s}")
    for m, k in jobs:
        run = os.path.join(a.from_runs, m)
        ov = {"n_candidates": k} if k else None
        agent, cfg, method, seed = load_policy(run, os.path.join(run, "snapshots", "final.pt"), dev, ov)
        obs = np.random.default_rng(0).uniform(-1, 1, agent.obs_dim if hasattr(agent, "obs_dim")
                                               else cfg["obs_dim"]).astype(np.float32)
        t = time_fn(lambda: agent.act(obs, deterministic=True), dev, a.n_act, 50)
        K = getattr(agent, "cfg", {}).get("n_candidates", "")
        r = {"model": m, "method": method, "K": K, "device": hw, "act_mean_ms": t.mean(),
             "act_p50_ms": np.percentile(t, 50), "act_p95_ms": np.percentile(t, 95),
             "act_p99_ms": np.percentile(t, 99)}
        rows.append(r)
        print(f"{m:16s} {str(K):>3s} {r['act_mean_ms']:11.2f} {r['act_p50_ms']:7.2f} "
              f"{r['act_p95_ms']:7.2f} {r['act_p99_ms']:7.2f}")
    print("\ncontrol period at 20 Hz = 50 ms.")
    if a.csv:
        os.makedirs(os.path.dirname(a.csv) or ".", exist_ok=True)
        with open(a.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"saved {a.csv}")


if __name__ == "__main__":
    main()
