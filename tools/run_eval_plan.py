# ==========================================================
# tools/run_eval_plan.py
# ----------------------------------------------------------
# Description:
#   Unattended evaluation plan (revision R2). Runs every
#   evaluation the paper needs as a list of evaluate.py jobs,
#   in priority order, so whatever is finished when it is
#   stopped is the most important part:
#
#     1 main      21 main runs (7 methods x 3 seeds), routes
#                 R1-R5 x 4 traffic levels, 3 episodes each,
#                 with candidate (multimodality) analysis
#     2 ablation  DQL-E ablations (eta 0.001 / 0.1, no
#                 distillation, no alpha; 3 seeds each), main
#                 suite, 3 episodes, with candidate analysis
#     3 ksweep    the 3 DQL-E runs acting with K = 1, 5, 10
#                 candidates (K = 50 is phase 1), main suite,
#                 3 episodes  -> results <run>@K01 / @K05 / @K10
#     4 speedcap  21 main runs with a 25 km/h speed limiter for
#                 every method, signalised routes R4-R5,
#                 2 episodes  -> results/eval/main_cap25
#     5 noise     21 main runs, observation noise on R1 and R3,
#                 3 episodes
#     6 town05    21 main runs on the unseen map, 5 episodes
#
#   Several workers can share the plan, each with its own CARLA
#   server: worker w of n takes every n-th job of each phase, so
#   no two processes ever write the same results folder.
#   Episode counts are set in EPISODES below (3 per condition
#   gives 60 episodes per run, 180 per method over 3 seeds).
#   Only episodes with index below the phase's count are
#   counted, so a lower count never mixes in extra episodes.
#   A job whose episodes.csv already has all its episodes is
#   skipped; a partly finished job resumes (evaluate.py skips
#   finished episodes). A failed job is retried, then left for a
#   later re-run, and the plan moves on.
#
#   Latency note: with two workers the GPU is shared, so the
#   per-decision latency logged here is NOT the reported figure.
#   Report latency from tools/bench_agents.py run alone.
#
#   Log: results/eval_plan_w<w>.log
#
#   Usage (one terminal per CARLA server):
#     python tools/run_eval_plan.py --worker 0 --workers 2 --port 2000 --tm-port 8000
#     python tools/run_eval_plan.py --worker 1 --workers 2 --port 3000 --tm-port 8100
#     python tools/run_eval_plan.py --list            (show jobs and progress only)
#     python tools/run_eval_plan.py --phases main ablation
# ==========================================================
import argparse
import csv
import glob
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EVAL = os.path.join(ROOT, "tools", "evaluate.py")

MAIN_METHODS = ["dqle", "dqlv", "dacer", "qvpo", "sac", "td3", "ppo"]
ABLATIONS = ["dqle_eta0.001", "dqle_eta0.1", "dqle_nodistill", "dqle_noalpha"]
SEEDS = [0, 1, 2]
K_SWEEP = [1, 5, 10]
SPEED_CAP_KMH = 25
ALL_ROUTES = ["R1", "R2", "R3", "R4", "R5"]
ALL_TRAFFIC = ["empty", "light", "medium", "heavy"]
EPISODES = {"main": 3, "ablation": 3, "ksweep": 3, "speedcap": 2, "noise": 3, "town05": 5}


def existing(runs, names):
    return [n for n in names if os.path.exists(os.path.join(runs, n, "snapshots", "final.pt"))]


def build_jobs(runs):
    """list of (phase, label, out_suite, n_expected, evaluate args)"""
    main = existing(runs, [f"{m}_s{s}" for s in SEEDS for m in MAIN_METHODS])
    abl = existing(runs, [f"{a}_s{s}" for s in SEEDS for a in ABLATIONS])
    dq = existing(runs, [f"dqle_s{s}" for s in SEEDS])
    jobs = []
    n_main = len(ALL_ROUTES) * len(ALL_TRAFFIC)
    E = EPISODES
    for m in main:
        jobs.append(("main", m, "main", n_main * E["main"],
                     ["--suite", "main", "--models", m, "--episodes", str(E["main"])]))
    for m in abl:
        jobs.append(("ablation", m, "main", n_main * E["ablation"],
                     ["--suite", "main", "--models", m, "--episodes", str(E["ablation"])]))
    for k in K_SWEEP:
        for m in dq:
            jobs.append(("ksweep", f"{m}@K{k:02d}", "main", n_main * E["ksweep"],
                         ["--suite", "main", "--models", m, "--episodes", str(E["ksweep"]),
                          "--set", f"n_candidates={k}", "--tag", f"K{k:02d}", "--cand-every", "0"]))
    for m in main:
        jobs.append(("speedcap", m, f"main_cap{SPEED_CAP_KMH}", 2 * len(ALL_TRAFFIC) * E["speedcap"],
                     ["--suite", "main", "--models", m, "--episodes", str(E["speedcap"]), "--routes", "R4", "R5",
                      "--speed-cap-kmh", str(SPEED_CAP_KMH), "--suite-name", f"main_cap{SPEED_CAP_KMH}",
                      "--cand-every", "0"]))
    for m in main:
        jobs.append(("noise", m, "noise", 2 * 3 * 1 * E["noise"],
                     ["--suite", "noise", "--models", m, "--episodes", str(E["noise"]), "--cand-every", "0"]))
    for m in main:
        jobs.append(("town05", m, "town05", 2 * E["town05"],
                     ["--suite", "town05", "--models", m, "--episodes", str(E["town05"]), "--cand-every", "0"]))
    return jobs


def n_done(out, suite, label, phase):
    """finished episodes of this job, counting only indices below the phase's episode count"""
    p = os.path.join(out, suite, label, "episodes.csv")
    if not os.path.exists(p):
        return 0
    with open(p) as f:
        return sum(1 for r in csv.DictReader(f) if int(r["episode"]) < EPISODES[phase])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--worker", type=int, default=0)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--port", type=int, default=2000)
    p.add_argument("--tm-port", type=int, default=8000)
    p.add_argument("--runs", default="runs")
    p.add_argument("--out", default="results/eval")
    p.add_argument("--phases", nargs="+",
                   default=["main", "ablation", "ksweep", "speedcap", "noise", "town05"])
    p.add_argument("--retries", type=int, default=2)
    p.add_argument("--list", action="store_true", help="print the jobs and their progress, run nothing")
    p.add_argument("--fake-env", action="store_true")
    p.add_argument("--python", default=sys.executable)
    a = p.parse_args()

    jobs = [j for j in build_jobs(a.runs) if j[0] in a.phases]
    if a.list:
        tot_d = tot_n = 0
        for ph in a.phases:
            J = [j for j in jobs if j[0] == ph]
            d = sum(min(n_done(a.out, j[2], j[1], j[0]), j[3]) for j in J)
            n = sum(j[3] for j in J)
            tot_d += d; tot_n += n
            print(f"{ph:9s} {len(J):3d} jobs  {d:5d}/{n:5d} episodes")
        print(f"{'total':9s}      {tot_d:5d}/{tot_n:5d} episodes")
        return

    os.makedirs("results", exist_ok=True)
    log_path = os.path.join("results", f"eval_plan_w{a.worker}.log")

    def log(msg):
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
        print(line, flush=True)
        with open(log_path, "a") as f:
            f.write(line + "\n")

    mine = []
    for ph in a.phases:
        J = [j for j in jobs if j[0] == ph]
        mine += J[a.worker::a.workers]
    log(f"[plan] worker {a.worker}/{a.workers}: {len(mine)} jobs, port {a.port}")
    t_all = time.time()
    for i, (ph, label, suite, expect, args) in enumerate(mine):
        if n_done(a.out, suite, label, ph) >= expect:
            continue
        cmd = [a.python, EVAL, *args, "--runs", a.runs, "--out", a.out,
               "--port", str(a.port), "--tm-port", str(a.tm_port)]
        if a.fake_env:
            cmd += ["--fake-env", "--device", "cpu", "--no-traj"]
        for attempt in range(a.retries + 1):
            t0 = time.time()
            log(f"[{ph}] ({i + 1}/{len(mine)}) {label}  start ({n_done(a.out, suite, label, ph)}/{expect} done)")
            try:
                rc = subprocess.call(cmd, cwd=ROOT)
            except KeyboardInterrupt:
                log("[plan] interrupted - re-run the same command to continue")
                return
            d = n_done(a.out, suite, label, ph)
            log(f"[{ph}] {label}  exit {rc}  {d}/{expect} episodes  {(time.time() - t0) / 60:.1f} min")
            if d >= expect:
                break
            time.sleep(20)                               # let CARLA settle before retrying
        else:
            log(f"[{ph}] {label}  incomplete after {a.retries + 1} attempts - left for a re-run")
    log(f"[plan] worker {a.worker} finished in {(time.time() - t_all) / 3600:.2f} h")


if __name__ == "__main__":
    main()
