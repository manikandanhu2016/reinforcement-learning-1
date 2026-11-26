# ==========================================================
# tools/summarize_eval.py
# ----------------------------------------------------------
# Description:
#   Aggregates results/eval/<suite>/<model>/episodes.csv and
#   candidates.csv into the tables used in the paper.
#
#   Aggregation (the seed is the unit of replication):
#     1. per run (method, seed): mean over its evaluation
#        episodes for each metric (per-km rates are computed
#        from summed events / summed distance);
#     2. per method: mean +- SD across the seeds.
#   Statistics, DQL-E vs every other method:
#     * Welch's t-test on the per-seed values (n = number of
#       seeds per method);
#     * Fisher's exact test on pooled episode outcomes
#       (success yes/no, all episodes of all seeds);
#     * 95% bootstrap CI of the difference in success rate
#       (resampling episodes within each method).
#   No scipy needed (exact implementations below).
#
#   Outputs (results/summary/<suite>/):
#     overall.csv              method x metric (mean, sd, n_seeds)
#     by_route_traffic.csv     method x route x traffic
#     stats_vs_dqle.csv        tests DQL-E vs each method
#     candidates_summary.csv   multimodality / selection metrics
#     speed_matched.csv        safety and success within bins of
#                              episode driving speed (does a method
#                              look safe only because it is slow?)
#   and prints a compact table.
#
#   Speed-independent safety metric: red_viol_per_light = red-light
#   violations / red or yellow lights encountered (per-km rates
#   favour slow driving less than per-episode counts, per-light
#   rates not at all). The other speed control is the speed-capped
#   evaluation (evaluate.py --speed-cap-kmh, summarised here with
#   --suite main_capXX).
#
#   NPC-caused collisions: environment classifies each collision
#   (ego / npc / side). npc_caused = share of episodes ended by an
#   NPC-caused collision; success_excl_npc = success over the other
#   episodes; at_fault_coll_per_km counts every collision except
#   NPC-caused ones (side contacts stay counted: conservative).
#   The raw success and collision rates are always reported too.
#
#   Variants from evaluate.py --tag (e.g. dqle@K1) and ablation
#   runs (dqle_eta0.1, dqle_nodistill, ...) are listed right after
#   their base method and tested against the reference like any
#   other method.
#
#   Usage:
#     python tools/summarize_eval.py --suite main
#     python tools/summarize_eval.py --suite noise
#     python tools/summarize_eval.py --suite main_cap25
# ==========================================================
import argparse
import csv
import glob
import math
import os
from collections import defaultdict

import numpy as np

METHOD_ORDER = ["dqle", "dqlv", "dacer", "qvpo", "sac", "td3", "ppo"]
METRICS = ["success", "completion", "collisions_per_km", "red_violations_per_km",
           "red_viol_per_light", "npc_caused", "success_excl_npc", "at_fault_coll_per_km", "timeouts",
           "mean_speed", "speed_ratio", "time_below_target", "ate_mean", "steer_osc", "jerk_mean",
           "stops_at_red", "lat_mean_ms", "lat_p99_ms"]


def fnum(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def load(suite_dir):
    rows = []
    for p in glob.glob(os.path.join(suite_dir, "*", "episodes.csv")):
        with open(p) as f:
            rows += list(csv.DictReader(f))
    return rows


def is_npc(r):
    """episode ended by a collision the NPC caused (ego standing or hit from behind)"""
    return r.get("term_reason") == "collision" and r.get("collision_fault", "") == "npc"


def run_metrics(R):
    """metrics of one run (list of episode rows)"""
    out = {}
    dist_km = sum(fnum(r["distance_m"]) or 0 for r in R) / 1000.0
    for m in METRICS:
        if m == "collisions_per_km":
            out[m] = sum(int(r["collisions"]) for r in R) / dist_km if dist_km > 0 else None
        elif m == "red_violations_per_km":
            out[m] = sum(int(r["red_violations"]) for r in R) / dist_km if dist_km > 0 else None
        elif m == "npc_caused":
            out[m] = float(np.mean([is_npc(r) for r in R])) if R else None
        elif m == "success_excl_npc":
            K = [r for r in R if not is_npc(r)]
            out[m] = float(np.mean([int(r["success"]) for r in K])) if K else None
        elif m == "at_fault_coll_per_km":
            n = sum(int(r["collisions"]) for r in R if r.get("collision_fault", "") != "npc")
            out[m] = n / dist_km if dist_km > 0 else None
        elif m == "red_viol_per_light":
            seen = sum(int(fnum(r.get("red_lights_seen")) or 0) for r in R)
            out[m] = sum(int(r["red_violations"]) for r in R) / seen if seen > 0 else None
        else:
            v = [fnum(r[m]) for r in R if fnum(r[m]) is not None]
            out[m] = float(np.mean(v)) if v else None
    out["episodes"] = len(R)
    out["distance_km"] = dist_km
    return out


def welch(a, b):
    """two-sided Welch t-test; returns (t, p) or (None, None)"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 2 or len(b) < 2:
        return None, None
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    if va + vb == 0:
        return None, None
    t = (a.mean() - b.mean()) / math.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    p = 2 * (1 - student_t_cdf(abs(t), df))
    return t, p


def student_t_cdf(t, df):
    """CDF of Student's t via the regularised incomplete beta function"""
    x = df / (df + t * t)
    ib = betainc(df / 2.0, 0.5, x)
    return 1 - 0.5 * ib


def betainc(a, b, x):
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    lbeta = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    front = math.exp(math.log(x) * a + math.log(1 - x) * b + lbeta)
    if x < (a + 1) / (a + b + 2):
        return front * betacf(a, b, x) / a
    return 1 - front * betacf(b, a, 1 - x) / b


def betacf(a, b, x, it=200, eps=3e-14):
    qab, qap, qam = a + b, a + 1, a - 1
    c, d = 1.0, 1 - qab * x / qap
    d = 1 / (d if abs(d) > 1e-300 else 1e-300)
    h = d
    for m in range(1, it):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1 + aa * d; d = 1 / (d if abs(d) > 1e-300 else 1e-300)
        c = 1 + aa / c if abs(1 + aa / c) > 1e-300 else 1e-300
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1 + aa * d; d = 1 / (d if abs(d) > 1e-300 else 1e-300)
        c = 1 + aa / c if abs(1 + aa / c) > 1e-300 else 1e-300
        de = d * c
        h *= de
        if abs(de - 1) < eps:
            break
    return h


def fisher_exact(a, b, c, d):
    """two-sided Fisher exact test for [[a, b], [c, d]]"""
    n1, n2, k = a + b, c + d, a + c
    def pmf(x):
        return math.comb(n1, x) * math.comb(n2, k - x) / math.comb(n1 + n2, k)
    p0 = pmf(a)
    lo, hi = max(0, k - n2), min(k, n1)
    return min(1.0, sum(pmf(x) for x in range(lo, hi + 1) if pmf(x) <= p0 * (1 + 1e-9)))


def bootstrap_diff(x, y, n=5000, seed=0):
    rng = np.random.default_rng(seed)
    x, y = np.asarray(x, float), np.asarray(y, float)
    d = [rng.choice(x, len(x)).mean() - rng.choice(y, len(y)).mean() for _ in range(n)]
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def method_key(m):
    """base methods in METHOD_ORDER, each followed by its variants"""
    base = m.split("@")[0]
    root = base.split("_")[0] if base not in METHOD_ORDER else base
    i = METHOD_ORDER.index(root) if root in METHOD_ORDER else len(METHOD_ORDER)
    return (i, base != root, base, "@" in m, m)


SPEED_BINS_KMH = [(0, 20), (20, 25), (25, 30), (30, 999)]


def fmt(m, s):
    if m is None:
        return "-"
    return f"{m:.3f}" if s is None else f"{m:.3f}±{s:.3f}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--suite", default="main")
    p.add_argument("--eval-dir", default="results/eval")
    p.add_argument("--out", default="results/summary")
    p.add_argument("--ref", default="dqle", help="method compared against all others")
    a = p.parse_args()
    rows = load(os.path.join(a.eval_dir, a.suite))
    if not rows:
        print("no evaluation rows found"); return
    out_dir = os.path.join(a.out, a.suite)
    os.makedirs(out_dir, exist_ok=True)

    # ---------- overall: per run -> per method ----------
    by_run = defaultdict(list)
    for r in rows:
        by_run[(r["method"], r["seed"])].append(r)
    per_run = {k: run_metrics(v) for k, v in by_run.items()}
    methods = sorted({k[0] for k in per_run}, key=method_key)
    with open(os.path.join(out_dir, "overall.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "n_seeds", "episodes"] + [f"{m}_{s}" for m in METRICS for s in ("mean", "sd")])
        print(f"\n{'method':16s} seeds " + " ".join(f"{m[:12]:>15s}" for m in METRICS[:8]))
        for meth in methods:
            runs = [v for k, v in per_run.items() if k[0] == meth]
            vals = []
            for m in METRICS:
                x = [r[m] for r in runs if r[m] is not None]
                vals += [np.mean(x) if x else None, np.std(x, ddof=1) if len(x) > 1 else None]
            w.writerow([meth, len(runs), sum(r["episodes"] for r in runs)] +
                       ["" if v is None else round(float(v), 5) for v in vals])
            print(f"{meth:16s} {len(runs):5d} " + " ".join(
                f"{fmt(vals[2 * i], vals[2 * i + 1]):>15s}" for i in range(8)))

    # ---------- by route x traffic ----------
    by_rt = defaultdict(list)
    for r in rows:
        by_rt[(r["method"], r["seed"], r["route"], r["traffic"], r["noise"])].append(r)
    with open(os.path.join(out_dir, "by_route_traffic.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "route", "traffic", "noise", "n_seeds"] +
                   [f"{m}_{s}" for m in METRICS for s in ("mean", "sd")])
        keys = sorted({(k[0], k[2], k[3], k[4]) for k in by_rt},
                      key=lambda k: (method_key(k[0]), k[1:]))
        for meth, route, traffic, noise in keys:
            runs = [run_metrics(v) for k, v in by_rt.items() if (k[0], k[2], k[3], k[4]) == (meth, route, traffic, noise)]
            vals = []
            for m in METRICS:
                x = [r[m] for r in runs if r[m] is not None]
                vals += [round(float(np.mean(x)), 5) if x else "",
                         round(float(np.std(x, ddof=1)), 5) if len(x) > 1 else ""]
            w.writerow([meth, route, traffic, noise, len(runs)] + vals)

    # ---------- statistics vs reference ----------
    ref_runs = [v for k, v in per_run.items() if k[0] == a.ref]
    ref_eps = [int(r["success"]) for r in rows if r["method"] == a.ref]
    with open(os.path.join(out_dir, "stats_vs_" + a.ref + ".csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "metric", "ref_mean", "other_mean", "welch_t", "welch_p",
                    "fisher_p_success", "success_diff_ci95_lo", "success_diff_ci95_hi"])
        for meth in methods:
            if meth == a.ref:
                continue
            oth_runs = [v for k, v in per_run.items() if k[0] == meth]
            oth_eps = [int(r["success"]) for r in rows if r["method"] == meth]
            fp = fisher_exact(sum(ref_eps), len(ref_eps) - sum(ref_eps), sum(oth_eps),
                              len(oth_eps) - sum(oth_eps)) if ref_eps and oth_eps else None
            lo, hi = bootstrap_diff(ref_eps, oth_eps) if ref_eps and oth_eps else (None, None)
            for m in METRICS:
                x = [r[m] for r in ref_runs if r[m] is not None]
                y = [r[m] for r in oth_runs if r[m] is not None]
                t, pv = welch(x, y)
                w.writerow([meth, m, round(np.mean(x), 5) if x else "", round(np.mean(y), 5) if y else "",
                            "" if t is None else round(t, 4), "" if pv is None else round(pv, 5),
                            "" if (fp is None or m != "success") else round(fp, 6),
                            "" if (lo is None or m != "success") else round(lo, 4),
                            "" if (hi is None or m != "success") else round(hi, 4)])

    # ---------- speed-matched safety ----------
    with open(os.path.join(out_dir, "speed_matched.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "speed_bin_kmh", "episodes", "n_seeds", "success",
                    "collisions_per_km", "red_violations_per_km", "red_viol_per_light", "distance_km"])
        for meth in methods:
            M = [r for r in rows if r["method"] == meth]
            for lo, hi in SPEED_BINS_KMH:
                B = [r for r in M if lo <= (fnum(r.get("mean_speed_moving")) or 0.0) * 3.6 < hi]
                if not B:
                    continue
                km = sum(fnum(r["distance_m"]) or 0 for r in B) / 1000.0
                seen = sum(int(fnum(r.get("red_lights_seen")) or 0) for r in B)
                viol = sum(int(r["red_violations"]) for r in B)
                w.writerow([meth, f"{lo}-{hi if hi < 999 else ''}", len(B), len({r["seed"] for r in B}),
                            round(np.mean([int(r["success"]) for r in B]), 4),
                            round(sum(int(r["collisions"]) for r in B) / km, 4) if km > 0 else "",
                            round(viol / km, 4) if km > 0 else "",
                            round(viol / seen, 4) if seen > 0 else "", round(km, 3)])

    # ---------- candidate / multimodality summary ----------
    cand = []
    for pth in glob.glob(os.path.join(a.eval_dir, a.suite, "*", "candidates.csv")):
        with open(pth) as f:
            cand += list(csv.DictReader(f))
    if cand:
        with open(os.path.join(out_dir, "candidates_summary.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["method", "context", "n", "both_modes_frac", "bimodal_long_frac",
                        "bimodal_steer_frac", "std_long", "std_steer",
                        "q_spread", "mode_avg_gap_mean", "mode_avg_gap_pos_frac"])
            for meth in methods:
                C = [c for c in cand if c["method"] == meth]
                if not C:
                    continue
                ctx = {
                    "all": C,
                    "red_or_yellow_ahead_<40m": [c for c in C if c["tl_state"] in ("1", "2")
                                                 and fnum(c["tl_dist"]) is not None and fnum(c["tl_dist"]) < 40],
                    "slowdown_needed (v > v*+1)": [c for c in C if (fnum(c["speed"]) or 0) > (fnum(c["target_speed"]) or 0) + 1],
                    "free_driving": [c for c in C if c["tl_state"] not in ("1", "2")
                                     and abs((fnum(c["speed"]) or 0) - (fnum(c["target_speed"]) or 0)) < 1],
                }
                for name, S in ctx.items():
                    if not S:
                        continue
                    g = lambda k: [fnum(c[k]) for c in S if fnum(c[k]) is not None]
                    gap = g("mode_avg_gap")
                    w.writerow([meth, name, len(S), round(np.mean(g("both_modes")), 4),
                                round(np.mean(g("bimodal_long")), 4) if g("bimodal_long") else "",
                                round(np.mean(g("bimodal_steer")), 4) if g("bimodal_steer") else "",
                                round(np.mean(g("std_long")), 4), round(np.mean(g("std_steer")), 4),
                                round(np.mean(g("q_spread")), 4) if g("q_spread") else "",
                                round(np.mean(gap), 4) if gap else "",
                                round(float(np.mean(np.asarray(gap) > 0)), 4) if gap else ""])
    print(f"\nwritten to {out_dir}/")


if __name__ == "__main__":
    main()
