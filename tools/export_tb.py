# ==========================================================
# tools/export_tb.py
# ----------------------------------------------------------
# Description:
#   Exports the TensorBoard training scalars of every run to
#   one CSV per run (results/tb_export/<run>.csv, columns:
#   tag, env_steps, value), so training-internal curves
#   (critic loss, Q mean, DQL-E dispersion D and temperature
#   alpha, eta, distillation statistics) can be plotted
#   offline. Only the train/* tags are exported; episode
#   statistics are already in runs/<run>/episodes.csv.
#
#   Usage:
#     python tools/export_tb.py                 (all runs)
#     python tools/export_tb.py --runs runs --only dqle_s0 sac_s0
# ==========================================================
import argparse
import csv
import glob
import os

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default="runs")
    p.add_argument("--out", default="results/tb_export")
    p.add_argument("--only", nargs="*", default=None)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for d in sorted(glob.glob(os.path.join(a.runs, "*", "tb"))):
        name = d.split(os.sep)[-2]
        if a.only and name not in a.only:
            continue
        ea = EventAccumulator(d, size_guidance={"scalars": 0})
        ea.Reload()
        tags = [t for t in ea.Tags()["scalars"] if t.startswith("train/")]
        n = 0
        with open(os.path.join(a.out, f"{name}.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["tag", "env_steps", "value"])
            for t in tags:
                for e in ea.Scalars(t):
                    w.writerow([t, e.step, f"{e.value:.6g}"])
                    n += 1
        print(f"{name}: {len(tags)} tags, {n} points")


if __name__ == "__main__":
    main()
