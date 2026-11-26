# Evaluation guide

Every method is evaluated the same way:

* deterministic actions with each method's own action rule;
* the same routes and the same traffic seeds;
* the same number of episodes.

The action rules are:

| Methods | Action rule |
|---|---|
| DQL-E, Vanilla DQL (K = 50) and QVPO (32 candidates) | argmax over the critic-scored candidates |
| DACER | one sample of the diffusion chain, with no added noise |
| SAC, TD3 and PPO | the mean action |

Run evaluation with CARLA running and **nothing else training on it**:

```bash
cd ~/Carla
./CarlaUE4.sh -vulkan -quality-level=Medium -carla-rpc-port=2000
```

## Suites

| Suite | What it tests |
|---|---|
| `main` | Town03 routes R1 (roundabout), R2 (curved road), R3 (straight road), R4 and R5 (signalized corridors with four junctions each) × traffic `empty`, `light`, `medium`, `heavy`. |
| `noise` | Gaussian noise (σ = 0.05, 0.10 and 0.20) added to the normalized observation on R1 and R3. |
| `town05` | Unseen map: fixed random routes, the same for every method. |

During evaluation, red-light violations are counted but do not end the episode, so compliance along a whole corridor can be measured. All other terminations are as in training.

## 1. The full evaluation plan

`tools/run_eval_plan.py` runs every evaluation in the paper as a list of `evaluate.py` jobs, most important first:

| Phase | Jobs | Episodes per condition | Output folder |
|---|---|---|---|
| `main` | 7 methods × 3 seeds, R1–R5 × 4 densities, with candidate analysis | 3 | `results/eval/main` |
| `ablation` | 4 DQL-E ablations × 3 seeds | 3 | `results/eval/main` |
| `ksweep` | DQL-E acting with K = 1, 5 and 10 | 3 | `results/eval/main` (`<run>@K01` …) |
| `speedcap` | 21 main runs with a 25 km/h limiter, R4–R5 | 2 | `results/eval/main_cap25` |
| `noise` | 21 main runs | 3 | `results/eval/noise` |
| `town05` | 21 main runs | 5 | `results/eval/town05` |

With one CARLA server:

```bash
cd ~/reinforcement-learning-1
source ~/anaconda3/etc/profile.d/conda.sh
conda activate diffusioncarla
python tools/run_eval_plan.py --list                          # show the jobs and what is finished
python tools/run_eval_plan.py --worker 0 --workers 1 --port 2000 --tm-port 8000
python tools/run_eval_plan.py --phases main ablation          # only some phases
```

With two CARLA servers (faster, if the GPU has enough memory), start a second CARLA on port 3000:

```bash
cd ~/Carla
./CarlaUE4.sh -vulkan -quality-level=Medium -carla-rpc-port=3000
```

Then run one worker per server, each in its own terminal:

```bash
source ~/anaconda3/etc/profile.d/conda.sh
conda activate diffusioncarla
python tools/run_eval_plan.py --worker 0 --workers 2 --port 2000 --tm-port 8000
```

```bash
source ~/anaconda3/etc/profile.d/conda.sh
conda activate diffusioncarla
python tools/run_eval_plan.py --worker 1 --workers 2 --port 3000 --tm-port 8100
```

The plan resumes where it stopped, and finished episodes are never repeated. The log is at `results/eval_plan_w<worker>.log`.

> The latency logged during evaluation is not the reported figure, especially with two workers sharing the GPU. Measure latency on its own with `bench_agents.py` (section 4).

## 2. Evaluating chosen models

```bash
source ~/anaconda3/etc/profile.d/conda.sh
conda activate diffusioncarla
python tools/evaluate.py --suite main   --models dqle_s0 sac_s0 --episodes 3
python tools/evaluate.py --suite main   --models dqle_s0 --routes R1 R4 --traffic heavy
python tools/evaluate.py --suite town05 --models all --episodes 5
python tools/evaluate.py --suite main   --models dqle_s0 --set n_candidates=1 --tag K1     # act with K = 1
python tools/evaluate.py --suite main   --models all --speed-cap-kmh 25 --suite-name main_cap25 --routes R4 R5
```

| Option | Default | Meaning |
|---|---|---|
| `--suite` | `main` | `main`, `noise` or `town05`. |
| `--models` | `all` | Run folder names in `runs/`, or `all`. |
| `--snapshot` | `final` | Which weights to load, e.g. `step_0100000`. |
| `--routes` / `--traffic` | all | Subsets of R1–R5 and of the four densities. |
| `--episodes` | 5 | Episodes per route and density. |
| `--cand-every` / `--cand-k` | 10 / 50 | Candidate (multimodality) analysis every N steps with K samples; 0 turns it off. |
| `--set k=v` | | Agent overrides at acting time. |
| `--tag` | | Label added to the output name (`<model>@TAG`). |
| `--speed-cap-kmh` | 0 (= 40) | Environment speed limiter. |
| `--suite-name` | = suite | Output folder name. |
| `--no-traj` | off | Do not save per-step trajectories. |
| `--port` / `--tm-port` | 2000 / 8000 | CARLA and Traffic Manager ports. |

The outputs are written to `results/eval/<suite>/<model>/`:

* `episodes.csv`: one row per episode, with outcome, completion, distance, per-km infraction rates, speed against the target speed, lateral error, smoothness, stops at red lights and latency.
* `candidates.csv`: the decision-level candidate analysis. It records:
  * the spread of the K candidates;
  * whether braking and accelerating options are both present;
  * a bimodality test;
  * the critic's spread over the candidates.
* `traj/*.npz`: the per-step path and control signals, used for the path and control figures.

## 3. Summaries and statistics

```bash
source ~/anaconda3/etc/profile.d/conda.sh
conda activate diffusioncarla
python tools/summarize_eval.py --suite main
python tools/summarize_eval.py --suite town05
python tools/summarize_eval.py --suite noise
python tools/summarize_eval.py --suite main_cap25
```

The seed is the unit of replication. Each run is first averaged over its episodes, and each method is then reported as the mean ± SD across its seeds. DQL-E is compared with every other method using three tests:

* Welch's t-test on the per-seed values;
* Fisher's exact test on the pooled episode outcomes;
* a bootstrap 95% confidence interval for the difference in success rate.

The outputs are written to `results/summary/<suite>/`:

| File | Content |
|---|---|
| `overall.csv` | method × metric (mean, SD, number of seeds) |
| `by_route_traffic.csv` | results by route and density |
| `stats_vs_dqle.csv` | statistical tests |
| `candidates_summary.csv` | multimodality and selection metrics |
| `speed_matched.csv` | safety and success within bins of driving speed |

## 4. Decision latency

Run this with nothing else using the GPU:

```bash
source ~/anaconda3/etc/profile.d/conda.sh
conda activate diffusioncarla
python tools/bench_agents.py --from-runs runs --csv results/latency_trained.csv
```

It times `act()` on the trained models and reports the mean, p50, p95 and p99 in milliseconds.
