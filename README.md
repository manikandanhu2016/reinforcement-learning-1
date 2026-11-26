# DQL-E: Entropy-Regularized Online Diffusion Q-Learning for Autonomous Driving

DQL-E learns a **diffusion driving policy entirely from online interaction** with the CARLA simulator. It needs no expert demonstrations and no offline dataset. This repository contains the code to install, train and run it:

* the CARLA 0.9.16 driving environment;
* DQL-E and the six baselines (Vanilla Diffusion-QL, DACER, QVPO, SAC, TD3 and PPO), all trained in one shared harness;
* the training queue with a CARLA watchdog;
* the evaluation suites.

<p align="center">
  <img src="assets/figures/fig1_overview.png" width="900" alt="Overview of the DQL-E driving framework">
  <br><em>Overview of the framework: CARLA sensing and route planning, the observation vector, the DQL-E agent and the vehicle controls.</em>
</p>

---

## Contents

1. [Highlights](#highlights)
2. [How DQL-E works](#how-dql-e-works)
3. [Repository structure](#repository-structure)
4. [Installation](#installation)
5. [Quick start (no simulator needed)](#quick-start-no-simulator-needed)
6. [Training](#training)
7. [Monitoring a run](#monitoring-a-run)
8. [Evaluation](#evaluation)
9. [Hardware and run times](#hardware-and-run-times)
10. [Troubleshooting](#troubleshooting)
11. [Citation](#citation)

Detailed guides are in [`docs/`](docs): [INSTALL](docs/INSTALL.md), [TRAINING](docs/TRAINING.md), [EVALUATION](docs/EVALUATION.md) and [ARCHITECTURE](docs/ARCHITECTURE.md).

---

## Highlights

* **Fully online diffusion RL for driving.** It needs no demonstrations or pre-collected data.
* **Q-selected distillation.** The actor imitates the highest-valued of its own sampled actions, so the behaviour-cloning term becomes a policy-improvement step.
* **Dispersion regularizer with automatic temperature.** It keeps the spread of the generated actions near a target d⋆ and acts as an entropy surrogate for a diffusion policy, whose likelihood cannot be computed.
* **Candidate selection by a clipped double-Q critic.** K = 50 candidates are drawn from the diffusion actor and scored by min-Q. Training uses Boltzmann sampling over the scores (temperature ν = 0.25); evaluation takes the argmax.
* **Fair comparison.** All seven methods use the same environment, reward, curriculum, warm-up, update ratio, replay buffer and critic architecture, with a 150,000-step budget and three seeds each.

---

## How DQL-E works

<p align="center">
  <img src="assets/figures/fig2_architecture.png" width="900" alt="DQL-E architecture">
  <br><em>DQL-E architecture: diffusion actor, twin critic, Q-selected distillation and the dispersion regularizer.</em>
</p>

### Acting (one decision, every 0.05 s of simulated time)

```mermaid
flowchart LR
    S["Observation s<br/>(150 features x 4 stacked frames)"] --> A["Diffusion actor<br/>VP schedule, T = 5 denoising steps"]
    A -->|"K = 50 candidate actions"| Q["Twin critic<br/>score = min(Q1, Q2)"]
    Q --> SEL{"Selection"}
    SEL -->|"training"| B["Boltzmann sampling<br/>temperature nu = 0.25"]
    SEL -->|"evaluation"| G["argmax"]
    B --> M["Action map acc2<br/>a0 -> throttle / brake, a1 -> steer"]
    G --> M
    M --> C["CARLA 0.9.16<br/>ego vehicle"]
    C -->|"next observation, reward r_t"| S
```

### Learning (one gradient update every 2 environment steps)

```mermaid
flowchart TB
    RB[("Replay buffer<br/>500k transitions")] --> CR["Critic update<br/>clipped double-Q TD target,<br/>next action from the EMA actor"]
    RB --> DS["Q-selected distillation<br/>best of N_c = 8 actor samples + replay action"]
    DS --> BC["Behaviour-cloning loss L_BC<br/>(denoising loss on the selected action)"]
    CR --> LQ["Q-guidance loss L_Q = -Q1(s, a) / mean|Q1|<br/>weight eta ramped 0 -> eta_end"]
    RB --> DP["Dispersion D<br/>mean per-dimension std of M = 4 samples"]
    DP --> AL["Automatic temperature alpha<br/>L(alpha) = alpha (D - d*), d* = 0.10, alpha >= alpha_min"]
    BC --> ACT["Actor loss<br/>L_BC + eta L_Q - alpha D"]
    LQ --> ACT
    AL --> ACT
    ACT --> EMA["EMA copy of the actor"]
```

Training starts with 10,000 random warm-up steps. Then come 5,000 critic-only pre-training updates, after which the Q-guidance weight is ramped over 15,000 updates. The curriculum moves from an empty map to light, medium and heavy traffic, and switches traffic lights on as the budget is used up.

### Observation, action and reward

| Item | Definition |
|---|---|
| Observation | 150 features per frame × 4 stacked frames (600). The features are ego state, route and lane geometry, the navigation command, the traffic light ahead, a 72-bin ground-filtered LiDAR histogram, the 4 nearest actors and 17 route waypoints. |
| Action (`acc2`) | Two values in [−1, 1]: a0 is the longitudinal command (throttle = max(a0, 0), brake = max(−a0, 0)) and a1 is steering. Throttle and brake are never applied at the same time. |
| Reward | r = 2.0 r_prog + 0.5 r_speed + 0.5 r_lane + 0.2 r_comf + 1.0 r_int + 100 r_event, with no clipping. The terms are route progress, deviation from the target speed v⋆, lane and heading error, control smoothness, the LiDAR proximity penalty, and terminal events (collision, off-road, off-route, wrong-way, red light and stuck at −1; goal at +1). |

The full definitions are in [`rlcarla/core/obs_builder.py`](rlcarla/core/obs_builder.py) and [`rlcarla/utils/reward.py`](rlcarla/utils/reward.py), and are summarized in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

---

## Repository structure

```text
.
├── train.py                  # single training harness for every method (resumable)
├── rl_agents/                # agents
│   ├── dqle.py               #   DQL-E and Vanilla Diffusion-QL
│   ├── diffusion_baselines.py#   DACER and QVPO
│   ├── gaussian.py           #   SAC and TD3
│   ├── ppo.py                #   PPO
│   ├── nets.py               #   diffusion actor, twin critic, MLPs
│   ├── buffer.py             #   replay buffer (saved with checkpoints)
│   ├── base.py               #   common agent interface
│   └── __init__.py           #   AGENTS registry and ablation variants
├── rlcarla/                  # CARLA environment
│   ├── envs/carla_env.py     #   gymnasium-style environment
│   ├── core/                 #   observation builder, route planner, traffic lights
│   ├── sensors/              #   LiDAR and camera
│   └── utils/                #   reward, traffic manager, trajectory helpers
├── tools/                    # queue, evaluation, summaries, viewers, benchmarks
├── queues/                   # exact training commands used in the paper
├── tests/                    # offline tests (no simulator needed)
├── docs/                     # detailed guides
├── assets/                   # README images and screenshots
├── requirements.txt
├── environment.yml
└── setup.py
```

The `runs/` (training output) and `results/` (evaluation output) folders are created when you run the code. They are not tracked by git.

---

## Installation

The short version is below. The full guide, including CARLA setup checks, is [docs/INSTALL.md](docs/INSTALL.md).

**Requirements:**

* Ubuntu 22.04
* an NVIDIA GPU with a recent driver
* about 20 GB of free disk space for CARLA
* Anaconda or Miniconda

**1. Install CARLA 0.9.16.** Download `CARLA_0.9.16.tar.gz` from the [CARLA releases page](https://github.com/carla-simulator/carla/releases) and extract it to `~/Carla`, so that `~/Carla/CarlaUE4.sh` exists:

```bash
mkdir -p ~/Carla
tar -xzf ~/Downloads/CARLA_0.9.16.tar.gz -C ~/Carla
ls ~/Carla/CarlaUE4.sh
```

**2. Clone the repository and create the environment:**

```bash
git clone https://github.com/manikandanhu2016/reinforcement-learning-1.git
cd reinforcement-learning-1
source ~/anaconda3/etc/profile.d/conda.sh
conda env create -f environment.yml
conda activate diffusioncarla
```

**3. Install the CARLA client and this package.** The 0.9.16 client is not on PyPI, so install the wheel that ships with the simulator:

```bash
source ~/anaconda3/etc/profile.d/conda.sh
conda activate diffusioncarla
pip install ~/Carla/PythonAPI/carla/dist/carla-0.9.16-cp310-*.whl
pip install -e .
python -c "import carla, torch; print('carla OK, CUDA:', torch.cuda.is_available())"
```

---

## Quick start (no simulator needed)

Every agent can run against a small CARLA-free test environment. Use it to check the installation before you start the simulator:

```bash
source ~/anaconda3/etc/profile.d/conda.sh
conda activate diffusioncarla
python -m pytest -q tests                      # 22 offline tests
python train.py --agent dqle --seed 0 --steps 2000 --warmup 500 \
    --action-map acc2 --fake-env --runs runs_test --set pretrain_updates=100
rm -rf runs_test
```

---

## Training

**1. Start CARLA** in its own terminal. Use Medium quality: Low crashed CARLA 0.9.16 on the test laptop.

```bash
cd ~/Carla
./CarlaUE4.sh -vulkan -quality-level=Medium -carla-rpc-port=2000
```

(The queue in step 3 can also start and restart CARLA by itself.)

**2. Check the environment.** A scripted route-following controller drives three episodes. Failures here point to the setup, not to RL:

```bash
source ~/anaconda3/etc/profile.d/conda.sh
conda activate diffusioncarla
python tools/check_env.py --episodes 3
```

**3. Train a single run**, for example DQL-E with seed 0 at the paper's settings:

```bash
source ~/anaconda3/etc/profile.d/conda.sh
conda activate diffusioncarla
python train.py --agent dqle --seed 0 --steps 150000 --action-map acc2 --keep-buffer --snapshot-every 25000
```

Valid `--agent` values are `dqle`, `dqlv` (Vanilla DQL), `dacer`, `qvpo`, `sac`, `td3`, `ppo`, `dqle_nodistill` and `dqle_noalpha`. Agent hyperparameters can be overridden with `--set key=value`, for example `--set eta_end=0.1 --name dqle_eta0.1_s0`.

**4. Train everything from the paper** with the unattended queue. The queue skips finished runs, resumes interrupted ones from their last checkpoint, and restarts CARLA if it crashes:

```bash
source ~/anaconda3/etc/profile.d/conda.sh
conda activate diffusioncarla
python tools/run_queue.py queues/main.txt      --runs runs --carla-flags=-vulkan --quality Medium   # 7 methods x 3 seeds
python tools/run_queue.py queues/ablations.txt --runs runs --carla-flags=-vulkan --quality Medium   # 4 ablations x 3 seeds
```

**Stopping and resuming:**

* To stop, press `Ctrl-C` (the run saves first), or create the stop file with `touch runs/STOP_ALL`.
* To resume, run the same command again. If you used the stop file, delete it first with `rm runs/STOP_ALL`.

Each run writes the following to `runs/<agent>_s<seed>/`:

* `config.json`: the exact command, settings and hardware;
* `episodes.csv`: one row per episode;
* TensorBoard logs in `tb/`;
* `progress.json`;
* checkpoints in `ckpt/`, plus snapshots in `snapshots/` every 25k steps and `final.pt` at the end.

More detail is in [docs/TRAINING.md](docs/TRAINING.md).

---

## Monitoring a run

Use one of these while training is running:

* **Live dashboard:** shows the ego vehicle, the reward terms and the selected action, updated live.

  ```bash
  source ~/anaconda3/etc/profile.d/conda.sh
  conda activate diffusioncarla
  python tools/live_viewer.py --runs runs --follow chase   # keys: F = cycle camera, Q = quit
  ```

* **TensorBoard:** training curves.

  ```bash
  source ~/anaconda3/etc/profile.d/conda.sh
  conda activate diffusioncarla
  tensorboard --logdir runs
  ```

  Then open http://localhost:6006 in a browser.

* **Episode log:** the latest episodes.

  ```bash
  tail -f runs/dqle_s0/episodes.csv
  ```

---

## Evaluation

Run these with CARLA running and nothing training on it. The plan runs the whole evaluation of the paper and can be split across two CARLA servers:

```bash
source ~/anaconda3/etc/profile.d/conda.sh
conda activate diffusioncarla
python tools/run_eval_plan.py --list                                   # jobs and progress
python tools/run_eval_plan.py --worker 0 --workers 1 --port 2000 --tm-port 8000
```

It has six phases:

| Phase | What it evaluates |
|---|---|
| `main` | 7 methods, 5 routes × 4 densities × 3 episodes per seed |
| `ablation` | the 4 DQL-E ablations |
| `ksweep` | DQL-E acting with K = 1, 5 and 10 |
| `speedcap` | 25 km/h cap |
| `noise` | observation-noise robustness |
| `town05` | the unseen map |

To evaluate a single model:

```bash
source ~/anaconda3/etc/profile.d/conda.sh
conda activate diffusioncarla
python tools/evaluate.py --suite main --models dqle_s0 --episodes 3
python tools/summarize_eval.py --suite main
```

Episodes are saved to `results/eval/<suite>/<model>/episodes.csv`, with per-step trajectories in `traj/`. Summaries go to `results/summary/<suite>/`. See [docs/EVALUATION.md](docs/EVALUATION.md) for all options.

---

## Hardware and run times

The code was developed and run on a laptop with:

* an AMD Ryzen 5 6600H;
* an NVIDIA RTX 4050 Laptop GPU (6 GB);
* 24 GB of RAM;
* Ubuntu 22.04, Python 3.10 and PyTorch 2.3.0 (CUDA 12.1);
* CARLA 0.9.16, windowed, Vulkan, Medium quality.

Measured wall-clock time per 150k-step run (mean of 3 seeds):

| Method | DQL-E | Vanilla DQL | DACER | QVPO | SAC | TD3 | PPO |
|---|---|---|---|---|---|---|---|
| Hours | 1.32 | 1.29 | 1.14 | 1.16 | 0.96 | 0.96 | 0.88 |

The 33 runs of the main comparison and the ablations took about 39 hours in total.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| CARLA crashes at start-up | Use `-quality-level=Medium` (or Epic) rather than Low, and add `-vulkan`. |
| `import carla` fails | Install the wheel from `~/Carla/PythonAPI/carla/dist/` that matches Python 3.10. |
| `checkpoint action dim 2 != 3` | The run folder was started with a different `--action-map`. Use a new `--name` or delete the folder. |
| The queue keeps restarting CARLA | Check `runs/carla.log` and `runs/queue.log`. Free GPU memory by closing other applications. |
| Port 2000 is busy | Another CARLA instance is still running. Stop it with `pkill -f CarlaUE4`. |
| Training stops on battery | This is deliberate: `train.py` saves and exits on battery power, and the queue waits and resumes when AC power returns. Pass `--no-ac-check` to disable it. |

---

## Citation

The paper is currently under review. A BibTeX entry will be added here once it is published.

```bibtex
@article{dqle,
  title   = {Entropy-Regularized Online Diffusion Q-Learning for Autonomous Driving},
  journal = {IEEE Access},
  note    = {under review}
}
```

## Acknowledgements

This work is built on the [CARLA simulator](https://carla.org). DQL-E extends Diffusion Q-Learning (Wang et al., ICLR 2023). DACER and QVPO are reimplemented here from their papers for the comparison.
