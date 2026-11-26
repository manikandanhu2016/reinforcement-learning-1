# Training guide

All methods are trained by one harness, `train.py`. They share:

* the environment, reward and curriculum;
* the step budget;
* the random warm-up;
* the update ratio;
* the replay buffer and critic architecture.

Only the agent changes.

## 1. Start CARLA

Open a terminal and run:

```bash
cd ~/Carla
./CarlaUE4.sh -vulkan -quality-level=Medium -carla-rpc-port=2000
```

Leave it running. When you use the queue (section 4), you can skip this step: the queue starts CARLA itself if nothing is listening on port 2000.

## 2. One training run

In a second terminal:

```bash
cd ~/reinforcement-learning-1
source ~/anaconda3/etc/profile.d/conda.sh
conda activate diffusioncarla
python train.py --agent dqle --seed 0 --steps 150000 --action-map acc2 --keep-buffer --snapshot-every 25000
```

This is exactly how the paper's DQL-E seed-0 run was started. The command is also stored in `runs/dqle_s0/config.json`.

### Agents

| `--agent` | Method |
|---|---|
| `dqle` | DQL-E (ours) |
| `dqlv` | Vanilla Diffusion Q-Learning (online) |
| `dacer` | DACER |
| `qvpo` | QVPO |
| `sac` | SAC |
| `td3` | TD3 |
| `ppo` | PPO |
| `dqle_nodistill` | DQL-E without Q-selected distillation |
| `dqle_noalpha` | DQL-E without the dispersion term (α = 0) |

### Main options

| Option | Default | Meaning |
|---|---|---|
| `--steps` | 1,000,000 | Environment-step budget. The paper uses 150,000. |
| `--action-map` | `split3` | The paper uses **`acc2`**: one longitudinal command plus steering. |
| `--seed` | 0 | The paper reports seeds 0, 1 and 2 (seed 99 was the development pilot). |
| `--name` | `<agent>_s<seed>` | Run folder name. |
| `--set k=v ...` | | Agent hyperparameter overrides, e.g. `eta_end=0.1`. |
| `--env-set K=v ...` | | Environment overrides, e.g. `MAP=Town05`. |
| `--warmup` | 10,000 | Random-action steps (off-policy agents). |
| `--update-every` | 2 | One gradient update per this many environment steps. |
| `--buffer` | 500,000 | Replay buffer size. |
| `--ckpt-every` | 20,000 | Checkpoint interval (used for resume). |
| `--snapshot-every` | 100,000 | Kept model snapshots. The paper uses 25,000. |
| `--keep-buffer` | off | Save the replay buffer with each checkpoint, so a resume continues exactly. |
| `--live-every` | 5 | Write `live.json` for the live viewer every N steps. |
| `--device` | `auto` | `cuda` or `cpu`. |
| `--fake-env` | off | Use a CARLA-free test environment. |
| `--no-ac-check` | off | Do not stop when the laptop switches to battery power. |

### DQL-E hyperparameters (defaults, as in the paper)

| Key | Value | Meaning |
|---|---|---|
| `T` | 5 | Diffusion denoising steps (VP schedule). |
| `n_candidates` | 50 | K candidates scored by the critic at every decision. |
| `select_temp` | 0.25 | Boltzmann temperature ν during training (argmax in evaluation). |
| `distill_k` | 8 | N_c actor samples for Q-selected distillation. |
| `disp_samples` | 4 | M samples per state for the dispersion D. |
| `d_target` | 0.10 | Dispersion target d⋆. |
| `alpha_init`, `alpha_min` | 0.1, 0.02 | Automatic temperature: initial value and floor. |
| `eta_end`, `eta_ramp` | 1.0, 15,000 | Q-guidance weight and its ramp (in updates). |
| `pretrain_updates` | 5,000 | Critic-only updates before the actor starts learning. |
| `lr_actor`, `lr_critic`, `lr_alpha` | 3e-4 | Learning rates. |
| `batch_size`, `gamma`, `tau` | 256, 0.99, 0.005 | Batch size, discount factor and soft-update rate. |

### Curriculum (by fraction of the step budget)

| Budget used | Traffic | Traffic lights |
|---|---|---|
| 0 – 5% | empty | off |
| 5 – 15% | light | off |
| 15 – 30% | light | on |
| 30 – 50% | light or medium | on |
| 50 – 100% | light, medium or heavy | on |

## 3. Output of a run

Each run writes the following to `runs/<name>/`:

```text
config.json        exact command, agent / environment / harness settings, hardware
episodes.csv       one row per episode: return, reward terms, outcome, completion, speed, ...
progress.json      step counter and status ("running" / "finished")
live.json          latest step, for tools/live_viewer.py
train.log          console log of the run
tb/                TensorBoard logs
ckpt/              latest checkpoint (model, optimizers, buffer with --keep-buffer)
snapshots/         step_XXXXXXX.pt every --snapshot-every steps and final.pt
```

## 4. The training queue (recommended)

`tools/run_queue.py` runs a list of training commands one after another, unattended. It also looks after CARLA:

* It starts CARLA if needed.
* If the simulator fails, it kills and restarts CARLA and resumes the run from its checkpoint.
* It restarts CARLA between runs to free memory.
* It skips runs that have already finished.

```bash
cd ~/reinforcement-learning-1
source ~/anaconda3/etc/profile.d/conda.sh
conda activate diffusioncarla
python tools/run_queue.py queues/main.txt      --runs runs --carla-flags=-vulkan --quality Medium
python tools/run_queue.py queues/ablations.txt --runs runs --carla-flags=-vulkan --quality Medium
```

The queue files:

| File | Content |
|---|---|
| `queues/main.txt` | 7 methods × seeds 0, 1, 2 at 150k steps (21 runs): the main comparison |
| `queues/ablations.txt` | `dqle_nodistill`, `dqle_noalpha`, η_end = 0.1 and η_end = 0.001 × 3 seeds (12 runs) |
| `queues/smoke.txt` | 3,000 steps per agent: a quick real-CARLA test of every code path |
| `queues/pilot.txt` | Development pilot (seed 99). Not part of the reported results. |

The 33 lines of `main.txt` and `ablations.txt` are the exact commands recorded in the paper runs' `config.json` files.

A queue file is plain text with one `train.py` argument line per run (without `python train.py`). Lines starting with `#` are comments. You can write your own.

### Queue options

| Option | Default | Meaning |
|---|---|---|
| `--runs` | `runs` | Output folder for all runs. |
| `--carla-root` | `$CARLA_ROOT` or `~/Carla` | CARLA folder (must contain `CarlaUE4.sh`). |
| `--carla-flags` | | Extra CARLA flags, e.g. `-vulkan`. |
| `--quality` | `Medium` | CARLA rendering quality. |
| `--keep-carla` | off | Do not restart CARLA between runs. |
| `--fake-env` | off | Offline test of the queue itself. |

Logs go to `runs/queue.log` (queue) and `runs/carla.log` (simulator output).

## 5. Stopping and resuming

* **Stop now:** press `Ctrl-C` in the training terminal. `train.py` saves a checkpoint, then exits.
* **Stop one run only, from another terminal:** `touch runs/<name>/STOP`.
* **Stop the whole queue, from another terminal:**

  ```bash
  touch runs/STOP_ALL
  ```

  The current run saves and exits, and the queue stops. Delete the file before you resume:

  ```bash
  rm runs/STOP_ALL
  ```

* **Resume:** run the same `train.py` or `run_queue.py` command again. Training continues from `runs/<name>/ckpt/`. With `--keep-buffer`, the replay buffer is restored as well.

`train.py` exit codes are used by the queue:

| Code | Meaning | What the queue does |
|---|---|---|
| 0 | finished | moves to the next run |
| 2 | stopped by the user | stops the queue |
| 3 | simulator error | restarts CARLA and resumes the same run |
| 4 | on battery | waits for AC power, then resumes |

## 6. Watching training

The live dashboard shows the ego vehicle, the current reward terms and the selected action:

```bash
source ~/anaconda3/etc/profile.d/conda.sh
conda activate diffusioncarla
python tools/live_viewer.py --runs runs --follow chase
```

* It shows the most recently updated run. To pick one, use `--run runs/dqle_s0`.
* Keys: `F` cycles the camera (chase, top or none); `Q` or `Esc` quits.

For training curves, use TensorBoard:

```bash
source ~/anaconda3/etc/profile.d/conda.sh
conda activate diffusioncarla
tensorboard --logdir runs
```

Then open http://localhost:6006 in a browser.

## 7. Quick tests

```bash
source ~/anaconda3/etc/profile.d/conda.sh
conda activate diffusioncarla
# offline, no CARLA
python -m pytest -q tests
python tools/run_queue.py queues/smoke.txt --runs runs_smoke --fake-env
# real CARLA, about 2 to 4 minutes per agent
python tools/run_queue.py queues/smoke.txt --runs runs_smoke --keep-carla
```
