# Architecture

## Code map

```mermaid
flowchart LR
    subgraph ENV["rlcarla/ (environment)"]
        E["envs/carla_env.py<br/>CarlaEnv: reset, step, terminations"]
        RP["core/route_planner.py<br/>routes R1-R5, random routes"]
        OB["core/obs_builder.py<br/>150 features x 4 frames"]
        TL["core/traffic_lights.py<br/>stop lines, light state"]
        RW["utils/reward.py<br/>grouped reward, target speed v*"]
        TM["utils/traffic_manager.py<br/>NPC traffic presets"]
        SE["sensors/lidar.py, camera.py"]
    end
    subgraph AG["rl_agents/ (agents)"]
        DQ["dqle.py<br/>DQL-E, Vanilla DQL"]
        DB["diffusion_baselines.py<br/>DACER, QVPO"]
        GA["gaussian.py<br/>SAC, TD3"]
        PP["ppo.py"]
        NE["nets.py<br/>diffusion actor, twin critic"]
        BU["buffer.py"]
    end
    T["train.py<br/>harness, curriculum,<br/>checkpoints, resume"]
    Q["tools/run_queue.py<br/>queue + CARLA watchdog"]
    EV["tools/evaluate.py<br/>tools/run_eval_plan.py"]
    SU["tools/summarize_eval.py"]
    Q --> T
    T --> E
    T --> AG
    E --> RP & OB & TL & RW & TM & SE
    T -->|"runs/"| EV
    EV -->|"results/eval/"| SU
```

## Data flow of one experiment

```mermaid
sequenceDiagram
    participant Q as run_queue.py
    participant C as CARLA server
    participant T as train.py
    participant A as Agent
    participant R as run folder
    Q->>C: start CARLA if port 2000 is free
    Q->>T: train.py <queue line>
    T->>R: resume from ckpt/ if present
    loop every environment step (dt = 0.05 s)
        T->>A: act(observation)
        A-->>T: action in [-1, 1]^2
        T->>C: throttle / brake / steer
        C-->>T: next observation, reward, done
        T->>A: store transition, update every 2 steps
    end
    T->>R: episodes.csv, tb/, checkpoints, snapshots
    T-->>Q: exit code 0 / 2 / 3 / 4
    Q->>C: restart between runs
```

## Environment (`rlcarla/`)

* **Simulator:** CARLA 0.9.16, synchronous mode, fixed Δt = 0.05 s, Town03 for training.
* **Routes:**
  * Training uses random routes of 150–500 m, planned at 1 m resolution.
  * Evaluation uses fixed routes R1–R5 on Town03 and fixed random routes on Town05.
* **Traffic:** the CARLA Traffic Manager presets `empty`, `light`, `medium` and `heavy`. The curriculum moves through them by budget fraction.
* **Traffic lights:** cycling with fixed timings (green 8 s, yellow 3 s, red 2 s) once the curriculum switches them on.
* **Speed limiter:** 40 km/h (11.1 m/s). In evaluation it can be lowered with `--speed-cap-kmh`.
* **Episode terminations (training):**
  * collision;
  * off-road;
  * off-route (more than 4 m for 10 steps, or more than 10 m at once);
  * wrong-way (more than 100° for 10 steps);
  * red-light violation;
  * stuck (100 steps below 0.3 m/s while the target speed is above 1 m/s and nothing is close ahead);
  * goal;
  * time limit (route length / 2 m/s + 30 s).

### Observation (150 features per frame, 4 stacked frames = 600)

| Index | Size | Content |
|---|---|---|
| 0–8 | 9 | ego speed, longitudinal and lateral velocity, yaw rate, applied steer/throttle/brake, longitudinal and lateral acceleration |
| 9–12 | 4 | lateral deviation and heading error to the route, lane width, in-junction flag |
| 13–18 | 6 | next navigation command (follow, left, right, straight), distance to it, distance to the goal |
| 19–23 | 5 | traffic light ahead (red, yellow, green), distance to its stop line, speed limit |
| 24–95 | 72 | ground-filtered polar LiDAR histogram |
| 96–115 | 20 | 4 nearest vehicles or walkers × (rel x, rel y, rel vx, rel vy, distance) |
| 116–149 | 34 | 17 route waypoints every 3 m, in the ego frame |

All features are normalized to [−1, 1]. The authoritative layout is the header of `core/obs_builder.py`.

### Action map `acc2`

The policy outputs (a0, a1) ∈ [−1, 1]², which are mapped to the vehicle controls as follows:

* throttle = max(a0, 0)
* brake = max(−a0, 0)
* steer = a1

Throttle and brake therefore never act together. The older `split3` map from the first submission is still available, but it is not used in the paper.

### Reward

r_t = 2.0 r_prog + 0.5 r_speed + 0.5 r_lane + 0.2 r_comf + 1.0 r_int + 100 r_event

| Term | Definition |
|---|---|
| r_prog | arc-length progress along the planned route in this step, capped at v⋆·Δt |
| r_speed | −min(\|v − v⋆\| / V_ref, 1). The target speed v⋆ includes the speed limit, slowing before turns, a braking profile to red or yellow stop lines, and car following. |
| r_lane | −(\|lateral\| / D_ref + \|heading error\| / ψ_ref), each term capped at 2 |
| r_comf | −(\|Δsteer\| + 0.5 \|Δthrottle\| + 0.5 \|Δbrake\|) |
| r_int | −max(0, 1 − d_front / D_warn), from the forward LiDAR bins |
| r_event | −1 for collision, off-road, off-route, wrong-way, a red light or stuck; +1 for reaching the goal |

The reward is not clipped. Standing at a red light earns nothing and costs nothing, because v⋆ = 0 there.

## Agents (`rl_agents/`)

| Method | Actor | Critic | Action rule (training / evaluation) |
|---|---|---|---|
| DQL-E | VP diffusion, T = 5, with an EMA copy | twin Q, clipped double-Q | Boltzmann over min-Q of K = 50 candidates (ν = 0.25) / argmax |
| Vanilla DQL | as DQL-E, without distillation or the dispersion term | twin Q | as DQL-E |
| DACER | diffusion, with entropy estimated from samples | twin Q | one sample plus exploration noise / one sample |
| QVPO | diffusion with Q-weighted variational loss | twin Q | best of 32 candidates plus small noise / best of 32 |
| SAC | tanh-Gaussian with automatic entropy | twin Q | sample / mean |
| TD3 | deterministic plus Gaussian noise | twin Q, delayed actor | noisy / mean |
| PPO | Gaussian, on-policy | value function | sample / mean |

The `dqle_nodistill` and `dqle_noalpha` ablation variants are registered in `rl_agents/__init__.py`. The η_end ablations use `--set eta_end=...`.

### The DQL-E update

1. **Critic.** Clipped double-Q TD target, with the next action sampled from the EMA actor. During the first 5,000 updates only the critic is trained.
2. **Q-selected distillation.** For each state, draw N_c = 8 actor samples, add the replay action, and keep the one with the highest min-Q. This becomes the behaviour-cloning target for the diffusion denoising loss L_BC.
3. **Q-guidance.** L_Q = −Q1(s, a_θ(s)) / mean\|Q1\|. Its weight η is ramped from 0 to η_end over 15,000 updates.
4. **Dispersion.** D_θ is the mean per-dimension standard deviation of M = 4 actor samples per state. The automatic temperature follows L(α) = α (D_θ − d⋆), with d⋆ = 0.10 and α ≥ α_min = 0.02.
5. **Actor loss.** L_BC + η L_Q − α D_θ, followed by an EMA update of the actor.
