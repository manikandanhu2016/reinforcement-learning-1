# ==========================================================
# tests/test_resume_offline.py
# ----------------------------------------------------------
# Description:
#   Offline tests (no CARLA) of the training harness and of
#   checkpoint/resume for every agent, using tools/fake_env.py.
#
#   test_state_roundtrip[agent]
#     Train a few hundred steps, save a checkpoint, build a NEW
#     trainer that resumes from it, and check that everything
#     is identical: all network tensors, optimiser states,
#     alpha / log-std parameters, counters, replay buffer
#     contents and pointer, and all RNG states. Then do one
#     gradient update in both (same sampled batch) and check
#     the resulting parameters are identical - this proves the
#     optimiser moments and alpha are live after resume (the
#     first submission's alpha froze after resume).
#
#   test_sigint_resume
#     Start train.py as a subprocess, Ctrl-C it mid-run, check
#     exit code 2 and a valid checkpoint, rerun to completion
#     and check: final env_steps == budget, episodes.csv has
#     unique increasing episode numbers, TensorBoard has no
#     duplicate steps.
#
#   test_crash_exit_code
#     Inject a simulator crash; check exit code 3 and that the
#     checkpoint was still written, then resume to completion.
#
#   Run:  python -m pytest -q tests/test_resume_offline.py
# ==========================================================
import copy
import csv
import os
import signal
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import train  # noqa: E402

FAST = {
    "dqle": ["pretrain_updates=20", "eta_ramp=50", "ema_start=10", "n_candidates=8",
             "batch_size=64"],
    "dqlv": ["pretrain_updates=20", "eta_ramp=50", "ema_start=10", "n_candidates=8",
             "batch_size=64"],
    "sac": ["batch_size=64"], "td3": ["batch_size=64"],
    "dacer": ["ent_every=20", "ent_samples=30", "ent_states=4", "batch_size=64"],
    "qvpo": ["n_candidates=8", "batch_size=64"],
    "ppo": ["rollout=128", "minibatch=32", "epochs=2"],
}


def make_args(tmp, agent, steps, seed=0):
    return SimpleNamespace(agent=agent, seed=seed, steps=steps, name=None, runs=str(tmp),
                           set=FAST[agent], env_set=[], device="cpu", warmup=100,
                           update_every=2, buffer=5000, ckpt_every=10 ** 9,
                           snapshot_every=10 ** 9, fake_env=True, no_ac_check=True,
                           action_map="split3", live_every=0, keep_buffer=False)


def tensors_equal(a, b, path=""):
    if isinstance(a, torch.Tensor):
        assert torch.equal(a.cpu(), b.cpu()), f"tensor mismatch at {path}"
    elif isinstance(a, dict):
        assert set(a) == set(b), f"key mismatch at {path}: {set(a) ^ set(b)}"
        for k in a:
            tensors_equal(a[k], b[k], f"{path}/{k}")
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), f"length mismatch at {path}"
        for i, (x, y) in enumerate(zip(a, b)):
            tensors_equal(x, y, f"{path}[{i}]")
    elif isinstance(a, np.ndarray):
        assert np.array_equal(a, b), f"array mismatch at {path}"
    elif isinstance(a, float) and np.isnan(a):
        assert isinstance(b, float) and np.isnan(b), f"nan mismatch at {path}"
    else:
        assert a == b, f"value mismatch at {path}: {a} != {b}"


def run_steps(tr, n):
    """Drive the trainer loop for n env steps without the outer run()."""
    obs, _, _ = tr._reset_env()
    for _ in range(n):
        if tr.agent.on_policy:
            act, inf = tr.agent.act_train(obs)
        elif tr.state["env_steps"] < tr.args.warmup:
            act = train.warmup_action(tr.rng)
        else:
            act = tr.agent.act(obs)
        obs2, r, te, tu, info = tr.env.step(train.to_env_action(act))
        tr.state["env_steps"] += 1
        if tr.agent.on_policy:
            tr.agent.observe(obs, inf, r, obs2, te, tu)
            if tr.agent.ready():
                tr.agent.update()
        else:
            tr.buffer.add(obs, act, r, obs2, te)
            if tr.state["env_steps"] >= tr.args.warmup and tr.state["env_steps"] % 2 == 0:
                tr.agent.update(tr.buffer)
        obs = obs2
        if te or tu:
            tr.state["episodes"] += 1
            obs, _, _ = tr._reset_env()


@pytest.mark.parametrize("agent", list(FAST))
def test_state_roundtrip(tmp_path, agent):
    tr = train.Trainer(make_args(tmp_path, agent, 10_000))
    run_steps(tr, 300)
    tr.save_checkpoint("test")
    sd_a = copy.deepcopy(tr.agent.state_dict())
    rng_a = copy.deepcopy(tr._rng_states())
    tr.close()

    tr2 = train.Trainer(make_args(tmp_path, agent, 10_000))
    assert tr2.resumed
    assert tr2.state["env_steps"] == 300
    sd_b = tr2.agent.state_dict()
    if agent == "ppo":           # resume marks the open rollout as cut
        sd_a["rollout"]["trunc"][-1] = 1.0
    tensors_equal(sd_a, sd_b, "agent")
    rng_b = tr2._rng_states()
    for k in ("harness", "agent"):
        if k in rng_a:
            tensors_equal(rng_a[k], rng_b[k], f"rng/{k}")
    assert np.array_equal(rng_a["numpy"][1], rng_b["numpy"][1])
    assert torch.equal(rng_a["torch"], rng_b["torch"])

    if agent != "ppo":
        assert len(tr2.buffer) == len(tr.buffer) and tr2.buffer.ptr == tr.buffer.ptr
        assert np.array_equal(tr2.buffer.obs[:len(tr.buffer)], tr.buffer.obs[:len(tr.buffer)])
        assert tr2.buffer.rng.bit_generator.state == tr.buffer.rng.bit_generator.state
        # one more update on both must give identical parameters
        torch.manual_seed(123)
        tr.agent.update(tr.buffer)
        torch.manual_seed(123)
        tr2.agent.update(tr2.buffer)
        tensors_equal({k: v.state_dict() for k, v in tr.agent.nets.items()},
                      {k: v.state_dict() for k, v in tr2.agent.nets.items()}, "after-update")
        for k in tr.agent.params:
            assert torch.equal(tr.agent.params[k], tr2.agent.params[k])
        if agent in ("sac", "dqle"):
            # alpha must actually move after resume (unless sitting on its floor)
            la = tr2.agent.params["log_alpha"].detach().cpu()
            floor = np.log(tr2.agent.cfg.get("alpha_min", 0.0) or 1e-12)
            assert (not torch.equal(la, sd_b["params"]["log_alpha"].cpu())) or \
                abs(float(la) - floor) < 1e-6, "log_alpha did not change after resume"
    tr2.close()


def _cmd(tmp, agent, steps, extra=()):
    return [sys.executable, os.path.join(ROOT, "train.py"), "--agent", agent, "--seed", "0",
            "--steps", str(steps), "--fake-env", "--runs", str(tmp), "--no-ac-check",
            "--warmup", "200", "--ckpt-every", "500", "--device", "cpu",
            "--set", *FAST[agent], *extra]


def _check_logs(run_dir, steps):
    import json
    with open(os.path.join(run_dir, "progress.json")) as f:
        prog = json.load(f)
    assert prog["env_steps"] == steps and prog["status"] == "finished"
    with open(os.path.join(run_dir, "episodes.csv")) as f:
        eps = [int(r["episode"]) for r in csv.DictReader(f)]
    assert eps == list(range(1, len(eps) + 1)), "episode numbers not unique/increasing"
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    ea = EventAccumulator(os.path.join(run_dir, "tb"))
    ea.Reload()
    st = [e.step for e in ea.Scalars("episode/return")]
    assert len(st) == len(eps), f"TB has {len(st)} episode points, csv {len(eps)}"
    assert st == sorted(st)


def test_sigint_resume(tmp_path):
    p = subprocess.Popen(_cmd(tmp_path, "sac", 3000), stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True)
    run_dir = os.path.join(tmp_path, "sac_s0")
    t0 = time.time()
    while time.time() - t0 < 120:       # wait until past the first checkpoint
        if os.path.exists(os.path.join(run_dir, "ckpt", "COMPLETE")):
            break
        time.sleep(0.5)
    time.sleep(2)
    p.send_signal(signal.SIGINT)
    out, _ = p.communicate(timeout=120)
    assert p.returncode == train.EXIT_STOPPED, out
    assert os.path.exists(os.path.join(run_dir, "ckpt", "COMPLETE"))
    r = subprocess.run(_cmd(tmp_path, "sac", 3000), capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "[resume]" in r.stdout
    _check_logs(run_dir, 3000)


def test_crash_exit_code(tmp_path):
    env = dict(os.environ, FAKE_ENV_CRASH_AT="900",
               FAKE_ENV_CRASH_FLAG=str(tmp_path / "crashed.flag"))
    r = subprocess.run(_cmd(tmp_path, "td3", 2000), capture_output=True, text=True,
                       timeout=600, env=env)
    assert r.returncode == train.EXIT_SIM_ERROR, r.stdout + r.stderr
    assert os.path.exists(tmp_path / "td3_s0" / "ckpt" / "COMPLETE")
    r = subprocess.run(_cmd(tmp_path, "td3", 2000), capture_output=True, text=True,
                       timeout=600, env=env)
    assert r.returncode == 0, r.stdout + r.stderr
    _check_logs(str(tmp_path / "td3_s0"), 2000)


def test_stopfile(tmp_path):
    p = subprocess.Popen(_cmd(tmp_path, "td3", 5000), stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True)
    time.sleep(8)
    (tmp_path / "STOP_ALL").touch()
    out, _ = p.communicate(timeout=120)
    assert p.returncode == train.EXIT_STOPPED, out
    os.remove(tmp_path / "STOP_ALL")


@pytest.mark.parametrize("agent", ["dqle", "sac", "ppo"])
def test_acc2_mapping(tmp_path, agent):
    a = train.to_env_action(np.array([0.6, -0.2]), "acc2")
    assert np.allclose(a, [0.6, -0.2, 0.0])
    a = train.to_env_action(np.array([-0.4, 0.1]), "acc2")
    assert np.allclose(a, [0.0, 0.1, 0.4])
    cmd = _cmd(tmp_path, agent, 600)
    i = cmd.index("--set")
    cmd = cmd[:i] + ["--action-map", "acc2"] + cmd[i:]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stdout + r.stderr


def test_finished_run_drops_buffer_and_relaunch_is_noop(tmp_path):
    r = subprocess.run(_cmd(tmp_path, "td3", 600), capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stdout + r.stderr
    d = tmp_path / "td3_s0"
    assert (d / "ckpt" / "agent.pt").exists() and not (d / "ckpt" / "buffer").exists()
    assert (d / "snapshots" / "final.pt").exists()
    r = subprocess.run(_cmd(tmp_path, "td3", 600), capture_output=True, text=True, timeout=600)
    assert r.returncode == 0 and "already finished" in r.stdout, r.stdout + r.stderr
