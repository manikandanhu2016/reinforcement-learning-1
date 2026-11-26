# ==========================================================
# rl_agents/buffer.py
# ----------------------------------------------------------
# Description:
#   Replay buffer for the off-policy agents.
#
#   * Observations are stored as float16 (values lie in [-1, 1],
#     so the precision loss is ~1e-3) to halve memory: a 500k
#     buffer of 600-D observations takes ~1.2 GB instead of
#     ~2.4 GB.
#   * Stores `terminated` only (true terminal states); time-limit
#     truncations are stored as non-terminal so TD targets
#     bootstrap through them.
#   * save(dir) / load(dir) write uncompressed .npy files of the
#     filled part plus pointer/size, so a resumed run continues
#     with exactly the same experience. The training harness
#     writes into a temporary checkpoint folder and swaps it in
#     atomically, so an interrupted save never corrupts a good
#     checkpoint.
#   * No reward clipping (the first submission clipped to
#     [-10, 10] here).
# ==========================================================
import json
import os

import numpy as np
import torch


class ReplayBuffer:
    def __init__(self, obs_dim, act_dim, capacity):
        self.capacity = int(capacity)
        self.obs = np.zeros((self.capacity, obs_dim), dtype=np.float16)
        self.next_obs = np.zeros((self.capacity, obs_dim), dtype=np.float16)
        self.act = np.zeros((self.capacity, act_dim), dtype=np.float32)
        self.rew = np.zeros((self.capacity, 1), dtype=np.float32)
        self.term = np.zeros((self.capacity, 1), dtype=np.float32)
        self.ptr = 0
        self.size = 0
        self.rng = np.random.default_rng()

    def __len__(self):
        return self.size

    def add(self, o, a, r, o2, terminated):
        i = self.ptr
        self.obs[i] = o
        self.next_obs[i] = o2
        self.act[i] = a
        self.rew[i] = r
        self.term[i] = float(terminated)
        self.ptr = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size, device):
        idx = self.rng.integers(0, self.size, size=batch_size)
        f = lambda x: torch.as_tensor(x[idx], dtype=torch.float32, device=device)
        return f(self.obs), f(self.act), f(self.rew), f(self.next_obs), f(self.term)

    # ------------------------------------------------------
    def save(self, folder):
        os.makedirs(folder, exist_ok=True)
        n = self.size
        for name in ("obs", "next_obs", "act", "rew", "term"):
            np.save(os.path.join(folder, f"{name}.npy"), getattr(self, name)[:n])
        with open(os.path.join(folder, "meta.json"), "w") as f:
            json.dump({"ptr": self.ptr, "size": self.size, "capacity": self.capacity}, f)
        np.save(os.path.join(folder, "rng.npy"),
                np.array([self.rng.bit_generator.state], dtype=object), allow_pickle=True)

    def load(self, folder):
        with open(os.path.join(folder, "meta.json")) as f:
            meta = json.load(f)
        n = meta["size"]
        if meta["capacity"] != self.capacity:
            raise ValueError(f"buffer capacity changed: {meta['capacity']} -> {self.capacity}")
        for name in ("obs", "next_obs", "act", "rew", "term"):
            getattr(self, name)[:n] = np.load(os.path.join(folder, f"{name}.npy"))
        self.ptr, self.size = meta["ptr"], n
        rp = os.path.join(folder, "rng.npy")
        if os.path.exists(rp):
            self.rng.bit_generator.state = np.load(rp, allow_pickle=True)[0]
