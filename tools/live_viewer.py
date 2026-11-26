# ==========================================================
# tools/live_viewer.py
# ----------------------------------------------------------
# Description:
#   Live dashboard for a training (or evaluation) run, in a
#   separate pygame window, plus an optional CARLA spectator
#   that follows the ego car in the CARLA window.
#
#   It is a PASSIVE second client: it never ticks the world,
#   never changes settings and spawns nothing, so training is
#   unaffected (no extra camera is rendered). Data sources:
#     * CARLA: the ego vehicle (role_name "hero") - speed,
#       applied throttle/steer/brake, gear, location, light
#       state.
#     * runs/<run>/live.json (written by train.py every
#       --live-every steps): reward and reward terms, target
#       speed, lateral / heading error, route completion,
#       navigation command, traffic light ahead, episode,
#       policy action, alpha.
#     * runs/<run>/progress.json and episodes.csv: training
#       progress, steps/s, recent success rate and end reasons.
#
#   Usage (in a second terminal while training runs):
#     python tools/live_viewer.py --runs runs_pilot           (newest run)
#     python tools/live_viewer.py --run runs_pilot/dqle_s99 --follow top
#     python tools/live_viewer.py --runs runs_pilot --follow none
#   Keys in the dashboard window: F = cycle follow mode
#   (chase / top / none), Q or Esc = quit.
# ==========================================================
import argparse
import collections
import csv
import glob
import json
import math
import os
import time

import carla
import pygame

W, H = 760, 600
CMD_NAMES = {0: "FOLLOW", 1: "LEFT", 2: "RIGHT", 3: "STRAIGHT"}
TL_NAMES = {0: ("none", (150, 150, 150)), 1: ("RED", (230, 60, 60)),
            2: ("YELLOW", (240, 200, 40)), 3: ("GREEN", (60, 200, 90))}
BG, FG, DIM, ACC = (18, 20, 24), (230, 232, 236), (140, 145, 155), (90, 160, 255)


def read_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def newest_run(runs):
    c = glob.glob(os.path.join(runs, "*", "progress.json"))
    return os.path.dirname(max(c, key=os.path.getmtime)) if c else None


def recent_episodes(path, n=50):
    try:
        with open(path) as f:
            rows = list(csv.DictReader(f))[-n:]
    except OSError:
        return [], {}
    return rows, collections.Counter(r["term_reason"] for r in rows)


class Viewer:
    def __init__(self, a):
        self.a = a
        self.client = carla.Client(a.host, a.port)
        self.client.set_timeout(10.0)
        self.world = self.client.get_world()
        self.hero = None
        self.follow = a.follow
        pygame.init()
        self.screen = pygame.display.set_mode((W, H))
        pygame.display.set_caption("RLCarla live")
        self.f = pygame.font.SysFont("dejavusansmono", 15)
        self.fb = pygame.font.SysFont("dejavusansmono", 20, bold=True)
        self.run_dir = a.run
        self._last_csv = 0.0
        self.ep_rows, self.ep_count = [], {}

    # ------------------------------------------------------
    def find_hero(self):
        if self.hero is not None and self.hero.is_alive:
            return self.hero
        self.hero = None
        for v in self.world.get_actors().filter("vehicle.*"):
            if v.attributes.get("role_name") == "hero":
                self.hero = v
                break
        return self.hero

    def move_spectator(self, v):
        if self.follow == "none" or v is None:
            return
        tf = v.get_transform()
        yaw = math.radians(tf.rotation.yaw)
        if self.follow == "chase":
            loc = tf.location + carla.Location(-8 * math.cos(yaw), -8 * math.sin(yaw), 4.0)
            rot = carla.Rotation(pitch=-15, yaw=tf.rotation.yaw)
        else:
            loc = tf.location + carla.Location(0, 0, 45.0)
            rot = carla.Rotation(pitch=-90, yaw=tf.rotation.yaw)
        self.world.get_spectator().set_transform(carla.Transform(loc, rot))

    # ------------------------------------------------------
    def text(self, s, x, y, col=FG, font=None):
        self.screen.blit((font or self.f).render(str(s), True, col), (x, y))

    def bar(self, x, y, w, h, val, lo, hi, col, centre=False):
        pygame.draw.rect(self.screen, (50, 54, 62), (x, y, w, h))
        v = max(lo, min(hi, val))
        if centre:
            mid = x + w // 2
            px = int((v - lo) / (hi - lo) * w) + x
            pygame.draw.rect(self.screen, col, (min(mid, px), y, abs(px - mid), h))
            pygame.draw.line(self.screen, DIM, (mid, y - 2), (mid, y + h + 2))
        else:
            pygame.draw.rect(self.screen, col, (x, y, int((v - lo) / (hi - lo) * w), h))

    def draw(self, v, live, prog):
        sc = self.screen
        sc.fill(BG)
        run = os.path.basename(self.run_dir) if self.run_dir else "(no run found)"
        self.text(f"{run}", 16, 10, ACC, self.fb)
        if prog:
            pct = 100 * prog["env_steps"] / max(prog["target_steps"], 1)
            self.text(f"{prog['env_steps']:,}/{prog['target_steps']:,} steps ({pct:.1f}%)  "
                      f"{prog['steps_per_sec']} st/s  ep {prog['episodes']}  {prog['status']}",
                      16, 38, DIM)
            self.bar(16, 58, W - 32, 6, pct, 0, 100, ACC)

        # ---- vehicle (CARLA) ----
        y = 78
        self.text("VEHICLE", 16, y, DIM)
        if v is None:
            self.text("no ego vehicle (episode reset?)", 16, y + 22)
        else:
            vel = v.get_velocity()
            kmh = 3.6 * math.sqrt(vel.x ** 2 + vel.y ** 2 + vel.z ** 2)
            c = v.get_control()
            loc = v.get_location()
            self.text(f"{kmh:5.1f} km/h", 16, y + 20, FG, self.fb)
            self.text(f"throttle {c.throttle:4.2f}", 16, y + 52)
            self.bar(150, y + 55, 180, 10, c.throttle, 0, 1, (60, 200, 90))
            self.text(f"brake    {c.brake:4.2f}", 16, y + 72)
            self.bar(150, y + 75, 180, 10, c.brake, 0, 1, (230, 60, 60))
            self.text(f"steer   {c.steer:+5.2f}", 16, y + 92)
            self.bar(150, y + 95, 180, 10, c.steer, -1, 1, (240, 200, 40), centre=True)
            self.text(f"gear {c.gear}  pos ({loc.x:7.1f},{loc.y:7.1f})", 16, y + 114, DIM)

        # ---- step info (live.json) ----
        x2 = 360
        self.text("STEP", x2, y, DIM)
        if live and time.time() - live.get("time", 0) < 10:
            i = live.get("info", {})
            tag = "  [random warm-up]" if live.get("warmup") else ""
            self.text(f"ep {live['episode']}  step {i.get('step', '?')}/{i.get('max_steps', '?')}"
                      f"{tag}", x2, y + 20)
            self.text(f"route {i.get('route', '?')}  {i.get('route_length', 0):.0f} m  "
                      f"done {100 * i.get('completion', 0):.0f}%", x2, y + 40)
            self.bar(x2, y + 60, 340, 6, i.get("completion", 0), 0, 1, ACC)
            sp, vt = i.get("speed", 0), i.get("target_speed", 0)
            self.text(f"speed {3.6 * sp:5.1f}  target {3.6 * vt:5.1f} km/h", x2, y + 72)
            self.text(f"lateral {i.get('lateral', 0):+5.2f} m  heading {i.get('heading_err', 0):+6.1f}°",
                      x2, y + 92)
            cmd, cd = i.get("command"), i.get("command_dist")
            self.text(f"next cmd {CMD_NAMES.get(cmd, '?')}" + (f" in {cd:.0f} m" if cd else ""),
                      x2, y + 112)
            tln, tlc = TL_NAMES.get(i.get("tl_state", 0), ("?", DIM))
            tld = i.get("tl_dist")
            self.text(f"light {tln}" + (f" in {tld:.0f} m" if tld not in (None, 0) else "")
                      + f"   ({live.get('traffic')}, lights {live.get('lights')})", x2, y + 132, tlc)
        else:
            self.text("waiting for live.json (train.py --live-every)", x2, y + 20, DIM)

        # ---- reward ----
        y = 250
        self.text("REWARD", 16, y, DIM)
        if live and time.time() - live.get("time", 0) < 10:
            self.text(f"step {live['reward']:+.3f}   episode return {live['episode_return']:+.1f}",
                      16, y + 20)
            terms = live.get("info", {}).get("reward_terms", {}) or {}
            for k, (name, val) in enumerate(terms.items()):
                yy = y + 44 + 18 * k
                self.text(f"{name:16s} {val:+7.3f}", 16, yy)
                self.bar(250, yy + 4, 130, 9, val, -2, 2, (60, 200, 90) if val >= 0 else (230, 60, 60),
                         centre=True)
            pa = live.get("policy_action")
            al = live.get("alpha")
            self.text(f"policy action {[round(z, 2) for z in pa] if pa else '-'} ({live.get('action_map')})",
                      16, y + 44 + 18 * max(len(terms), 1) + 6, DIM)
            if al is not None:
                self.text(f"alpha {al:.4f}", 16, y + 62 + 18 * max(len(terms), 1) + 6, DIM)
            ev = [k for k, val in (live.get("info", {}).get("events") or {}).items() if val]
            if ev:
                self.text("EVENT: " + ", ".join(ev), 410, y + 44, (230, 60, 60), self.fb)

        # ---- recent episodes ----
        y = 480
        n = len(self.ep_rows)
        self.text(f"LAST {n} EPISODES", 16, y, DIM)
        if n:
            succ = sum(int(r["success"]) for r in self.ep_rows) / n
            comp = sum(float(r["completion"]) for r in self.ep_rows) / n
            self.text(f"success {100 * succ:4.0f}%   mean completion {100 * comp:4.0f}%", 16, y + 20)
            reasons = "  ".join(f"{k}:{c}" for k, c in self.ep_count.most_common())
            self.text(reasons, 16, y + 42, DIM)
            last = self.ep_rows[-1]
            self.text(f"last: ep {last['episode']} {last['term_reason']} "
                      f"ret {float(last['return']):.1f} len {last['length']}", 16, y + 64, DIM)
        self.text(f"[F] follow: {self.follow}   [Q] quit", W - 300, H - 22, DIM)
        pygame.display.flip()

    # ------------------------------------------------------
    def run(self):
        modes = ["chase", "top", "none"]
        clock = pygame.time.Clock()
        while True:
            for e in pygame.event.get():
                if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key in (pygame.K_q,
                                                                                    pygame.K_ESCAPE)):
                    return
                if e.type == pygame.KEYDOWN and e.key == pygame.K_f:
                    self.follow = modes[(modes.index(self.follow) + 1) % 3]
            if not self.a.run:
                self.run_dir = newest_run(self.a.runs)
            live = prog = None
            if self.run_dir:
                live = read_json(os.path.join(self.run_dir, "live.json"))
                prog = read_json(os.path.join(self.run_dir, "progress.json"))
                if time.time() - self._last_csv > 5:
                    self._last_csv = time.time()
                    self.ep_rows, self.ep_count = recent_episodes(
                        os.path.join(self.run_dir, "episodes.csv"))
            try:
                v = self.find_hero()
                self.move_spectator(v)
            except RuntimeError:
                v = self.hero = None
            try:
                self.draw(v, live, prog)
            except RuntimeError:          # actor destroyed mid-draw (episode reset)
                self.hero = None
            clock.tick(self.a.fps)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default="runs_pilot", help="pick the most recently updated run here")
    p.add_argument("--run", default=None, help="a specific run folder")
    p.add_argument("--follow", default="chase", choices=["chase", "top", "none"])
    p.add_argument("--host", default="localhost")
    p.add_argument("--port", type=int, default=2000)
    p.add_argument("--fps", type=int, default=10)
    Viewer(p.parse_args()).run()


if __name__ == "__main__":
    main()
