# ==========================================================
# tools/run_queue.py
# ----------------------------------------------------------
# Description:
#   Unattended training queue with a CARLA watchdog.
#
#   Reads a plain-text queue file (one train.py command line
#   per line, without "python train.py"; '#' comments allowed):
#       --agent dqle --seed 0 --steps 1000000
#       --agent sac  --seed 0 --steps 1000000
#   and runs the entries one after another. For each entry:
#     * if its progress.json says "finished", it is skipped;
#     * CARLA is started if nothing listens on port 2000;
#     * train.py is run; on exit code
#         0 -> next entry
#         2 -> stopped by user: the queue stops
#         3 -> simulator error: CARLA is killed and restarted,
#              the same entry resumes from its checkpoint
#              (up to --max-retries consecutive failures)
#         4 -> on battery: wait until AC power returns, resume
#     * between entries CARLA is restarted (fresh memory) unless
#       --keep-carla is given.
#   Re-running the queue after any interruption simply
#   continues where it left off.
#
#   Stop gracefully: Ctrl-C (train.py saves first), or
#     touch runs/STOP_ALL      (current run saves and exits;
#                               delete the file before resuming)
#
#   Logs: runs/queue.log, CARLA output in runs/carla.log
#
#   Usage:
#     python tools/run_queue.py queue.txt
#     python tools/run_queue.py queue.txt --quality Epic
#     python tools/run_queue.py queue.txt --carla-flags "-vulkan"   (windowed CARLA)
#     python tools/run_queue.py queue.txt --fake-env   (offline test)
# ==========================================================
import argparse
import os
import shlex
import signal
import socket
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from train import EXIT_DONE, EXIT_POWER, EXIT_SIM_ERROR, EXIT_STOPPED, on_ac_power  # noqa: E402

LOG = None


def log(msg):
    line = time.strftime("%Y-%m-%d %H:%M:%S ") + msg
    print(line, flush=True)
    if LOG:
        with open(LOG, "a") as f:
            f.write(line + "\n")


def port_open(port, host="127.0.0.1"):
    with socket.socket() as s:
        s.settimeout(1.0)
        return s.connect_ex((host, port)) == 0


class Carla:
    def __init__(self, args):
        self.args = args
        self.proc = None
        self.carla_log = os.path.join(args.runs, "carla.log")

    def start(self):
        if self.args.fake_env:
            return True
        if port_open(self.args.port) and self._world_ready():
            log(f"[carla] already running on port {self.args.port}")
            return True
        if port_open(self.args.port):
            log("[carla] port open but server not answering - restarting it")
            self.kill()
        root = os.path.expanduser(self.args.carla_root)
        cmd = ["./CarlaUE4.sh", *shlex.split(self.args.carla_flags),
               f"-quality-level={self.args.quality}", f"-carla-rpc-port={self.args.port}"]
        env = dict(os.environ, __NV_PRIME_RENDER_OFFLOAD="1",
                   __VK_LAYER_NV_optimus="NVIDIA_only")
        # do not leak the conda env's libraries into Unreal (can crash it)
        for k in ("LD_LIBRARY_PATH", "LD_PRELOAD", "PYTHONPATH", "PYTHONHOME"):
            env.pop(k, None)
        log(f"[carla] starting: {' '.join(cmd)} (in {root}); output -> {self.carla_log}")
        out = open(self.carla_log, "a")
        out.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(cmd)} =====\n")
        out.flush()
        self.proc = subprocess.Popen(cmd, cwd=root, env=env, stdout=out,
                                     stderr=subprocess.STDOUT, start_new_session=True)
        t0 = time.time()
        while time.time() - t0 < self.args.carla_timeout:
            if port_open(self.args.port) and self._world_ready():
                time.sleep(self.args.carla_settle)   # let the world finish loading
                log(f"[carla] up after {time.time() - t0:.0f}s")
                return True
            if self.proc.poll() is not None:
                log(f"[carla] process exited with {self.proc.returncode}")
                return False
            time.sleep(2)
        log("[carla] did not open its port in time")
        return False

    def _world_ready(self):
        """Port open is not enough: the server must answer get_world()."""
        try:
            import carla
            c = carla.Client("localhost", self.args.port)
            c.set_timeout(10.0)
            c.get_world().get_map().name
            return True
        except Exception:
            return False

    def kill(self):
        if self.args.fake_env:
            return
        log("[carla] stopping")
        if self.proc and self.proc.poll() is None:
            try:
                os.killpg(self.proc.pid, signal.SIGTERM)
                self.proc.wait(timeout=20)
            except Exception:
                pass
        # also catch servers started outside this script / orphaned children
        subprocess.run(["pkill", "-f", "CarlaUE4-Linux-Shipping"], check=False)
        subprocess.run(["pkill", "-f", "CarlaUE4.sh"], check=False)
        t0 = time.time()
        while port_open(self.args.port) and time.time() - t0 < 30:
            time.sleep(1)
        time.sleep(3)
        self.proc = None


def read_queue(path):
    entries = []
    with open(path) as f:
        for line in f:
            line = line.split("#", 1)[0].strip()
            if line:
                entries.append(shlex.split(line))
    return entries


def run_name(entry_args):
    def get(flag, default=None):
        return entry_args[entry_args.index(flag) + 1] if flag in entry_args else default
    return get("--name") or f"{get('--agent')}_s{get('--seed', '0')}"


def is_finished(runs, name):
    import json
    p = os.path.join(runs, name, "progress.json")
    try:
        with open(p) as f:
            return json.load(f).get("status") == "finished"
    except (OSError, ValueError):
        return False


def main():
    global LOG
    p = argparse.ArgumentParser()
    p.add_argument("queue")
    p.add_argument("--runs", default="runs")
    p.add_argument("--carla-root", default=os.environ.get("CARLA_ROOT", "~/Carla"))
    p.add_argument("--port", type=int, default=2000)
    p.add_argument("--quality", default="Medium", help="Low, Medium or Epic (rendering only; Low crashed CARLA 0.9.16 on the test laptop)")
    p.add_argument("--carla-flags", default="-RenderOffScreen -vulkan",
                   help='extra CarlaUE4.sh flags, e.g. "-vulkan" for a normal window')
    p.add_argument("--carla-timeout", type=int, default=180)
    p.add_argument("--carla-settle", type=int, default=15)
    p.add_argument("--max-retries", type=int, default=5)
    p.add_argument("--keep-carla", action="store_true", help="do not restart CARLA between runs")
    p.add_argument("--fake-env", action="store_true")
    p.add_argument("--python", default=sys.executable)
    args = p.parse_args()

    os.makedirs(args.runs, exist_ok=True)
    LOG = os.path.join(args.runs, "queue.log")
    carla = Carla(args)
    stop = {"flag": False}

    def on_sigint(signum, frame):
        stop["flag"] = True
        log("[queue] Ctrl-C: waiting for the current run to save...")
    signal.signal(signal.SIGINT, on_sigint)
    signal.signal(signal.SIGTERM, on_sigint)

    entries = read_queue(args.queue)
    log(f"[queue] {len(entries)} entries from {args.queue}")
    for i, entry in enumerate(entries):
        if stop["flag"]:
            break
        name = run_name(entry)
        if is_finished(args.runs, name):
            log(f"[queue] ({i + 1}/{len(entries)}) {name}: already finished, skipping")
            continue
        retries = 0
        while not stop["flag"]:
            if os.path.exists(os.path.join(args.runs, "STOP_ALL")):
                log("[queue] runs/STOP_ALL exists - delete it to continue. Exiting.")
                return
            if not args.fake_env and not on_ac_power():
                log("[queue] on battery - waiting for AC power...")
                while not on_ac_power() and not stop["flag"]:
                    time.sleep(30)
                continue
            if not carla.start():
                retries += 1
                carla.kill()
                if retries > args.max_retries:
                    log("[queue] CARLA will not start - giving up")
                    return
                continue
            cmd = [args.python, os.path.join(ROOT, "train.py"), *entry, "--runs", args.runs]
            if args.fake_env and "--fake-env" not in entry:
                cmd.append("--fake-env")
            if args.fake_env:
                cmd.append("--no-ac-check")
            log(f"[queue] ({i + 1}/{len(entries)}) {name}: {' '.join(cmd[1:])}")
            t0 = time.time()
            # child ignores our SIGINT handler's effect: it receives Ctrl-C itself
            # (same process group) and saves; we just wait for it.
            proc = subprocess.Popen(cmd, cwd=ROOT)
            while True:
                try:
                    rc = proc.wait()
                    break
                except KeyboardInterrupt:
                    continue
            log(f"[queue] {name}: exit {rc} after {(time.time() - t0) / 3600:.2f} h")
            if rc == EXIT_DONE:
                break
            if rc == EXIT_STOPPED:
                log("[queue] run was stopped by the user - queue stops here")
                return
            if rc == EXIT_POWER:
                continue          # loop waits for AC, then resumes
            # simulator error or unexpected crash: restart CARLA and resume
            if time.time() - t0 > 600:
                retries = 0           # it was making progress: count "in a row" only
            retries += 1
            if retries > args.max_retries:
                log(f"[queue] {name}: {retries - 1} failures in a row - skipping to next entry")
                break
            log(f"[queue] {name}: restarting CARLA and resuming (retry {retries})")
            carla.kill()
            if rc not in (EXIT_SIM_ERROR,):
                time.sleep(5)
        if not args.keep_carla and i < len(entries) - 1:
            carla.kill()
    log("[queue] done" if not stop["flag"] else "[queue] stopped")


if __name__ == "__main__":
    main()
