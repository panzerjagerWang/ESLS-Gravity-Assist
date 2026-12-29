"""Runs the study stage by stage with two jobs at a time, skipping finished jobs, and stops a job when the machine runs short of memory."""
import json
import os
import pathlib
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

ROOT = pathlib.Path("study")
RUNS = ROOT / "runs"
PY = sys.executable
SLOTS = 2
CASES = ["mars", "venus", "jupiter", "saturn", "uranus", "neptune", "pluto", "pluto_flyby", "vesta", "ceres", "mercury"]
SHORT = ["mars", "venus", "jupiter", "saturn"]
LIMITS = {"leg_dp": 5400, "leg_2": 5400, "leg_4": 9000, "vec_4": 5400}
ENV = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", PYTHONPATH=str(pathlib.Path.cwd()))
LOCK = threading.Lock()


def avail_gb():
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable"):
            return int(line.split()[1]) / 1e6
    return 0.0


def stages():
    # The planner first, because its CPU time per case and seed is the budget of the baselines.
    yield [("esls", k, s) for s in (0, 1, 2) for k in CASES]
    yield [(m, k, s) for s in (0, 1, 2) for m in ("hoc_ga", "enum_de") for k in CASES]
    yield [("gtop", "cassini1", 0)]
    yield [(c, k, 0) for c in ("speed_one", "one_grid", "spd_2", "vec_2", "leg_2") for k in CASES]
    yield [(f"esls_{c}", k, 0) for c in ("one_cell", "no_revs", "coarse", "no_share", "no_soi", "w200", "w800", "beam") for k in CASES]
    yield [(f"{m}_long", k, 0) for m in ("hoc_ga", "enum_de") for k in ("saturn", "jupiter")]
    yield [(f"{rule}_4", k, 0) for rule in ("spd", "vec", "leg") for k in ("jupiter", "saturn")]


def command(config, case, seed):
    out = RUNS / config / f"{case}_s{seed}.json"
    if config == "gtop":
        return out, [PY, str(ROOT / "gtop_cassini1.py"), str(seed), str(out)]
    if config.replace("_long", "") in ("hoc_ga", "enum_de"):
        budget = json.loads((RUNS / "esls" / f"{case}_s{seed}.json").read_text())["plan_cpu_s"]
        budget *= 10 if config.endswith("_long") else 1
        return out, [PY, str(ROOT / "baselines.py"), config.replace("_long", ""), case, str(seed), str(budget), str(out)]
    return out, [PY, str(ROOT / "run_planner.py"), config, case, str(seed), str(out)]


def say(*a):
    with LOCK:
        print(time.strftime("%m-%d %H:%M"), *a, flush=True)


def run(job):
    config, case, seed = job
    out, cmd = command(config, case, seed)
    if out.exists():
        return
    log = ROOT / "logs" / f"{config}_{case}_s{seed}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, 4):
        while avail_gb() < 6.0:
            time.sleep(30)
        t0 = time.time()
        with open(log, "w") as f:
            p = subprocess.Popen(["nice", "-n", "10"] + cmd, stdout=f, stderr=subprocess.STDOUT, env=ENV, start_new_session=True)
        stopped = False
        while p.poll() is None:
            time.sleep(5)
            if avail_gb() < 3.0 or time.time() - t0 > LIMITS.get(config, 1e9):
                os.killpg(p.pid, signal.SIGTERM)
                time.sleep(5)
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                stopped = True
                break
        p.wait()
        say(config, case, seed, "exit", p.returncode, "wall", round(time.time() - t0), "stopped" if stopped else "")
        if out.exists():
            return
        if not stopped or config in LIMITS:
            say("FAILED", config, case, seed)
            return
        time.sleep(120)


for jobs in stages():
    with ThreadPoolExecutor(SLOTS) as pool:
        list(pool.map(run, jobs))
    say("stage finished")
say("queue finished")
