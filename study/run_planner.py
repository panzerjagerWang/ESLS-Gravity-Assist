"""One planner run of the least-propellant study: python run_planner.py CONFIG CASE SEED OUT_JSON
A case is a destination (cheapest bound orbit) or pluto_flyby."""
import json
import pathlib
import resource
import sys
import time

from esls.io import _json
import esls.planning.min_fuel as mf
from esls.planning.min_fuel import FlyTo, best_verified, plan_min_fuel, propellant_used, resolve, summarize

WINDOW = ("2026-11-01", "2036-11-01")
CONFIGS = {
    "esls": {},
    "one_cell": {"v_cell": float("inf")},
    "no_revs": {"max_revs": 0},
    "one_grid": {"grids": (1.0,)},
    "no_share": {"share_flybys": False},
    "no_soi": {"soi_limit": False},
    "speed_cell": {"merge": "speed"},
    "leg_dp": {"merge": "leg", "grids": (1.0,)},
    "speed_one": {"merge": "speed", "grids": (1.0,)},
}


ABLATIONS = {"one_cell": {"v_cell": float("inf")}, "w200": {"v_cell": 200.0}, "w800": {"v_cell": 800.0}, "no_revs": {"max_revs": 0},
             "one_grid": {"grids": (1.0,)}, "no_share": {"share_flybys": False}, "no_soi": {"soi_limit": False}}


def cpu():
    a, b = resource.getrusage(resource.RUSAGE_SELF), resource.getrusage(resource.RUSAGE_CHILDREN)
    return a.ru_utime + a.ru_stime + b.ru_utime + b.ru_stime


config, case, seed, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), pathlib.Path(sys.argv[4])
dest, ARRIVE = ("pluto", ("flyby",)) if case == "pluto_flyby" else (case, ("orbit",))
extra = dict(CONFIGS.get(config, {}))
if config == "beam":
    # The cheapest labels, as many as the planner keeps at its fullest depth on its finest grid.
    base = json.loads((out.parent.parent / "esls" / f"{case}_s{seed}.json").read_text())
    extra["beam"] = max(st["labels"] for st in base["stats"]["0.69"])
if config.startswith("cell"):
    extra["v_cell"] = float(config[4:])
if config.startswith("speed") and config[5:].isdigit():
    extra.update(merge="speed", v_cell=float(config[5:]))
if config[:4] in ("leg_", "vec_", "spd_") and config[4:].isdigit():
    # One grid at a finer resolution: the step shrinks and the flight times grow by the same factor.
    r = int(config[4:])
    extra.update(grids=(1.0,), n_tof=72 * r, box_scale=float(r), merge={"leg_": "leg", "vec_": "vector", "spd_": "speed"}[config[:4]])
    extra["dt_days"] = resolve(FlyTo(dest, ARRIVE, window=WINDOW))[-1] / 86400.0 / r
if config == "esls" or config.startswith("esls_"):
    # The proposed planner: speed cells on three grids of different steps at twice the base resolution.
    change = config[5:]
    r = 1 if change == "coarse" else 2
    extra.update(merge="speed", n_tof=72 * r, box_scale=float(r), **ABLATIONS.get(change, {}))
    extra["dt_days"] = resolve(FlyTo(dest, ARRIVE, window=WINDOW))[-1] / 86400.0 / r
    if change == "beam":
        base = json.loads((out.parent.parent / "esls" / f"{case}_s{seed}.json").read_text())
        extra["beam"] = max(st["labels"] for st in base["stats"]["0.69"])
req = FlyTo(dest, ARRIVE, window=WINDOW, workers=6, seed=seed, **extra)
search = {"wall": 0.0, "cpu": 0.0}
inner_search = mf._forward_search


def timed_search(*a, **k):
    t, c = time.time(), cpu()
    out = inner_search(*a, **k)
    search["wall"] += time.time() - t
    search["cpu"] += cpu() - c
    return out


mf._forward_search = timed_search
t0, c0 = time.time(), cpu()
res = plan_min_fuel(req, verbose=True)
plan_s, plan_cpu = time.time() - t0, cpu() - c0
row = {"config": config, "case": case, "dest": dest, "seed": seed, "extra": {k: str(v) for k, v in extra.items()}, "plan_wall_s": plan_s, "plan_cpu_s": plan_cpu, "stats": res.stats,
       "via": res.via, "dt_days": res.dt_days, "search_wall_s": search["wall"], "search_cpu_s": search["cpu"], "peak_rss_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6}
for m in ARRIVE:
    plan, check = best_verified(res, m)
    if plan is None:
        row[m] = None
        continue
    s = summarize(res.problems[m], plan, check)
    direct = res.direct(m)
    s["direct_ms"] = None if direct is None else direct.dv_total
    s["max_duration_years"] = res.problems[m].max_duration / 86400.0 / 365.25
    s["others"] = [{"route": p.sequence, "branches": p.info["branches"], "dv_total_ms": p.dv_total, "grid_dv_ms": p.info.get("grid_dv_ms"),
                    "years": p.duration / 86400.0 / 365.25} for p in res.plans[m][:24]]
    row[m] = s
row["total_wall_s"] = time.time() - t0
out.parent.mkdir(parents=True, exist_ok=True)
tmp = out.with_suffix(".tmp")
tmp.write_text(_json(row))
tmp.rename(out)
print("saved", out, round(row["total_wall_s"]))
