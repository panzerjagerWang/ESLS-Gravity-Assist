"""External anchor: the GTOP Cassini1 problem with the problem's own ephemeris and constants. The published best is
4.9307 km/s. It prints the cost at the published epochs, then what each optimiser reaches inside the published box with
zero-revolution arcs: differential evolution from random starts, and the planner on this one sequence of bodies.
python gtop_cassini1.py SEED OUT_JSON"""
import pathlib
import sys
import time

import numpy as np

import esls.planning.min_fuel as mf
import esls.planning.route as rt
from esls.celestial import ephemeris
from esls.io import _json
from esls.constants import DAY
from esls.planning.min_fuel import (FlyTo, build_plan, differential_evolution, make_problem, plan_min_fuel, resolve, route_cost)
from esls.planning.route import Target

SEQ = ["earth", "venus", "venus", "earth", "jupiter", "saturn"]
BEST_X = np.array([-789.8117, 158.302027105278, 449.385873819743, 54.7489684339665, 1024.36205846918, 4552.30796805542])
LO = np.array([-1000.0, 30.0, 100.0, 30.0, 400.0, 1000.0])
HI = np.array([0.0, 400.0, 470.0, 400.0, 2000.0, 6000.0])
# The problem counts epochs from 2000-01-01 00:00, this code from J2000 twelve hours later.
BEST_X[0] -= 0.5
LO[0] -= 0.5
HI[0] -= 0.5
RP_MIN = {"venus": 6351.8e3, "earth": 6778.1e3, "jupiter": 671492e3}
RP_SATURN, E_SATURN = 108950e3, 0.98
MU = {"sun": 1.32712428e20, "venus": 324860e9, "earth": 398601.19e9, "jupiter": 126.7e15, "saturn": 37.9e15}
KM_AU = 149597870.66e3
RAD = np.pi / 180.0
seed, out = int(sys.argv[1]), pathlib.Path(sys.argv[2])


def elements(name, T):
    """a [m], e, i, node, argument of periapsis, mean anomaly [rad] of the problem's polynomial elements, T from 1900."""
    if name == "venus":
        el = (0.72333160, 0.006820690 - 0.000047740 * T + 0.0000000910 * T * T, 3.393630555555555560 + 1.00583333333333333e-3 * T - 9.72222222222222222e-7 * T * T,
              7.57796472222222222e+1 + 8.9985e-1 * T + 4.1e-4 * T * T, 5.43841861111111111e+1 + 5.08186111111111111e-1 * T - 1.38638888888888889e-3 * T * T,
              2.12603219444444444e2 + (5.8517803875e+4 + 1.28605555555555556e-3 * T) * T)
    elif name == "earth":
        el = (1.000000230, 0.016751040 - 0.000041800 * T - 0.0000001260 * T * T, 0.0 * T, 0.0 * T,
              1.01220833333333333e+2 + 1.7191750 * T + 4.52777777777777778e-4 * T * T + 3.33333333333333333e-6 * T * T * T,
              3.58475844444444444e2 + (3.599904975e+4 - 1.50277777777777778e-4 * T - 3.33333333333333333e-6 * T * T) * T)
    elif name == "jupiter":
        el = (5.2025610, 0.048334750 + 0.000164180 * T - 0.00000046760 * T * T - 0.00000000170 * T * T * T,
              1.308736111111111110 - 5.69611111111111111e-3 * T + 3.88888888888888889e-6 * T * T,
              9.94433861111111111e+1 + 1.010530 * T + 3.52222222222222222e-4 * T * T - 8.51111111111111111e-6 * T * T * T,
              2.73277541666666667e+2 + 5.99431666666666667e-1 * T + 7.0405e-4 * T * T + 5.07777777777777778e-6 * T * T * T,
              2.25328327777777778e2 + (3.03469202388888889e+3 - 7.21588888888888889e-4 * T + 1.78444444444444444e-6 * T * T) * T)
    elif name == "saturn":
        el = (9.5547470, 0.055892320 - 0.00034550 * T - 0.0000007280 * T * T + 0.000000000740 * T * T * T,
              2.492519444444444440 - 3.91888888888888889e-3 * T - 1.54888888888888889e-5 * T * T + 4.44444444444444444e-8 * T * T * T,
              1.12790388888888889e+2 + 8.73195138888888889e-1 * T - 1.52180555555555556e-4 * T * T - 5.30555555555555556e-6 * T * T * T,
              3.38307772222222222e+2 + 1.085220694444444440 * T + 9.78541666666666667e-4 * T * T + 9.91666666666666667e-6 * T * T * T,
              1.75466216666666667e2 + (1.22155146777777778e+3 - 5.01819444444444444e-4 * T - 5.19444444444444444e-6 * T * T) * T)
    else:
        raise KeyError(name)
    return el[0] * KM_AU, el[1], el[2] * RAD, el[3] * RAD, el[4] * RAD, np.mod(el[5] * RAD, 2.0 * np.pi)


def gtop_state(name, t):
    t = np.asarray(t, dtype=float)
    T = (t / DAY + 0.5 + 36525.0) / 36525.0
    a, e, inc, node, w, M = elements(name, T)
    E = M + e * np.sin(M)
    for _ in range(12):
        E = E - (E - e * np.sin(E) - M) / (1.0 - e * np.cos(E))
    b = a * np.sqrt(1.0 - e * e)
    n = np.sqrt(MU["sun"] / a ** 3)
    xp, yp = a * (np.cos(E) - e), b * np.sin(E)
    edot = n / (1.0 - e * np.cos(E))
    vx, vy = -a * np.sin(E) * edot, b * np.cos(E) * edot
    cO, sO, cw, sw, ci, si = np.cos(node), np.sin(node), np.cos(w), np.sin(w), np.cos(inc), np.sin(inc)
    Px, Py, Pz = cO * cw - sO * sw * ci, sO * cw + cO * sw * ci, sw * si
    Qx, Qy, Qz = -cO * sw - sO * cw * ci, -sO * sw + cO * cw * ci, cw * si
    r = np.stack([Px * xp + Qx * yp, Py * xp + Qy * yp, Pz * xp + Qz * yp], axis=-1)
    v = np.stack([Px * vx + Qx * vy, Py * vx + Qy * vy, Pz * vx + Qz * vy], axis=-1)
    return r, v


launch = lambda mu, r, v: np.asarray(v, dtype=float)
mf.departure_dv = launch
rt.departure_dv = launch
mf.SOI_LIMIT = False
system = ephemeris.solar_system()
system.central.mu = MU["sun"]
system.state = gtop_state
system.position = lambda name, t: gtop_state(name, t)[0]
for name, rp in RP_MIN.items():
    system.body(name).min_flyby_altitude = rp - system.body(name).radius
for name in ("venus", "earth", "jupiter", "saturn"):
    system.body(name).mu = MU[name]
sat = system.body("saturn")
ra = RP_SATURN * (1.0 + E_SATURN) / (1.0 - E_SATURN)
mf.arrival_target = lambda s, d, a: Target(d, "orbit", required=True, orbit_altitude=RP_SATURN - sat.radius, apo_altitude=ra - sat.radius)
BOX = {("earth", "venus"): (30.0, 400.0), ("venus", "venus"): (100.0, 470.0), ("venus", "earth"): (30.0, 400.0),
       ("earth", "jupiter"): (400.0, 2000.0), ("jupiter", "saturn"): (1000.0, 6000.0)}
modes = ["start", "flyby", "flyby", "flyby", "flyby", "orbit"]
branches = [0, 0, 0, 0, 0]


def request(**kw):
    return FlyTo("saturn", ("orbit",), system=system, window=(float(LO[0]), float(HI[0])), max_days=float(HI[1:].sum()), soi_limit=False,
                 via=["venus", "earth", "jupiter"], max_flybys=4, workers=6, seed=seed, pin=tuple(SEQ), merge="speed", n_tof=144, box_scale=2.0, **kw)


problem = make_problem(request(), "orbit")
f = lambda X: route_cost(problem, SEQ, branches, modes, X)
at_best = float(f(BEST_X[None, :])[0])
plan = build_plan(problem, SEQ, branches, modes, BEST_X)
row = {"published_ms": 4930.7, "at_published_epochs_ms": at_best,
       "published_legs": [{"from": l.frm, "to": l.to, "dep_ms": l.dv_dep, "arr_ms": l.dv_arr, "rp_km": l.flyby_rp / 1e3} for l in plan.legs]}
print("cost at the published epochs", at_best, flush=True)
for l in plan.legs:
    print(" ", l.frm, l.to, round(l.dv_dep, 1), round(l.dv_arr, 1), round(l.flyby_rp / 1e3), flush=True)
t0 = time.time()
runs = [differential_evolution(f, LO, HI, None, 600, 600, np.random.default_rng(seed + s)) for s in range(8)]
row["global_de_ms"] = sorted(float(r[1]) for r in runs)
row["global_de_wall_s"] = time.time() - t0
print("DE from random starts", np.round(row["global_de_ms"], 1).tolist(), round(row["global_de_wall_s"]), flush=True)

# The planner inside the published box: its flight times, its refinement boxes and zero-revolution arcs.
orig_grid = mf._tof_grid


def grid_in_box(S, a, b):
    lo, hi = BOX.get((a, b), (1e9, 1e9))
    idx = np.unique(np.round(np.geomspace(lo, hi, S.req.n_tof) * DAY / S.dt).astype(np.int32))
    return idx[(idx >= 1) & (idx <= S.max_steps)]


orig_objective = mf._objective


def objective_in_box(p, seq, br, md, t_last_days):
    g = orig_objective(p, seq, br, md, t_last_days)

    def h(X):
        return np.where(((X < LO) | (X > HI)).any(axis=1), np.inf, g(X))
    return h


mf._tof_grid = grid_in_box
mf._objective = objective_in_box
t0 = time.time()
STEP = resolve(request())[-1] / DAY / 2.0
res = plan_min_fuel(request(max_revs=0, dt_days=STEP), verbose=True)
row["in_box_wall_s"] = time.time() - t0
row["in_box"] = [{"route": p.sequence, "branches": p.info["branches"], "dv_total_ms": p.dv_total, "grid_dv_ms": p.info.get("grid_dv_ms"),
                  "epochs_days": [p.legs[0].t_dep / DAY] + [(l.t_arr - l.t_dep) / DAY for l in p.legs]} for p in res.plans["orbit"][:6]]
row["in_box_stats"] = res.stats
for r in row["in_box"]:
    print("in box", round(r["dv_total_ms"], 1), r["branches"], np.round(r["epochs_days"], 2).tolist(), flush=True)

# The same bodies with whole-revolution arcs and the planner's own flight times.
mf._tof_grid = orig_grid
mf._objective = orig_objective
t0 = time.time()
res = plan_min_fuel(request(dt_days=STEP), verbose=True)
row["free_wall_s"] = time.time() - t0
row["free"] = [{"route": p.sequence, "branches": p.info["branches"], "dv_total_ms": p.dv_total, "grid_dv_ms": p.info.get("grid_dv_ms"),
                "epochs_days": [p.legs[0].t_dep / DAY] + [(l.t_arr - l.t_dep) / DAY for l in p.legs]} for p in res.plans["orbit"][:6]]
for r in row["free"]:
    print("free", round(r["dv_total_ms"], 1), r["branches"], np.round(r["epochs_days"], 2).tolist(), flush=True)
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(_json(row))
print("saved", out)
