"""Arc polylines of the planner's routes for the figures: python export_routes.py OUT_JSON"""
import json
import pathlib
import sys

import numpy as np

from esls.constants import AU
from esls.planning.min_fuel import FlyTo, build_plan, make_problem

ROOT = pathlib.Path("study/runs/esls")
out = {}
for f in sorted(ROOT.glob("*_s0.json")):
    r = json.loads(f.read_text())
    case = r["case"]
    m = "flyby" if case == "pluto_flyby" else "orbit"
    s = r[m]
    problem = make_problem(FlyTo(r["dest"], (m,), window=("2026-11-01", "2036-11-01")), m)
    plan = build_plan(problem, s["route"], s["branches"], s["modes"], np.array(s["epochs_days"]))
    assert abs(plan.dv_total - s["dv_total_ms"]) < 0.1, case
    sys_ = problem.system
    arcs = [(a[:, :2] / AU).tolist() for a in plan.trajectory(sys_, n=300)]
    names = list(dict.fromkeys(plan.sequence))
    t0 = plan.legs[0].t_dep
    orbits = {n: (sys_.position(n, t0 + np.linspace(0.0, sys_.period(n), 300))[:, :2] / AU).tolist() for n in names}
    stops = [(plan.legs[0].frm, t0)] + [(l.to, l.t_arr) for l in plan.legs]
    points = [(n, (sys_.position(n, t)[:2] / AU).tolist()) for n, t in stops]
    out[case] = {"arcs": arcs, "orbits": orbits, "stops": points, "route": plan.sequence}
pathlib.Path(sys.argv[1]).write_text(json.dumps(out))
print("saved", len(out))
