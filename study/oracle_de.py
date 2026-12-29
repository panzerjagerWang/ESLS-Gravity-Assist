"""The inner optimizer of the baselines on the sequence that the planner found. It separates the search over sequences
from the search over epochs: the baselines' differential evolution gets the planner's bodies and arc shapes for the
case and seed, eight times with fresh random starts, and its routes go through the same refinement and N-body check.
python oracle_de.py CASE SEED OUT_JSON"""
import json
import pathlib
import sys
import time

import numpy as np

from esls.io import _json

# The functions of baselines.py, without its command line part, so both use the same code.
SRC = pathlib.Path(__file__).with_name("baselines.py").read_text()
exec(SRC[:SRC.index("method, case, seed, budget, out = ")])

RESTARTS = 8
case, seed, out = sys.argv[1], int(sys.argv[2]), pathlib.Path(sys.argv[3])
dest, ARRIVE = ("pluto", ("flyby",)) if case == "pluto_flyby" else (case, ("orbit",))
planner = json.loads((out.parent.parent / "esls" / f"{case}_s{seed}.json").read_text())
row = {"config": "oracle_de", "case": case, "dest": dest, "seed": seed}
for arrive in ARRIVE:
    setup(dest, arrive, seed)
    ref = planner[arrive]
    bodies, branches = ref["route"][1:-1], ref["branches"]
    rng = np.random.default_rng(seed)
    t0 = time.process_time()
    results = [inner((bodies, branches, int(rng.integers(1 << 31)))) for _ in range(RESTARTS)]
    memo = {k: r[:5] for k, r in enumerate(results)}
    plan, check = finish(memo, seed)
    s = summarize(CTX.problem, plan, check) if plan is not None else None
    row[arrive] = s
    row[arrive + "_stats"] = {"inner_ms": [r[0] for r in results], "cpu_s": time.process_time() - t0, "planner_ms": ref["dv_total_ms"] + ref["check"]["tcm_total_ms"]}
    print(case, seed, arrive, [round(r[0]) for r in results], None if s is None else round(s["dv_total_ms"] + s["check"]["tcm_total_ms"]), flush=True)
out.parent.mkdir(parents=True, exist_ok=True)
tmp = out.with_suffix(".tmp")
tmp.write_text(_json(row))
tmp.rename(out)
