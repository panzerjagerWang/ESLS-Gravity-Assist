"""Tables and values of the study, from the run files only. Prints what is missing."""
import json
import pathlib
import statistics as st

import numpy as np

R = pathlib.Path(__file__).parent / "runs"
CASES = ["mercury", "venus", "mars", "vesta", "ceres", "jupiter", "saturn", "uranus", "neptune", "pluto", "pluto_flyby"]
NAME = {"mercury": "Mercury", "venus": "Venus", "mars": "Mars", "vesta": "Vesta", "ceres": "Ceres", "jupiter": "Jupiter", "saturn": "Saturn",
        "uranus": "Uranus", "neptune": "Neptune", "pluto": "Pluto", "pluto_flyby": "Pluto flyby"}
ABBR = {"mercury": "Me", "venus": "V", "earth": "E", "mars": "Ma", "jupiter": "J", "saturn": "S", "uranus": "U", "neptune": "N", "pluto": "P", "vesta": "Vs", "ceres": "C"}
SEEDS = (0, 1, 2)


def arrive(case):
    return "flyby" if case == "pluto_flyby" else "orbit"


def load(config, case, seed):
    f = R / config / f"{case}_s{seed}.json"
    return json.loads(f.read_text()) if f.exists() else None


def total(run):
    if run is None:
        return None
    s = run[arrive(run["case"])]
    return None if s is None else s["dv_total_ms"] + s["check"]["tcm_total_ms"]


def passed(run):
    return run[arrive(run["case"])]["check"]["passed"]


def route(run):
    return "-".join(ABBR[b] for b in run[arrive(run["case"])]["route"])


def summary(config, seeds=SEEDS):
    out = {}
    for c in CASES:
        runs = [r for r in (load(config, c, s) for s in seeds) if r is not None]
        vals = [total(r) for r in runs]
        out[c] = {"n": len(runs), "mean": np.mean(vals) if vals else None, "min": min(vals) if vals else None, "max": max(vals) if vals else None,
                  "passed": sum(passed(r) for r in runs), "runs": runs}
    return out


if __name__ == "__main__":
    E, H, N = summary("esls"), summary("hoc_ga"), summary("enum_de")
    print(f"{'case':12s} {'route':24s} n  esls  [min,max]  hoc n mean  enum n mean direct")
    for c in CASES:
        e, h, n = E[c], H[c], N[c]
        r = e["runs"][0] if e["runs"] else None
        d = r[arrive(c)]["direct_ms"] if r else None
        print(f"{c:12s} {route(r) if r else '-':24s} {e['n']} {e['mean'] and round(e['mean'])} [{e['min'] and round(e['min'])},{e['max'] and round(e['max'])}] pass{e['passed']}  hoc {h['n']} {h['mean'] and round(h['mean'])} pass{h['passed']}  enum {n['n']} {n['mean'] and round(n['mean'])} pass{n['passed']}  direct {d and round(d)}")
    print()
    base = {c: load("esls", c, 0) for c in CASES}
    for cfg in ("one_cell", "speed_cell", "cell800", "cell200", "beam", "no_revs", "one_grid", "no_share", "no_soi", "leg_dp"):
        rows = []
        for c in CASES:
            r = load(cfg, c, 0)
            if r is None or base[c] is None:
                continue
            ref = load("one_grid", c, 0) if cfg == "leg_dp" else base[c]
            if ref is None:
                continue
            labels = sum(x["labels"] for g in r["stats"] if g != "before_polish_ms" for x in r["stats"][g])
            rl = sum(x["labels"] for g in ref["stats"] if g != "before_polish_ms" for x in ref["stats"][g])
            rows.append((c, total(r) - total(ref), labels / rl, r["plan_cpu_s"] / ref["plan_cpu_s"], passed(r)))
        if rows:
            d = np.array([x[1] for x in rows])
            print(f"{cfg:11s} n={len(rows):2d} mean {d.mean():8.1f} median {np.median(d):8.1f} max {d.max():8.1f} min {d.min():8.1f} worse>20: {(d > 20).sum()} better<-20: {(d < -20).sum()} labels x{np.mean([x[2] for x in rows]):.2f} cpu x{np.mean([x[3] for x in rows]):.2f} passed {sum(x[4] for x in rows)}")
    # What the refinement and the wider search add, from the planner's own runs.
    gaps = []
    for c in CASES:
        r = base[c]
        if r is None:
            continue
        m = arrive(c)
        best_grid = min(x["grid_best_ms"][m] for g in ("1.0", "0.83", "0.69") for x in r["stats"][g][-1:])
        gaps.append((c, best_grid, r["stats"]["before_polish_ms"][m], r[m]["dv_total_ms"]))
    for g in gaps:
        print(g[0], "grid", round(g[1]), "refined", round(g[2]), "final", round(g[3]))
