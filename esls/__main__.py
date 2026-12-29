# SPDX-License-Identifier: BSD-3-Clause
"""Least-propellant route to one body.

    python -m esls jupiter
    python -m esls saturn --arrive flyby,orbit --window 2030-01-01 2040-01-01 --out saturn.json --plot saturn.png
    python -m esls trappist1b --system trappist1 --start trappist1e
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np

from .io import _json


def plot(problem, plan, out):
    """The route in the ecliptic plane."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from .constants import AU
    s = problem.system
    t0 = plan.legs[0].t_dep
    fig, ax = plt.subplots(figsize=(6, 6))
    for n in dict.fromkeys(plan.sequence):
        o = s.position(n, t0 + np.linspace(0.0, s.period(n), 300)) / AU
        ax.plot(o[:, 0], o[:, 1], lw=0.6, color="0.7")
    for k, arc in enumerate(plan.trajectory(s, n=300)):
        ax.plot(arc[:, 0] / AU, arc[:, 1] / AU, lw=1.4, label=f"{plan.sequence[k]} to {plan.sequence[k + 1]}")
    ax.plot(0, 0, "o", color="#e0a000")
    ax.set_aspect("equal")
    ax.set_xlabel("x (AU)")
    ax.set_ylabel("y (AU)")
    ax.legend(fontsize=7, loc="upper right")
    fig.savefig(out, dpi=200, bbox_inches="tight")
    print("plot", out)


def run(a):
    from .planning.min_fuel import FlyTo, best_verified, plan_min_fuel, report, summarize
    system = a.system
    if system.endswith((".yaml", ".yml")):
        import yaml
        system = yaml.safe_load(pathlib.Path(system).read_text())

    def epoch(x):
        try:
            return float(x)
        except ValueError:
            return x

    arrive = tuple(a.arrive.split(","))
    via = None if a.via is None else [] if a.via == "none" else a.via.split(",")
    req = FlyTo(a.dest, arrive, system=system, start=a.start, rocket=a.rocket, park_altitude=a.park_altitude * 1e3,
                window=tuple(epoch(x) for x in a.window) if a.window else None,
                max_days=a.max_years * 365.25 if a.max_years else None, via=via, max_flybys=a.max_flybys,
                dt_days=a.dt_days, candidates=a.candidates, workers=a.workers, seed=a.seed)
    try:
        res = plan_min_fuel(req, verbose=True)
    except ValueError as e:
        sys.exit(str(e))
    out = {}
    for m in arrive:
        plan, check = best_verified(res, m)
        print()
        print(report(res, m, check))
        out[m] = summarize(res.problems[m], plan, check) if plan else None
    if a.out:
        pathlib.Path(a.out).write_text(_json(out))
        print("saved", a.out)
    if a.plot and res.best(arrive[0]):
        plot(res.problems[arrive[0]], res.best(arrive[0]), a.plot)


def main():
    p = argparse.ArgumentParser(prog="esls", description="Least-propellant gravity-assist route by excess-speed label search")
    p.add_argument("dest")
    p.add_argument("--arrive", default="orbit", help="flyby, orbit (cheapest bound orbit), circular (300 km), land; comma-separated")
    p.add_argument("--rocket", default="nezha_probe")
    p.add_argument("--system", default="solar_system", help="solar_system, trappist1 or a YAML file")
    p.add_argument("--start", help="default: earth")
    p.add_argument("--park-altitude", type=float, default=300.0, help="km")
    p.add_argument("--window", nargs=2, metavar=("FROM", "TO"), help="departure window: dates, or days past J2000; default: the next 10 years")
    p.add_argument("--max-years", type=float, help="longest flight; default: 12 years or 1.5 Hohmann times, at most 22")
    p.add_argument("--via", help="flyby bodies, comma-separated, or none; default: the heavy bodies out to the destination")
    p.add_argument("--max-flybys", type=int, help="default: 5, or 7 for a target far inside the start body's orbit")
    p.add_argument("--dt-days", type=float, help="search step; default: 1/40 of the shortest orbital period")
    p.add_argument("--candidates", type=int, default=96, help="sequences refined per arrival and grid; more finds a little more, slower")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", help="save the routes as JSON")
    p.add_argument("--plot")
    run(p.parse_args())


if __name__ == "__main__":
    main()
