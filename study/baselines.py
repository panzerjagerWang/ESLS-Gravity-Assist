"""Two-level baselines of the least-propellant study on the planner's own costs, with the planner's CPU time per
destination and seed as their budget. Both search over flyby sequences with an inner differential evolution on the
epochs, and their best routes get the same final refinement and N-body check as the planner.
hoc_ga: a hybrid optimal control scheme, an outer genetic algorithm over the sequence and its arc shapes.
enum_de: every sequence by rising length until the budget runs out.
python baselines.py METHOD CASE SEED CPU_BUDGET_S OUT_JSON"""
import itertools
import json
import multiprocessing as mp
import pathlib
import sys
import time

import numpy as np

from esls.io import _json
from esls.constants import DAY
from esls.planning.min_fuel import (BRANCHES, FlyTo, build_plan, default_flybys, default_via, differential_evolution, make_problem,
                                         polish_plan, refine_route, resolve, route_cost, summarize, verify_route, propellant_used, REFINE_BOXES,
                                         arcs_close)
from esls.planning.route import hohmann_tof

WINDOW = ("2026-11-01", "2036-11-01")
WORKERS = 6
INNER_GENS = 120
NONE = -1


class Ctx:
    pass


CTX = Ctx()


def setup(dest, arrive, seed):
    req = FlyTo(dest, (arrive,), window=WINDOW, workers=1, seed=seed)
    problem = make_problem(req, arrive)
    system, start, window, t_last, max_dur, via, dt = resolve(req)
    CTX.req, CTX.problem, CTX.system, CTX.start, CTX.window, CTX.t_last, CTX.max_dur, CTX.via, CTX.dt = (
        req, problem, system, start, window, t_last, max_dur, via, dt)
    CTX.dest = dest
    CTX.max_flybys = default_flybys(system, start, dest)
    CTX.mode = problem.target(dest).mode
    # A flyby gene is a body and an arc shape for the leg that reaches it.
    CTX.genes = [(b, k) for b in via for k in range(len(BRANCHES))]


def box(seq):
    lo, hi = [CTX.window[0] / DAY], [CTX.window[1] / DAY]
    for a, b in zip(seq[:-1], seq[1:]):
        th = hohmann_tof(CTX.system, a, b) / DAY
        lo.append(th * (1.1 if a == b else 0.25))
        hi.append(th * (8.0 if a == b else 4.0))
    return np.array(lo), np.array(hi)


def inner(task):
    """Best delta-v and epochs of one sequence: (bodies, branches, seed)."""
    flybys, branches, seed = task
    c0 = time.process_time()
    seq = [CTX.start] + list(flybys) + [CTX.dest]
    modes = ["start"] + ["flyby"] * len(flybys) + [CTX.mode]
    lo, hi = box(seq)
    max_days, last_days = CTX.max_dur / DAY, CTX.t_last / DAY

    def f(X):
        c = route_cost(CTX.problem, seq, list(branches), modes, X)
        return np.where((X[:, 1:].sum(1) > max_days) | (X.sum(1) > last_days), np.inf, c)

    x, c = differential_evolution(f, lo, hi, None, 16 + 10 * len(lo), INNER_GENS, np.random.default_rng(seed))
    return float(c), seq, list(branches), modes, x, time.process_time() - c0


def shape(a, b, k):
    """Arc shape k on a leg from a to b. Two whole revolutions only return to one body, as in the planner."""
    revs, side = BRANCHES[k]
    return k if a == b or revs <= 1 else BRANCHES.index((1, side))


def decode(g):
    """A chromosome (shape of the last leg, then a gene or NONE per flyby) to its flyby bodies and arc shapes."""
    genes = [CTX.genes[k] for k in g[1:] if k != NONE]
    bodies = [b for b, _ in genes]
    seq = [CTX.start] + bodies + [CTX.dest]
    return bodies, [shape(a, b, k) for a, b, k in zip(seq[:-1], seq[1:], [k for _, k in genes] + [g[0]])]


def fresh(rng, count, flybys):
    """Random chromosomes. A flyby gene is empty with probability one half, which spreads the sequence lengths."""
    F = rng.integers(0, len(CTX.genes), (count, flybys))
    F[rng.random((count, flybys)) < 0.5] = NONE
    return np.column_stack([rng.integers(0, len(BRANCHES), count), F])


def hoc_ga(budget, seed, pool, log):
    rng = np.random.default_rng(seed)
    n, pop = CTX.max_flybys, 48
    P = fresh(rng, pop, n)
    memo, evals, best, spent = {}, 0, (np.inf, None), 0.0
    fit = np.full(pop, np.inf)
    gen = 0
    while True:
        keys = [tuple(map(tuple, decode(p))) for p in P]
        todo = [k for k in dict.fromkeys(keys) if k not in memo]
        tasks = [(k[0], k[1], int(rng.integers(1 << 31))) for k in todo]
        for k, r in zip(todo, pool.map(inner, tasks, chunksize=1)):
            memo[k] = r[:5]
            spent += r[5]
            evals += 1
        fit = np.array([memo[k][0] for k in keys])
        i = int(np.argmin(fit))
        if fit[i] < best[0]:
            best = (fit[i], memo[keys[i]])
        log.append((spent, float(best[0]), evals))
        gen += 1
        if spent > budget:
            break
        # Tournament, uniform crossover, gene mutation, one elite.
        Q = [P[i].copy()]
        while len(Q) < pop:
            a, b = (P[min(rng.integers(0, pop, 3), key=lambda j: fit[j])] for _ in range(2))
            c = np.where(rng.random(n + 1) < 0.5, a, b)
            mut = rng.random(n + 1) < 0.15
            c[mut] = fresh(rng, 1, n)[0][mut]
            Q.append(c)
        P = np.array(Q)
    return memo, evals, spent


def enum_de(budget, seed, pool, log):
    rng = np.random.default_rng(seed)
    memo, evals, best, spent = {}, 0, (np.inf, None), 0.0
    done = False
    for depth in range(CTX.max_flybys + 1):
        seqs = list(itertools.product(range(len(BRANCHES)), *[range(len(CTX.genes))] * depth))
        rng.shuffle(seqs)
        for c in range(0, len(seqs), 4 * WORKERS):
            keys = [tuple(map(tuple, decode(s))) for s in seqs[c:c + 4 * WORKERS]]
            keys = [k for k in dict.fromkeys(keys) if k not in memo]
            tasks = [(k[0], k[1], int(rng.integers(1 << 31))) for k in keys]
            for k, r in zip(keys, pool.map(inner, tasks, chunksize=1)):
                memo[k] = r[:5]
                spent += r[5]
                evals += 1
                if r[0] < best[0]:
                    best = (r[0], r[:5])
            log.append((spent, float(best[0]), evals))
            if spent > budget:
                done = True
                break
        if done:
            break
    return memo, evals, spent


def finish(memo, seed):
    """The planner's refinement, ranking and N-body check on the best routes found."""
    rows = sorted((r for r in memo.values() if np.isfinite(r[0])), key=lambda r: r[0])[:8]
    plans = []
    for c, seq, branches, modes, x in rows:
        x2, c2 = refine_route(CTX.problem, seq, branches, modes, x, CTX.dt / DAY, CTX.t_last / DAY, seed)
        plan = build_plan(CTX.problem, seq, branches, modes, x2 if c2 <= c else x)
        if plan.legs and arcs_close(CTX.problem, plan):
            plans.append(plan)
    plans.sort(key=lambda p: p.dv_total)
    plans = [polish_plan(CTX.problem, p, CTX.dt / DAY, CTX.t_last / DAY, seed + k) for k, p in enumerate(plans[:4])] + plans[4:]
    plans.sort(key=lambda p: p.dv_total)
    scored = []
    for p in plans[:4]:
        c = verify_route(CTX.problem, p)
        if c["passed"]:
            scored.append((p.dv_total + c["tcm_total_ms"], p, c))
    if not scored:
        return (plans[0], verify_route(CTX.problem, plans[0])) if plans else (None, None)
    _, p, c = min(scored, key=lambda s: s[0])
    return p, c


method, case, seed, budget, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4]), pathlib.Path(sys.argv[5])
dest, ARRIVE = ("pluto", ("flyby",)) if case == "pluto_flyby" else (case, ("orbit",))
row = {"config": method, "case": case, "dest": dest, "seed": seed, "cpu_budget_s": budget}
for arrive in ARRIVE:
    setup(dest, arrive, seed)
    log = []
    t0 = time.time()
    with mp.get_context("fork").Pool(WORKERS) as pool:
        memo, evals, search_cpu = {"hoc_ga": hoc_ga, "enum_de": enum_de}[method](budget / len(ARRIVE), seed, pool, log)
    plan, check = finish(memo, seed)
    s = None
    if plan is not None:
        s = summarize(CTX.problem, plan, check)
        s["search_best_ms"] = min(r[0] for r in memo.values())
    row[arrive] = s
    row[arrive + "_stats"] = {"sequences_tried": evals, "search_cpu_s": search_cpu, "wall_s": time.time() - t0, "log": log[-200:], "genes": len(CTX.genes)}
    print(method, dest, seed, arrive, "sequences", evals, "cpu", round(search_cpu), None if s is None else round(s["dv_total_ms"]), None if s is None else s["route"], flush=True)
out.parent.mkdir(parents=True, exist_ok=True)
tmp = out.with_suffix(".tmp")
tmp.write_text(_json(row))
tmp.rename(out)
print("saved", out)
