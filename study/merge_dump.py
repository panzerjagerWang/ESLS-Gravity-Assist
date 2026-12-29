"""One real merge of the Jupiter case: every label that reaches Earth at one epoch before the merge,
with its excess velocity, its cost, its route and whether it goes on.
python merge_dump.py OUT_JSON REFINEMENT BODY,BODY,..."""
import json
import pathlib
import sys

import numpy as np

import esls.planning.min_fuel as mf
from esls.planning.min_fuel import FlyTo, resolve

WINDOW = ("2026-11-01", "2036-11-01")
out_path = pathlib.Path(sys.argv[1])
REFINE = int(sys.argv[2])
TARGET = sys.argv[3].split(",")
FIELDS = ("i", "cost", "vin", "code", "parent", "i_dep", "body")
raw = []
layers = []
holder = {}
orig_dom = mf._dominance
orig_labels = mf._Labels


class Done(Exception):
    pass


def recording_labels(*a, **k):
    obj = orig_labels(*a, **k)
    if k:
        layers.append(obj)
    return obj


def dominance(S, ch):
    holder["S"] = S
    depth = len(S.stats)
    if sys._getframe(1).f_code.co_name == "_expand" and depth == len(TARGET) - 2:
        m = ch["body"] == S.bodies.index("earth")
        if m.any():
            raw.append({k: ch[k][m] for k in FIELDS})
    return orig_dom(S, ch)


mf._dominance = dominance
mf._Labels = recording_labels
orig_stats = None


class StopAfter(list):
    def append(self, row):
        super().append(row)
        print("depth", row["depth"], "labels", row["labels"], flush=True)
        if row["depth"] == len(TARGET) - 1:
            raise Done


base_step = resolve(FlyTo("jupiter", ("orbit",), window=WINDOW))[-1] / 86400.0
req = FlyTo("jupiter", ("orbit",), window=WINDOW, workers=1, seed=0, grids=(1.0,), merge="speed", n_tof=72 * REFINE, dt_days=base_step / REFINE)
orig_search = orig_labels
real_init = mf._Search.__post_init__ if hasattr(mf._Search, "__post_init__") else None


def post_init(self):
    if real_init:
        real_init(self)
    self.stats = StopAfter()


mf._Search.__post_init__ = post_init
S = None
try:
    mf._forward_search(req, True, 1.0)
except Done:
    pass
S = holder["S"]
A = {k: np.concatenate([r[k] for r in raw]) for k in FIELDS}
n_legs = len(TARGET) - 1
codes, inv = np.unique(A["code"], return_inverse=True)
seqs = [mf._decode(S, int(c), n_legs)[0] for c in codes]
comp = A["vin"].astype(np.float64)
cell = np.floor(np.linalg.norm(comp, axis=1, keepdims=True) / req.v_cell).astype(np.int64)
is_target = np.array([seqs[j] == TARGET for j in inv])
# The state where the target sequence wins a cell that holds the most other sequences.
best, best_score = None, -1
for i in np.unique(A["i"][is_target]):
    m = A["i"] == i
    groups = {}
    for k in np.nonzero(m)[0]:
        groups.setdefault(tuple(cell[k]), []).append(k)
    for c, members in groups.items():
        fam = {tuple(seqs[inv[k]]) for k in members}
        # The target must win the merge, so the figure shows the route that goes on.
        winner = min(members, key=lambda k: A["cost"][k])
        if seqs[inv[winner]] == TARGET and len(fam) > 1:
            score = len(fam) * 1000 + len(m)
            if score > best_score:
                best, best_score = (int(i), c), score
i_state, c_state = best
m = np.nonzero(A["i"] == i_state)[0]


def trace(k):
    """(body, grid index) from the start to label k."""
    pts = [("earth", int(A["i"][k]))]
    parent = int(A["parent"][k])
    i_dep = int(A["i_dep"][k])
    for d in range(n_legs - 2, -1, -1):
        L = layers[d]
        pts.append((S.bodies[int(L.body[parent])], int(L.i[parent])))
        i_dep = int(L.i_dep[parent])
        parent = int(L.parent[parent])
    pts.append((S.start, i_dep))
    return pts[::-1]


rows = []
for k in m:
    rows.append({"v": [float(x) for x in comp[k]], "speed": float(np.linalg.norm(comp[k])), "cost": float(A["cost"][k]),
                 "seq": seqs[inv[k]], "cell": [int(x) for x in cell[k]]})
in_cell = [k for k in m if tuple(cell[k]) == c_state]
in_cell.sort(key=lambda k: A["cost"][k])
kept = in_cell[0]
target_in = [k for k in in_cell if seqs[inv[k]] == TARGET][0]
rivals = [k for k in in_cell if seqs[inv[k]] != seqs[inv[kept]]][:6]
# Labels of the neighbouring cells, which keep their own place in the search.
others = [k for k in m if tuple(cell[k]) != c_state]
others.sort(key=lambda k: (abs(int(cell[k, 0]) - int(c_state[0])), A["cost"][k]))
result = {"dt_days": S.dt / 86400.0, "t0_days": float(S.t_grid[0] / 86400.0), "i_state": i_state, "epoch_days": float(S.t_grid[i_state] / 86400.0), "cell_state": [int(x) for x in c_state],
          "v_cell": req.v_cell, "labels": rows, "n_labels_at_earth_depth": int(len(A["i"])),
          "kept_route": trace(kept), "kept_cost": float(A["cost"][kept]), "kept_seq": seqs[inv[kept]],
          "target_route": trace(target_in), "target_cost": float(A["cost"][target_in]),
          "rival_routes": [{"route": trace(k), "cost": float(A["cost"][k]), "seq": seqs[inv[k]]} for k in rivals],
          "other_routes": [{"route": trace(k), "cost": float(A["cost"][k]), "seq": seqs[inv[k]], "cell": [int(x) for x in cell[k]]} for k in others[:6]],
          "grid_days": {str(i): float(S.t_grid[i] / 86400.0) for i in sorted({p[1] for r in [trace(kept), trace(target_in)] + [trace(k) for k in rivals + others[:6]] for p in r})}}
out_path.write_text(json.dumps(result))
print("saved", out_path, "labels at state", len(m), "in cell", len(in_cell), "sequences", len({tuple(r["seq"]) for r in rows}), flush=True)
