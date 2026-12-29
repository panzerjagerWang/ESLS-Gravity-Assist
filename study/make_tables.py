"""Writes the comparison, merge-rule and ablation tables of the paper from the run files, and prints the values the text quotes."""
import json
import pathlib

import numpy as np

from analyze import ABBR, CASES, NAME, arrive, load, passed, route, summary, total

OUT = pathlib.Path(__file__).parent / "tables"
OUT.mkdir(exist_ok=True)
E, H, N = summary("esls"), summary("hoc_ga"), summary("enum_de")


def best(config, case):
    runs = [r for r in (load(config, case, s) for s in (0, 1, 2)) if r is not None]
    return min(runs, key=total) if runs else None


def num(x):
    return "" if x is None else f"{x:,.0f}"


def main_table():
    rows = []
    for c in CASES:
        r = best("esls", c)
        s = r[arrive(c)]
        prop = s["propellant_with_tcm"] if "propellant_with_tcm" in s else s["propellant"]
        # A route beyond the budget would need more propellant than the stages hold.
        kg = ("" if prop["feasible"] else "$>$") + num(prop["total_kg"])
        # Bold marks the lowest mean and the lowest best of the case, ties within 0.5 m/s included.
        bold = lambda x, xs: "\\textbf{" + num(x) + "}" if x <= min(xs) + 0.5 else num(x)
        means, mins = [S[c]["mean"] for S in (E, H, N)], [S[c]["min"] for S in (E, H, N)]
        cells = [NAME[c], route(r).replace("-", "-\\allowbreak "), s["depart"], f"{s['duration_years']:.1f}", kg] + [
            v for S in (E, H, N) for v in (bold(S[c]["mean"], means), bold(S[c]["min"], mins))] + [num(s["direct_ms"])]
        rows.append(" & ".join(cells) + " \\\\")
    body = "\n".join(rows)
    tex = ("\\begin{table*}[!t]\n\\caption{Total delta-v of each planner in m/s, with the cheapest ESLS route of three seeds. Bold marks the lowest mean and best of each case. The direct transfer has no course corrections}\n\\label{tab:main}\n\\centering\n\\footnotesize\n"
           "\\begin{tabular}{llcrrrrrrrrr}\n\\toprule\n"
           " & & & Flight & Propellant & \\multicolumn{2}{c}{ESLS} & \\multicolumn{2}{c}{HOC-GA} & \\multicolumn{2}{c}{Enum-DE} & Direct \\\\\n"
           "\\cmidrule(lr){6-7}\\cmidrule(lr){8-9}\\cmidrule(lr){10-11}\n"
           "Case & Route & Departure & (y) & (kg) & Mean & Best & Mean & Best & Mean & Best & transfer \\\\\n\\midrule\n" + body + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n")
    (OUT / "tab_main.tex").write_text(tex)


def labels(run):
    return sum(x["labels"] for g in run["stats"] if g != "before_polish_ms" for x in run["stats"][g])


def grid_best(run):
    m = arrive(run["case"])
    return min(run["stats"][g][-1]["grid_best_ms"][m] for g in run["stats"] if g != "before_polish_ms")


# In the order of the text: the merge, the arcs, the grids and the selection.
ABL = [("esls_one_cell", "Body and epoch only"), ("esls_w200", "Cell width 200~m/s"), ("esls_w800", "Cell width 800~m/s"), ("esls_beam", "Cheapest-label beam"),
       ("esls_no_revs", "No whole revolutions"), ("esls_no_soi", "Keep distant flybys"), ("spd_2", "One grid"), ("esls_coarse", "Half the resolution"), ("esls_no_share", "No flyby share")]


def ablation(cfg, ref="esls"):
    rows = []
    for c in CASES:
        r, b = load(cfg, c, 0), load(ref, c, 0)
        if r is not None and b is not None and r[arrive(c)] is not None:
            rows.append((c, total(r) - total(b), labels(r) / labels(b), r["plan_cpu_s"] / b["plan_cpu_s"], passed(r)))
    return rows


def signed(x):
    return "0" if round(x) == 0 else f"{x:+,.0f}"


def abl_table():
    out = []
    for cfg, name in ABL:
        rows = ablation(cfg)
        # A change enters the table once it has run on every case.
        if len(rows) < len(CASES):
            continue
        d = np.array([x[1] for x in rows])
        out.append(f"{name} & {signed(np.median(d))} & {signed(d.max())} & {(d > 20).sum()} & {(d < -20).sum()} & {np.median([x[2] for x in rows]):.2f} & {np.median([x[3] for x in rows]):.2f} \\\\")
    tex = ("\\begin{table}[!t]\n\\caption{Ablation of ESLS over the 11 cases. Delta-v changes are in m/s. Worse and better count changes beyond 20~m/s. Ratios are medians}\n\\label{tab:abl}\n\\centering\n\\footnotesize\n\\setlength{\\tabcolsep}{3pt}\n"
           "\\begin{tabular}{@{}lrrrrrr@{}}\n\\toprule\n & \\multicolumn{2}{c}{Change} & & & \\multicolumn{2}{c}{Ratio} \\\\\n\\cmidrule(lr){2-3}\\cmidrule(lr){6-7}\n"
           "Variant & Median & Worst & Worse & Better & Labels & CPU \\\\\n\\midrule\n" + "\n".join(out) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")
    (OUT / "tab_abl.tex").write_text(tex)


# One grid at each resolution: the rule, its run key and the speed-cell run it is compared with.
RULES = [("Vector cell", 1, "one_grid", "speed_one"), ("Last leg", 1, "leg_dp", "speed_one"), ("Vector cell", 2, "vec_2", "spd_2"), ("Last leg", 2, "leg_2", "spd_2")]


def rule_rows(cfg, ref):
    rows = []
    for c in CASES:
        r, b = load(cfg, c, 0), load(ref, c, 0)
        if r is None or b is None:
            continue
        rows.append({"case": c, "grid": grid_best(b) - grid_best(r), "final": total(b) - total(r), "labels": labels(r) / labels(b), "search": r["search_cpu_s"] / b["search_cpu_s"], "plan": r["plan_cpu_s"] / b["plan_cpu_s"]})
    return rows


def merge_table():
    out = []
    for name, q, cfg, ref in RULES:
        rows = rule_rows(cfg, ref)
        if not rows:
            continue
        g, f = np.array([x["grid"] for x in rows]), np.array([x["final"] for x in rows])
        # No other rule found a dearer grid optimum, so the grid columns need no loss.
        assert g.min() > -1 and len(rows) == len(CASES)
        out.append(f"{name} & {q} & {(abs(g) < 1).sum()} & {g.max():.0f} & {(abs(f) < 1).sum()} & {max(f.max(), 0):.0f} & {max(-f.min(), 0):.0f} & {np.median([x['labels'] for x in rows]):.1f} & {np.median([x['search'] for x in rows]):.1f} \\\\")
    tex = ("\\begin{table}[!t]\n\\caption{Other merge rules against the speed cell on one grid over the 11 cases. Same counts the cases of equal delta-v. Saving and loss are the largest in m/s. Ratios are medians}\n\\label{tab:merge}\n\\centering\n\\footnotesize\n\\setlength{\\tabcolsep}{3pt}\n"
           "\\begin{tabular}{@{}lrrrrrrrr@{}}\n\\toprule\n & & \\multicolumn{2}{c}{Grid} & \\multicolumn{3}{c}{Final} & \\multicolumn{2}{c}{Times speed} \\\\\n"
           "\\cmidrule(lr){3-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-9}\nRule & $q$ & Same & Saving & Same & Saving & Loss & Labels & Search \\\\\n\\midrule\n" + "\n".join(out) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")
    (OUT / "tab_merge.tex").write_text(tex)


if __name__ == "__main__":
    main_table()
    abl_table()
    merge_table()
    for cfg, _ in ABL:
        rows = ablation(cfg)
        print(cfg, [(c, round(d), round(l, 2), round(u, 2), p) for c, d, l, u, p in rows])
    for name, q, cfg, ref in RULES:
        print(name, q, [(x["case"], round(x["grid"]), round(x["final"]), round(x["labels"], 1), round(x["search"], 1)) for x in rule_rows(cfg, ref)])
    wins = {}
    for name, S in (("hoc_ga", H), ("enum_de", N)):
        pairs = [(c, E[c]["mean"], S[c]["mean"]) for c in CASES if S[c]["mean"] is not None]
        wins[name] = {"n": len(pairs), "esls_lower": int(sum(a < b for _, a, b in pairs)), "median_gap": float(np.median([b - a for _, a, b in pairs])) if pairs else None,
                      "pairs": [(c, round(a), round(b)) for c, a, b in pairs]}
    print(json.dumps(wins, indent=0, default=float))
    print("direct", [(c, round(E[c]["mean"]), round(best("esls", c)[arrive(c)]["direct_ms"])) for c in CASES if E[c]["n"]])
    print("passed", {c: E[c]["passed"] for c in CASES}, {c: H[c]["passed"] for c in CASES}, {c: N[c]["passed"] for c in CASES})
