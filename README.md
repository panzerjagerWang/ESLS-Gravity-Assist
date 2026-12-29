# Excess-Speed Label Search for Least-Propellant Gravity-Assist Route Planning

Jiaqing Wang\* (Shanghai Jiao Tong University), Jiaqi Wang (The University of Tokyo). \* Corresponding author.

[Project page](https://panzerjagerwang.github.io/ESLS-Gravity-Assist/) · [Paper (PDF)](docs/paper/ESLS.pdf) · [Video](https://panzerjagerwang.github.io/ESLS-Gravity-Assist/#video)

![Overview](docs/img/fig1.jpg)

ESLS plans gravity-assist routes for the least propellant. It chooses the flyby bodies, their order and the epochs of all
encounters. Each label holds a body, a grid epoch, the arrival excess velocity and the delta-v spent. Labels of all
sequences merge when their excess speeds at one body and epoch share a cell, because a flyby without a burn keeps the
speed. The best grid routes are refined and flown in an N-body model.

## Install and run

Python 3.10 or newer with NumPy, SciPy, PyYAML and Matplotlib.

```bash
git clone https://github.com/panzerjagerWang/ESLS-Gravity-Assist && cd ESLS-Gravity-Assist
pip install -e ".[test]"
python -m esls jupiter --window 2026-11-01 2036-11-01 --out jupiter.json   # plan a route
cd study
python run_planner.py esls saturn 0 saturn_s0.json                         # one run of the paper
python make_tables.py                                                      # tables of the paper from runs/
cd .. && python -m pytest -q tests
```

`python -m esls --help` lists the options: arrival (`flyby`, `orbit`, `circular`, `land`), departure window, flyby bodies,
flight-time limit, rocket file and system (`solar_system`, `trappist1` or a YAML file).

## Results of the paper

Mean total delta-v in m/s over three seeds at equal computing time.

| Case | Route of ESLS | ESLS | HOC-GA | Enum-DE | Direct transfer |
|---|---|---|---|---|---|
| Mercury | E-V-V-E-V-V-V-V-Me | 6,555 | 8,493 | 8,438 | 11,653 |
| Venus | E-V | 4,026 | 4,031 | 4,027 | 4,026 |
| Mars | E-V-E-E-Ma | 4,206 | 4,274 | 4,275 | 4,269 |
| Vesta | E-V-V-E-Ma-Ma-Vs | 6,089 | 6,681 | 6,838 | 8,677 |
| Ceres | E-Ma-Ma-Ma-C | 6,791 | 7,862 | 8,229 | 9,854 |
| Jupiter | E-V-E-V-E-E-J | 3,908 | 4,855 | 5,131 | 6,613 |
| Saturn | E-V-V-V-E-J-S | 4,076 | 6,099 | 6,670 | 7,829 |
| Uranus | E-E-V-E-E-J-U | 4,038 | 6,721 | 6,688 | 8,906 |
| Neptune | E-V-E-E-J-N | 4,636 | 6,444 | 7,234 | 9,487 |
| Pluto | E-Ma-E-J-P | 11,069 | 13,192 | 14,232 | 18,509 |
| Pluto flyby | E-Ma-E-J-P | 4,703 | 6,242 | 7,268 | 12,032 |

E Earth, V Venus, Ma Mars, Me Mercury, Vs Vesta, C Ceres, J Jupiter, S Saturn, U Uranus, N Neptune, P Pluto.

## Layout

| Path | Content |
|---|---|
| `esls/` | planner, Lambert solver, ephemerides, flyby and N-body models, command line |
| `rockets/nezha_probe.yaml` | vehicle of the study |
| `study/run_planner.py`, `study/run_all.py` | one run, and the whole study |
| `study/baselines.py` | HOC-GA and Enum-DE |
| `study/gtop_*.py` | Cassini1 benchmark |
| `study/runs/` | run files of every planner, case, seed and ablation |
| `study/make_tables.py` | tables of the paper |
| `docs/` | project page, paper and video |

## Limitations

The routes are preliminary designs that rest on patched conics with impulsive burns, approximate ephemerides and no
deep-space maneuvers. The N-body check covers only the arcs between encounters. A grid cannot see a basin narrower than
its step, as the Cassini1 benchmark showed.

## Citation

```bibtex
@misc{wang2026esls,
  title  = {Excess-Speed Label Search for Least-Propellant Gravity-Assist Route Planning},
  author = {Wang, Jiaqing and Wang, Jiaqi},
  year   = {2026},
  note   = {Preprint. https://panzerjagerwang.github.io/ESLS-Gravity-Assist/}
}
```

## License

BSD-3-Clause, see [LICENSE](LICENSE). Sources of data and images are listed in [THIRD_PARTY.md](THIRD_PARTY.md).
