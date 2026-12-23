# Trapped charge from ionizing radiation in silicon spin-qubit devices

Code for the paper *Trapped charge from ionizing radiation in silicon spin-qubit devices* by Zackary White, Evan Wilson, and
Alexander V. Balatsky.

Gamma rays create electron–hole pairs in the silicon under a qubit chip. Some of that charge gets trapped near the qubits and
shifts their frequencies. This code calculates how much radiation a device can absorb before a given fraction of its qubits
exceeds an error budget, the **threshold dose**

$$D_x(\mathcal I_*) = \frac{-\ln(1-x)}{\kappa\,Y\rho_{\rm Si}L\,\mathcal A(\mathcal I_*)}$$

where $\mathcal A$ is the damage area: the area around a qubit in which a single trapped charge pushes it over the budget.

## Install

You need Python 3.10 or newer. In this folder, run

```
python -m pip install -e ".[test]"
```

## Quick start

These commands need no data files.

```
python scripts/benchmark_table.py                          # damage areas, threshold doses, exchange areas of the paper
python scripts/run_exposure.py --synthetic --trials 50     # try the strike simulation on invented strikes
python scripts/compare_full_and_reduced.py --synthetic     # try the full model on one invented event
python figures/make_figures.py                             # draw the figures into figures/output
python -m pytest                                           # run the tests (two to three minutes)
```

## Use it for your own device

Describe the gate stack and the qubit, then ask for the threshold dose:

```python
from trapped_charge import Device, damage_area, threshold_dose

my_device = Device(name="my Si/SiGe device", coupling="in-plane", stark_hz_per_V_m=300.0, dot_depth=60e-9, trap_depth=60e-9,
                   oxide_thickness=15e-9, eps_oxide=9.0, eps_semiconductor=13.0, dot_spacing=90e-9, cutoff=8e-6)

print(damage_area(my_device, budget=1e-4))                 # um^2
print(threshold_dose(my_device, budget=1e-4, fraction=0.01, thickness_cm=0.05, kappa=0.05))      # rad
```

`kappa` is the fraction of the trapped charge that survives losses in the substrate. The default, 1, gives the lowest threshold
dose.

## What is where

| Path | Contents | Paper |
|---|---|---|
| `trapped_charge/devices.py` | constants and the two reference devices | Table 1 |
| `trapped_charge/electrostatics.py` | field and potential of a trapped charge in the gate stack | App. A |
| `trapped_charge/damage.py` | damage area, threshold dose, and time | Sec. 3, App. B |
| `trapped_charge/exchange.py` | errors of CZ gates | App. C |
| `trapped_charge/patches.py` | surface-code patches | Sec. 4.2, App. B |
| `trapped_charge/reconstruction.py` | from simulated carriers to trapped charges, with optional losses | Sec. 4.4, App. D |
| `trapped_charge/exposure.py` | accumulated strikes on qubits and patches | Sec. 4 |
| `trapped_charge/full_model/` | spin and valley dynamics in the field of the moving charges | App. D |
| `scripts/` | command-line programs, start here | |
| `figures/` | figure script and the curves it draws | |
| `tests/` | checks against analytic limits and the values in the paper | App. D |
| `docs/DATA_FORMAT.md` | input format for simulated carriers | |

## Data

The Geant4/G4CMP simulation output is **not** included. Everything that rests on closed-form expressions runs without it. The
programs that follow simulated strikes accept any files in the format of [docs/DATA_FORMAT.md](docs/DATA_FORMAT.md).

The Geant4/G4CMP application that produced the simulated carriers is not included either. Its settings are listed in Appendix D
of the paper.

## Citation

If you use this code, please cite the paper. GitHub shows the reference under "Cite this repository".
