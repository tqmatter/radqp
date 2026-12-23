"""Expose qubits and distance-25 code patches to gamma strikes and report when they exceed a level (Sec. 4).

Try it without data:        python scripts/run_exposure.py --synthetic
With simulation output:     python scripts/run_exposure.py FOLDER --energy 662 --device SiMOS
With charge losses:         add  --free-fraction 0.2 --trapping-length 300
With exchange errors:       add  --cz symmetric   (or tilted)

FOLDER holds the *.p2part.h5 files of one gamma energy (format: docs/DATA_FORMAT.md).
"""

import argparse

import numpy as np

from trapped_charge import DEVICES
from trapped_charge.devices import GROUND_DOSE_RATE
from trapped_charge.exposure import DOSE_PER_FLUENCE, crossing_time, simulate_exposure, strike_rate
from trapped_charge.patches import event_level
from trapped_charge.reconstruction import find_files, load_carriers, reconstruct
from trapped_charge.synthetic import make_strikes

LEVELS = (1e-4, 1e-3, 1e-2)
TIME_RANGE = {"SiMOS": (20, 5 * 3600), "SiGe": (5, 900)}  # seconds, without losses


def show(seconds):
    if np.isnan(seconds):
        return "out of range"
    for unit, size in (("days", 86400), ("h", 3600), ("min", 60)):
        if seconds >= 1.5 * size:
            return f"{seconds/size:.3g} {unit}"
    return f"{seconds:.3g} s"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folder", nargs="?", help="folder with the simulation files of one gamma energy")
    p.add_argument("--synthetic", action="store_true", help="use invented strikes instead of simulation files")
    p.add_argument("--energy", type=int, default=662, choices=sorted(DOSE_PER_FLUENCE), help="gamma energy in keV")
    p.add_argument("--device", default="SiMOS", choices=DEVICES)
    p.add_argument("--distance", type=int, default=25, help="code distance")
    p.add_argument("--trials", type=int, default=300, help="number of simulated patches")
    p.add_argument("--dose-rate", type=float, default=GROUND_DOSE_RATE, help="rad per day")
    p.add_argument("--cz", choices=("symmetric", "tilted"), help="include errors of the CZ gates")
    p.add_argument("--free-fraction", type=float, default=1.0, help="fraction of pairs that escape recombination")
    p.add_argument("--trapping-length", type=float, default=np.inf, help="bulk trapping length in um")
    p.add_argument("--seed", type=int, default=1)
    a = p.parse_args()
    if not a.synthetic and not a.folder:
        p.error("give a folder with simulation files, or use --synthetic")

    rng = np.random.default_rng(a.seed)
    dev = DEVICES[a.device]
    if a.synthetic:
        print("Using invented strikes. The times below are not results.")
        strikes = make_strikes(rng)
    else:
        carriers = load_carriers(find_files(a.folder))
        strikes = reconstruct(carriers, rng, a.free_fraction, a.trapping_length)
    print(f"{strikes.n_strikes} strikes, {len(strikes.x_um)} trapped charges, surviving fraction {strikes.kappa:.4f}")

    rate = strike_rate(strikes, DOSE_PER_FLUENCE[a.energy], a.dose_rate)
    start, stop = TIME_RANGE[a.device]
    times = np.geomspace(start, stop, 28) * GROUND_DOSE_RATE / a.dose_rate / strikes.kappa
    error = simulate_exposure(strikes, dev, times, rate, a.trials, rng, a.distance, cz=a.cz)
    patch = event_level(error, a.distance)

    print(f"{dev.name}, {a.trials} patches of distance {a.distance}, {a.dose_rate*1e3:.3g} mrad/day")
    print(f"{'level':>8}  {'1% of qubits':>14}  {'1% of patches':>14}")
    for level in LEVELS:
        qubits = crossing_time(times, (error > level).mean((0, 2)))
        patches = crossing_time(times, (patch > level).mean(0))
        print(f"{level:>8.0e}  {show(qubits):>14}  {show(patches):>14}")


if __name__ == "__main__":
    main()
