"""Compare the full model with the reduced (static Stark) model, event by event (Appendix D).

Try it without data:        python scripts/compare_full_and_reduced.py --synthetic
With simulation output:     python scripts/compare_full_and_reduced.py FOLDER --device SiMOS --limit 20

As in the paper, events with a reduced-model infidelity of at least 1e-6 are compared. Each one takes from seconds to
minutes, so use --limit for a first try.
"""

import argparse
import tempfile
from pathlib import Path

import numpy as np

from trapped_charge.full_model import load_events, master_equation as me
from trapped_charge.full_model.reduced import event_error
from trapped_charge.full_model.synthetic import write_synthetic_events
from trapped_charge.reconstruction import find_files

WINDOW = 1e-5  # idle window, s


def full_model_infidelity(carriers, dev, all_processes):
    history, cfg, potential = me.event_history(carriers, dev, me.ENCOUNTER_RADIUS[dev], WINDOW, me.kernel_for(dev))
    phys = dict(me.PHYS) if all_processes else dict(me.PHYS, valley=False, tunnel=False)
    return 1 - me.solve(history, potential, cfg, dev, phys)["F"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folder", nargs="?", help="folder with simulation files")
    p.add_argument("--synthetic", action="store_true", help="use one invented event")
    p.add_argument("--device", default="SiMOS", choices=("SiMOS", "SiGe"))
    p.add_argument("--limit", type=int, default=0, help="stop after this many events (0: all)")
    p.add_argument(
        "--all-processes",
        action="store_true",
        help="also switch on valley relaxation, the valley hotspot, and tunneling out of the dot",
    )
    a = p.parse_args()
    if not a.synthetic and not a.folder:
        p.error("give a folder with simulation files, or use --synthetic")

    print(f"{'event':>14}  {'reduced':>11}  {'full':>11}  {'difference':>10}")
    differences = []
    with tempfile.TemporaryDirectory() as tmp:
        files = (
            [write_synthetic_events(Path(tmp) / "synthetic.h5", encounter_at_mm=(3e-4, 1e-4))]
            if a.synthetic
            else find_files(a.folder)
        )
        for f in files:
            _, events, _ = load_events(f, face_z_mm=0.175, type_codes={0: "e", 1: "h"})
            for uid, carriers in events.items():
                reduced = event_error(carriers, a.device)[0]
                if reduced < 1e-6 and not (a.synthetic and len(carriers)):
                    continue
                full = full_model_infidelity(carriers, a.device, a.all_processes)
                differences.append(abs(full / reduced - 1) if reduced else np.nan)
                print(f"{uid:>14}  {reduced:>11.4e}  {full:>11.4e}  {differences[-1]:>10.2%}", flush=True)
                if a.limit and len(differences) >= a.limit:
                    break
            if a.limit and len(differences) >= a.limit:
                break
    if differences:
        print(f"{len(differences)} events, median relative difference {np.nanmedian(differences):.2%}")


if __name__ == "__main__":
    main()
