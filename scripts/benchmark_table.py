"""Print the closed-form results of the paper: damage areas, threshold doses, times, and exchange areas.

Needs no simulation data. Run from the main folder:  python scripts/benchmark_table.py
"""

from trapped_charge import DEVICES, damage_area, threshold_dose, threshold_time
from trapped_charge.damage import charge_density_per_rad
from trapped_charge.devices import GROUND_DOSE_RATE
from trapped_charge.exchange import SENSITIVITY_V, exchange_damage_area


def main():
    density = charge_density_per_rad() * GROUND_DOSE_RATE
    print(f"Trapped charge at ground level, no losses: {density:.2f} per um^2 per day\n")
    print("Idle of 1 us, 1% of qubits over budget (Table 2)")
    print(f"{'device':<9}{'budget':>8}{'area (um^2)':>13}{'D_1% (urad)':>13}{'time (min)':>12}")
    for dev in DEVICES.values():
        for budget in (1e-6, 1e-5, 1e-4, 1e-3, 1e-2):
            print(
                f"{dev.name:<9}{budget:>8.0e}{damage_area(dev, budget):>13.3f}{threshold_dose(dev, budget)*1e6:>13.2f}"
                f"{threshold_time(dev, budget)/60:>12.1f}"
            )
    print("\nCZ gate, area in which one charge causes an error of 1e-4 (Table C1)")
    for dev in DEVICES.values():
        for operation in SENSITIVITY_V:
            area = exchange_damage_area(dev, 1e-4, operation)
            print(f"{dev.name:<9}{operation:<11}{area:>7.3f} um^2, {area/damage_area(dev, 1e-4):.2f} x the idle area")


if __name__ == "__main__":
    main()
