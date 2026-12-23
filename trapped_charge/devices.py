"""Physical constants and the two reference devices (Table 1 of the paper).

To study another device, create a new ``Device`` with its own depths, permittivities, and Stark coefficient.
All lengths are in meters and measured downward from the metal gate at z = 0.
"""

from dataclasses import dataclass

E_CHARGE = 1.602176634e-19  # C
EPS0 = 8.8541878128e-12  # F/m
EV_PER_G_PER_RAD = 6.2415e13  # energy per gram in one rad, eV/g
SI_DENSITY = 2.33  # g/cm^3

DIE_THICKNESS_CM = 0.035  # simulated die, 0.35 mm
YIELD_PER_EV = 0.245  # trapped charges (both signs) per eV deposited, no losses
GROUND_DOSE_RATE = 0.2016e-3  # rad/day, 84 nGy/h (UNSCEAR 2000, indoor, terrestrial gammas)


@dataclass(frozen=True)
class Device:
    """One gate stack and qubit.

    coupling = "vertical": the qubit responds to E_z. Stack: gate / oxide / silicon. The charge sits on the lower oxide
    interface, so ``trap_depth`` equals the oxide thickness.
    coupling = "in-plane": the qubit responds to E_x. Stack: gate / oxide / semiconductor half-space, which holds both
    the charge and the dot.
    """

    name: str
    coupling: str
    stark_hz_per_V_m: float
    dot_depth: float
    trap_depth: float
    oxide_thickness: float
    eps_oxide: float
    eps_semiconductor: float
    dot_spacing: float  # distance between two exchange-coupled dots, used for the exchange area
    cutoff: float  # charges farther away than this are ignored in the strike simulation


SI_MOS = Device("Si MOS", "vertical", 4.5, 9.5e-9, 8e-9, 8e-9, 3.9, 11.7, 60e-9, 3e-6)
SI_SIGE = Device("Si/SiGe", "in-plane", 561.0, 53e-9, 53e-9, 10e-9, 9.0, 13.0, 100e-9, 8e-6)
DEVICES = {"SiMOS": SI_MOS, "SiGe": SI_SIGE}
