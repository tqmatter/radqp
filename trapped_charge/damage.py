"""Damage area and threshold dose (Sec. 3 of the paper)."""

import numpy as np

from .devices import DIE_THICKNESS_CM, EV_PER_G_PER_RAD, GROUND_DOSE_RATE, SI_DENSITY, YIELD_PER_EV, Device
from .electrostatics import field


def infidelity(phase):
    """Average gate infidelity of a static phase error, (1 - cos phi)/3."""
    return (1 - np.cos(phase)) / 3


def threshold_phase(budget):
    """Phase at which the infidelity reaches the budget."""
    return np.arccos(1 - 3 * np.asarray(budget, float))


def single_charge_phase(dev: Device, dx, dy=0.0, tau=1e-6):
    """Phase (rad) accumulated in a time tau in the field of one elementary charge."""
    return 2 * np.pi * dev.stark_hz_per_V_m * field(dev, dx, dy) * tau


def damage_area(dev: Device, budget, tau=1e-6, r_min=1e-9, r_max=3e-5, n_r=3000, n_phi=360):
    """Area (um^2) in which one trapped charge pushes the qubit over the infidelity budget."""
    phi_star = threshold_phase(budget)
    log_r = np.linspace(np.log(r_min), np.log(r_max), n_r)
    r = np.exp(log_r)
    if dev.coupling == "vertical":
        cos_phi, weight = np.array([1.0]), 2 * np.pi
    else:
        cos_phi, weight = np.cos((np.arange(n_phi) + 0.5) * np.pi / 2 / n_phi), 2 * np.pi / n_phi
    phase_r = np.abs(single_charge_phase(dev, r, 0.0, tau))
    area = 0.0
    for c in cos_phi:  # each direction: outermost radius that is still over budget
        over = phase_r * c >= phi_star
        if not over.any():
            continue
        i = np.nonzero(over)[0].max()
        if i == n_r - 1:
            raise ValueError("the damage area extends beyond r_max; increase r_max")
        a, b = np.log(phase_r[i] * c), np.log(phase_r[i + 1] * c)
        edge = np.exp(log_r[i] + (a - np.log(phi_star)) / (a - b) * (log_r[1] - log_r[0]))
        area += 0.5 * edge**2 * weight
    return area * 1e12


def charge_density_per_rad(yield_per_eV=YIELD_PER_EV, thickness_cm=DIE_THICKNESS_CM, kappa=1.0):
    """Trapped charges per um^2 for a dose of 1 rad, kappa Y rho L."""
    return kappa * yield_per_eV * EV_PER_G_PER_RAD * SI_DENSITY * thickness_cm * 1e-8


def dose_for_area(area_um2, fraction=0.01, **substrate):
    """Dose (rad) at which a fraction of qubits has at least one charge within the given area, Eq. (1)."""
    return -np.log1p(-fraction) / (charge_density_per_rad(**substrate) * area_um2)


def threshold_dose(dev: Device, budget, fraction=0.01, tau=1e-6, **substrate):
    """Threshold dose D_x (rad) of an idle of duration tau.

    ``substrate`` accepts yield_per_eV, thickness_cm, and kappa (surviving fraction of the trapped charge).
    """
    return dose_for_area(damage_area(dev, budget, tau), fraction, **substrate)


def threshold_time(dev: Device, budget, fraction=0.01, tau=1e-6, dose_rate=GROUND_DOSE_RATE, **substrate):
    """Time (s) to reach the threshold dose at a constant dose rate (rad/day)."""
    return threshold_dose(dev, budget, fraction, tau, **substrate) / dose_rate * 86400


def pi_gate_duration(rabi_hz):
    """A driven pi rotation has the error of an idle of this duration, 1/(pi f_R)."""
    return 1 / (np.pi * rabi_hz)
