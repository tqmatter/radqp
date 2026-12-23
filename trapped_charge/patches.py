"""Rotated surface-code patches (Sec. 4.2 and Appendix B)."""

import numpy as np
from scipy.optimize import brentq
from scipy.stats import poisson

from .damage import damage_area, single_charge_phase, threshold_phase
from .devices import Device

QUBIT_PITCH = 100e-9
DATA_SPACING = QUBIT_PITCH * np.sqrt(2)


def correctable_errors(distance):
    return (distance - 1) // 2


def data_qubits(distance):
    """Positions (m) of the d^2 data qubits, centered on the origin."""
    k = (np.arange(distance) - (distance - 1) / 2) * DATA_SPACING
    x, y = np.meshgrid(k, k)
    return x.ravel(), y.ravel()


def measure_qubits(distance):
    """Positions (m) of the d^2 - 1 measure qubits, including those on the boundary."""
    k = (np.arange(distance - 1) - (distance - 2) / 2) * DATA_SPACING
    x, y = (a.ravel() for a in np.meshgrid(k, k))
    edge, even, odd = distance / 2 * DATA_SPACING, k[::2], k[1::2]
    x = np.concatenate([x, even, odd, np.full(len(odd), -edge), np.full(len(even), edge)])
    y = np.concatenate([y, np.full(len(even), edge), np.full(len(odd), -edge), odd, even])
    return x, y


def cz_pairs(distance):
    """Index arrays (data qubit, measure qubit) of the pairs coupled by CZ gates."""
    dx, dy = data_qubits(distance)
    mx, my = measure_qubits(distance)
    return np.nonzero(np.hypot(dx[:, None] - mx, dy[:, None] - my) < 1.01 * QUBIT_PITCH)


def event_level(infidelities, distance):
    """Largest level at which a correlated error event has occurred.

    More than t(d) data qubits are above a level exactly when the (t(d)+1)-th largest infidelity is above it.
    The last axis of ``infidelities`` runs over the data qubits.
    """
    n = infidelities.shape[-1]
    k = n - 1 - correctable_errors(distance)
    return np.partition(infidelities, k, axis=-1)[..., k]


def independent_charge_time(dev: Device, distance, level, charges_per_um2_per_s, fraction=0.01, tau=1e-6, step=None):
    """Time (s) at which a fraction of patches has had an event, if charges land independently (Appendix B)."""
    step = step or (8e-9 if dev.coupling == "vertical" else 15e-9)
    x, y = data_qubits(distance)
    reach = 1.05 * np.sqrt(damage_area(dev, level, tau) * 1e-12)
    half = x.max() + reach
    g = np.arange(-half, half + step, step)
    gx, gy = np.meshgrid(g, g)
    hit = np.zeros(gx.shape, int)
    phi_star = threshold_phase(level)
    for x0, y0 in zip(x, y):
        hit += np.abs(single_charge_phase(dev, x0 - gx, y0 - gy, tau)) >= phi_star
    t, cell = correctable_errors(distance), step**2 * 1e12
    per_charge = damage_area(dev, level, tau) / (DATA_SPACING**2 * 1e12)
    if per_charge > t:  # one charge is enough
        return -np.log1p(-fraction) / (charges_per_um2_per_s * np.sum(hit > t) * cell)
    needed = int(t // max(per_charge, 1)) + 1
    mean = brentq(lambda mu: poisson.sf(needed - 1, mu) - fraction, 1e-9, 100)
    return mean / (charges_per_um2_per_s * np.sum(hit >= 1) * cell)
