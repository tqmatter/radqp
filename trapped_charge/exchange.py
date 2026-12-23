"""Exchange (CZ) errors from trapped charge (Appendix C)."""

import numpy as np

from .devices import Device
from .electrostatics import potential

LEVER_ARM = 0.1  # eV/V, assumed
SENSITIVITY_V = {"symmetric": 30e-3, "tilted": 4e-3}  # gate voltage for an e-fold change of J, assumed


def cz_infidelity(relative_exchange_error):
    """Average infidelity of a CZ gate with exchange error dJ/J."""
    return 0.8 * np.sin(np.pi * np.asarray(relative_exchange_error) / 4) ** 2


def threshold_exchange_error(budget):
    """|dJ/J| at which the CZ infidelity reaches the budget."""
    return 4 / np.pi * np.arcsin(np.sqrt(5 * budget / 4))


def threshold_potential(budget, operation):
    """Potential shift (V) at which the CZ gate exceeds the budget."""
    return LEVER_ARM * SENSITIVITY_V[operation] * threshold_exchange_error(budget)


def exchange_damage_area(dev: Device, budget, operation, half_width=6e-6, n=4801):
    """Area (um^2) in which one charge pushes a CZ gate over the budget."""
    x = np.linspace(-half_width, half_width, n)
    X, Y = np.meshgrid(x, x[n // 2 :])  # upper half plane, by symmetry
    left, right = (potential(dev, np.hypot(X + s * dev.dot_spacing / 2, Y)) for s in (1, -1))
    if operation == "tilted":
        shift = left - right
    elif operation == "symmetric":
        shift = potential(dev, np.hypot(X, Y)) - 0.5 * (left + right)
    else:
        raise ValueError("operation must be 'symmetric' or 'tilted'")
    weight = np.where(Y > 0, 2.0, 1.0)
    return float(np.sum(weight * (np.abs(shift) > threshold_potential(budget, operation)))) * (x[1] - x[0]) ** 2 * 1e12
