"""Accumulated strikes: qubits and code patches exposed to a steady gamma flux (Sec. 4 of the paper).

Strikes land at random around a surface-code patch at the rate set by the dose rate. The signed fields of all their
charges add up at every data qubit, and the infidelities are recorded at a list of times.
"""

import numpy as np

from .damage import infidelity
from .devices import GROUND_DOSE_RATE, Device
from .electrostatics import field, potential
from .exchange import LEVER_ARM, SENSITIVITY_V, cz_infidelity
from .patches import cz_pairs, data_qubits, measure_qubits
from .reconstruction import Strikes

# Dose absorbed in the simulated 0.35 mm die per unit fluence, rad cm^2, for each gamma energy (keV).
_SECONDS_PER_YEAR = 365 * 86400
DOSE_PER_FLUENCE = {
    k: v * 1e-3 / (5 * _SECONDS_PER_YEAR) for k, v in {30: 86.0, 200: 14.0, 662: 25.0, 2615: 9.5, 15000: 6.0}.items()
}
STRIKE_RADIUS_UM = 2600.0  # strikes farther from the patch than this are accounted for by raising the rate


def strike_rate(strikes: Strikes, dose_per_fluence, dose_rate=GROUND_DOSE_RATE):
    """Interacting gammas per second within STRIKE_RADIUS_UM of the patch, for a dose rate in rad/day."""
    flux = dose_rate / 86400 / dose_per_fluence  # gammas per cm^2 per s
    beyond = np.mean(np.hypot(strikes.x_um, strikes.y_um) > STRIKE_RADIUS_UM)
    area_cm2 = np.pi * (STRIKE_RADIUS_UM * 1e-4) ** 2
    return flux * area_cm2 * strikes.n_strikes / strikes.n_incident / (1 - beyond)


def simulate_exposure(strikes: Strikes, dev: Device, times_s, rate, trials, rng, distance=25, tau=1e-6, cz=None):
    """Infidelity of every data qubit, array of shape (trials, times, distance^2).

    rate: strikes per second (see ``strike_rate``). tau: idle duration. cz: None, "symmetric", or "tilted". With cz, the
    infidelity of a data qubit is the largest of its idle error and its CZ errors.
    """
    times_s = np.asarray(times_s, float)
    qx, qy = data_qubits(distance)
    n_data = len(qx)
    if cz:
        pair_data, pair_measure = cz_pairs(distance)
        mx, my = measure_qubits(distance)
        px, py = np.r_[qx, mx], np.r_[qy, my]
        if cz == "symmetric":  # also the barrier, midway between the two dots
            px = np.r_[px, (qx[pair_data] + mx[pair_measure]) / 2]
            py = np.r_[py, (qy[pair_data] + my[pair_measure]) / 2]
    margin = dev.cutoff * 1e6
    half = max(np.abs(px if cz else qx).max(), np.abs(py if cz else qy).max()) * 1e6 + margin
    out = np.zeros((trials, len(times_s), n_data), np.float32)

    for trial in range(trials):
        n = rng.poisson(rate * times_s[-1])
        when = np.searchsorted(times_s, np.sort(rng.uniform(0, times_s[-1], n)))  # first recorded time after a strike
        which = rng.integers(strikes.n_strikes, size=n)
        radius, angle = STRIKE_RADIUS_UM * np.sqrt(rng.random(n)), 2 * np.pi * rng.random(n)
        cx, cy = radius * np.cos(angle), radius * np.sin(angle)
        x, y, q, slot = [], [], [], []
        for i in range(n):
            a, b = strikes.start[which[i]], strikes.start[which[i] + 1]
            xs = strikes.x_um[a:b]  # sorted, so the slice near the patch is found quickly
            lo, hi = a + np.searchsorted(xs, np.float32(-half - cx[i])), a + np.searchsorted(
                xs, np.float32(half - cx[i])
            )
            near = np.abs(strikes.y_um[lo:hi] + cy[i]) < half
            if near.any():
                x.append(strikes.x_um[lo:hi][near] + cx[i])
                y.append(strikes.y_um[lo:hi][near] + cy[i])
                q.append(strikes.sign[lo:hi][near])
                slot.append(np.full(int(near.sum()), when[i]))
        if not x:
            continue
        x, y, q, slot = np.concatenate(x) * 1e-6, np.concatenate(y) * 1e-6, np.concatenate(q), np.concatenate(slot)

        total_field = _accumulate(lambda dx, dy: field(dev, dx, dy), qx, qy, x, y, q, slot, len(times_s), dev.cutoff)
        error = infidelity(2 * np.pi * dev.stark_hz_per_V_m * total_field * tau)
        if cz:
            v = _accumulate(
                lambda dx, dy: potential(dev, np.hypot(dx, dy)), px, py, x, y, q, slot, len(times_s), dev.cutoff
            )
            v_data, v_measure = v[:, pair_data], v[:, n_data + pair_measure]
            shift = v_data - v_measure if cz == "tilted" else v[:, n_data + len(mx) :] - 0.5 * (v_data + v_measure)
            # Clip at the first maximum of the CZ error, so that a very large shift is not counted as harmless.
            relative = np.minimum(np.abs(shift) / (LEVER_ARM * SENSITIVITY_V[cz]), 2.0)
            cz_error = cz_infidelity(relative)
            for k in range(len(times_s)):
                np.maximum.at(error[k], pair_data, cz_error[k])
        out[trial] = error
    return out


def _accumulate(kernel, px, py, x, y, q, slot, n_times, cutoff):
    """Sum of q * kernel(point - charge) at every point, cumulative over the time slots."""
    total = np.zeros((n_times, len(px)))
    for i in range(0, len(x), 512):
        s = slice(i, i + 512)
        dx, dy = px - x[s, None], py - y[s, None]
        value = np.where(np.hypot(dx, dy) < cutoff, kernel(dx, dy), 0.0) * q[s, None]
        np.add.at(total, slot[s], value)
    return np.cumsum(total, axis=0)


def crossing_time(times_s, fraction_over, target=0.01):
    """Time at which a growing fraction reaches the target, by logarithmic interpolation. NaN if out of range."""
    f = np.maximum.accumulate(np.asarray(fraction_over, float))
    i = int(np.searchsorted(f, target))
    if i == 0 or i == len(f) or f[i - 1] <= 0:
        return np.nan
    return float(
        np.exp(np.interp(np.log(target), np.log(f[i - 1 : i + 1]), np.log(np.asarray(times_s)[i - 1 : i + 1])))
    )
