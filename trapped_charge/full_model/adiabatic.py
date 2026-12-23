"""Fast propagation of the equations of ``six_state`` for slow electric valley mixing.

With valley mixing zeta(t) switched on, the exact solver must resolve the valley frequency (about 1e11 rad/s), which costs
about a million steps per microsecond. Here the coefficients are held at the midpoint of each interval and the full
generator is exponentiated exactly, but at every interval boundary the dressed valley states are carried over continuously
instead of being projected suddenly.

Approximation C1: valley excitation by fast field changes is omitted. ``nonadiabatic_estimate`` evaluates its first-order
amplitude, and ``nonadiabatic_bound`` is a rigorous first-order bound,
    |c_ex| <= (|zeta'(0)| + |zeta'(T)| + sum over knots of |jump of zeta'|)/Omega^2 .
``simulate_hybrid`` treats the short windows where the estimate is too large with the exact solver.
"""

from __future__ import annotations

import numpy as np
from scipy.constants import elementary_charge, hbar
from scipy.linalg import expm

from .six_state import ChannelResult, CoefficientHistory, NumericalError, _generators, bare_readout


def _dressed_basis(coeff, gap):
    """2x2 unitaries (columns: lower, upper) for spin blocks +1, -1 at given coefficients."""
    nu0, nu1, zr, zi = coeff[:4]
    z = complex(zr, zi)
    out = []
    for s in (1, -1):
        delta = gap + s * (nu1 - nu0) / 2
        if delta <= 0:
            raise NumericalError("adiabatic transport needs positive spin-resolved valley gaps")
        r = -2 * z / (delta + np.hypot(delta, 2 * abs(z))) if z != 0 else 0j
        c = 1 / np.sqrt(1 + abs(r) ** 2)
        out.append(np.array([[c, -np.conj(r) * c], [r * c, c]], dtype=complex))
    return out


def _vec(m):
    return m.ravel(order="F")


def _mat(v):
    return v.reshape((2, 2), order="F")


def _transport(state, ua, ub):
    """Map the dressed basis at a onto the dressed basis at b (both spin blocks)."""
    tp, tm = ub[0] @ ua[0].conj().T, ub[1] @ ua[1].conj().T
    out = state.copy()
    out[0:4] = _vec(tp @ _mat(state[0:4]) @ tp.conj().T)
    out[7:11] = _vec(tm @ _mat(state[7:11]) @ tm.conj().T)
    out[14:18] = _vec(tp @ _mat(state[14:18]) @ tm.conj().T)
    return out


def nonadiabatic_bound(history: CoefficientHistory, gap):
    """First-order bound on the omitted excitation probability for piecewise-linear zeta."""
    t, z = history.t_s, history.values[:, 2] + 1j * history.values[:, 3]
    slope = np.diff(z) / np.diff(t)
    total = abs(slope[0]) + abs(slope[-1]) + np.sum(abs(np.diff(slope)))
    nu0, nu1 = history.values[:, 0], history.values[:, 1]
    omega_min = float(np.min(gap - abs(nu1 - nu0) / 2))
    return float((total / omega_min**2) ** 2)


def nonadiabatic_estimate(history: CoefficientHistory, gap):
    """First-order omitted excitation, max over knots of |c_ex(t)|^2 for both spin blocks.

    c_ex(t) = (1/Omega) int_0^t zeta'(t') exp(i phi(t')) dt', exact
    for piecewise-linear zeta with the segment-midpoint spin-resolved gap.
    Unlike ``nonadiabatic_bound`` it keeps the phases, so many uncorrelated
    kinks do not add coherently.
    """
    t, v = history.t_s, history.values
    z = v[:, 2] + 1j * v[:, 3]
    h = np.diff(t)
    slope = np.diff(z) / h
    worst = 0.0
    for s in (1, -1):
        om = gap + s * (0.5 * (v[:-1, 1] + v[1:, 1]) - 0.5 * (v[:-1, 0] + v[1:, 0])) / 2
        phase = np.r_[0.0, np.cumsum(om * h)[:-1]]
        piece = slope / om * np.exp(1j * phase) * np.expm1(1j * om * h) / (1j * om)
        worst = max(worst, float(np.max(abs(np.cumsum(piece)) ** 2)))
    return worst


def simulate_adiabatic(
    history: CoefficientHistory,
    valley_splitting_eV,
    *,
    t_eval=None,
    max_step_s=None,
    nonadiabatic_tolerance=1e-6,
    validation_tolerance=1e-8,
):
    """Propagate with adiabatic basis transport; returns a validated ChannelResult.

    The initial state is the spin-labelled lower dressed doublet at the first
    time (bare valley 0 when zeta(t0) = 0). Output densities are in the fixed
    bare basis, so readout conventions are those of core.ChannelResult.
    """
    if history.interpolation != "linear":
        raise ValueError("adiabatic transport is defined for linearly interpolated coefficients")
    gap = valley_splitting_eV * elementary_charge / hbar
    bound = nonadiabatic_bound(history, gap)
    estimate = nonadiabatic_estimate(history, gap)
    if estimate > nonadiabatic_tolerance:
        raise NumericalError(
            f"omitted non-adiabatic excitation (first-order estimate {estimate:.3g}) exceeds tolerance "
            f"{nonadiabatic_tolerance:.3g}; use core.simulate with fine steps, or a smoother history"
        )
    times = history.t_s.copy() if t_eval is None else np.asarray(t_eval, float)
    if np.any(np.diff(times) <= 0) or times[0] < history.t_s[0] or times[-1] > history.t_s[-1]:
        raise ValueError("t_eval must increase within the history")
    grid = np.unique(np.r_[history.t_s[(history.t_s >= history.t_s[0]) & (history.t_s <= times[-1])], times])
    if max_step_s is not None:
        pieces = [np.linspace(a, b, int(np.ceil((b - a) / max_step_s)) + 1)[:-1] for a, b in zip(grid[:-1], grid[1:])]
        grid = np.r_[np.concatenate(pieces), grid[-1]]
    u0 = _dressed_basis(history.at(grid[0]), gap)
    w = np.array([u0[0][:, 0], u0[1][:, 0]])
    ap, am = np.outer(w[0], w[0].conj()), np.outer(w[1], w[1].conj())
    state = np.r_[_vec(ap), np.zeros(3), _vec(am), np.zeros(3), _vec(np.outer(w[0], w[1].conj()))].astype(complex)
    lookup = {float(t): i for i, t in enumerate(times)}
    saved = np.empty((len(times), 18), complex)
    if float(grid[0]) in lookup:
        saved[lookup[float(grid[0])]] = state
    u_prev = u0
    for a, b in zip(grid[:-1], grid[1:]):
        cm = history.at(0.5 * (a + b))
        um = _dressed_basis(cm, gap)
        state = _transport(state, u_prev, um)
        gens = _generators(cm, gap, False)
        state = np.concatenate(
            [expm(g * (b - a)) @ state[s] for g, s in zip(gens, (slice(0, 7), slice(7, 14), slice(14, 18)))]
        )
        ub = _dressed_basis(history.at(b), gap)
        state = _transport(state, um, ub)
        u_prev = ub
        if float(b) in lookup:
            saved[lookup[float(b)]] = state
    A_plus = np.stack([_mat(v) for v in saved[:, 0:4]])
    A_minus = np.stack([_mat(v) for v in saved[:, 7:11]])
    B = np.stack([_mat(v) for v in saved[:, 14:18]])
    if max(abs(saved[:, 4:7].imag).max(), abs(saved[:, 11:14].imag).max()) > validation_tolerance:
        raise NumericalError("cause probabilities developed imaginary parts")
    result = ChannelResult(
        times.copy(),
        A_plus,
        A_minus,
        B,
        saved[:, 4:7].real.copy(),
        saved[:, 11:14].real.copy(),
        {
            "method": "adiabatic_transport",
            "bins": len(grid) - 1,
            "C1_nonadiabatic_probability_estimate": estimate,
            "C1_nonadiabatic_probability_bound": bound,
            "nonadiabatic_tolerance": nonadiabatic_tolerance,
        },
        {
            "valley_splitting_eV": valley_splitting_eV,
            "history": history.metadata,
            "initial_valley_vectors_real": bare_readout().real.tolist(),
            "initial_valley_vectors_imag": bare_readout().imag.tolist(),
            "initial_state": "lower dressed doublet at t0",
        },
    )
    result.validate(validation_tolerance)
    return result


# ---------------------------------------------------------------------------
# Hybrid: exact fixed-basis propagation inside short windows around the fast
# changes of zeta, adiabatic transport everywhere else.
# ---------------------------------------------------------------------------

_GAUSS = (0.5 - np.sqrt(3) / 6, 0.5 + np.sqrt(3) / 6)
_SLICES = (slice(0, 7), slice(7, 14), slice(14, 18))


def _magnus4(state, history, start, dt, gap):
    """Fourth-order Magnus step in the FIXED basis (valid for dt*Omega << 1)."""
    g1 = _generators(history.at(start + _GAUSS[0] * dt), gap, False)
    g2 = _generators(history.at(start + _GAUSS[1] * dt), gap, False)
    c = np.sqrt(3) / 12 * dt * dt
    return np.concatenate(
        [expm(0.5 * dt * (a1 + a2) - c * (a1 @ a2 - a2 @ a1)) @ state[s] for a1, a2, s in zip(g1, g2, _SLICES)]
    )


def plan_exact_windows(history: CoefficientHistory, gap, tolerance, *, min_periods=10.0, max_exact_s=2e-7):
    """Choose knot intervals to propagate exactly so the omitted excitation is below ``tolerance``.

    First-order theory (integrated by parts) attributes the omitted
    amplitude to slope jumps of zeta at knots, K_k = dzeta'_k e^{i phi_k}/Omega^2,
    plus the instantaneous term zeta'/Omega^2 wherever exact and adiabatic
    propagation meet. Kinks are moved into exact windows, largest first, until
    the phase-aware residual (unwindowed kinks + window-edge terms) is below
    the tolerance. A window spans at least ``min_periods`` valley periods and is
    widened until the slope at its edges is small.
    """
    t, v = history.t_s, history.values
    z = v[:, 2] + 1j * v[:, 3]
    h = np.diff(t)
    s = np.diff(z) / h  # slope on each segment
    om = gap - abs(0.5 * (v[:-1, 1] + v[1:, 1]) - 0.5 * (v[:-1, 0] + v[1:, 0])) / 2
    phase = np.r_[0.0, np.cumsum((gap * h))]  # planning phase at knots
    om_k = np.r_[om[0], np.minimum(om[:-1], om[1:]), om[-1]]
    jump = np.r_[s[0], np.diff(s), -s[-1]]  # slope jumps at every knot (incl. ends)
    K = jump * np.exp(1j * phase) / om_k**2
    edge_amp = np.r_[abs(s) / om**2]  # instantaneous term on each segment
    period = 2 * np.pi / gap
    n = len(t)

    def windows_for(marked):
        inside = np.zeros(n - 1, bool)  # segment flags
        for k in np.nonzero(marked)[0]:
            lo, hi = max(k - 1, 0), min(k, n - 2)
            # widen to the minimum duration
            while lo > 0 and t[k] - t[lo] < min_periods * period:
                lo -= 1
            while hi < n - 2 and t[hi + 1] - t[k] < min_periods * period:
                hi += 1
            # widen while the edge slope is still large compared with the tolerance
            thr = 0.1 * np.sqrt(tolerance)
            while lo > 0 and edge_amp[lo - 1] > thr and t[k] - t[lo] < max_exact_s:
                lo -= 1
            while hi < n - 2 and edge_amp[hi + 1] > thr and t[hi + 1] - t[k] < max_exact_s:
                hi += 1
            inside[lo : hi + 1] = True
        return inside

    # Direct first-order amplitude, integrated exactly segment by segment (as in
    # nonadiabatic_estimate) over the ADIABATIC segments only. Exact windows add
    # their own increment exactly, so the omitted amplitude is this restricted
    # integral; no integration by parts, so window hand-offs are included.
    zmid = 0.5 * (z[:-1] + z[1:])
    pieces = []
    for sgn in (1, -1):
        om_s = gap + sgn * (0.5 * (v[:-1, 1] + v[1:, 1]) - 0.5 * (v[:-1, 0] + v[1:, 0])) / 2
        om_s = np.sqrt(om_s**2 + 4 * abs(zmid) ** 2)  # dressed gap: better phases near strong mixing
        ph = np.r_[0.0, np.cumsum(om_s * h)[:-1]]
        pieces.append(s / om_s * np.exp(1j * ph) * np.expm1(1j * om_s * h) / (1j * om_s))

    # The omitted amplitude r interferes with the excitation amplitude a that the
    # exact windows DO produce: population errors are up to r*(r + 2a), not r^2.
    # a is bounded by the full first-order amplitude (all segments).
    a_full = max(float(np.max(abs(np.cumsum(pc)))) for pc in pieces)

    def residual(inside):
        r = max(float(np.max(abs(np.cumsum(np.where(inside, 0, pc))))) for pc in pieces)
        return r * (r + 2 * a_full), r

    order = np.argsort(-abs(K))
    marked = np.zeros(n, bool)
    inside = np.zeros(n - 1, bool)
    res, r_amp = residual(inside)
    m = 0
    while res > tolerance and m < n:
        step = max(1, m)  # doubling search over the largest kinks
        marked[order[m : m + step]] = True
        m += step
        inside = windows_for(marked)
        res, r_amp = residual(inside)
    exact_time = float(np.sum(h[inside]))
    _, r_amp = residual(inside)
    return inside, {
        "residual_estimate": res,
        "residual_amplitude": r_amp,
        "windowed_amplitude_bound": a_full,
        "n_kinks_windowed": int(marked.sum()),
        "n_windows": int(np.sum(np.diff(np.r_[False, inside].astype(int)) == 1)),
        "exact_time_s": exact_time,
    }


def simulate_hybrid(
    history: CoefficientHistory,
    valley_splitting_eV,
    *,
    t_eval=None,
    nonadiabatic_tolerance=1e-6,
    step_phase=0.1,
    min_periods=10.0,
    max_exact_s=2e-7,
    max_exact_total_s=2e-6,
    validation_tolerance=1e-8,
):
    """Adiabatic transport with exact fixed-basis windows around fast changes of zeta.

    Inside windows: fourth-order Magnus steps with Omega*dt <= ``step_phase``,
    no basis transport, so non-adiabatic excitation is produced as in core.py.
    Outside: as ``simulate_adiabatic``. The remaining first-order omitted
    excitation (unwindowed kinks and window hand-offs) is reported as
    ``C1_residual_estimate`` and must be below ``nonadiabatic_tolerance``.
    """
    if history.interpolation != "linear":
        raise ValueError("hybrid propagation is defined for linearly interpolated coefficients")
    gap = valley_splitting_eV * elementary_charge / hbar
    inside, plan = plan_exact_windows(
        history, gap, nonadiabatic_tolerance, min_periods=min_periods, max_exact_s=max_exact_s
    )
    if plan["residual_estimate"] > nonadiabatic_tolerance:
        raise NumericalError(f"hybrid: residual omitted excitation {plan['residual_estimate']:.3g} above tolerance")
    if plan["exact_time_s"] > max_exact_total_s:
        raise NumericalError(f"hybrid: exact windows total {plan['exact_time_s']:.3g} s > max_exact_total_s")
    times = history.t_s.copy() if t_eval is None else np.asarray(t_eval, float)
    if np.any(np.diff(times) <= 0) or times[0] < history.t_s[0] or times[-1] > history.t_s[-1]:
        raise ValueError("t_eval must increase within the history")
    knots = history.t_s
    grid = np.unique(np.r_[knots[knots <= times[-1]], times])
    seg_of = np.clip(np.searchsorted(knots, 0.5 * (grid[:-1] + grid[1:]), side="right") - 1, 0, len(knots) - 2)
    omax = gap + float(np.max(abs(history.values[:, 1] - history.values[:, 0]))) / 2
    u_prev = _dressed_basis(history.at(grid[0]), gap)
    w = np.array([u_prev[0][:, 0], u_prev[1][:, 0]])
    state = np.r_[
        _vec(np.outer(w[0], w[0].conj())),
        np.zeros(3),
        _vec(np.outer(w[1], w[1].conj())),
        np.zeros(3),
        _vec(np.outer(w[0], w[1].conj())),
    ].astype(complex)
    lookup = {float(t): i for i, t in enumerate(times)}
    saved = np.empty((len(times), 18), complex)
    if float(grid[0]) in lookup:
        saved[lookup[float(grid[0])]] = state
    exact_steps = 0
    for a, b, seg in zip(grid[:-1], grid[1:], seg_of):
        if inside[seg]:
            nsub = max(1, int(np.ceil((b - a) * omax / step_phase)))
            dt = (b - a) / nsub
            for j in range(nsub):
                state = _magnus4(state, history, a + j * dt, dt, gap)
            exact_steps += nsub
            u_prev = _dressed_basis(history.at(b), gap)  # next adiabatic bin starts from the true state at b
        else:
            cm = history.at(0.5 * (a + b))
            um = _dressed_basis(cm, gap)
            state = _transport(state, u_prev, um)
            gens = _generators(cm, gap, False)
            state = np.concatenate([expm(g * (b - a)) @ state[s] for g, s in zip(gens, _SLICES)])
            ub = _dressed_basis(history.at(b), gap)
            state = _transport(state, um, ub)
            u_prev = ub
        if float(b) in lookup:
            saved[lookup[float(b)]] = state
    A_plus = np.stack([_mat(x) for x in saved[:, 0:4]])
    A_minus = np.stack([_mat(x) for x in saved[:, 7:11]])
    B = np.stack([_mat(x) for x in saved[:, 14:18]])
    if max(abs(saved[:, 4:7].imag).max(), abs(saved[:, 11:14].imag).max()) > validation_tolerance:
        raise NumericalError("cause probabilities developed imaginary parts")
    result = ChannelResult(
        times.copy(),
        A_plus,
        A_minus,
        B,
        saved[:, 4:7].real.copy(),
        saved[:, 11:14].real.copy(),
        {
            "method": "hybrid",
            "C1_residual_estimate": plan["residual_estimate"],
            "C1_estimate_without_windows": nonadiabatic_estimate(history, gap),
            "n_windows": plan["n_windows"],
            "n_kinks_windowed": plan["n_kinks_windowed"],
            "exact_time_s": plan["exact_time_s"],
            "exact_steps": exact_steps,
            "nonadiabatic_tolerance": nonadiabatic_tolerance,
        },
        {
            "valley_splitting_eV": valley_splitting_eV,
            "history": history.metadata,
            "initial_valley_vectors_real": bare_readout().real.tolist(),
            "initial_valley_vectors_imag": bare_readout().imag.tolist(),
            "initial_state": "lower dressed doublet at t0",
        },
    )
    result.validate(validation_tolerance)
    return result
