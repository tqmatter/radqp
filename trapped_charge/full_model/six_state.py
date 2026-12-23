"""Spin-valley dynamics of the dot electron with valley jumps and charge loss (Appendix D, "Full model").

States: lower and upper valley, each with spin up and down, plus the loss of the electron through capture,
recombination, or impact ionization. Spin is conserved, so the evolution splits into two 2x2 population responses
(A_plus, A_minus) and one cross response (B), which determine the channel for every input state. Matrices are
vectorized column by column.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence
import numpy as np
from scipy.constants import elementary_charge, hbar
from scipy.linalg import expm

COEFFICIENT_COLUMNS = (
    "nu0_rad_s",
    "nu1_rad_s",
    "zeta_re_rad_s",
    "zeta_im_rad_s",
    "u_s_inv",
    "d_s_inv",
    "Gamma_c0_s_inv",
    "Gamma_c1_s_inv",
    "Gamma_h0_s_inv",
    "Gamma_h1_s_inv",
    "Gamma_I0_s_inv",
    "Gamma_I1_s_inv",
)
CAUSES = ("capture", "recombination", "ionization")


class NumericalError(RuntimeError):
    """Propagation failed a convergence or physical-consistency requirement."""


def _finite_array(x, shape=None, name="array", dtype=float):
    raw = np.asarray(x)
    if dtype is float and np.iscomplexobj(raw) and np.any(raw.imag != 0):
        raise ValueError(f"{name} must be real")
    a = np.asarray(x, dtype=dtype)
    if shape is not None and a.shape != shape:
        raise ValueError(f"{name} must have shape {shape}; received {a.shape}")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} contains nonfinite values")
    return a


@dataclass
class CoefficientHistory:
    """Sampled generator coefficients; explicit zeros mean deliberate omissions.

    values has shape (n_time, 12), ordered as COEFFICIENT_COLUMNS. zeta columns
    contain zeta/hbar, not zeta in joules. With previous interpolation row i
    governs [t_i,t_(i+1)); the final row supplies only the endpoint value.
    No extrapolation outside the supplied closed time window is permitted.
    """

    t_s: np.ndarray
    values: np.ndarray
    interpolation: str = "previous"
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        self.t_s = _finite_array(self.t_s, name="t_s").copy()
        if self.t_s.ndim != 1 or len(self.t_s) < 2 or np.any(np.diff(self.t_s) <= 0):
            raise ValueError("t_s must contain at least two strictly increasing finite times")
        self.values = _finite_array(self.values, (len(self.t_s), 12), "coefficients").copy()
        if np.any(self.values[:, 4:] < 0):
            raise ValueError("All transition and reaction rates must be nonnegative")
        if self.interpolation not in {"previous", "linear"}:
            raise ValueError("interpolation must be 'previous' or 'linear'")
        self.t_s.setflags(write=False)
        self.values.setflags(write=False)

    def at(self, time_s: float) -> np.ndarray:
        if not np.isfinite(time_s) or time_s < self.t_s[0] or time_s > self.t_s[-1]:
            raise ValueError("Requested time lies outside the supplied history; extrapolation is disabled")
        i = min(np.searchsorted(self.t_s, time_s, side="right") - 1, len(self.t_s) - 2)
        if self.interpolation == "previous":
            return self.values[-1] if time_s == self.t_s[-1] else self.values[i]
        f = (time_s - self.t_s[i]) / (self.t_s[i + 1] - self.t_s[i])
        return (1 - f) * self.values[i] + f * self.values[i + 1]

    def integral(self, end_s=None) -> np.ndarray:
        """Exact coefficient integrals from preparation to end_s, not probabilities."""
        end = self.t_s[-1] if end_s is None else float(end_s)
        if not np.isfinite(end) or end < self.t_s[0] or end > self.t_s[-1]:
            raise ValueError("Integration endpoint lies outside the history")
        dt = np.maximum(0.0, np.minimum(self.t_s[1:], end) - self.t_s[:-1])
        v = self.values[:-1].copy()
        if self.interpolation == "linear":
            fraction = dt / np.diff(self.t_s)
            v += 0.5 * fraction[:, None] * (self.values[1:] - self.values[:-1])
        return np.sum(dt[:, None] * v, axis=0)

    def scaled(self, columns: str | Sequence[str], factor: float) -> "CoefficientHistory":
        """Create a new history, useful for explicit parameter-sensitivity scans."""
        if not np.isfinite(factor):
            raise ValueError("Scale factor must be finite")
        cols = [columns] if isinstance(columns, str) else list(columns)
        if not cols:
            raise ValueError("Select at least one coefficient column")
        vals = self.values.copy()
        for c in cols:
            if c not in COEFFICIENT_COLUMNS:
                raise ValueError(f"Unknown coefficient {c!r}")
            vals[:, COEFFICIENT_COLUMNS.index(c)] *= factor
        return CoefficientHistory(
            self.t_s, vals, self.interpolation, {**self.metadata, "scaled_columns": cols, "scale_factor": factor}
        )


def constant_history(
    duration_s: float, *, nu_rad_s=(0.0, 0.0), zeta_rad_s=0j, u_s_inv=0.0, d_s_inv=0.0, gamma_s_inv=None, start_s=0.0
) -> CoefficientHistory:
    """Build constant coefficients. gamma_s_inv is (cause c/h/I, valley 0/1)."""
    if not np.isfinite(duration_s) or duration_s <= 0:
        raise ValueError("duration_s must be positive")
    nu = _finite_array(nu_rad_s, (2,), "nu_rad_s")
    gamma = np.zeros((3, 2)) if gamma_s_inv is None else _finite_array(gamma_s_inv, (3, 2), "gamma_s_inv")
    z = complex(zeta_rad_s)
    row = np.r_[nu, z.real, z.imag, u_s_inv, d_s_inv, gamma.ravel()]
    return CoefficientHistory([start_s, start_s + duration_s], np.tile(row, (2, 1)))


def bare_readout() -> np.ndarray:
    """Rows are the spin-up and spin-down valley vectors, respectively."""
    return np.array([[1.0, 0.0], [1.0, 0.0]], dtype=complex)


def _vectors(vectors, name="readout_vectors") -> np.ndarray:
    w = _finite_array(vectors, (2, 2), name, complex)
    if not np.allclose(np.sum(np.abs(w) ** 2, axis=1), 1.0, rtol=0, atol=1e-11):
        raise ValueError(f"Each row of {name} must be a unit valley vector")
    return w


def dressed_readout(
    valley_splitting_eV: float, *, nu0_rad_s: float, nu1_rad_s: float, zeta_rad_s: complex
) -> np.ndarray:
    """Fixed spin-labeled lower doublet.

    The |0> amplitude is real and positive, fixing the relative logical phase.
    Positive effective valley gaps are required to stay connected to the given
    reference encoding. Call ONCE for a specified measurement, not separately
    for unobserved event-dependent final fields.
    """
    if not np.isfinite(valley_splitting_eV) or valley_splitting_eV <= 0:
        raise ValueError("valley_splitting_eV must be positive")
    _finite_array([nu0_rad_s, nu1_rad_s, complex(zeta_rad_s).real, complex(zeta_rad_s).imag])
    gap = valley_splitting_eV * elementary_charge / hbar
    w = bare_readout()
    z = complex(zeta_rad_s)
    for j, s in enumerate((1, -1)):
        delta = gap + s * (nu1_rad_s - nu0_rad_s) / 2
        if delta <= 0:
            raise ValueError("Fixed dressed readout requires positive spin-resolved valley gaps")
        if abs(z) > 0:
            # Rationalized lower-eigenvector ratio avoids cancellation for weak z.
            ratio = -2 * z / (delta + np.hypot(delta, 2 * abs(z)))
            w[j] = np.array([1, ratio]) / np.sqrt(1 + abs(ratio) ** 2)
    return w


_I2 = np.eye(2, dtype=complex)
_UP = np.array([[0, 0], [1, 0]], dtype=complex)
_DN = _UP.T.conj()


def _dissipator(op):
    ldl = op.conj().T @ op
    return np.kron(op.conj(), op) - 0.5 * (np.kron(_I2, ldl) + np.kron(ldl.T, _I2))


_DU = _dissipator(_UP)
_DD = _dissipator(_DN)


def _generators(coeff, gap_rad_s, scalar):
    nu0, nu1, zr, zi, u, d = coeff[:6]
    gamma = coeff[6:].reshape(3, 2)
    g0, g1 = gamma.sum(axis=0)
    if scalar:
        pop = np.zeros((5, 5), dtype=complex)
        pop[:2, :2] = [[-u - g0, d], [u, -d - g1]]
        pop[2:, :2] = gamma
        coh = pop[:2, :2].copy() - 1j * np.diag([nu0, nu1])
        return pop, coh
    z = complex(zr, zi)
    mix = np.array([[0, z.conjugate()], [z, 0]])
    common = (
        u * _DU
        + d * _DD
        - np.diag([g0, (g0 + g1) / 2, (g0 + g1) / 2, g1])
        - 1j * (np.kron(_I2, mix) - np.kron(mix.T, _I2))
    )
    generators = []
    for sign in (1, -1):
        delta = gap_rad_s + sign * (nu1 - nu0) / 2
        gen = np.zeros((7, 7), dtype=complex)
        gen[:4, :4] = common - 1j * np.diag([0, delta, -delta, 0])
        gen[4:, 0] = gamma[:, 0]
        gen[4:, 3] = gamma[:, 1]
        generators.append(gen)
    # Construct diagonal differences explicitly; do not subtract two huge
    # valley energies to obtain the small spin precession frequency.
    cross_freq = [nu0, gap_rad_s + (nu0 + nu1) / 2, -gap_rad_s + (nu0 + nu1) / 2, nu1]
    generators.append(common - 1j * np.diag(cross_freq))
    return tuple(generators)


def _advance(state, coefficient, gap, scalar, dt):
    gens = _generators(coefficient, gap, scalar)
    slices = (slice(0, 5), slice(5, 7)) if scalar else (slice(0, 7), slice(7, 14), slice(14, 18))
    return np.concatenate([expm(g * dt) @ state[s] for g, s in zip(gens, slices)])


@dataclass
class ChannelResult:
    """Unnormalized channel responses plus cause-resolved first-loss records."""

    t_s: np.ndarray
    A_plus: np.ndarray
    A_minus: np.ndarray
    B: np.ndarray
    loss_plus: np.ndarray
    loss_minus: np.ndarray
    diagnostics: dict = field(default_factory=dict)
    metadata: dict = field(default_factory=dict)

    def density(self, spin_density=None) -> np.ndarray:
        """Reconstruct R(t) in (0up,0down,1up,1down), default input |+x>."""
        rho = (
            np.array([[0.5, 0.5], [0.5, 0.5]], complex)
            if spin_density is None
            else _finite_array(spin_density, (2, 2), "spin_density", complex)
        )
        if (
            not np.allclose(rho, rho.conj().T, atol=1e-12, rtol=0)
            or not np.isclose(np.trace(rho), 1.0, atol=1e-12, rtol=0)
            or np.linalg.eigvalsh(rho).min() < -1e-12
        ):
            raise ValueError("spin_density must be a positive Hermitian matrix of trace one")
        r = np.zeros((len(self.t_s), 4, 4), complex)
        r[:, 0::2, 0::2] = rho[0, 0] * self.A_plus
        r[:, 1::2, 1::2] = rho[1, 1] * self.A_minus
        r[:, 0::2, 1::2] = rho[0, 1] * self.B
        r[:, 1::2, 0::2] = rho[1, 0] * self.B.conj().transpose(0, 2, 1)
        return r

    def loss_probabilities(self, spin_density=None) -> np.ndarray:
        if spin_density is None:
            return (self.loss_plus + self.loss_minus) / 2
        self.density(spin_density)  # validates the state
        return (
            float(np.real(spin_density[0][0])) * self.loss_plus + float(np.real(spin_density[1][1])) * self.loss_minus
        )

    def observables(self, readout_vectors=None, target_phase_rad=0.0) -> dict[str, np.ndarray]:
        """Haar-average fidelity/acceptance and |+x> coherence.

        y is the normalized channel coherence response; C_Q=y/2 for |+x>.
        Fidelity counts ALL outcomes outside the chosen encoding as zero.
        target_phase_rad specifies a real intended Z rotation; it is never
        optimized separately for unknown histories. Conditional purity is that
        of the surviving spin for |+x>, after tracing valley.
        """
        w = bare_readout() if readout_vectors is None else _vectors(readout_vectors)
        phase = np.asarray(target_phase_rad, dtype=float)
        if phase.shape not in ((), self.t_s.shape) or not np.all(np.isfinite(phase)):
            raise ValueError("target_phase_rad must be finite and scalar or one value per output time")
        qp = np.einsum("i,tij,j->t", w[0].conj(), self.A_plus, w[0]).real
        qm = np.einsum("i,tij,j->t", w[1].conj(), self.A_minus, w[1]).real
        y = np.einsum("i,tij,j->t", w[0].conj(), self.B, w[1])
        p0 = (self.A_plus[:, 0, 0].real + self.A_minus[:, 0, 0].real) / 2
        p1 = (self.A_plus[:, 1, 1].real + self.A_minus[:, 1, 1].real) / 2
        survival = p0 + p1
        pq = (qp + qm) / 2
        fq = (qp + qm + np.real(np.exp(1j * phase) * y)) / 3
        loss = self.loss_probabilities()
        spin_c = np.trace(self.B, axis1=1, axis2=2) / 2
        spin_up = np.trace(self.A_plus, axis1=1, axis2=2).real / 2
        spin_down = np.trace(self.A_minus, axis1=1, axis2=2).real / 2
        purity = np.full_like(survival, np.nan)
        normalized_spin_c = np.full(len(survival), np.nan + 1j * np.nan)
        conditional_fidelity = np.full_like(survival, np.nan)
        positive = survival > 1e-14
        purity[positive] = (
            spin_up[positive] ** 2 + spin_down[positive] ** 2 + 2 * abs(spin_c[positive]) ** 2
        ) / survival[positive] ** 2
        normalized_spin_c[positive] = spin_c[positive] / survival[positive]
        accepted = pq > 1e-14
        conditional_fidelity[accepted] = fq[accepted] / pq[accepted]
        return {
            "t_s": self.t_s,
            "S_N": survival,
            "p0": p0,
            "p1": p1,
            "P_Q": pq,
            "P_charge": loss.sum(axis=1),
            "P_c": loss[:, 0],
            "P_h": loss[:, 1],
            "P_I": loss[:, 2],
            "P_empty": loss[:, 1] + loss[:, 2],
            "q_plus": qp,
            "q_minus": qm,
            "y_Q": y,
            "C_Q": y / 2,
            "C_spin": spin_c,
            "C_spin_given_survival": normalized_spin_c,
            "F_Q": fq,
            "infidelity": 1 - fq,
            "spin_purity_given_survival": purity,
            "F_Q_acceptance_weighted": conditional_fidelity,
        }

    def validate(self, tolerance=1e-8) -> dict:
        """Check conservation and positivity of the full input-to-survivor map.

        The 8x8 Choi matrix check tests all spin inputs, not just |+x>.
        Substantial failures raise; probabilities are never silently clipped.
        """
        if not np.isfinite(tolerance) or tolerance <= 0:
            raise ValueError("tolerance must be positive")
        arrays = (self.A_plus, self.A_minus, self.B, self.loss_plus, self.loss_minus)
        if any(not np.all(np.isfinite(a)) for a in arrays):
            raise NumericalError("Nonfinite channel response")
        plus_sum = np.trace(self.A_plus, axis1=1, axis2=2) + self.loss_plus.sum(axis=1)
        minus_sum = np.trace(self.A_minus, axis1=1, axis2=2) + self.loss_minus.sum(axis=1)
        conservation = max(float(np.max(abs(plus_sum - 1))), float(np.max(abs(minus_sum - 1))))
        herm = max(float(np.max(abs(a - a.conj().transpose(0, 2, 1)))) for a in (self.A_plus, self.A_minus))
        choi_min = np.inf
        for ap, am, b in zip(self.A_plus, self.A_minus, self.B):
            # In the supported spin block, the nonzero Choi sector is 4x4.
            ch = np.block([[ap, b], [b.conj().T, am]])
            choi_min = min(choi_min, float(np.linalg.eigvalsh((ch + ch.conj().T) / 2).min()))
        min_loss = min(float(np.min(self.loss_plus)), float(np.min(self.loss_minus)))
        max_loss = max(float(np.max(self.loss_plus)), float(np.max(self.loss_minus)))
        loss_decrease = 0.0
        if len(self.t_s) > 1:
            loss_decrease = min(
                float(np.diff(self.loss_plus, axis=0).min()), float(np.diff(self.loss_minus, axis=0).min()), 0.0
            )
        d = {
            "max_conservation_error": conservation,
            "max_hermiticity_error": herm,
            "minimum_choi_eigenvalue": choi_min,
            "minimum_cause_probability": min_loss,
            "maximum_cause_probability": max_loss,
            "largest_negative_cause_increment": loss_decrease,
        }
        if max(conservation, herm, -choi_min, -min_loss, max_loss - 1, -loss_decrease) > tolerance:
            raise NumericalError(
                f"Physical validation failed at tolerance {tolerance}: {d}. Refine time discretization or inspect coefficient magnitudes."
            )
        self.diagnostics.update(d)
        return d


def simulate(
    history: CoefficientHistory,
    valley_splitting_eV: float,
    *,
    method="auto",
    t_eval=None,
    rtol=1e-7,
    atol=1e-10,
    max_step_s=None,
    max_steps=200000,
    initial_valley_vectors=None,
    validation_tolerance=1e-8,
) -> ChannelResult:
    """Propagate the model with exact constant-bin matrix exponentials.

    For linearly interpolated coefficients, midpoint exponentials with step
    doubling control local error. The accepted solution is two physical half
    steps, never a positivity-breaking Richardson extrapolation. Input knots
    and requested output times are mandatory boundaries. max_step_s can impose
    a finer resolution, but cannot reconstruct missing source bandwidth.
    """
    if not isinstance(history, CoefficientHistory):
        raise TypeError("history must be a CoefficientHistory")
    if not np.isfinite(valley_splitting_eV) or valley_splitting_eV <= 0:
        raise ValueError("valley_splitting_eV must be finite and positive")
    if method not in {"auto", "scalar", "full"}:
        raise ValueError("method must be auto, scalar, or full")
    if not np.isfinite(rtol) or rtol <= 0 or not np.isfinite(atol) or atol <= 0:
        raise ValueError("rtol and atol must be finite and positive")
    if isinstance(max_steps, bool) or int(max_steps) != max_steps or max_steps <= 0:
        raise ValueError("max_steps must be a positive integer")
    cap = np.inf if max_step_s is None else float(max_step_s)
    if np.isnan(cap) or cap <= 0:
        raise ValueError("max_step_s must be positive")
    w = bare_readout() if initial_valley_vectors is None else _vectors(initial_valley_vectors, "initial_valley_vectors")
    scalar_possible = np.all(history.values[:, 2:4] == 0) and np.array_equal(w, bare_readout())
    if method == "scalar" and not scalar_possible:
        raise ValueError("Scalar evolution requires zero coherent valley mixing and initial bare valley 0")
    scalar = method == "scalar" or (method == "auto" and scalar_possible)
    times = history.t_s.copy() if t_eval is None else _finite_array(t_eval, name="t_eval")
    if times.ndim != 1 or not len(times) or np.any(np.diff(times) <= 0):
        raise ValueError("t_eval must contain strictly increasing output times")
    if times[0] < history.t_s[0] or times[-1] > history.t_s[-1]:
        raise ValueError("Output times must lie within the supplied history")
    gap = valley_splitting_eV * elementary_charge / hbar
    if scalar:
        state = np.array([1.0, 0, 0, 0, 0, 1.0, 0], complex)
    else:
        ap = np.outer(w[0], w[0].conj()).ravel(order="F")
        am = np.outer(w[1], w[1].conj()).ravel(order="F")
        b = np.outer(w[0], w[1].conj()).ravel(order="F")
        state = np.r_[ap, np.zeros(3), am, np.zeros(3), b].astype(complex)
    endpoints = np.unique(np.r_[history.t_s[history.t_s <= times[-1]], times])
    current = float(history.t_s[0])
    output_lookup = {float(t): i for i, t in enumerate(times)}
    saved = np.empty((len(times), len(state)), complex)
    if current in output_lookup:
        saved[output_lookup[current]] = state
    accepted = rejected = calls = 0
    next_h = cap
    min_dt, max_dt, max_error_ratio = np.inf, 0.0, 0.0
    for end in endpoints:
        end = float(end)
        if end <= current:
            continue
        seg = min(np.searchsorted(history.t_s, current, side="right") - 1, len(history.t_s) - 2)
        exact = history.interpolation == "previous" or np.array_equal(history.values[seg], history.values[seg + 1])
        while current < end:
            if accepted + rejected >= max_steps:
                raise NumericalError(
                    f"Exceeded max_steps={max_steps}; shorten the interval, use resolved bins, or inspect tolerances"
                )
            remaining = end - current
            dt = min(remaining, cap, next_h if not exact else np.inf)
            # Avoid an extra sub-ulp residue when a nominally exact subdivision
            # lands just short of the endpoint through floating-point addition.
            rounding_scale = (
                8 * np.finfo(float).eps * max(abs(current), abs(end), abs(dt), history.t_s[-1] - history.t_s[0])
            )
            if 0 < remaining - dt <= rounding_scale:
                dt = remaining
            if current + dt == current or dt <= 0:
                raise NumericalError("Time-step underflow: use times relative to the event, not a large absolute clock")
            if exact:
                state = _advance(state, history.values[seg], gap, scalar, dt)
                calls += 1
                ratio = 0.0
            else:
                coarse = _advance(state, history.at(current + dt / 2), gap, scalar, dt)
                first = _advance(state, history.at(current + dt / 4), gap, scalar, dt / 2)
                fine = _advance(first, history.at(current + 3 * dt / 4), gap, scalar, dt / 2)
                calls += 3
                scale = atol + rtol * np.maximum(abs(state), abs(fine))
                ratio = float(np.max(abs(fine - coarse) / (3 * scale)))
                if not np.isfinite(ratio):
                    raise NumericalError("Nonfinite integration error estimate")
                factor = 2.0 if ratio == 0 else min(2.0, max(0.2, 0.9 * ratio ** (-1 / 3)))
                next_h = dt * factor
                if ratio > 1:
                    rejected += 1
                    continue
                state = fine
            accepted += 1
            min_dt, max_dt = min(min_dt, dt), max(max_dt, dt)
            max_error_ratio = max(max_error_ratio, ratio)
            # Set exact boundary when the remaining interval was accepted.
            current = end if dt == remaining else current + dt
        if end in output_lookup:
            saved[output_lookup[end]] = state
    n = len(times)
    if scalar:
        ap = np.zeros((n, 2, 2), complex)
        ap[:, 0, 0], ap[:, 1, 1] = saved[:, 0], saved[:, 1]
        am = ap.copy()
        b = np.zeros_like(ap)
        b[:, 0, 0], b[:, 1, 1] = saved[:, 5], saved[:, 6]
        lp, lm = saved[:, 2:5].real.copy(), saved[:, 2:5].real.copy()
    else:
        ap = np.stack([a.reshape((2, 2), order="F") for a in saved[:, :4]])
        am = np.stack([a.reshape((2, 2), order="F") for a in saved[:, 7:11]])
        b = np.stack([a.reshape((2, 2), order="F") for a in saved[:, 14:18]])
        loss_imag = max(float(abs(saved[:, 4:7].imag).max()), float(abs(saved[:, 11:14].imag).max()))
        if loss_imag > validation_tolerance:
            raise NumericalError("Cause probabilities developed significant imaginary parts")
        lp, lm = saved[:, 4:7].real.copy(), saved[:, 11:14].real.copy()
    diagnostics = {
        "method": "scalar" if scalar else "full",
        "interpolation": history.interpolation,
        "accepted_steps": accepted,
        "rejected_steps": rejected,
        "propagator_evaluations": calls,
        "min_step_s": None if not accepted else min_dt,
        "max_step_s": max_dt,
        "largest_accepted_local_error_ratio": max_error_ratio,
        "rtol": rtol,
        "atol": atol,
    }
    metadata = {
        "valley_splitting_eV": valley_splitting_eV,
        "coefficient_integrals": dict(zip(COEFFICIENT_COLUMNS, history.integral(times[-1]).tolist())),
        "integral_window_s": [float(history.t_s[0]), float(times[-1])],
        "history": history.metadata,
        "initial_valley_vectors_real": w.real.tolist(),
        "initial_valley_vectors_imag": w.imag.tolist(),
    }
    result = ChannelResult(times.copy(), ap, am, b, lp, lm, diagnostics, metadata)
    result.validate(validation_tolerance)
    return result


def ensemble_average(results: Sequence[ChannelResult], weights=None) -> ChannelResult:
    """Average unnormalized channels, preserving correlated phase and loss.

    weights are nonnegative probabilities/relative event weights, never carrier
    multiplicities. Results must share times and the input encoding; the caller
    must also use the same intended control frame and actual readout.
    """
    results = list(results)
    if not results:
        raise ValueError("At least one history is required")
    w = np.ones(len(results)) if weights is None else _finite_array(weights, (len(results),), "weights")
    if np.any(w < 0) or not np.isfinite(w.sum()) or w.sum() <= 0:
        raise ValueError("Weights must be nonnegative with positive finite sum")
    w = w / w.sum()
    ref = results[0]
    for r in results:
        if not np.array_equal(r.t_s, ref.t_s):
            raise ValueError("Ensemble histories must share the same output times")
        for key in ("initial_valley_vectors_real", "initial_valley_vectors_imag"):
            if r.metadata.get(key) != ref.metadata.get(key):
                raise ValueError("Ensemble histories use different initial encodings")

    def avg(name):
        return sum(wi * getattr(r, name) for wi, r in zip(w, results))

    out = ChannelResult(
        ref.t_s.copy(),
        *(avg(k) for k in ("A_plus", "A_minus", "B", "loss_plus", "loss_minus")),
        diagnostics={
            "method": "ensemble",
            "number_of_histories": len(results),
            "effective_sample_size": float(1 / np.sum(w * w)),
            "normalized_weights": w.tolist(),
        },
        metadata={
            "meaning": "probability-weighted mean of unnormalized channel responses",
            "initial_valley_vectors_real": ref.metadata.get("initial_valley_vectors_real"),
            "initial_valley_vectors_imag": ref.metadata.get("initial_valley_vectors_imag"),
        },
    )
    out.validate()
    return out
