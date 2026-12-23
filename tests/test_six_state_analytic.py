"""The six-state solver against analytic solutions and independent integrators."""

import unittest

import numpy as np
from numpy.testing import assert_allclose
from scipy.constants import elementary_charge, hbar
from scipy.integrate import solve_ivp
from scipy.linalg import expm

from trapped_charge.full_model.six_state import (
    CoefficientHistory,
    constant_history,
    simulate,
)


def gap_eV(angular_frequency):
    return angular_frequency * hbar / elementary_charge


def hamiltonian4(nu, zeta, gap):
    """Direct Eq. A.53, expressed as H/hbar in the published basis."""
    h = np.diag([nu[0] / 2, -nu[0] / 2, gap + nu[1] / 2, gap - nu[1] / 2]).astype(complex)
    h[2, 0] = h[3, 1] = zeta
    h[0, 2] = h[1, 3] = np.conjugate(zeta)
    return h


def exp2_from_paper(matrix, duration):
    """The scalar 2x2 closed form H.48, independent of scipy.linalg.expm."""
    mean = np.trace(matrix) / 2
    q = matrix - mean * np.eye(2)
    chi = np.sqrt(complex(np.trace(q @ q) / 2))
    sinc = duration if abs(chi) < 1e-14 else np.sinh(chi * duration) / chi
    return np.exp(mean * duration) * (np.cosh(chi * duration) * np.eye(2) + sinc * q)


def independent_full_generator(nu, zeta, gap, u, d, gamma):
    """Build all 19 columns by applying Eq. 6.1 to matrix units.

    This intentionally does not use the solver's spin block decomposition,
    Kronecker products, or private helpers.
    """
    h = hamiltonian4(nu, zeta, gap)
    up = np.zeros((4, 4), complex)
    up[2, 0] = up[3, 1] = 1
    down = up.conj().T
    g = np.diag(np.repeat(np.sum(gamma, axis=0), 2))

    def rhs(vector):
        r = vector[:16].reshape(4, 4)
        dr = -1j * (h @ r - r @ h) - 0.5 * (g @ r + r @ g)
        for rate, jump in ((u, up), (d, down)):
            jj = jump.conj().T @ jump
            dr += rate * (jump @ r @ jump.conj().T - 0.5 * (jj @ r + r @ jj))
        pop = np.array([r[0, 0] + r[1, 1], r[2, 2] + r[3, 3]])
        return np.r_[dr.ravel(), gamma @ pop]

    eye = np.eye(19, dtype=complex)
    return np.column_stack([rhs(eye[:, j]) for j in range(19)])


class TestAnalyticModel(unittest.TestCase):
    def setUp(self):
        self.gap = gap_eV(7.3)

    def test_identity_and_coherence_normalization(self):
        result = simulate(constant_history(1.0), self.gap)
        obs = result.observables()
        assert_allclose(obs["F_Q"], 1.0, atol=1e-13)
        assert_allclose(obs["S_N"], 1.0, atol=1e-13)
        assert_allclose(obs["C_Q"], 0.5, atol=1e-13)
        assert_allclose(obs["y_Q"], 1.0, atol=1e-13)
        assert_allclose(result.loss_probabilities(), 0.0, atol=1e-13)

    def test_phase_only_exact_at_many_times(self):
        frequency, duration = 1.7, 2.1
        times = np.linspace(0.0, duration, 17)
        for method in ("scalar", "full"):
            result = simulate(
                constant_history(duration, nu_rad_s=(frequency, -9.0)), self.gap, method=method, t_eval=times
            )
            obs = result.observables()
            assert_allclose(obs["y_Q"], np.exp(-1j * frequency * times), atol=3e-13)
            assert_allclose(obs["F_Q"], (2 + np.cos(frequency * times)) / 3, atol=3e-13)
            assert_allclose(obs["spin_purity_given_survival"], 1.0, atol=3e-13)

    def test_charge_only_competing_causes_saturate(self):
        rates = np.array([0.8, 0.3, 1.2])
        duration = 2.3
        gamma = np.column_stack([rates, rates * 3])
        result = simulate(constant_history(duration, gamma_s_inv=gamma), self.gap)
        obs = result.observables()
        survival = np.exp(-rates.sum() * duration)
        causes = rates / rates.sum() * (1 - survival)
        assert_allclose(result.loss_plus[-1], causes, rtol=2e-13, atol=1e-14)
        assert_allclose(obs["F_Q"][-1], survival, rtol=2e-13, atol=1e-14)
        self.assertLess(causes.sum(), 1)
        self.assertGreater((rates * duration).sum(), 1)
        assert_allclose(obs["C_spin_given_survival"][-1], 0.5, atol=3e-13)

    def test_worked_example(self):
        gamma = np.array([[0.020, 0.080], [0.005, 0.020], [0.015, 0.030]])
        result = simulate(constant_history(1.0, nu_rad_s=(0.20, 1.4), gamma_s_inv=gamma), self.gap, method="full")
        obs = result.observables()
        survival = np.exp(-0.040)
        assert_allclose(obs["S_N"][-1], survival, atol=2e-13)
        assert_allclose(result.loss_plus[-1], np.array([0.020, 0.005, 0.015]) / 0.040 * (1 - survival), atol=2e-13)
        assert_allclose(obs["F_Q"][-1], survival * (2 + np.cos(0.20)) / 3, atol=2e-13)

    def test_common_time_dependent_envelope_and_phase(self):
        duration = 1.2
        first = constant_history(
            duration, nu_rad_s=(0.2, 4.0), gamma_s_inv=[[0.2, 0.4], [0.3, 0.5], [0.1, 0.6]]
        ).values[0]
        last = first.copy()
        last[0] = 0.8
        last[6:] *= 3
        history = CoefficientHistory([0.0, duration], [first, last], "linear")
        result = simulate(history, self.gap)
        survival = np.exp(-duration * 2 * 0.6)
        phi = duration * (0.2 + 0.8) / 2
        assert_allclose(result.loss_plus[-1], np.array([0.2, 0.3, 0.1]) / 0.6 * (1 - survival), atol=2e-12)
        assert_allclose(result.observables()["y_Q"][-1], survival * np.exp(-1j * phi), atol=2e-12)

    def test_valley_entry_without_return(self):
        u, omega, duration = 0.8, 2.7, 1.6
        times = np.linspace(0.0, duration, 11)
        result = simulate(constant_history(duration, u_s_inv=u, nu_rad_s=(0.0, omega)), self.gap, t_eval=times)
        p0 = np.exp(-u * times)
        y1 = u * (np.exp(-u * times) - np.exp(-1j * omega * times)) / (1j * omega - u)
        assert_allclose(result.A_plus[:, 0, 0], p0, atol=2e-13)
        assert_allclose(result.A_plus[:, 1, 1], 1 - p0, atol=2e-13)
        assert_allclose(result.B[:, 0, 0], p0, atol=2e-13)
        assert_allclose(result.B[:, 1, 1], y1, atol=2e-13)
        assert_allclose(result.observables()["F_Q"], p0, atol=2e-13)

    def test_finite_random_excursion_return(self):
        d, omega, duration = 1.6, 2.4, 2.0
        times = np.linspace(0.0, duration, 13)
        result = simulate(
            constant_history(duration, d_s_inv=d, nu_rad_s=(0.0, omega)),
            self.gap,
            method="full",
            t_eval=times,
            initial_valley_vectors=[[0.0, 1.0], [0.0, 1.0]],
        )
        multiplier = d / (d + 1j * omega)
        returned = multiplier * (1 - np.exp(-(d + 1j * omega) * times))
        assert_allclose(result.A_plus[:, 0, 0], 1 - np.exp(-d * times), atol=3e-13)
        assert_allclose(result.B[:, 0, 0], returned, atol=3e-13)
        assert_allclose(result.B[:, 1, 1], np.exp(-(d + 1j * omega) * times), atol=3e-13)

    def test_repeated_valley_visits_exact_2x2_solution(self):
        u, d, nu, duration = 0.7, 1.3, (0.4, -1.7), 2.4
        gamma = np.array([[0.12, 0.25], [0.13, 0.05], [0.06, 0.15]])
        totals = gamma.sum(axis=0)
        pop_generator = np.array([[-u - totals[0], d], [u, -d - totals[1]]])
        coherence_generator = pop_generator - 1j * np.diag(nu)
        expected_pop = exp2_from_paper(pop_generator, duration) @ np.array([1.0, 0.0])
        expected_coh = exp2_from_paper(coherence_generator, duration) @ np.array([1.0, 0.0])
        result = simulate(constant_history(duration, u_s_inv=u, d_s_inv=d, nu_rad_s=nu, gamma_s_inv=gamma), self.gap)
        assert_allclose(np.diag(result.A_plus[-1]), expected_pop, atol=3e-13)
        assert_allclose(np.diag(result.B[-1]), expected_coh, atol=3e-13)

    def test_equal_spin_frequencies_preserve_coherence_through_jumps(self):
        nu, duration = 1.2, 2.3
        result = simulate(
            constant_history(duration, u_s_inv=2.1, d_s_inv=0.6, nu_rad_s=(nu, nu)), self.gap, method="full"
        )
        assert_allclose(result.B[-1], np.exp(-1j * nu * duration) * result.A_plus[-1], atol=4e-13)
        obs = result.observables()
        assert_allclose(obs["C_spin"][-1], np.exp(-1j * nu * duration) / 2, atol=4e-13)
        assert_allclose(obs["spin_purity_given_survival"][-1], 1.0, atol=4e-13)

    def test_complex_coherent_square_pulse(self):
        gap, zeta, duration = 7.3, 1.2 + 0.9j, 1.1
        times = np.linspace(0.0, duration, 12)
        result = simulate(constant_history(duration, zeta_rad_s=zeta), gap_eV(gap), method="full", t_eval=times)
        split = np.sqrt(gap**2 + 4 * abs(zeta) ** 2)
        p1 = 4 * abs(zeta) ** 2 / split**2 * np.sin(split * times / 2) ** 2
        assert_allclose(result.observables()["p1"], p1, atol=4e-13)
        assert_allclose(result.observables()["F_Q"], 1 - p1, atol=4e-13)
        assert_allclose(result.observables()["C_spin"], 0.5, atol=4e-13)

    def test_spin_dependent_coherent_evolution_against_hilbert_unitary(self):
        gap, nu, zeta, duration = 7.3, (0.6, -2.1), 0.9 - 1.1j, 1.3
        result = simulate(constant_history(duration, nu_rad_s=nu, zeta_rad_s=zeta), gap_eV(gap), method="full")
        unitary = expm(-1j * hamiltonian4(nu, zeta, gap) * duration)
        spin = np.array([np.sqrt(0.37), np.sqrt(0.63) * np.exp(0.61j)])
        initial = np.r_[spin, [0.0, 0.0]]
        final = unitary @ initial
        expected = np.outer(final, final.conj())
        assert_allclose(result.density(np.outer(spin, spin.conj()))[-1], expected, atol=5e-13)
        self.assertGreater(abs(result.observables()["q_plus"][-1] - result.observables()["q_minus"][-1]), 1e-3)

    def test_scalar_full_equivalence_at_large_physical_valley_gap(self):
        duration = 3e-6
        history = constant_history(
            duration, nu_rad_s=(3e5, -8e5), u_s_inv=7e4, d_s_inv=2e5, gamma_s_inv=[[2e4, 5e4], [1e4, 3e4], [4e4, 1e4]]
        )
        times = np.linspace(0.0, duration, 7)
        splitting = gap_eV(2 * np.pi * 12e9)
        a = simulate(history, splitting, method="scalar", t_eval=times)
        b = simulate(history, splitting, method="full", t_eval=times)
        for name in ("A_plus", "A_minus", "B", "loss_plus", "loss_minus"):
            assert_allclose(getattr(a, name), getattr(b, name), atol=2e-11, rtol=2e-11)

    def test_full_blocks_against_independent_19_state_generator(self):
        gap, nu, zeta, duration, u, d = 7.3, (0.6, -1.9), 0.8 + 1.2j, 1.4, 0.7, 1.3
        gamma = np.array([[0.12, 0.25], [0.13, 0.05], [0.06, 0.15]])
        result = simulate(
            constant_history(duration, nu_rad_s=nu, zeta_rad_s=zeta, u_s_inv=u, d_s_inv=d, gamma_s_inv=gamma),
            gap_eV(gap),
            method="full",
        )
        direct = expm(independent_full_generator(nu, zeta, gap, u, d, gamma) * duration)
        for rho in (
            np.array([[0.3, 0.2 + 0.1j], [0.2 - 0.1j, 0.7]]),
            np.array([[0.5, -0.5j], [0.5j, 0.5]]),
            np.diag([1.0, 0.0]),
        ):
            initial = np.zeros((4, 4), complex)
            initial[:2, :2] = rho
            expected = direct @ np.r_[initial.ravel(), np.zeros(3)]
            assert_allclose(result.density(rho)[-1], expected[:16].reshape(4, 4), atol=6e-13)
            assert_allclose(result.loss_probabilities(rho)[-1], expected[16:].real, atol=6e-13)

    def test_general_average_fidelity_against_six_bloch_inputs(self):
        result = simulate(
            constant_history(
                1.2,
                nu_rad_s=(0.5, -2.1),
                zeta_rad_s=0.7 + 1.3j,
                u_s_inv=0.6,
                d_s_inv=0.3,
                gamma_s_inv=[[0.1, 0.4], [0.2, 0.1], [0.1, 0.2]],
            ),
            self.gap,
            method="full",
        )
        states = [np.array([1.0, 0.0]), np.array([0.0, 1.0])]
        states += [np.array([1.0, phase]) / np.sqrt(2) for phase in (1.0, -1.0, 1j, -1j)]
        overlaps = []
        for psi in states:
            out = result.density(np.outer(psi, psi.conj()))[-1, :2, :2]
            overlaps.append(np.vdot(psi, out @ psi).real)
        assert_allclose(result.observables()["F_Q"][-1], np.mean(overlaps), atol=5e-13)

    def test_linear_coherent_drive_against_independent_schrodinger_solver(self):
        gap, duration, zeta_end, nu = 7.3, 1.1, 1.4 + 0.6j, (0.3, -0.7)
        first = constant_history(duration, nu_rad_s=nu).values[0]
        last = first.copy()
        last[2:4] = [zeta_end.real, zeta_end.imag]
        history = CoefficientHistory([0.0, duration], [first, last], "linear")
        result = simulate(history, gap_eV(gap), method="full", rtol=2e-9, atol=1e-11, max_step_s=0.05)
        psi0 = np.array([1.0, 1j, 0.0, 0.0]) / np.sqrt(2)
        reference = solve_ivp(
            lambda t, psi: -1j * hamiltonian4(nu, zeta_end * t / duration, gap) @ psi,
            (0.0, duration),
            psi0.astype(complex),
            method="DOP853",
            rtol=2e-12,
            atol=2e-14,
        )
        self.assertTrue(reference.success)
        psi = reference.y[:, -1]
        rho_spin = np.array([[0.5, -0.5j], [0.5j, 0.5]])
        assert_allclose(result.density(rho_spin)[-1], np.outer(psi, psi.conj()), atol=3e-7, rtol=3e-7)

    def test_invalid_rate_and_invalid_initial_state_fail(self):
        with self.assertRaises(ValueError):
            constant_history(1.0, u_s_inv=-0.1)
        with self.assertRaises(ValueError):
            simulate(constant_history(1.0, zeta_rad_s=0.1), self.gap, method="scalar")
        result = simulate(constant_history(1.0), self.gap)
        with self.assertRaises(ValueError):
            result.density([[0.5, 1.0], [1.0, 0.5]])


if __name__ == "__main__":
    unittest.main()
