"""Independent end-to-end checks of channel, ensemble and data semantics.

The reference time-dependent solver integrates the full 4x4 matrix directly;
it does not reuse the implementation's vectorization or generator routines.
Synthetic coefficients deliberately use small angular frequencies so the
independent explicit ODE reference is well resolved.
"""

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
    ensemble_average,
    dressed_readout,
)

GAP_RAD_S = 4.3
GAP_EV = GAP_RAD_S * hbar / elementary_charge


def reference_hamiltonian(row, gap=GAP_RAD_S):
    nu0, nu1, zr, zi = row[:4]
    h = np.diag([nu0 / 2, -nu0 / 2, gap + nu1 / 2, gap - nu1 / 2]).astype(complex)
    z = complex(zr, zi)
    h[2, 0] = h[3, 1] = z
    h[0, 2] = h[1, 3] = z.conjugate()
    return h


def initial_density(spin_rho):
    rho = np.zeros((4, 4), complex)
    rho[:2, :2] = spin_rho
    return rho


def direct_reference(history, spin_rho, times):
    """Direct matrix master equation with appended real cause fluxes."""
    tplus = np.zeros((4, 4), complex)
    tplus[2, 0] = tplus[3, 1] = 1
    tminus = tplus.conj().T

    def rhs(time, vector):
        row = history.at(time)
        rho = vector[:16].reshape(4, 4)
        h = reference_hamiltonian(row)
        drho = -1j * (h @ rho - rho @ h)
        for rate, jump in ((row[4], tplus), (row[5], tminus)):
            jdj = jump.conj().T @ jump
            drho += rate * (jump @ rho @ jump.conj().T - (jdj @ rho + rho @ jdj) / 2)
        gamma = row[6:].reshape(3, 2)
        g = np.diag(np.repeat(gamma.sum(axis=0), 2))
        drho -= (g @ rho + rho @ g) / 2
        p = np.array([np.trace(rho[:2, :2]), np.trace(rho[2:, 2:])])
        return np.r_[drho.ravel(), gamma @ p]

    y0 = np.r_[initial_density(spin_rho).ravel(), np.zeros(3)]
    ref = solve_ivp(
        rhs,
        (history.t_s[0], times[-1]),
        y0,
        method="DOP853",
        t_eval=times,
        rtol=2e-12,
        atol=2e-14,
        max_step=(history.t_s[-1] - history.t_s[0]) / 100,
    )
    if not ref.success:
        raise AssertionError(ref.message)
    return ref.y[:16].T.reshape(-1, 4, 4), ref.y[16:].T.real


class IndependentIntegrationTests(unittest.TestCase):
    def test_correlated_phase_loss_ensemble_and_physical_postselection(self):
        # Strong phase errors occur precisely in the history with poor survival.
        phases = np.array([0.0, 1.9])
        survivals = np.array([1.0, 0.15])
        weights = np.array([0.25, 0.75])
        results = []
        for phase, survival in zip(phases, survivals):
            gamma = np.zeros((3, 2))
            gamma[0] = -np.log(survival)
            results.append(simulate(constant_history(1.0, nu_rad_s=(phase, phase), gamma_s_inv=gamma), GAP_EV))
        average = ensemble_average(results, weights).observables()
        expected_s = weights @ survivals
        expected_y = weights @ (survivals * np.exp(-1j * phases))
        assert_allclose(average["S_N"][-1], expected_s, atol=2e-14)
        assert_allclose(average["C_spin"][-1], expected_y / 2, atol=2e-14)
        assert_allclose(average["C_spin_given_survival"][-1], expected_y / (2 * expected_s), atol=2e-14)
        assert_allclose(average["F_Q"][-1], (2 * expected_s + expected_y.real) / 3, atol=2e-14)
        # A wrong normalize-each-history-first implementation is visibly different.
        wrong = weights @ np.exp(-1j * phases) / 2
        self.assertGreater(abs(wrong - average["C_spin_given_survival"][-1]), 0.2)
        assert_allclose(average["P_c"][-1], 1 - expected_s, atol=2e-14)
        assert_allclose(ensemble_average(results, 7 * weights).B, ensemble_average(results, weights).B, atol=2e-14)

    def test_sequential_noncommuting_intervals_follow_chronological_order(self):
        row_a = np.zeros(12)
        row_b = np.zeros(12)
        row_a[:4] = [0.1, 0.7, 1.4, 0.0]
        row_b[:4] = [-0.2, 1.1, 0.0, 0.9]
        durations = (0.31, 0.53)
        history = CoefficientHistory([0.0, durations[0], sum(durations)], [row_a, row_b, row_b], "previous")
        spin = np.array([np.sqrt(0.3), np.sqrt(0.7) * np.exp(0.4j)])
        rho0 = initial_density(np.outer(spin, spin.conj()))
        u_a = expm(-1j * reference_hamiltonian(row_a) * durations[0])
        u_b = expm(-1j * reference_hamiltonian(row_b) * durations[1])
        u = u_b @ u_a
        actual = simulate(history, GAP_EV, method="full").density(np.outer(spin, spin.conj()))[-1]
        assert_allclose(actual, u @ rho0 @ u.conj().T, atol=3e-14)
        wrong_u = u_a @ u_b
        self.assertGreater(np.linalg.norm(actual - wrong_u @ rho0 @ wrong_u.conj().T), 0.1)

    def test_dressed_projection_and_six_state_haar_fidelity(self):
        gamma = np.array([[0.12, 0.31], [0.04, 0.13], [0.23, 0.05]])
        history = constant_history(
            0.8, nu_rad_s=(0.3, 1.4), zeta_rad_s=0.8 + 0.45j, u_s_inv=0.2, d_s_inv=0.4, gamma_s_inv=gamma
        )
        result = simulate(history, GAP_EV, method="full")
        readout = dressed_readout(GAP_EV, nu0_rad_s=0.2, nu1_rad_s=0.9, zeta_rad_s=0.6 - 0.2j)
        # Independently diagonalize each spin block and fix the |0> gauge.
        for j, sign in enumerate((1, -1)):
            z = 0.6 - 0.2j
            h = np.array([[sign * 0.2 / 2, z.conjugate()], [z, GAP_RAD_S + sign * 0.9 / 2]])
            vals, vectors = np.linalg.eigh(h)
            v = vectors[:, 0] * np.exp(-1j * np.angle(vectors[0, 0]))
            assert_allclose(readout[j], v, atol=2e-14)
        w = np.zeros((4, 2), complex)
        w[0::2, 0] = readout[0]
        w[1::2, 1] = readout[1]
        states = [
            np.array([1.0, 0.0]),
            np.array([0.0, 1.0]),
            np.array([1.0, 1.0]) / np.sqrt(2),
            np.array([1.0, -1.0]) / np.sqrt(2),
            np.array([1.0, 1j]) / np.sqrt(2),
            np.array([1.0, -1j]) / np.sqrt(2),
        ]
        phase = 0.28
        target_u = np.diag(np.exp(-0.5j * phase * np.array([1.0, -1.0])))
        fidelities, accepted = [], []
        for spin in states:
            rho = result.density(np.outer(spin, spin.conj()))[-1]
            logical = w.conj().T @ rho @ w
            target = target_u @ spin
            fidelities.append(np.vdot(target, logical @ target).real)
            accepted.append(np.trace(logical).real)
        obs = result.observables(readout, phase)
        assert_allclose(obs["F_Q"][-1], np.mean(fidelities), atol=3e-14)
        assert_allclose(obs["P_Q"][-1], np.mean(accepted), atol=3e-14)
        assert_allclose(obs["F_Q_acceptance_weighted"][-1], np.sum(fidelities) / np.sum(accepted), atol=3e-14)
        plus = states[2]
        plus_density = result.density(np.outer(plus, plus.conj()))[-1]
        assert_allclose(obs["C_Q"][-1], (w.conj().T @ plus_density @ w)[0, 1], atol=3e-14)
        assert_allclose(obs["C_spin"][-1], plus_density[0, 1] + plus_density[2, 3], atol=3e-14)

    def test_time_dependent_full_matrix_against_independent_ode(self):
        rows = np.zeros((2, 12))
        rows[0] = [0.2, 0.9, 0.5, -0.3, 0.4, 0.8, 0.1, 0.3, 0.05, 0.1, 0.2, 0.08]
        rows[1] = [-0.4, 1.3, -0.2, 0.7, 0.1, 0.2, 0.4, 0.1, 0.12, 0.2, 0.05, 0.16]
        history = CoefficientHistory([0.0, 0.5], rows, "linear")
        times = np.array([0.0, 0.17, 0.32, 0.5])
        spin = np.array([np.sqrt(0.37), np.sqrt(0.63) * np.exp(0.71j)])
        spin_rho = np.outer(spin, spin.conj())
        result = simulate(history, GAP_EV, method="full", t_eval=times, rtol=2e-8, atol=2e-11)
        reference_rho, reference_loss = direct_reference(history, spin_rho, times)
        assert_allclose(result.density(spin_rho), reference_rho, rtol=0, atol=2e-6)
        assert_allclose(result.loss_probabilities(spin_rho), reference_loss, rtol=0, atol=2e-7)
        self.assertGreater(result.diagnostics["accepted_steps"], 3)

    def test_requested_output_can_start_after_preparation(self):
        history = constant_history(2.0, nu_rad_s=(0.7, 1.2), gamma_s_inv=[[0.2, 0.2], [0, 0], [0, 0]], start_s=5.0)
        obs = simulate(history, GAP_EV, t_eval=[6.0, 7.0]).observables()
        assert_allclose(obs["S_N"], np.exp(-0.2 * np.array([1.0, 2.0])), atol=2e-14)
        assert_allclose(obs["y_Q"], np.exp(-(0.2 + 0.7j) * np.array([1.0, 2.0])), atol=2e-14)

    def test_last_previous_row_does_not_create_a_final_time_impulse(self):
        rows = np.zeros((3, 12))
        rows[1, 0] = 2.0
        rows[2, 0] = 1e9
        history = CoefficientHistory([0.0, 0.5, 1.0], rows, "previous")
        result = simulate(history, GAP_EV)
        assert_allclose(result.observables()["y_Q"][-1], np.exp(-1j), atol=2e-14)

    def test_history_integral_obeys_declared_interpolation(self):
        rows = np.zeros((3, 12))
        rows[:, 0] = [1.0, 2.0, 9.0]
        previous = CoefficientHistory([0.0, 0.3, 1.0], rows, "previous")
        linear = CoefficientHistory([0.0, 0.3, 1.0], rows, "linear")
        assert_allclose(previous.integral()[0], 1.7, atol=2e-14)
        assert_allclose(linear.integral()[0], 4.3, atol=2e-14)
        for history in (previous, linear):
            obs = simulate(history, GAP_EV).observables()
            assert_allclose(obs["y_Q"][-1], np.exp(-1j * history.integral()[0]), atol=2e-13)


class InputRejectionTests(unittest.TestCase):
    def test_nonfinite_and_nonmonotonic_inputs_rejected(self):
        for times in ([0, 0], [1, 0], [0, np.nan], [0, np.inf]):
            with self.subTest(times=times), self.assertRaises(ValueError):
                CoefficientHistory(times, np.zeros((2, 12)))
        rows = np.zeros((2, 12))
        rows[0, 6] = np.nan
        with self.assertRaises(ValueError):
            CoefficientHistory([0, 1], rows)
        with self.assertRaises(ValueError):
            CoefficientHistory([0, 1], np.zeros((2, 11)))

    def test_negative_rates_and_extrapolation_rejected(self):
        rows = np.zeros((2, 12))
        rows[1, 4] = -0.001
        with self.assertRaises(ValueError):
            CoefficientHistory([0, 1], rows)
        history = constant_history(1.0)
        for time in (-1e-6, 1.0001):
            with self.subTest(time=time), self.assertRaises(ValueError):
                history.at(time)
        with self.assertRaises(ValueError):
            simulate(history, GAP_EV, t_eval=[0.0, 1.1])
        with self.assertRaises(ValueError):
            simulate(history, GAP_EV, t_eval=[0.5, 0.3])

    def test_ensemble_rejects_bad_weights_and_mismatched_times(self):
        r0 = simulate(constant_history(1.0), GAP_EV)
        r1 = simulate(constant_history(2.0), GAP_EV)
        for weights in ([0.0, 0.0], [1.0, -1.0], [np.nan, 1.0]):
            with self.subTest(weights=weights), self.assertRaises(ValueError):
                ensemble_average([r0, r0], weights)
        with self.assertRaises(ValueError):
            ensemble_average([r0, r1])

    def test_scalar_route_rejects_coherent_mix_and_invalid_spin_inputs(self):
        with self.assertRaises(ValueError):
            simulate(constant_history(1.0, zeta_rad_s=0.01j), GAP_EV, method="scalar")
        result = simulate(constant_history(1.0), GAP_EV)
        bad_states = [np.diag([0.6, 0.6]), np.diag([1.1, -0.1]), np.array([[0.5, 1j], [0.0, 0.5]])]
        for rho in bad_states:
            with self.subTest(rho=rho), self.assertRaises(ValueError):
                result.density(rho)
        with self.assertRaises(ValueError):
            result.observables(readout_vectors=[[2.0, 0.0], [1.0, 0.0]])


if __name__ == "__main__":
    unittest.main()
