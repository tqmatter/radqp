import unittest
import numpy as np
from trapped_charge.full_model import CoefficientHistory, constant_history, simulate


class ReportingAndTimeGridRegressions(unittest.TestCase):
    def test_reported_exposure_stops_at_actual_observation(self):
        values = np.zeros((3, 12))
        values[:, 6] = [2.0, 4.0, 10.0]
        history = CoefficientHistory([0.0, 1.0, 3.0], values, "linear")
        result = simulate(history, 1e-6, t_eval=[2.0])
        # 0..1 trapezoid: 3; 1..2 linear rate from 4 to 7: 5.5.
        self.assertAlmostEqual(result.metadata["coefficient_integrals"]["Gamma_c0_s_inv"], 8.5)
        self.assertEqual(result.metadata["integral_window_s"], [0.0, 2.0])
        self.assertAlmostEqual(result.observables()["S_N"][-1], np.exp(-8.5), places=12)

    def test_roundoff_does_not_create_spurious_tiny_integration_steps(self):
        base = constant_history(1e-5, nu_rad_s=(2e4, 2e4))
        t = np.linspace(0.0, 1e-5, 101)
        history = CoefficientHistory(t, np.tile(base.values[0], (len(t), 1)))
        result = simulate(history, 1e-4, max_step_s=np.min(np.diff(t)) / 2)
        self.assertGreater(result.diagnostics["min_step_s"], 1e-8)
        self.assertLessEqual(result.diagnostics["accepted_steps"], 205)


if __name__ == "__main__":
    unittest.main()
