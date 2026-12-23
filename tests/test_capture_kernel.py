"""Breit-Wigner capture probability (Appendix D)."""

import unittest
import numpy as np
from scipy.integrate import quad
from trapped_charge.full_model import ResonantCaptureKernel

HB = 6.582119569e-13  # meV s


def kernel(**kw):
    a = dict(
        gamma_t_s_inv=3e7,
        gamma_st_s_inv=1 / 140e-12,
        E_r_eV=0.5e-3,
        acceptance=1.0,
        recombination_h=[0, 0],
        ionization_e=[0, 0],
        ionization_h=[0, 0],
        binding_energies_eV=[8e-3, 7.7e-3],
    )
    a.update(kw)
    return ResonantCaptureKernel(**a)


class CaptureProbability(unittest.TestCase):
    def test_peak_width_and_average(self):
        k = kernel()
        d = k.describe()
        self.assertAlmostEqual(d["peak_probability"], 0.0166597641, places=9)
        self.assertAlmostEqual(d["width_eV"] * 1e3, 0.004721260337, places=11)
        avg = quad(lambda E: k.p_capture(E * 1e-3, 0), 0, 1, points=[0.5], epsabs=1e-15)[0]  # uniform on [0,1] meV
        self.assertAlmostEqual(avg / 1.231797678e-4, 1, places=8)

    def test_probability_conservation(self):
        k = kernel()
        E = np.linspace(0, 1e-3, 2001)
        hb = HB * 1e-3
        a = 0.5 * hb * (k.gt + k.gs)
        Stt = 1 - 1j * hb * k.gt / (E - k.Er[0] + 1j * a)
        np.testing.assert_allclose(abs(Stt) ** 2 + k.p_capture(E, 0), 1, atol=1e-12)

    def test_per_arrival_and_acceptance(self):
        k = kernel(acceptance=0.5, energy_offset_eV=0.1e-3)
        p = k(np.array(["e", "h"]), np.array([0.4e-3, 0.4e-3]), np.zeros((2, 3)))
        self.assertAlmostEqual(p[0, 0, 0], 0.5 * 0.0166597641, places=9)  # 0.4 + 0.1 meV = on resonance
        self.assertEqual(p[1, 0, 0], 0.0)  # holes are not captured
        with self.assertRaises(ValueError):
            kernel(acceptance=1.5)


if __name__ == "__main__":
    unittest.main()
