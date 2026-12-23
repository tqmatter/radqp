"""Reduced model v2 (trapped charge + valley sector, closed form)."""

import unittest
import numpy as np
from scipy.constants import elementary_charge as e, hbar
from trapped_charge.full_model.reduced import VALLEY_DEVICES, dressed


class Dressed(unittest.TestCase):
    def test_zero_dipole_is_stark_only(self):
        dev = dict(VALLEY_DEVICES["SiMOS"], d10=[0, 0, 0])
        E = np.array([[0, 0, 1e4], [3e3, 0, -2e4]])
        nu, cp, cm = dressed(dev, E)
        np.testing.assert_allclose(nu, 2 * np.pi * (E @ np.array(dev["a0"])), rtol=1e-9)
        np.testing.assert_allclose([cp, cm], 1.0)

    def test_small_mixing_matches_perturbative_shift(self):
        dev = dict(VALLEY_DEVICES["SiGe"], a0=[0, 0, 0], a1=[0, 0, 0])
        E = np.array([[2e4, 0, 0]])
        nu, cp, cm = dressed(dev, E)
        zeta = e * 1e-10 * 2e4
        dnu = 2 * np.pi * dev["offset_hz"]
        gap = dev["gap_eV"] * e
        expected = zeta**2 * dnu / (gap**2 - (hbar * dnu / 2) ** 2)
        self.assertLess(abs(nu[0] / expected - 1), 5e-3)  # higher orders ~ (zeta/gap)^2 = 4e-4
        self.assertAlmostEqual(1 - cp[0] ** 2, (zeta / (gap + hbar * dnu / 2)) ** 2, delta=1e-2 * (zeta / gap) ** 2)


if __name__ == "__main__":
    unittest.main()
