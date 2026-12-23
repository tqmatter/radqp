"""The closed-form results of the paper: gate-stack fields, damage areas, threshold doses, exchange areas."""

from dataclasses import replace

import numpy as np
import pytest

from trapped_charge import SI_MOS, SI_SIGE, damage_area, infidelity, threshold_dose, threshold_phase
from trapped_charge.devices import E_CHARGE, EPS0
from trapped_charge.electrostatics import exact_field, exact_potential, field, potential
from trapped_charge.exchange import cz_infidelity, exchange_damage_area, threshold_exchange_error
from trapped_charge.patches import cz_pairs, data_qubits, event_level, measure_qubits

COULOMB = E_CHARGE / (4 * np.pi * EPS0)

# Table 2 of the paper: budget, damage area (um^2), D_1% (urad)
TABLE_2 = [
    (SI_MOS, 1e-6, 0.512, 1.57),
    (SI_MOS, 1e-5, 0.233, 3.47),
    (SI_MOS, 1e-4, 0.103, 7.8),
    (SI_MOS, 1e-3, 0.044, 18),
    (SI_MOS, 1e-2, 0.018, 46),
    (SI_SIGE, 1e-6, 4.23, 0.19),
    (SI_SIGE, 1e-5, 2.37, 0.34),
    (SI_SIGE, 1e-4, 1.32, 0.61),
    (SI_SIGE, 1e-3, 0.73, 1.1),
    (SI_SIGE, 1e-2, 0.40, 2.0),
]


@pytest.mark.parametrize("dev, budget, area, dose", TABLE_2)
def test_table_2(dev, budget, area, dose):
    assert damage_area(dev, budget) == pytest.approx(area, rel=0.03)
    assert threshold_dose(dev, budget) * 1e6 == pytest.approx(dose, rel=0.03)


@pytest.mark.parametrize(
    "dev, operation, area",
    [(SI_MOS, "symmetric", 0.021), (SI_MOS, "tilted", 0.15), (SI_SIGE, "symmetric", 0.054), (SI_SIGE, "tilted", 0.45)],
)
def test_exchange_areas(dev, operation, area):
    assert exchange_damage_area(dev, 1e-4, operation, n=2401) == pytest.approx(area, rel=0.05)


@pytest.mark.parametrize("r", [3e-9, 30e-9, 300e-9, 3e-6])
def test_uniform_dielectric_gives_the_image_charge_result(r):
    mos = replace(SI_MOS, eps_oxide=11.7)
    a, b = mos.dot_depth - mos.trap_depth, mos.dot_depth + mos.trap_depth
    image = COULOMB / 11.7 * (a / (r**2 + a**2) ** 1.5 - b / (r**2 + b**2) ** 1.5)
    assert exact_field(mos, r) == pytest.approx(image, rel=1e-6)
    assert exact_potential(mos, r) == pytest.approx(
        COULOMB / 11.7 * (1 / np.hypot(r, a) - 1 / np.hypot(r, b)), rel=1e-6
    )
    sige = replace(SI_SIGE, eps_oxide=13.0)
    image = COULOMB / 13.0 * (1 / r**2 - r / (r**2 + 4 * sige.dot_depth**2) ** 1.5)
    assert exact_field(sige, r) == pytest.approx(image, rel=1e-6)


@pytest.mark.parametrize("dev", [SI_MOS, SI_SIGE])
@pytest.mark.parametrize("r", [2e-9, 41e-9, 333e-9, 2.7e-6, 2.5e-5])
def test_interpolation_tables(dev, r):
    assert field(dev, r) == pytest.approx(exact_field(dev, r), rel=1e-4)
    assert potential(dev, r) == pytest.approx(exact_potential(dev, r), rel=1e-4)


def test_far_field_power_laws():
    r = 20e-6
    assert abs(field(SI_MOS, r)) == pytest.approx(2 * COULOMB / 3.9 * SI_MOS.trap_depth / r**3, rel=0.01)
    ratio = field(SI_SIGE, r) / field(SI_SIGE, 2 * r)
    assert ratio == pytest.approx(16, rel=0.01)


def test_thresholds_invert_the_infidelities():
    for budget in (1e-6, 1e-4, 1e-2):
        assert infidelity(threshold_phase(budget)) == pytest.approx(budget)
        assert cz_infidelity(threshold_exchange_error(budget)) == pytest.approx(budget)


@pytest.mark.parametrize("d", [3, 7, 25])
def test_surface_code_layout(d):
    assert len(data_qubits(d)[0]) == d**2
    assert len(measure_qubits(d)[0]) == d**2 - 1
    data, measure = cz_pairs(d)
    assert len(data) == 4 * d * (d - 1)  # number of CZ gates per cycle
    assert set(np.bincount(measure)) == {2, 4}


def test_event_level_is_the_order_statistic():
    values = np.random.default_rng(0).random((10, 25))
    assert np.allclose(event_level(values, 5), np.sort(values, axis=1)[:, -3])  # t(5) = 2
