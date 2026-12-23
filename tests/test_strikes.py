"""Charge reconstruction and accumulated strikes, checked on invented data."""

import numpy as np
import pytest

from trapped_charge import SI_MOS, SI_SIGE, damage_area
from trapped_charge.exposure import STRIKE_RADIUS_UM, crossing_time, simulate_exposure, strike_rate
from trapped_charge.reconstruction import Carriers, reconstruct
from trapped_charge.synthetic import make_strikes


def carriers(n=4000, weight=20.0, path_mm=0.3):
    rng = np.random.default_rng(1)
    z0 = rng.uniform(-0.175, 0.175, n)
    return Carriers(
        np.repeat(np.arange(n // 100), 100),
        np.zeros(n),
        np.zeros(n),
        z0,
        *rng.normal(0, 0.2, (2, n)),
        np.full(n, path_mm),
        np.full(n, weight),
        rng.choice([-1, 1], n),
        10_000,
    )


def test_every_weight_unit_becomes_one_charge():
    c = carriers()
    s = reconstruct(c, np.random.default_rng(2))
    assert len(s.x_um) == 20 * len(c.x0) and s.kappa == 1
    assert s.n_strikes == 40 and s.start[-1] == len(s.x_um)
    assert np.isin((c.x1 * 1e3).astype(np.float32), s.x_um).all()  # recorded carriers stay in place
    assert np.std(s.x_um) == pytest.approx(200, rel=0.05)  # siblings have the same spread


def test_losses():
    s = reconstruct(carriers(), np.random.default_rng(3), free_fraction=0.2, trapping_length_um=300)
    assert s.kappa == pytest.approx(0.2 * np.exp(-1), rel=0.03)


def test_missing_track_lengths_are_refused():
    c = carriers()
    c.path[:10] = np.nan
    with pytest.raises(ValueError, match="track length"):
        reconstruct(c, np.random.default_rng(0), trapping_length_um=300)


@pytest.mark.parametrize("dev, time", [(SI_MOS, 3600.0), (SI_SIGE, 300.0)])
def test_accumulated_strikes_follow_the_damage_area(dev, time):
    """Widely spread charges must give P = 1 - exp(-n A)."""
    rng = np.random.default_rng(4)
    strikes = make_strikes(rng, n_strikes=200, mean_charges=3000, spread_um=400)
    charges_per_strike = len(strikes.x_um) / strikes.n_strikes
    density = 0.05 / damage_area(dev, 1e-4)  # charges per um^2 for n A = 0.05
    rate = density * np.pi * STRIKE_RADIUS_UM**2 / charges_per_strike / time
    over = simulate_exposure(strikes, dev, [time], rate, 250, rng, distance=5) > 1e-4
    error = over.mean((1, 2)).std() / np.sqrt(len(over))
    assert over.mean() == pytest.approx(1 - np.exp(-0.05), abs=4 * error + 0.004)


def test_cz_errors_only_add_to_the_idle_error():
    strikes = make_strikes(np.random.default_rng(5), n_strikes=50, mean_charges=5000)
    run = lambda cz: simulate_exposure(strikes, SI_MOS, [1800, 3600], 0.05, 5, np.random.default_rng(6), 5, cz=cz)
    idle = run(None)
    for cz in ("symmetric", "tilted"):
        assert (run(cz) >= idle - 1e-7).all()


def test_rate_and_crossing_time():
    s = make_strikes(np.random.default_rng(8), n_strikes=20)
    assert strike_rate(s, 1e-10, 2e-4) == pytest.approx(2 * strike_rate(s, 1e-10, 1e-4))
    t = np.geomspace(1, 100, 20)
    assert crossing_time(t, t * 1e-3) == pytest.approx(10, rel=1e-6)
    assert np.isnan(crossing_time(t, np.zeros(20)))
