"""Invented strikes, so that the code can be tried without the simulation data.

Each strike gets a random number of charges of both signs, scattered around the impact point with a width of a few
hundred micrometers. The numbers are only of the right order of magnitude. Do not use them for results.
"""

import numpy as np

from .reconstruction import Strikes


def make_strikes(rng, n_strikes=400, mean_charges=30_000, spread_um=250.0, interaction_probability=0.006) -> Strikes:
    n = np.maximum(rng.exponential(mean_charges, n_strikes).astype(int), 10)
    strike = np.repeat(np.arange(n_strikes), n)
    x = rng.normal(0, spread_um, len(strike))
    y = rng.normal(0, spread_um, len(strike))
    order = np.lexsort((x, strike))
    return Strikes(
        x[order].astype(np.float32),
        y[order].astype(np.float32),
        rng.choice(np.array([-1, 1], np.int8), len(strike)),
        np.r_[0, np.cumsum(n)],
        int(n_strikes / interaction_probability),
        1.0,
    )
