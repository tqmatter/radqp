"""Field and potential of one trapped charge at the dot, in the layered gate stack (Appendix A).

The gates are one grounded plane at z = 0. Poisson's equation is solved layer by layer with a Hankel transform. The
integrals are evaluated interval by interval between the zeros of the Bessel function with Gauss-Legendre quadrature,
which stays accurate at any distance.

``field`` and ``potential`` interpolate tables that are computed once per device (a few seconds) and kept in memory.
"""

from functools import lru_cache

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.special import j0, j1, jn_zeros

from .devices import E_CHARGE, EPS0, Device

R_MIN, R_MAX = 1e-10, 1e-4  # range of the tables, m
_XG, _WG = np.polynomial.legendre.leggauss(12)


@lru_cache(maxsize=None)
def _zeros(order):
    return np.r_[0.0, jn_zeros(order, 200_000)]


def _hankel(f, r, order, k_max):
    """Integral of f(k) J_order(k r) from 0 to k_max."""
    zeros = _zeros(order)
    edges = np.r_[zeros[: np.searchsorted(zeros, k_max * r)] / r, k_max]
    if len(edges) < 2000:
        edges = np.unique(np.r_[edges, np.linspace(0, k_max, 2001)])
    mid, half = 0.5 * (edges[:-1] + edges[1:]), 0.5 * np.diff(edges)
    k = mid[:, None] + half[:, None] * _XG
    bessel = j0(k * r) if order == 0 else j1(k * r)
    return float(np.sum(f(k) * bessel * _WG * half[:, None]))


def _image_factor(dev, k):
    """Wavevector-dependent image strength of metal + oxide seen from the semiconductor, Q(k)."""
    c = dev.eps_oxide / np.tanh(k * dev.oxide_thickness)
    return (dev.eps_semiconductor - c) / (dev.eps_semiconductor + c)


def exact_field(dev: Device, r: float) -> float:
    """|E_z| (vertical coupling) or radial E_r (in-plane coupling) at the dot, V/m per elementary charge."""
    if dev.coupling == "vertical":
        dz = dev.dot_depth - dev.trap_depth
        f = lambda k: k * np.exp(-k * dz) / (dev.eps_semiconductor + dev.eps_oxide / np.tanh(k * dev.oxide_thickness))
        return E_CHARGE / (2 * np.pi * EPS0) * _hankel(f, r, 0, 40 / dz)
    path = dev.dot_depth + dev.trap_depth - 2 * dev.oxide_thickness
    direct = r / (r**2 + (dev.trap_depth - dev.dot_depth) ** 2) ** 1.5
    f = lambda k: k * _image_factor(dev, k) * np.exp(-k * path)
    return E_CHARGE / (4 * np.pi * EPS0 * dev.eps_semiconductor) * (direct + _hankel(f, r, 1, 40 / path))


def exact_potential(dev: Device, r: float) -> float:
    """Potential at the dot, V per elementary charge."""
    if dev.coupling == "vertical":
        dz = dev.dot_depth - dev.trap_depth
        f = lambda k: np.exp(-k * dz) / (dev.eps_semiconductor + dev.eps_oxide / np.tanh(k * dev.oxide_thickness))
        return E_CHARGE / (2 * np.pi * EPS0) * _hankel(f, r, 0, 40 / dz)
    path = dev.dot_depth + dev.trap_depth - 2 * dev.oxide_thickness
    direct = 1 / np.hypot(r, dev.trap_depth - dev.dot_depth)
    f = lambda k: _image_factor(dev, k) * np.exp(-k * path)
    return E_CHARGE / (4 * np.pi * EPS0 * dev.eps_semiconductor) * (direct + _hankel(f, r, 0, 40 / path))


@lru_cache(maxsize=None)
def _table(dev, kind):
    """Spline of (value * smooth envelope) against log r, so the interpolated function varies slowly."""
    r = np.geomspace(R_MIN, 3e-5, 500)
    exact = exact_field if kind == "field" else exact_potential
    v = np.array([exact(dev, x) for x in r])
    spline = CubicSpline(np.log(r), v * _envelope(dev, kind, r))
    grid = np.linspace(np.log(R_MIN), np.log(3e-5), 40_001)
    return grid, spline(grid)


def _envelope(dev, kind, r):
    s = dev.dot_depth + dev.trap_depth
    near = 2 if kind == "field" else 1  # Coulomb exponent close to the charge
    far = 3 if (dev.coupling == "vertical" or kind == "potential") else 4
    if dev.coupling == "vertical":
        return (r**2 + dev.trap_depth**2) ** (far / 2)
    return r**near * (1 + (r / s) ** 2) ** ((far - near) / 2)


def _lookup(dev, kind, r):
    r = np.maximum(np.asarray(r, float), R_MIN)
    grid, values = _table(dev, kind)
    # Beyond the table the envelope alone carries the far-field power law.
    return np.interp(np.log(r), grid, values) / _envelope(dev, kind, r)


def field(dev: Device, dx, dy=0.0):
    """Field component that shifts the qubit, at a dot displaced by (dx, dy) from a charge +e. V/m."""
    r = np.hypot(dx, dy)
    e = _lookup(dev, "field", r)
    return e if dev.coupling == "vertical" else e * np.asarray(dx) / np.maximum(r, R_MIN)


def potential(dev: Device, r):
    """Potential at a dot a lateral distance r from a charge +e. V."""
    return _lookup(dev, "potential", r)
