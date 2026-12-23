"""Reduced model with valley mixing, in closed form (Appendix D, "Reduced model and valley mixing").

Every carrier that stops at the device face before the end of the window adds a static field from its arrival time on.
Between arrivals the electron follows the dressed lower valley adiabatically, and the spin phase accumulates at the dressed
frequency. With a zero valley dipole this is the Stark phase alone.

patch='keep' keeps every stopped charge. patch='remove' drops carriers that arrive or pass within ``patch_radius_m`` of the
dot, as the full model does when it hands them to the reaction channels.
"""

from __future__ import annotations

import numpy as np
from scipy.constants import elementary_charge as E_CH, epsilon_0, hbar

VALLEY_DEVICES = {
    "SiMOS": dict(
        dot=-9.5e-9, trap=-8e-9, a0=[0, 0, -4.5], a1=[0, 0, 10.0], offset_hz=-120e6, gap_eV=0.3e-3, d10=[1e-10, 0, 0]
    ),
    "SiGe": dict(
        dot=-53e-9, trap=-53e-9, a0=[561.0, 0, 0], a1=[561.0, 0, 0], offset_hz=-10e6, gap_eV=1e-4, d10=[1e-10, 0, 0]
    ),
}


def _fields(dev, xy, q, eps_r=11.7):
    """Image-plane field at the dot (0, 0, dot) from charges q at (x, y, trap); gate plane at z = 0."""
    R = np.c_[xy, np.full(len(xy), dev["trap"])]
    Ri = R.copy()
    Ri[:, 2] *= -1
    dot = np.array([0.0, 0.0, dev["dot"]])
    d, di = dot - R, dot - Ri
    k = q / (4 * np.pi * epsilon_0 * eps_r)
    return k[:, None] * (
        d / np.maximum(np.linalg.norm(d, axis=1), 1e-10)[:, None] ** 3 - di / np.linalg.norm(di, axis=1)[:, None] ** 3
    )  # same 0.1 nm floor as the full model


def dressed(dev, E):
    """Dressed spin frequency (rad/s) and cos(theta_+), cos(theta_-) for fields E (n, 3)."""
    a0, a1, d10 = (np.asarray(dev[k], float) for k in ("a0", "a1", "d10"))
    nu0 = 2 * np.pi * (E @ a0)
    nu1 = 2 * np.pi * (dev["offset_hz"] + E @ a1)
    zeta = E_CH * (E @ d10)  # energy (J); d10 taken real
    gap = dev["gap_eV"] * E_CH
    _out, cos = np.zeros(len(E)), []
    El = []
    for s in (1, -1):
        Ds = gap + s * hbar * (nu1 - nu0) / 2
        root = np.sqrt(Ds**2 + 4 * zeta**2)
        El.append(s * hbar * nu0 / 2 + (Ds - root) / 2)
        r = np.where(zeta != 0, -2 * zeta / (Ds + root), 0.0)  # c1/c0 of the lower eigenvector
        cos.append(1 / np.sqrt(1 + r**2))
    return (El[0] - El[1]) / hbar, cos[0], cos[1]


def event_error(cs, dev_name, T=1e-5, unit=False, patch="keep", patch_radius_m=100e-9, use_valley=True):
    dev = dict(VALLEY_DEVICES[dev_name])
    if not use_valley:
        dev["d10"] = [0, 0, 0]
    m = (cs.status == 0) & (cs.t1_s < T)
    if patch == "remove" and m.any():
        # Same rule as the full model (assemble.build_event_history): a carrier whose first device-face arrival lies
        # within the patch is handed to the capture channel; any other carrier whose straight path comes within
        # patch_radius_m of the dot (3-D) is excluded. Device face at z = 0.175 mm.
        face = 0.175e-3
        dot = np.array([0.0, 0.0, face - (dev["trap"] - dev["dot"])])
        enc = cs.has_arrival & (np.hypot(cs.ra_m[:, 0], cs.ra_m[:, 1]) <= patch_radius_m) & (cs.v_arrival_mps[:, 2] > 0)
        p0, p1 = cs.r0_m, cs.r1_m
        dvec = p1 - p0
        dd = np.einsum("ij,ij->i", dvec, dvec)
        f = np.clip(np.einsum("ij,ij->i", dot - p0, dvec) / np.where(dd > 0, dd, 1), 0, 1)
        closest = np.linalg.norm(p0 + f[:, None] * dvec - dot, axis=1)
        m &= ~(enc | (closest < patch_radius_m))
    if not m.any():
        return 0.0, 0.0
    w = np.ones(m.sum()) if unit else cs.weight[m]
    t = cs.t1_s[m]
    o = np.argsort(t)
    Ei = _fields(dev, cs.r1_m[m][:, :2], cs.charge_e[m] * E_CH * w)[o]
    t = t[o]
    Ecum = np.cumsum(Ei, axis=0)  # field after each arrival
    nu, cp, cm = dressed(dev, Ecum)
    dt = np.diff(np.r_[t, T])
    phi = float(np.sum(nu * dt))
    F = (cp[-1] ** 2 + cm[-1] ** 2 + cp[-1] * cm[-1] * np.cos(phi)) / 3
    return float(1 - F), phi
