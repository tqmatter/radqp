"""Capture, recombination, and impact ionization by carriers that arrive close to the dot.

B1  An arrival counts as an encounter if it lies within ``radius_m`` of the dot.
B2  The probabilities per arrival are inputs, not calculated here (except ``ResonantCaptureKernel``).
B3  They are given separately for the two valleys.
B4  An arrival of weight w counts as w independent arrivals: the survival probability is (1 - P)^w.
B5  Each arrival acts as a triangular pulse of width ``pulse_width_s``. The integrated effect is exact.
"""

from __future__ import annotations

import numpy as np


class ConstantKernel:
    """Energy-independent per-arrival probabilities with the ionization threshold.

    Arguments are length-2 sequences over the resident valley (0, 1):
    ``capture_e`` (electron adds to the dot), ``recombination_h`` (hole fills
    the resident electron), ``ionization_e``/``ionization_h`` (resident
    ejected; applied only when the arrival kinetic energy >= binding energy
    I_v). ``kinetic_range_eV`` rejects arrivals outside the range for
    which the kernel was derived (the reproduced capture kernel: 0.01-5 meV).
    """

    def __init__(
        self,
        *,
        capture_e,
        recombination_h,
        ionization_e,
        ionization_h,
        binding_energies_eV,
        kinetic_range_eV=None,
        out_of_range="error",
    ):
        self.ce, self.rh = np.asarray(capture_e, float), np.asarray(recombination_h, float)
        self.ie, self.ih = np.asarray(ionization_e, float), np.asarray(ionization_h, float)
        self.I = np.asarray(binding_energies_eV, float)
        for name, a in (
            ("capture_e", self.ce),
            ("recombination_h", self.rh),
            ("ionization_e", self.ie),
            ("ionization_h", self.ih),
            ("binding_energies_eV", self.I),
        ):
            if a.shape != (2,) or np.any(~np.isfinite(a)) or np.any(a < 0):
                raise ValueError(f"{name} must be two finite nonnegative values (valley 0, valley 1)")
        if np.any(self.ce + self.ie > 1) or np.any(self.rh + self.ih > 1):
            raise ValueError("exclusive per-arrival probabilities must sum to <= 1 for each species and valley")
        if np.any(self.I <= 0):
            raise ValueError("binding energies must be positive")
        self.range = None if kinetic_range_eV is None else tuple(map(float, kinetic_range_eV))
        if out_of_range not in ("error", "zero"):
            raise ValueError("out_of_range must be 'error' or 'zero'")
        self.out_of_range = out_of_range

    def describe(self):
        return {
            "kind": "constant",
            "capture_e": self.ce.tolist(),
            "recombination_h": self.rh.tolist(),
            "ionization_e": self.ie.tolist(),
            "ionization_h": self.ih.tolist(),
            "binding_energies_eV": self.I.tolist(),
            "kinetic_range_eV": self.range,
            "out_of_range": self.out_of_range,
        }

    def __call__(self, species, ke_eV, v_mps):
        n = len(species)
        p = np.zeros((n, 3, 2))
        e = species == "e"
        above = ke_eV[:, None] >= self.I[None, :]
        p[e, 0, :] = self.ce
        p[~e, 1, :] = self.rh
        p[:, 2, :] = np.where(e[:, None], self.ie, self.ih) * above
        if self.range is not None:
            bad = (ke_eV < self.range[0]) | (ke_eV > self.range[1])
            if np.any(bad):
                if self.out_of_range == "error":
                    raise ValueError(
                        f"{int(bad.sum())} encounter arrivals lie outside the kernel's kinetic range {self.range} eV"
                    )
                p[bad] = 0
        return p


def select_encounters(cs, dot_xy_m, radius_m, inward_normal=(0, 0, 1)):
    """Boolean mask of carriers whose first device incidence is an incoming crossing in the patch."""
    if radius_m <= 0:
        raise ValueError("encounter radius must be positive")
    if not len(cs):
        return np.zeros(0, bool)
    lateral = np.linalg.norm(cs.ra_m[:, :2] - np.asarray(dot_xy_m)[None, :], axis=1)
    incoming = cs.v_arrival_mps @ np.asarray(inward_normal, float) > 0
    return cs.has_arrival & (lateral <= radius_m) & incoming


def encounter_exposures(cs, mask, kernel):
    """Integrated hazards Lambda[k, cause, valley] for the selected arrivals (rule B4)."""
    if not np.any(mask):
        return np.zeros((0, 3, 2)), np.zeros(0)
    p = kernel(cs.species[mask], cs.ke_arrival_eV[mask], cs.v_arrival_mps[mask])
    total = p.sum(axis=1)
    if np.any(total > 1 + 1e-12) or np.any(p < 0):
        raise ValueError("kernel returned invalid exclusive probabilities")
    w = cs.weight[mask]
    with np.errstate(divide="ignore", invalid="ignore"):
        lam_tot = np.where(total < 1, -w[:, None] * np.log1p(-np.minimum(total, 1)), np.inf)
        share = np.where(total[:, None, :] > 0, p / np.where(total > 0, total, 1)[:, None, :], 0)
    if np.any(~np.isfinite(lam_tot) & (total > 0)):
        raise ValueError("a per-arrival probability of exactly 1 gives an infinite hazard; use < 1")
    return share * lam_tot[:, None, :], cs.ta_s[mask]


class HazardPulses:
    """Sum of triangular pulses: exact piecewise-linear rates, exact integrals."""

    def __init__(self, exposures, times, width_s):
        if width_s <= 0:
            raise ValueError("pulse_width_s must be positive")
        self.L = np.asarray(exposures, float).reshape(-1, 6)
        self.t = np.asarray(times, float)
        self.w = float(width_s)

    def knots(self):
        return np.r_[self.t, self.t + self.w / 2, self.t + self.w]

    def __call__(self, times):
        times = np.asarray(times, float)
        out = np.zeros((len(times), 6))
        for t0, lam in zip(self.t, self.L):
            x = (times - t0) / self.w
            tri = np.clip(np.where(x < 0.5, 2 * x, 2 - 2 * x), 0, None) * (x >= 0) * (x <= 1)
            out += np.outer(tri * 2 / self.w, lam)  # peak 2*Lambda/width -> area Lambda
        return out


HBAR_MEV_S = 6.582119569e-13


class ResonantCaptureKernel(ConstantKernel):
    """Energy-resolved electron capture from a single two-electron resonance (Breit-Wigner).

        p_c(E) = hbar^2 g_t g_r / ((E - E_r)^2 + hbar^2 (g_t + g_r)^2 / 4)

    This is the capture probability of Appendix D, evaluated at the kinetic energy of each arrival plus
    ``energy_offset_eV`` and multiplied by ``acceptance``, the fraction of arrivals that enter the modeled channel.
    ``gamma_t_s_inv`` is the tunnel rate and ``gamma_st_s_inv`` the relaxation rate into the bound two-electron state.
    """

    def __init__(
        self,
        *,
        gamma_t_s_inv,
        gamma_st_s_inv,
        E_r_eV,
        acceptance,
        recombination_h,
        ionization_e,
        ionization_h,
        binding_energies_eV,
        energy_offset_eV=0.0,
    ):
        super().__init__(
            capture_e=[0, 0],
            recombination_h=recombination_h,
            ionization_e=ionization_e,
            ionization_h=ionization_h,
            binding_energies_eV=binding_energies_eV,
        )
        self.gt, self.gs = float(gamma_t_s_inv), float(gamma_st_s_inv)
        self.Er = np.broadcast_to(np.asarray(E_r_eV, float), (2,)).copy()
        self.eta, self.offset = float(acceptance), float(energy_offset_eV)
        if not (self.gt > 0 and self.gs > 0 and 0 <= self.eta <= 1):
            raise ValueError("rates must be positive and acceptance in [0, 1]")

    def p_capture(self, E_eV, valley):
        hb = HBAR_MEV_S * 1e-3  # eV s
        g = self.gt + self.gs
        return hb**2 * self.gt * self.gs / ((np.asarray(E_eV) - self.Er[valley]) ** 2 + (0.5 * hb * g) ** 2)

    def describe(self):
        d = super().describe()
        d.update(
            kind="resonant_capture",
            gamma_t_s_inv=self.gt,
            gamma_st_s_inv=self.gs,
            E_r_eV=self.Er.tolist(),
            acceptance=self.eta,
            energy_offset_eV=self.offset,
            peak_probability=float(4 * self.gt * self.gs / (self.gt + self.gs) ** 2),
            width_eV=float(HBAR_MEV_S * 1e-3 * (self.gt + self.gs)),
        )
        d.pop("capture_e", None)
        return d

    def __call__(self, species, ke_eV, v_mps):
        p = super().__call__(species, ke_eV, v_mps)
        e = species == "e"
        E = np.asarray(ke_eV, float) + self.offset
        for v in (0, 1):
            p[e, 0, v] = self.eta * self.p_capture(E[e], v)
        if np.any(p[:, 0, :] + p[:, 2, :] > 1 + 1e-12):
            raise ValueError("capture + ionization probability exceeds 1 for some arrival")
        return p
