"""The master equation of the full model against analytic limits, with synthetic coefficient histories."""

import numpy as np
import pytest
from scipy.constants import elementary_charge as QE, hbar, k as KB
from scipy.linalg import expm

from trapped_charge.full_model import master_equation as me
from trapped_charge.full_model.six_state import CoefficientHistory

STARK_ONLY = dict(me.PHYS, valley=False, tunnel=False)
T = 1e-6


def history(t, nu0=0.0, nu1=None, zeta=0.0, u=0.0, d=0.0, losses=(0,) * 6):
    t = np.asarray(t, float)
    column = lambda v: np.broadcast_to(np.asarray(v, float), t.shape).copy()
    nu1 = nu0 if nu1 is None else nu1
    values = [nu0, nu1, np.real(zeta), np.imag(zeta), u, d, *losses]
    return CoefficientHistory(t, np.column_stack([column(v) for v in values]), "linear", {"source": "test"})


def config(dev="SiGe", window=T):
    return me.config(dev, 1e-12, window)


def upper_valley_offset(cfg):
    f = cfg["device"]["spin_frequencies_hz"]
    return 2 * np.pi * (f[1] - f[0])


@pytest.mark.parametrize("phase", [0.3, 2.0, 7.5, -1.3])
def test_static_stark_shift(phase):
    r = me.solve(history([0, T], nu0=phase / T), np.zeros(2), config(), "SiGe", STARK_ONLY)
    assert r["F"] == pytest.approx((2 + np.cos(phase)) / 3, abs=1e-9)


def test_phase_is_the_time_integral_of_the_shift():
    t = np.linspace(0, T, 400)
    shift = 3.0 / T * np.sin(np.pi * t / T) ** 2
    r = me.solve(history(t, nu0=shift), np.zeros(len(t)), config(), "SiGe", STARK_ONLY)
    phase = np.sum(0.5 * (shift[1:] + shift[:-1]) * np.diff(t))
    assert r["F"] == pytest.approx((2 + np.cos(phase)) / 3, abs=1e-6)


def test_static_valley_mixing_shifts_the_qubit_frequency():
    cfg = config("SiMOS")
    gap = cfg["device"]["valley_splitting_eV"] * QE / hbar
    offset, z = upper_valley_offset(cfg), 2e8
    expected = z**2 * (1 / (gap - offset / 2) - 1 / (gap + offset / 2))
    r = me.solve(history([0, T], nu1=offset, zeta=z), np.zeros(2), cfg, "SiMOS", STARK_ONLY)
    assert -np.angle(r["coh"]) / T == pytest.approx(expected, rel=2e-3)


def near_hotspot(detuning_eV):
    cfg = config()
    d = cfg["device"]
    d["valley_splitting_eV"] = d["reference_frequency_hz"] * 2 * np.pi * hbar / QE + detuning_eV
    return cfg, dict(me.PHYS, valley=True, tunnel=False, gap_frac=1e-3)


@pytest.mark.parametrize("detuning_eV", [3e-6, 10e-6])
def test_hotspot_relaxation_rate(detuning_eV):
    cfg, phys = near_hotspot(detuning_eV)
    splitting = cfg["device"]["valley_splitting_eV"]
    coupling, relaxation = 1e-3 * splitting, phys["Gv0"] * (splitting / phys["E0"]) ** 5
    root = np.hypot(detuning_eV, coupling)
    rate = relaxation * (root - detuning_eV) / (2 * root)
    r = me.solve(history([0, T]), np.zeros(2), cfg, "SiGe", phys, t_extra=[1e-3])
    assert np.log(r["extra"][1e-3]["q1"]) == pytest.approx(-rate * (T + 1e-3), rel=0.05)


def test_fidelity_equals_the_average_over_six_input_states():
    cfg, phys = near_hotspot(3e-6)
    t = 3e-4
    h = history([0, t])
    c = {k: v[0] for k, v in me._coeff_arrays(h, np.zeros(2), cfg, "SiGe", phys).items()}
    propagator = expm(me._generator(c, phys, 2 * np.pi * cfg["device"]["reference_frequency_hz"]) * t)
    frame = np.diag([1, np.exp(1j * me.reference_frequency(cfg, phys) * t)])
    fidelities = []
    for psi in ([1, 0], [0, 1], [1, 1], [1, -1], [1, 1j], [1, -1j]):
        v = np.zeros(6, complex)
        v[:2] = np.asarray(psi, complex) / np.linalg.norm(psi)
        rho = (propagator @ np.outer(v, v.conj()).reshape(-1)).reshape(6, 6)[:2, :2]
        fidelities.append((v[:2].conj() @ frame @ rho @ frame.conj().T @ v[:2]).real)
    r = me.solve(h, np.zeros(2), cfg, "SiGe", phys)
    assert r["F"] == pytest.approx(np.mean(fidelities), abs=1e-6)
    assert r["t10"] > 1e-4  # the test includes population transfer


def test_tunneling_out_of_the_dot():
    phys = dict(me.PHYS, valley=False, tunnel=True)
    potential = 0.9e-3
    rate = phys["Gt"] / (1 + np.exp((phys["V_m"] - potential) / (KB * phys["T_e"] / QE)))
    r = me.solve(history([0, T]), np.full(2, potential), config(), "SiGe", phys)
    assert [r["q0"], r["q1"]] == pytest.approx([np.exp(-rate * T)] * 2, abs=1e-9)


@pytest.mark.parametrize("dev", ["SiMOS", "SiGe"])
def test_undisturbed_qubit_has_no_frequency_offset(dev):
    window = 1e-5
    r = me.solve(history([0, window]), np.zeros(2), config(dev, window), dev, dict(me.PHYS))
    assert abs(np.angle(r["coh"])) < 2e-2
    assert 1 - r["F"] < 0.5 * (1 - r["q1"]) + 1e-6


def test_collective_valley_jumps_preserve_coherence():
    r = me.solve(history([0, T], nu1=0.0, u=3e6, d=3e6), np.zeros(2), config(), "SiGe", STARK_ONLY)
    assert abs(r["coh"]) == pytest.approx(0.5 * (r["q0"] + r["q1"]), abs=1e-6)


def test_physical_state_and_step_convergence():
    cfg = config("SiMOS")
    offset, t = upper_valley_offset(cfg), np.linspace(0, T / 200, 30)
    h = history(
        t,
        nu0=2e6 * np.sin(7e6 * t),
        nu1=offset + 3e6 * np.cos(5e6 * t),
        zeta=3e7 * np.sin(1e7 * t) + 1e7j,
        u=1e5,
        d=2e5,
        losses=(1e4, 2e4, 3e3, 4e3, 1e3, 2e3),
    )
    v = np.full(len(t), 0.5e-3)
    c = {k: a[10] for k, a in me._coeff_arrays(h, v, cfg, "SiMOS", me.PHYS).items()}
    rho = np.zeros((6, 6), complex)
    rho[:2, :2] = 0.5
    out = (
        expm(me._generator(c, me.PHYS, 2 * np.pi * cfg["device"]["reference_frequency_hz"]) * 2e-7) @ rho.reshape(-1)
    ).reshape(6, 6)
    assert np.trace(out).real == pytest.approx(1, abs=1e-10)
    assert np.abs(out - out.conj().T).max() < 1e-10
    assert np.linalg.eigvalsh((out + out.conj().T) / 2).min() > -1e-10
    coarse = me.solve(h, v, cfg, "SiMOS", rtol=1e-8)
    fine = me.solve(h, v, cfg, "SiMOS", rtol=1e-10, atol=1e-13)
    assert coarse["F"] == pytest.approx(fine["F"], abs=1e-7)
