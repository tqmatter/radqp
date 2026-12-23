"""Full model: spin-valley dynamics of the dot in the field of moving and trapped charges (Appendix D).

One Lindblad master equation with valley drive, field-dependent valley splitting, spin-valley mixing (hotspot), valley
relaxation, capture, recombination, impact ionization, and thermally broadened tunneling out of the dot.

Basis (first label = valley): 0 |0,down>, 1 |0,up>, 2 |1,down>, 3 |1,up>, 4 empty dot, 5 doubly occupied dot.
Energies in rad/s with |0,down> at zero:
    E1 = wZ + nu0,  E2 = wv - (nu1 - nu0)/2,  E3 = wZ + wv + (nu0 + nu1)/2,
where wv is the valley splitting and nu0, nu1 are the Stark shifts (nu1 includes the Zeeman offset of the upper valley).
The coherence is read in the frame that rotates at the calibrated qubit frequency.
"""

import copy

import numpy as np
from scipy.constants import elementary_charge as QE, epsilon_0, hbar, k as KB
from scipy.linalg import expm

from .assemble import _dot, build_event_history
from .encounters import ConstantKernel, select_encounters
from .histories import ChargeHistories, ImagePlaneGeometry
from .six_state import CoefficientHistory

ENCOUNTER_RADIUS = {"SiMOS": 10e-9, "SiGe": 28e-9}

# Physics switches and inputs: slope of the valley splitting (eV per V/m for Si MOS, eV per m for Si/SiGe), displacement per
# field, spin-valley coupling as a fraction of the valley splitting, valley relaxation rate Gv0 at splitting E0, charge-state
# margin V_m (V), tunnel rate Gt (1/s), and electron temperature T_e (K).
PHYS = dict(
    valley=True,
    tunnel=True,
    s_MOS=50e-6 / 1e6,
    g_SiGe=10e-6 / 1e-9,
    disp=QE / (0.19 * 9.1093837e-31 * (1e-3 * QE / hbar) ** 2),
    gap_frac=1e-3,
    Gv0=2e7,
    E0=0.2e-3,
    V_m=1e-3,
    Gt=1e6,
    T_e=0.1,
)
N = 6
I6 = np.eye(N)


def _coeff_arrays(history, V, cfg, dev, phys):
    vals = history.values
    d = cfg["device"]
    nu0, nu1 = vals[:, 0], vals[:, 1]
    zeta = vals[:, 2] + 1j * vals[:, 3]
    ud = vals[:, 4:6]
    gam = vals[:, 6:]
    a0 = np.asarray(d["electric_susceptibility_hz_per_V_m"][0], float)
    comp = int(np.argmax(np.abs(a0)))
    Ef = nu0 / (2 * np.pi * a0[comp])  # field component the qubit responds to (lower valley has no offset)
    slope = phys["s_MOS"] if dev == "SiMOS" else phys["g_SiGe"] * phys["disp"]
    evs = d["valley_splitting_eV"] + (slope * Ef if phys["valley"] else 0.0 * Ef)
    return dict(nu0=nu0, nu1=nu1, zeta=zeta, ud=ud, gam=gam, evs=evs, V=np.asarray(V, float))


def _hamiltonian(c, phys, wZ):
    nu0, nu1, z, evs = c["nu0"], c["nu1"], c["zeta"], c["evs"]
    wv = evs * QE / hbar
    H = np.zeros((N, N), complex)
    H[1, 1] = wZ + nu0
    H[2, 2] = wv - 0.5 * (nu1 - nu0)
    H[3, 3] = wZ + wv + 0.5 * (nu0 + nu1)
    H[2, 0] = z
    H[0, 2] = np.conj(z)
    H[3, 1] = z
    H[1, 3] = np.conj(z)  # valley drive within each spin
    if phys["valley"]:
        H[1, 2] = H[2, 1] = 0.5 * phys["gap_frac"] * evs * QE / hbar  # spin-valley mixing (hotspot)
    return H


def reference_frequency(cfg, phys):
    """Qubit frequency of the calibrated device: dressed splitting of the two computational states with NO trapped charge.
    Calibration removes any static offset (e.g. the spin-valley level repulsion), so coherence is read in this frame."""
    d = cfg["device"]
    wZ = 2 * np.pi * d["reference_frequency_hz"]
    off1 = 2 * np.pi * (d["spin_frequencies_hz"][1] - d["spin_frequencies_hz"][0])
    H = _hamiltonian(dict(nu0=0.0, nu1=off1, zeta=0.0, evs=d["valley_splitting_eV"]), phys, wZ)[:4, :4]
    w, v = np.linalg.eigh(H)
    i0 = int(np.argmax(np.abs(v[0, :])))
    i1 = int(np.argmax(np.abs(v[1, :])))
    return float(w[i1] - w[i0])


def _generator(c, phys, wZ):
    """25x25 Lindblad generator acting on row-major vec(rho) (rho.reshape(-1))."""
    H = _hamiltonian(c, phys, wZ)
    evs = c["evs"]
    Ls = []
    u, dn = c["ud"]
    g = c["gam"]  # g = (capture v0, v1, recombination v0, v1, ionization v0, v1)
    if phys["valley"]:
        dn = (
            dn + phys["Gv0"] * (max(evs, 1e-7) / phys["E0"]) ** 5
        )  # valley relaxation joins the phonon-induced downward rate
    # Valley jumps are COLLECTIVE and spin-preserving: one operator moves both spin components together, carrying the spin
    # coherence; separate jumps per spin would describe a bath that measures the spin.
    Tm = np.outer(I6[0], I6[2]) + np.outer(I6[1], I6[3])
    if u > 0:
        Ls.append(np.sqrt(u) * Tm.T)
    if dn > 0:
        Ls.append(np.sqrt(dn) * Tm)
    # Charge-changing jumps, one per initial spin-valley state and outcome (rates into the same outcome add):
    # capture -> doubly occupied (5); recombination, ionization and tunnelling out -> empty (4).
    Gt = 0.0
    if phys["tunnel"]:
        kT = KB * phys["T_e"] / QE
        Gt = phys["Gt"] / (1 + np.exp(np.clip((phys["V_m"] - abs(c["V"])) / kT, -700, 700)))
    for j, v in ((0, 0), (1, 0), (2, 1), (3, 1)):
        to_D = g[v]
        to_empty = g[2 + v] + g[4 + v] + Gt
        if to_D > 0:
            Ls.append(np.sqrt(to_D) * np.outer(I6[5], I6[j]))
        if to_empty > 0:
            Ls.append(np.sqrt(to_empty) * np.outer(I6[4], I6[j]))
    L = -1j * (np.kron(H, I6) - np.kron(I6, H.T))
    for Lm in Ls:
        AdA = Lm.conj().T @ Lm
        L += np.kron(Lm, Lm.conj()) - 0.5 * np.kron(AdA, I6) - 0.5 * np.kron(I6, AdA.T)
    return L


def _interp(arrs, t, tk, k, f):
    out = {}
    for key, a in arrs.items():
        out[key] = (1 - f) * a[k] + f * a[k + 1]
    return out


def solve(history, V, cfg, dev, phys=PHYS, t_extra=(), rtol=1e-8, atol=1e-11, max_depth=12):
    """Integrate from t=0 to the end of the history; returns the qubit-channel fidelity and populations.
    t_extra: further times after the window, continued with the final (static) generator."""
    d = cfg["device"]
    wZ = 2 * np.pi * d["reference_frequency_hz"]
    t = history.t_s
    arrs = _coeff_arrays(history, V, cfg, dev, phys)
    wR = reference_frequency(cfg, phys)  # calibrated qubit frequency (frame for reading coherence)
    R = np.array(
        [
            np.outer(p, p.conj()).reshape(-1)
            for p in (I6[0], I6[1], (I6[0] + I6[1]) / np.sqrt(2), (I6[0] + 1j * I6[1]) / np.sqrt(2))
        ]
    ).T.astype(complex)

    def gen_at(k, f):
        c = {key: (1 - f) * a[k] + f * a[k + 1] for key, a in arrs.items()}
        c["ud"] = (1 - f) * arrs["ud"][k] + f * arrs["ud"][k + 1]
        c["gam"] = (1 - f) * arrs["gam"][k] + f * arrs["gam"][k + 1]
        return _generator(c, phys, wZ)

    def step(Rin, k, f0, f1, depth):
        dt = (f1 - f0) * (t[k + 1] - t[k])
        coarse = expm(gen_at(k, 0.5 * (f0 + f1)) * dt) @ Rin
        fm = 0.5 * (f0 + f1)
        half = expm(gen_at(k, 0.5 * (f0 + fm)) * (dt / 2)) @ Rin
        fine = expm(gen_at(k, 0.5 * (fm + f1)) * (dt / 2)) @ half
        if depth >= max_depth or np.max(np.abs(fine - coarse)) <= atol + rtol * np.max(np.abs(fine)):
            return fine
        return step(step(Rin, k, f0, fm, depth + 1), k, fm, f1, depth + 1)

    for k in range(len(t) - 1):
        if t[k + 1] > t[k]:
            R = step(R, k, 0.0, 1.0, 0)
    T = t[-1]

    def readout(Rm, tt):
        rd = [Rm[:, i].reshape(N, N) for i in range(4)]
        q0, q1 = rd[0][0, 0].real, rd[1][1, 1].real
        c = 2 * (rd[2][1, 0] - 0.5 * (rd[0][1, 0] + rd[1][1, 0])) * np.exp(1j * wR * tt)
        return q0, q1, c, [float(rd[i][4, 4].real + rd[i][5, 5].real) for i in range(2)]

    q0, q1, c, lost = readout(R, T)

    def six_state(Rm, tt):
        U = np.diag([1, np.exp(1j * wR * tt)])
        rs = [U @ Rm[:, i].reshape(N, N)[:2, :2] @ U.conj().T for i in range(4)]
        rm = rs[0] + rs[1] - rs[2]
        rmi = rs[0] + rs[1] - rs[3]
        kets = [
            np.array([1, 0]),
            np.array([0, 1]),
            np.array([1, 1]) / np.sqrt(2),
            np.array([1, 1j]) / np.sqrt(2),
            np.array([1, -1]) / np.sqrt(2),
            np.array([1, -1j]) / np.sqrt(2),
        ]
        return float(np.mean([(k.conj() @ r @ k).real for k, r in zip(kets, rs + [rm, rmi])]))

    rd0 = R[:, 0].reshape(N, N)
    rd1 = R[:, 1].reshape(N, N)
    t01, t10 = rd0[1, 1].real, rd1[0, 0].real  # computational 0 -> 1 and 1 -> 0 transfer (e.g. hotspot relaxation)
    out = dict(
        F=six_state(R, T),
        F_formula=(q0 + q1 + c.real) / 3 + (t01 + t10) / 6,
        t01=float(t01),
        t10=float(t10),
        q0=q0,
        q1=q1,
        coh=complex(c),
        lost=lost,
        empty_from_1=float(rd1[4, 4].real),
        double_from_1=float(rd1[5, 5].real),
        n_grid=len(t),
    )
    if len(t_extra):
        Lf = gen_at(len(t) - 2, 1.0)
        out["extra"] = {}
        for te in t_extra:
            Re = expm(Lf * te) @ R
            a, b, cc, ls = readout(Re, T + te)
            out["extra"][float(te)] = dict(q0=a, q1=b, lost=ls, F=six_state(Re, T + te))
    return out


TINY = 1e-12


def event_history(cs, dev, r_enc, T, kernel, dipole=1e-10, phonon_rates=None, extra_knots=()):
    """Coefficients for one event under the consistent near-field rule: the field, Stark shifts, valley drive and potential
    come from EVERY carrier (point dot, nothing removed); carriers arriving within the encounter radius r_enc additionally
    trigger the capture / recombination / ionization hazards. Returns (history, cfg, V)."""

    def cfg_for(r):
        c = config(dev, r, T)
        c["device"]["transition_dipole_m"] = {"real": [dipole, 0, 0], "imag": [0, 0, 0]}
        return c

    cfg_f = cfg_for(TINY)
    cfg_h = cfg_for(r_enc)
    hf, _ = build_event_history(
        cs, cfg_f, kernel, phonon_rates=phonon_rates, extra_knots=extra_knots
    )  # field from all carriers
    hh, _ = build_event_history(cs, cfg_h, kernel, extra_knots=extra_knots)  # encounter hazards
    t = np.union1d(hf.t_s, hh.t_s)
    vals = np.column_stack(
        [np.interp(t, hf.t_s, hf.values[:, j]) for j in range(6)]
        + [np.interp(t, hh.t_s, hh.values[:, j]) for j in range(6, 12)]
    )
    hist = CoefficientHistory(t, vals, "linear", {"source": "master_equation.event_history"})
    h, geom = charge_histories(cs, cfg_f)
    V = potential(geom, h, t)
    return hist, cfg_f, V


def run(cs, dev, r_enc, T, kernel, phys=PHYS, t_extra=(), dipole=1e-10, phonon_rates=None, extra_knots=()):
    hist, cfg, V = event_history(cs, dev, r_enc, T, kernel, dipole, phonon_rates, extra_knots)
    return solve(hist, V, cfg, dev, phys, t_extra=t_extra), cfg, hist, V


# Reaction kernel per carrier arriving within the encounter radius (Appendix D):
# capture and recombination 1e-4 (single-resonance benchmark); impact ionization from the binary-encounter estimate over the
# simulated arrival spectrum (binding energy 8 meV), electrons / holes.
IONIZATION = {"SiMOS": (5e-3, 3e-3), "SiGe": (7e-4, 4e-4)}


def kernel_for(dev):
    ie, ih = IONIZATION[dev]
    return ConstantKernel(
        capture_e=[1e-4, 1e-4],
        recombination_h=[1e-4, 1e-4],
        ionization_e=[ie, ie],
        ionization_h=[ih, ih],
        binding_energies_eV=[8e-3, 7.7e-3],
    )


# Event geometry, device inputs, and the potential at the dot


def config(dev, r_dot, T=1e-5):
    if dev == "SiMOS":
        geom = dict(
            dot_xy_m=[0.0, 0.0],
            dot_depth_m=1.5e-9,
            face_z_m=0.175e-3,
            gate_plane_height_m=8e-9,
            relative_permittivity=11.7,
        )
        device = dict(
            valley_splitting_eV=0.3e-3,
            spin_frequencies_hz=[39.1e9, 39.1e9 - 120e6],
            reference_frequency_hz=39.1e9,
            electric_susceptibility_hz_per_V_m=[[0, 0, -4.5], [0, 0, 10.0]],
            transition_dipole_m={"real": [0.0, 0, 0], "imag": [0, 0, 0]},
        )
    else:
        geom = dict(
            dot_xy_m=[0.0, 0.0],
            dot_depth_m=0.0,
            face_z_m=0.175e-3,
            gate_plane_height_m=53e-9,
            relative_permittivity=11.7,
        )
        device = dict(
            valley_splitting_eV=1e-4,
            spin_frequencies_hz=[15e9, 15e9 - 10e6],
            reference_frequency_hz=15e9,
            electric_susceptibility_hz_per_V_m=[[561, 0, 0], [561, 0, 0]],
            transition_dipole_m={"real": [0.0, 0, 0], "imag": [0, 0, 0]},
        )
    return dict(
        window_s=T,
        geometry=geom,
        post_end={
            "device_face": "persist",
            "other_surface": "remove",
            "bulk_trap": "persist",
            "escaped": "remove",
            "other": "remove",
        },
        switch_time_s=1e-10,
        weights="mean_field",
        encounter=dict(radius_m=r_dot, pulse_width_s=1e-9, handover_time_s=3e-9),
        near_field=dict(min_distance_m=r_dot, policy="exclude_carrier"),
        refinement=dict(rtol=1e-3, atol_V_m=1e-2),
        device=device,
    )


def charge_histories(cs, cfg):
    """The charge histories used by assemble.build_event_history (truncation of encounter carriers, near-field exclusion)."""
    g = cfg["geometry"]
    dot = _dot(cfg)
    geom = ImagePlaneGeometry(dot, g["face_z_m"] + g["gate_plane_height_m"], g["relative_permittivity"])
    enc = select_encounters(cs, dot[:2], cfg["encounter"]["radius_m"])
    work = copy.copy(cs)
    probe = ChargeHistories(
        work, post_end=cfg["post_end"], switch_time_s=cfg["switch_time_s"], weights=cfg["weights"], rng=None
    )
    rmin = cfg["near_field"]["min_distance_m"]
    t_enter = probe.entry_time(dot, rmin) if len(cs) else np.zeros(0)
    trunc = np.where(enc, np.minimum(cs.ta_s, t_enter), np.inf) if len(cs) else None
    hist = ChargeHistories(
        work,
        post_end=cfg["post_end"],
        switch_time_s=cfg["switch_time_s"],
        weights=cfg["weights"],
        truncate_at_s=trunc,
        handover_time_s=cfg["encounter"]["handover_time_s"],
        rng=None,
    )
    close = (hist.closest_approach(dot) < rmin) & ~enc
    hist.qw = np.where(close, 0.0, hist.qw)
    return hist, geom


def potential(geom, hist, times):
    """Potential at the dot: charges at rest summed once with cumulative sums (as in ImagePlaneGeometry.field);
    only moving or ramping carriers evaluated per time."""
    times = np.asarray(times, float)
    out = np.zeros(len(times))
    c = 1 / (4 * np.pi * epsilon_0 * geom.eps)
    live = hist.qw != 0
    if hist.n == 0 or not np.any(live):
        return out
    a, b = hist.static_intervals()
    rest = live & (b > a)
    if np.any(rest):
        p = hist.vr[rest, 2]
        img = p.copy()
        img[:, 2] = 2 * geom.zp - p[:, 2]
        with np.errstate(divide="ignore"):
            F = hist.qw[rest] * (
                1 / np.maximum(np.linalg.norm(geom.dot - p, axis=1), 1e-10) - 1 / np.linalg.norm(geom.dot - img, axis=1)
            )
        oa, ob = np.argsort(a[rest]), np.argsort(b[rest])
        ca = np.r_[0.0, np.cumsum(F[oa])]
        cb = np.r_[0.0, np.cumsum(F[ob])]
        out += (
            ca[np.searchsorted(a[rest][oa], times, side="right")]
            - cb[np.searchsorted(b[rest][ob], times, side="right")]
        )
    end = hist.t_off + hist.s_off
    order = np.argsort(times)
    ts = times[order]
    chunk = 256
    for i in range(0, len(ts), chunk):
        sel = order[i : i + chunk]
        lo, hi = ts[i], ts[min(i + chunk, len(ts)) - 1]
        dyn = live & (((hist.t_on <= hi) & (a > lo)) | ((b <= hi) & (end > lo)))
        idx = np.nonzero(dyn)[0]
        if not len(idx):
            continue
        for j in range(0, len(idx), 2000):
            sub = idx[j : j + 2000]
            pos, amp = hist._state(times[sel], sub)
            in_rest = (times[sel][None, :] >= a[sub][:, None]) & (times[sel][None, :] < b[sub][:, None])
            w = hist.qw[sub][:, None] * np.where(in_rest, 0.0, amp)
            img = pos.copy()
            img[..., 2] = 2 * geom.zp - pos[..., 2]
            dr = np.linalg.norm(geom.dot - pos, axis=-1)
            di = np.linalg.norm(geom.dot - img, axis=-1)
            with np.errstate(divide="ignore", invalid="ignore"):
                out[sel] += np.nansum(
                    w * (1 / np.maximum(dr, 1e-10) - 1 / di), axis=0
                )  # same 0.1 nm floor as the field
    return out * c
