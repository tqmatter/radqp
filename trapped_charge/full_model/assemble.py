"""One gamma event: from carriers to the coefficients of the master equation, and averages over events.

Every approximation is recorded in the ledger returned with the result.
"""

from __future__ import annotations

import copy
import numpy as np

from .six_state import CoefficientHistory, ChannelResult, ensemble_average, simulate
from .fields import field_to_drives
from .adiabatic import nonadiabatic_estimate, simulate_adiabatic, simulate_hybrid
from .encounters import HazardPulses, encounter_exposures, select_encounters
from .histories import STATUS_NAMES, ChargeHistories, ImagePlaneGeometry, adaptive_field

_LAMBDA = ("Lambda_c0", "Lambda_c1", "Lambda_h0", "Lambda_h1", "Lambda_I0", "Lambda_I1")
REQUIRED = {
    "window_s",
    "geometry",
    "post_end",
    "switch_time_s",
    "weights",
    "encounter",
    "near_field",
    "refinement",
    "device",
}
GEOMETRY_KEYS = {"dot_xy_m", "dot_depth_m", "face_z_m", "gate_plane_height_m", "relative_permittivity"}
DEVICE_KEYS = {
    "valley_splitting_eV",
    "spin_frequencies_hz",
    "reference_frequency_hz",
    "electric_susceptibility_hz_per_V_m",
    "transition_dipole_m",
}


def validate_charge_config(cfg):
    missing = REQUIRED - set(cfg)
    if missing:
        raise ValueError(f"charge-path config missing {sorted(missing)} (no physical defaults are supplied)")
    if set(cfg["geometry"]) != GEOMETRY_KEYS:
        raise ValueError(f"geometry needs exactly {sorted(GEOMETRY_KEYS)}")
    if not DEVICE_KEYS <= set(cfg["device"]):
        raise ValueError(f"device needs {sorted(DEVICE_KEYS)}")
    g = cfg["geometry"]
    if g["dot_depth_m"] < 0 or g["gate_plane_height_m"] <= 0:
        raise ValueError("dot_depth_m >= 0 below the face and gate_plane_height_m > 0 above it")
    if set(cfg["encounter"]) != {"radius_m", "pulse_width_s", "handover_time_s"}:
        raise ValueError(
            "encounter needs radius_m, pulse_width_s and handover_time_s (the kernel object is passed separately)"
        )
    if set(cfg["near_field"]) != {"min_distance_m", "policy"} or cfg["near_field"]["policy"] not in (
        "error",
        "exclude_carrier",
    ):
        raise ValueError("near_field needs min_distance_m and policy 'error' | 'exclude_carrier'")
    if cfg["window_s"] <= 0:
        raise ValueError("window_s must be positive")
    return cfg


def _dot(cfg):
    g = cfg["geometry"]
    return np.array([g["dot_xy_m"][0], g["dot_xy_m"][1], g["face_z_m"] - g["dot_depth_m"]])


def build_event_history(cs, cfg, kernel, *, rng=None, phonon_rates=None, extra_knots=()):
    """Return (CoefficientHistory with linear interpolation, ledger dict)."""
    validate_charge_config(cfg)
    T = float(cfg["window_s"])
    g, dev = cfg["geometry"], cfg["device"]
    dot = _dot(cfg)
    geom = ImagePlaneGeometry(dot, g["face_z_m"] + g["gate_plane_height_m"], g["relative_permittivity"])
    enc = select_encounters(cs, dot[:2], cfg["encounter"]["radius_m"])
    in_window = enc & (cs.ta_s <= T) if len(cs) else enc
    if np.any(in_window & (cs.ta_s + cfg["encounter"]["pulse_width_s"] > T)):
        raise ValueError("an encounter pulse would extend past window_s; lengthen the window or shorten pulse_width_s")
    work = copy.copy(cs)
    excluded = np.zeros(len(cs), bool)
    # Encounter carriers hand over to the reaction channel when they first enter the
    # near-field sphere around the dot, and at the latest at their surface arrival.
    probe = ChargeHistories(
        work,
        post_end=cfg["post_end"],
        switch_time_s=cfg["switch_time_s"],
        weights=cfg["weights"],
        rng=None if rng is None else np.random.default_rng(0),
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
        rng=rng,
    )
    dmin = hist.closest_approach(dot)
    close = (dmin < cfg["near_field"]["min_distance_m"]) & ~enc
    if np.any(close):
        if cfg["near_field"]["policy"] == "error":
            raise ValueError(
                f"{int(close.sum())} non-encounter carriers pass within {cfg['near_field']['min_distance_m']} m "
                "of the dot; enlarge the encounter radius or use policy 'exclude_carrier'"
            )
        excluded = close
        hist.qw = np.where(excluded, 0.0, hist.qw)
    lam, ta = encounter_exposures(cs, in_window, kernel)
    pulses = HazardPulses(lam, ta, cfg["encounter"]["pulse_width_s"])
    ref = cfg["refinement"]
    grid, E, fmeta = adaptive_field(
        geom,
        hist,
        T,
        extra_knots=np.r_[pulses.knots(), np.asarray(extra_knots, float)],
        rtol=ref["rtol"],
        atol_V_m=ref["atol_V_m"],
        max_interval_s=ref.get("max_interval_s"),
        max_points=ref.get("max_points", 200_000),
    )
    dip = dev["transition_dipole_m"]
    drives = field_to_drives(
        E,
        dev["electric_susceptibility_hz_per_V_m"],
        np.asarray(dip["real"]) + 1j * np.asarray(dip["imag"]),
        dev["spin_frequencies_hz"],
        dev["reference_frequency_hz"],
    )
    if phonon_rates is None:
        ud = np.zeros((len(grid), 2))
        phonon_note = "not included"
    else:
        ud = np.asarray(phonon_rates(grid), float)
        phonon_note = phonon_rates.describe() if hasattr(phonon_rates, "describe") else "user-supplied u(t), d(t)"
        if ud.shape != (len(grid), 2) or np.any(ud < 0):
            raise ValueError("phonon_rates(t) must return nonnegative (n, 2) [u, d]")
    gamma = pulses(grid)
    values = np.column_stack(
        [drives["nu0_rad_s"], drives["nu1_rad_s"], drives["zeta_re_rad_s"], drives["zeta_im_rad_s"], ud, gamma]
    )
    hist_obj = CoefficientHistory(
        grid, values, "linear", {"source": "assemble.build_event_history", "event_uid": int(cs.event_uid)}
    )
    w = cs.weight if len(cs) else np.zeros(0)
    ledger = {
        "event_uid": int(cs.event_uid),
        "window_s": T,
        "n_carriers": len(cs),
        "n_by_status": {name: int(np.sum(cs.status == k)) for k, name in enumerate(STATUS_NAMES)},
        "A1_straight_line_bridge": "linear between creation, interior first incidence and end vertices",
        "A2_post_end": cfg["post_end"],
        "A2_stochastic_realization": bool(hist.stochastic),
        "A3_switch_time_s": cfg["switch_time_s"],
        "A4_weights": cfg["weights"],
        "A4_max_weight": float(w.max()) if len(w) else 0.0,
        "A4_phase_variance_factor_bound": float(w.max()) if len(w) else 1.0,
        "A5_electrostatics": {"model": "grounded plane, homogeneous dielectric", **{k: g[k] for k in sorted(g)}},
        "B1_encounter_radius_m": cfg["encounter"]["radius_m"],
        "A6_handover_time_s": cfg["encounter"]["handover_time_s"],
        "B5_pulse_width_s": cfg["encounter"]["pulse_width_s"],
        "B2_kernel": kernel.describe() if hasattr(kernel, "describe") else repr(kernel),
        "n_encounters_in_window": int(in_window.sum()),
        "encounter_weight_sum": float(w[in_window].sum()) if len(w) else 0.0,
        "integrated_exposure_dimensionless": (
            dict(zip(_LAMBDA, lam.reshape(-1, 6).sum(axis=0).tolist())) if len(lam) else dict.fromkeys(_LAMBDA, 0.0)
        ),
        "near_field": {
            **cfg["near_field"],
            "n_excluded": int(excluded.sum()),
            "excluded_weight": float(w[excluded].sum()) if len(w) else 0.0,
            "closest_non_encounter_m": float(np.min(dmin[~enc])) if np.any(~enc) else None,
        },
        "phonons": phonon_note,
        "field_grid": fmeta,
        "carrier_provenance": cs.provenance,
    }
    return hist_obj, ledger


def run_event(cs, cfg, kernel, *, t_eval, rng=None, phonon_rates=None, solver_options=None, extra_knots=()):
    """Solve one event. zeta == 0: exact solver. zeta != 0: adiabatic transport (approximation C1).

    solver_options: six_state.simulate options, plus ``nonadiabatic_tolerance``
    (default 1e-6) for the adiabatic route.
    """
    history, ledger = build_event_history(cs, cfg, kernel, rng=rng, phonon_rates=phonon_rates, extra_knots=extra_knots)
    opts = dict(solver_options or {})
    tol = opts.pop("nonadiabatic_tolerance", 1e-6)
    gap_eV = cfg["device"]["valley_splitting_eV"]
    if np.all(history.values[:, 2:4] == 0):
        result = simulate(history, gap_eV, t_eval=t_eval, **opts)
        ledger["C1_valley_mixing"] = "zeta = 0: exact fixed-basis solver, no adiabatic approximation"
    else:
        from scipy.constants import elementary_charge, hbar

        est = nonadiabatic_estimate(history, gap_eV * elementary_charge / hbar)
        if est <= tol:
            result = simulate_adiabatic(
                history,
                gap_eV,
                t_eval=t_eval,
                nonadiabatic_tolerance=tol,
                max_step_s=opts.get("max_step_s"),
                validation_tolerance=opts.get("validation_tolerance", 1e-8),
            )
            ledger["C1_valley_mixing"] = {
                "method": "adiabatic transport",
                "nonadiabatic_probability_estimate": result.diagnostics["C1_nonadiabatic_probability_estimate"],
                "nonadiabatic_probability_bound": result.diagnostics["C1_nonadiabatic_probability_bound"],
                "tolerance": tol,
            }
        else:
            # Fast changes present: exact fixed-basis windows around them (hybrid solver).
            result = simulate_hybrid(
                history,
                gap_eV,
                t_eval=t_eval,
                nonadiabatic_tolerance=tol,
                max_exact_total_s=opts.get("max_exact_total_s", 2e-6),
                validation_tolerance=opts.get("validation_tolerance", 1e-8),
            )
            d = result.diagnostics
            ledger["C1_valley_mixing"] = {
                "method": "hybrid (exact windows + adiabatic transport)",
                "nonadiabatic_probability_estimate": d["C1_estimate_without_windows"],
                "residual_estimate": d["C1_residual_estimate"],
                "n_windows": d["n_windows"],
                "exact_time_s": d["exact_time_s"],
                "exact_steps": d["exact_steps"],
                "tolerance": tol,
            }
    result.metadata["ledger"] = ledger
    return result, ledger


def baseline_result(cfg, *, t_eval, solver_options=None):
    """Channel for a primary with no carriers: baseline detuning only."""
    dev = cfg["device"]
    nu = 2 * np.pi * (np.asarray(dev["spin_frequencies_hz"], float) - dev["reference_frequency_hz"])
    row = np.r_[nu, 0, 0, np.zeros(8)]
    h = CoefficientHistory([0.0, cfg["window_s"]], np.tile(row, (2, 1)), "linear", {"source": "baseline"})
    return simulate(h, dev["valley_splitting_eV"], t_eval=t_eval, **(solver_options or {}))


def per_incident_ensemble(event_results, n_incident, baseline: ChannelResult, *, event_weights=None):
    """Average per INCIDENT primary: quiet primaries and carrier-free events enter as the baseline channel.

    ``event_results`` are channels of distinct simulated events (each one
    realization; for stochastic policies pass realizations with
    ``event_weights`` summing to one per event). ``n_incident`` counts every
    simulated primary, including those with no B_events row.
    """
    results = list(event_results)
    w = np.ones(len(results)) if event_weights is None else np.asarray(event_weights, float)
    n_events = float(w.sum())
    if n_incident < n_events:
        raise ValueError("n_incident is smaller than the number of simulated events")
    weights = np.r_[w, n_incident - n_events]
    return ensemble_average(results + [baseline], weights)
