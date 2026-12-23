"""Reader, field, encounters, and fast solvers, checked on small synthetic files."""

import tempfile
import unittest
from pathlib import Path
import numpy as np
from scipy.constants import elementary_charge

from trapped_charge.full_model import (
    ChargeHistories,
    ConstantKernel,
    ImagePlaneGeometry,
    adaptive_field,
    baseline_result,
    build_event_history,
    decode_type_codes,
    load_events,
    per_incident_ensemble,
    run_event,
    select_encounters,
    HazardPulses,
)
from trapped_charge.full_model.carriers import CarrierSet
from trapped_charge.full_model.synthetic import write_synthetic_events
from trapped_charge.full_model.fields import image_plane_field
from trapped_charge.full_model.six_state import simulate

UID = (7 << 32) | 11
POST = {
    "device_face": "persist",
    "other_surface": "remove",
    "bulk_trap": "persist",
    "escaped": "remove",
    "other": "remove",
}


def config(**over):
    c = dict(
        window_s=1e-6,
        geometry=dict(
            dot_xy_m=[0, 0], dot_depth_m=10e-9, face_z_m=0.175e-3, gate_plane_height_m=20e-9, relative_permittivity=11.7
        ),
        post_end=dict(POST),
        switch_time_s=1e-10,
        weights="mean_field",
        encounter=dict(radius_m=100e-9, pulse_width_s=1e-9, handover_time_s=1e-9),
        near_field=dict(min_distance_m=100e-9, policy="error"),
        refinement=dict(rtol=1e-3, atol_V_m=1e-2),
        device=dict(
            valley_splitting_eV=1e-4,
            spin_frequencies_hz=[1e9, 1e9 + 2e4],
            reference_frequency_hz=1e9,
            electric_susceptibility_hz_per_V_m=[[20, 0, 10], [30, 0, 12]],
            transition_dipole_m={"real": [1e-12, 0, 0], "imag": [0, 0, 0]},
        ),
    )
    c.update(over)
    return c


def kernel(**over):
    k = dict(
        capture_e=[0.1, 0.05],
        recombination_h=[0.02, 0.01],
        ionization_e=[0.01, 0.0],
        ionization_h=[0, 0],
        binding_energies_eV=[1e-3, 0.9e-3],
    )
    k.update(over)
    return ConstantKernel(**k)


def one_carrier(r0, r1, t0, t1, *, q=-1, w=1.0, status=0, arrival=None, uid=1):
    has = arrival is not None
    ra, ta, ke, v = arrival if has else (np.zeros(3), 0.0, 0.0, np.zeros(3))
    return CarrierSet(
        9,
        0.0,
        np.array([uid]),
        np.array(["e" if q < 0 else "h"]),
        np.array([float(q)]),
        np.array([w]),
        np.array([r0], float),
        np.array([t0]),
        np.array([r1], float),
        np.array([t1]),
        np.array([status]),
        np.array([has]),
        np.array([ra], float),
        np.array([ta]),
        np.array([ke]),
        np.array([v], float),
        np.array([0 if has else -1]),
        {},
    )


class Reader(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.TemporaryDirectory()
        cls.cols = write_synthetic_events(Path(cls.dir.name) / "c.h5", layout="columns")
        cls.comp = write_synthetic_events(Path(cls.dir.name) / "k.h5", layout="compound")

    @classmethod
    def tearDownClass(cls):
        cls.dir.cleanup()

    def test_layouts_identical_and_units(self):
        _, a, _ = load_events(self.cols, face_z_mm=0.175)
        _, b, _ = load_events(self.comp, face_z_mm=0.175)
        for name in ("r0_m", "t0_s", "r1_m", "t1_s", "ra_m", "ta_s", "weight", "charge_e"):
            np.testing.assert_array_equal(getattr(a[UID], name), getattr(b[UID], name))
        cs = a[UID]
        self.assertAlmostEqual(cs.t0_s[0], 0.0)  # t0_ns = t_ref
        self.assertAlmostEqual(cs.r0_m[0, 0], 0.30e-3)  # mm -> m
        np.testing.assert_allclose(cs.ra_m[cs.has_arrival, 2], 0.175e-3)
        self.assertEqual(len(a), 2)  # carrier-free event row kept
        self.assertEqual(len(a[UID + 1]), 0)

    def test_type_codes(self):
        self.assertEqual(decode_type_codes({"0": "electron", "1": "hole"}), {0: "e", 1: "h"})
        self.assertEqual(decode_type_codes({"e": 3, "h": 4}), {3: "e", 4: "h"})
        self.assertEqual(decode_type_codes(["e-", "h+"]), {0: "e", 1: "h"})
        # exact strings stored in the simulation files
        self.assertEqual(decode_type_codes({"0": "electron (charge -1)", "1": "hole (charge +1)"}), {0: "e", 1: "h"})
        with self.assertRaises(ValueError):
            decode_type_codes(None)
        with self.assertRaises(ValueError):
            decode_type_codes({"0": "e", "1": "e"})

    def test_face_frame_check(self):
        with self.assertRaises(ValueError):
            load_events(self.cols, face_z_mm=0.0)


class Field(unittest.TestCase):
    def setUp(self):
        self.dot = np.array([0, 0, 0.175e-3 - 10e-9])
        self.geom = ImagePlaneGeometry(self.dot, 0.175e-3 + 20e-9, 11.7)

    def test_static_charge_matches_package_formula(self):
        r = np.array([3e-6, -2e-6, 0.175e-3 - 1e-6])
        cs = one_carrier(r, r, 0.0, 1e-9, w=7.0, status=2)
        h = ChargeHistories(cs, post_end=POST, switch_time_s=1e-12)
        E = self.geom.field(h, [5e-7])[0]
        ref = image_plane_field(
            self.dot, r[None, :], -elementary_charge, 11.7, plane_point_m=(0, 0, 0.175e-3 + 20e-9), weights=7.0
        )
        np.testing.assert_allclose(E, ref, rtol=1e-12)

    def test_pair_created_together_is_neutral_and_removal_is_continuous(self):
        r0, r1 = np.array([5e-6, 0, 0.17e-3]), np.array([8e-6, 0, 0.175e-3])
        e = one_carrier(r0, r1, 0.0, 1e-7, q=-1, status=0)
        hcs = one_carrier(r0, r0 + [0, 0, -1e-5], 0.0, 1e-7, q=+1, status=0, uid=2)
        both = CarrierSet(
            9,
            0.0,
            *[
                (
                    np.r_[getattr(e, f), getattr(hcs, f)]
                    if getattr(e, f).ndim == 1
                    else np.vstack([getattr(e, f), getattr(hcs, f)])
                )
                for f in (
                    "uid",
                    "species",
                    "charge_e",
                    "weight",
                    "r0_m",
                    "t0_s",
                    "r1_m",
                    "t1_s",
                    "status",
                    "has_arrival",
                    "ra_m",
                    "ta_s",
                    "ke_arrival_eV",
                    "v_arrival_mps",
                    "arrival_outcome",
                )
            ],
            {}
        )
        post = dict(POST, device_face="remove")
        h = ChargeHistories(both, post_end=post, switch_time_s=1e-9)
        E = self.geom.field(h, [0.0, 1e-10, 1e-7 + 0.5e-9, 1e-7 + 1e-9, 5e-7])
        self.assertTrue(np.allclose(E[0], 0) and np.allclose(E[-1], 0))
        self.assertTrue(0 < np.linalg.norm(E[2]) < np.linalg.norm(self.geom.field(h, [1e-7])[0]))

    def test_adaptive_grid_reproduces_field(self):
        cs = one_carrier([-50e-6, 0, 0.17e-3], [50e-6, 0, 0.17e-3], 0.0, 1e-6, status=2)
        h = ChargeHistories(cs, post_end=POST, switch_time_s=1e-10)
        grid, E, meta = adaptive_field(self.geom, h, 1e-6, rtol=1e-4, atol_V_m=1e-6)
        t = np.random.default_rng(1).uniform(0, 1e-6, 400)
        Ei = np.column_stack([np.interp(t, grid, E[:, j]) for j in range(3)])
        Ed = self.geom.field(h, t)
        self.assertLess(np.max(np.linalg.norm(Ei - Ed, axis=1)), 3e-4 * meta["max_abs_field_V_m"])

    def test_fast_field_equals_brute_force(self):
        with tempfile.TemporaryDirectory() as d:
            _, sets, _ = load_events(write_synthetic_events(Path(d) / "f.h5", n_pairs=60), face_z_mm=0.175)
        cs = sets[UID]
        trunc = np.where(np.arange(len(cs)) % 7 == 0, cs.t1_s - 2e-9, np.inf)
        for post in (POST, dict(POST, device_face={"residence_s": 3e-8}), dict(POST, device_face="remove")):
            h = ChargeHistories(cs, post_end=post, switch_time_s=5e-10, truncate_at_s=trunc, handover_time_s=1e-9)
            t = np.sort(np.r_[np.random.default_rng(2).uniform(0, 1e-6, 300), h.knots(1e-6)[:200]])
            pos, amp = h._state(t)
            brute = self.geom._kernel(pos, h.qw[:, None] * amp)
            np.testing.assert_allclose(self.geom.field(h, t), brute, rtol=1e-9, atol=1e-9 * np.abs(brute).max())

    def test_post_end_policies(self):
        cs = one_carrier([0, 0, 0.17e-3], [20e-6, 0, 0.175e-3], 0.0, 1e-7, status=0)
        Ep = self.geom.field(ChargeHistories(cs, post_end=POST, switch_time_s=1e-10), [5e-7])
        Er = self.geom.field(
            ChargeHistories(cs, post_end=dict(POST, device_face="remove"), switch_time_s=1e-10), [5e-7]
        )
        Es = self.geom.field(
            ChargeHistories(cs, post_end=dict(POST, device_face={"residence_s": 1e-6}), switch_time_s=1e-10), [5e-7]
        )
        self.assertGreater(np.linalg.norm(Ep), 0)
        np.testing.assert_allclose(Er, 0)
        np.testing.assert_allclose(Es, Ep)
        with self.assertRaises(ValueError):
            ChargeHistories(cs, post_end=dict(POST, device_face={"exponential_residence_s": 1e-6}), switch_time_s=1e-10)
        with self.assertRaises(ValueError):
            ChargeHistories(cs, post_end={"device_face": "persist"}, switch_time_s=1e-10)
        with self.assertRaises(ValueError):
            ChargeHistories(
                one_carrier([0, 0, 0], [0, 0, 0], 0, 1, w=20),
                post_end=POST,
                switch_time_s=1e-10,
                weights="require_unit",
            )


class Encounters(unittest.TestCase):
    def arriving(self, xy, *, w=1.0, ke=2e-3, vz=1e5, t1=3e-7):
        ra = np.array([xy[0], xy[1], 0.175e-3])
        return one_carrier([xy[0] + 30e-6, xy[1], 0.1e-3], ra, 0.0, t1, w=w, arrival=(ra, t1, ke, np.array([0, 0, vz])))

    def test_selection(self):
        self.assertTrue(select_encounters(self.arriving([50e-9, 0]), [0, 0], 100e-9)[0])
        self.assertFalse(select_encounters(self.arriving([150e-9, 0]), [0, 0], 100e-9)[0])
        self.assertFalse(select_encounters(self.arriving([0, 0], vz=-1e5), [0, 0], 100e-9)[0])

    def test_exact_survival_with_weight(self):
        cs = self.arriving([0, 0], w=20.0)
        k = kernel()
        cfg = config(
            device=dict(
                config()["device"],
                transition_dipole_m={"real": [0, 0, 0], "imag": [0, 0, 0]},
                electric_susceptibility_hz_per_V_m=[[0, 0, 0], [0, 0, 0]],
            )
        )
        r, led = run_event(cs, cfg, k, t_eval=np.linspace(0, 1e-6, 5))
        o = r.observables()
        P = 0.1 + 0.01
        self.assertAlmostEqual(o["S_N"][-1], (1 - P) ** 20, places=9)
        self.assertAlmostEqual(o["P_c"][-1] / o["P_I"][-1], 10.0, places=6)
        self.assertEqual(led["n_encounters_in_window"], 1)
        self.assertEqual(r.diagnostics["method"], "scalar")

    def test_threshold_and_range(self):
        k = kernel(kinetic_range_eV=[1e-5, 5e-3])
        p = k(np.array(["e", "e", "h"]), np.array([0.5e-3, 0.95e-3, 2e-3]), np.zeros((3, 3)))
        np.testing.assert_allclose(p[0, 2], [0, 0])
        np.testing.assert_allclose(p[1, 2], [0, 0.0])
        np.testing.assert_allclose(p[2, 0], [0, 0])
        np.testing.assert_allclose(p[2, 1], [0.02, 0.01])
        with self.assertRaises(ValueError):
            k(np.array(["e"]), np.array([1e-2]), np.zeros((1, 3)))

    def test_pulse_integral(self):
        hp = HazardPulses(np.ones((1, 3, 2)) * 0.3, [1e-7], 2e-9)
        t = np.sort(np.r_[np.linspace(0, 2e-7, 101), hp.knots()])
        np.testing.assert_allclose(np.trapezoid(hp(t), t, axis=0), 0.3, rtol=1e-12)

    def test_encounter_field_handed_over_before_near_zone(self):
        cs = self.arriving([0, 0], w=20.0, t1=3e-7)
        h, led = build_event_history(cs, config(), kernel())
        # without hand-over this carrier would reach 10 nm from the dot (~1e7 V/m)
        # bound: 20 e at the 100 nm hand-over radius, unscreened, is 2.5e5 V/m
        self.assertLess(led["field_grid"]["max_abs_field_V_m"], 2.6e5)

    def test_near_field_policies(self):
        cs = one_carrier([20e-9, 0, 0.1749e-3], [20e-9, 0, 0.1e-3], 0.0, 3e-7, status=1)
        with self.assertRaises(ValueError):
            build_event_history(cs, config(), kernel())
        _, led = build_event_history(
            cs, config(near_field=dict(min_distance_m=100e-9, policy="exclude_carrier")), kernel()
        )
        self.assertEqual(led["near_field"]["n_excluded"], 1)


class Ensemble(unittest.TestCase):
    def test_per_incident_weighting(self):
        cfg = config()
        t = np.linspace(0, 1e-6, 5)
        cs = Encounters().arriving([0, 0], w=5.0)
        r, _ = run_event(cs, cfg, kernel(), t_eval=t)
        b = baseline_result(cfg, t_eval=t)
        ens = per_incident_ensemble([r], 100, b)
        expected = (r.observables()["S_N"][-1] + 99 * b.observables()["S_N"][-1]) / 100
        self.assertAlmostEqual(ens.observables()["S_N"][-1], expected, places=12)
        with self.assertRaises(ValueError):
            per_incident_ensemble([r, r], 1, b)


class SteppedFieldArtefact(unittest.TestCase):
    def test_linear_history_insensitive_to_grid(self):
        """Charge-path histories are linear; the valley response does not depend on grid density."""
        cs = one_carrier([-2e-6, 0, 0.1748e-3], [2e-6, 0, 0.1748e-3], 0.0, 1e-6, status=2, w=50.0)
        dev = dict(config()["device"], transition_dipole_m={"real": [1e-10, 0, 0], "imag": [0, 0, 0]})
        out = []
        for rtol in (1e-2, 1e-5):
            r, led = run_event(
                cs, config(device=dev, refinement=dict(rtol=rtol, atol_V_m=1e-6)), kernel(), t_eval=[0, 1e-6]
            )
            self.assertEqual(r.diagnostics["method"], "adiabatic_transport")
            out.append(r.observables()["p1"][-1])
        self.assertGreater(out[0], 0)
        self.assertAlmostEqual(out[0] / out[1], 1.0, places=3)


class AdiabaticTransport(unittest.TestCase):
    def test_matches_exact_fixed_basis_solver(self):
        from scipy.constants import e, hbar
        from trapped_charge.full_model.six_state import CoefficientHistory, dressed_readout
        from trapped_charge.full_model.adiabatic import simulate_adiabatic

        gap_eV = 1e-4
        om = gap_eV * e / hbar
        t = np.linspace(0, 4e-9, 41)
        z = 0.05 * om * np.clip(t / 2e-9, 0, 1)
        v = np.zeros((len(t), 12))
        v[:, 0] = 2e6
        v[:, 1] = 2e6 + 2 * np.pi * 3e6
        v[:, 2] = z
        v[:, 4], v[:, 5], v[:, 6] = 1e7, 2e7, 3e7
        h = CoefficientHistory(t, v, "linear")
        ra = simulate_adiabatic(h, gap_eV, t_eval=t, nonadiabatic_tolerance=1e-3)
        rf = simulate(h, gap_eV, t_eval=t, method="full", rtol=1e-9, atol=1e-12, max_steps=10**6)
        w = dressed_readout(gap_eV, nu0_rad_s=v[-1, 0], nu1_rad_s=v[-1, 1], zeta_rad_s=z[-1])
        oa, of = ra.observables(w), rf.observables(w)
        bound = ra.diagnostics["C1_nonadiabatic_probability_bound"]
        for k in ("S_N", "P_c", "P_Q", "F_Q"):
            self.assertLess(abs(oa[k][-1] - of[k][-1]), 2 * bound)
        self.assertLess(abs(oa["y_Q"][-1] - of["y_Q"][-1]), 2 * bound)

    def test_zero_mixing_equals_core(self):
        from trapped_charge.full_model.six_state import constant_history
        from trapped_charge.full_model.adiabatic import simulate_adiabatic

        g = np.zeros((3, 2))
        g[:, 0] = [1e5, 2e5, 3e5]
        g[:, 1] = [2e5, 1e5, 0]
        h = constant_history(1e-6, nu_rad_s=(1e6, 3e6), u_s_inv=2e5, d_s_inv=4e5, gamma_s_inv=g)
        h = type(h)(h.t_s, h.values, "linear")
        a = simulate_adiabatic(h, 1e-4, t_eval=[0, 5e-7, 1e-6])
        b = simulate(h, 1e-4, t_eval=[0, 5e-7, 1e-6])
        np.testing.assert_allclose(a.B, b.B, atol=1e-12)
        np.testing.assert_allclose(a.loss_plus, b.loss_plus, atol=1e-12)

    def test_bound_rejects_sudden_switching(self):
        from trapped_charge.full_model.six_state import CoefficientHistory, NumericalError
        from trapped_charge.full_model.adiabatic import simulate_adiabatic

        v = np.zeros((3, 12))
        v[1:, 2] = 1e10
        with self.assertRaises(NumericalError):
            simulate_adiabatic(CoefficientHistory([0, 1e-13, 1e-9], v, "linear"), 1e-4)


class HybridSolver(unittest.TestCase):
    def handover_history(self):
        from scipy.constants import e, hbar
        from trapped_charge.full_model.six_state import CoefficientHistory

        om = 1e-4 * e / hbar
        s, t1 = 1e-10, 6e-9
        tt = np.r_[np.linspace(0, t1 - s, 60), t1, 8e-9]
        z = np.where(tt <= t1 - s, 0.016 * om * (1 / (1 + (t1 - s - tt) / 1e-9)) ** 2, 0.0)
        z[0] = 0.0
        v = np.zeros((len(tt), 12))
        v[:, 2] = z
        v[:, 1] = 2 * np.pi * 3e6
        v[:, 4] = 1e6
        v[:, 7] = 2e6
        return CoefficientHistory(tt, v, "linear")

    def test_hybrid_matches_exact_where_adiabatic_fails(self):
        from trapped_charge.full_model.adiabatic import simulate_adiabatic, simulate_hybrid

        h = self.handover_history()
        rf = simulate(h, 1e-4, t_eval=[0, 8e-9], method="full", rtol=1e-11, atol=1e-14, max_steps=10**6)
        rh = simulate_hybrid(h, 1e-4, t_eval=[0, 8e-9], nonadiabatic_tolerance=1e-8, max_exact_total_s=1)
        ra = simulate_adiabatic(h, 1e-4, t_eval=[0, 8e-9], nonadiabatic_tolerance=1)
        of, oh, oa = rf.observables(), rh.observables(), ra.observables()
        self.assertGreater(abs(oa["F_Q"][-1] - of["F_Q"][-1]), 1e-6)  # adiabatic misses ~5e-6
        for k in ("F_Q", "p1", "S_N", "P_c"):
            self.assertLess(abs(oh[k][-1] - of[k][-1]), 1e-8)
        self.assertLess(abs(oh["y_Q"][-1] - of["y_Q"][-1]), 1e-8)

    def test_windows_stay_short_in_long_history(self):
        from scipy.constants import e, hbar
        from trapped_charge.full_model.six_state import CoefficientHistory
        from trapped_charge.full_model.adiabatic import simulate_hybrid

        om = 1e-4 * e / hbar
        tt = np.r_[np.linspace(0, 5e-7, 200), 5e-7 + 1e-10, np.linspace(5.1e-7, 1e-6, 100)]
        z = 1e-3 * om * np.sin(np.pi * tt / 1e-6)
        z[tt > 5e-7] *= 0.2  # one abrupt drop
        v = np.zeros((len(tt), 12))
        v[:, 2] = z
        r = simulate_hybrid(CoefficientHistory(tt, v, "linear"), 1e-4, t_eval=[0, 1e-6], nonadiabatic_tolerance=1e-8)
        d = r.diagnostics
        self.assertEqual(d["method"], "hybrid")
        self.assertLess(d["exact_time_s"], 2e-8)
        self.assertLessEqual(d["C1_residual_estimate"], 1e-8)

    def test_zero_mixing_hybrid_equals_core(self):
        from trapped_charge.full_model.six_state import constant_history
        from trapped_charge.full_model.adiabatic import simulate_hybrid

        h = constant_history(1e-6, nu_rad_s=(1e6, 3e6), u_s_inv=2e5, d_s_inv=4e5)
        h = type(h)(h.t_s, h.values, "linear")
        a = simulate_hybrid(h, 1e-4, t_eval=[0, 1e-6])
        b = simulate(h, 1e-4, t_eval=[0, 1e-6])
        np.testing.assert_allclose(a.B, b.B, atol=1e-12)
