"""From recorded carrier positions to the time-dependent field at the dot.

Approximations, labeled as in the ledger that ``assemble.build_event_history`` returns:

A1  Carriers move in straight lines between creation, first arrival at the device face, and end point.
A2  What happens to a carrier after it stops (stay, disappear, or stay for a time) is an input, with no default.
A3  Charges are switched on and off by a linear ramp over ``switch_time_s``. A sudden step would create spurious valley
    excitation.
A4  A simulated carrier of weight w is a point charge w*q. This gives the mean field. ``weights='require_unit'`` refuses
    weighted input.
A5  Electrostatics: one grounded plane in a homogeneous dielectric.
A6  A carrier that arrives within the encounter radius hands its field over to the reaction channels: its charge ramps
    to zero over ``handover_time_s``.
"""

from __future__ import annotations

import numpy as np
from scipy.constants import elementary_charge, epsilon_0

STATUS_NAMES = ("device_face", "other_surface", "bulk_trap", "escaped", "other")


def _off_times(cs, post_end, rng):
    """Time at which each carrier's charge starts to switch off (inf = persists)."""
    if set(post_end) != set(STATUS_NAMES):
        raise ValueError(f"post_end must specify every status class {STATUS_NAMES}; got {sorted(post_end)}")
    off = np.full(len(cs), np.inf)
    stochastic = False
    for code, name in enumerate(STATUS_NAMES):
        sel = cs.status == code
        if not np.any(sel):
            continue
        rule = post_end[name]
        if rule == "remove":
            off[sel] = cs.t1_s[sel]
        elif rule == "persist":
            off[sel] = np.inf
        elif isinstance(rule, dict) and set(rule) == {"residence_s"} and rule["residence_s"] > 0:
            off[sel] = cs.t1_s[sel] + float(rule["residence_s"])
        elif (
            isinstance(rule, dict) and set(rule) == {"exponential_residence_s"} and rule["exponential_residence_s"] > 0
        ):
            if rng is None:
                raise ValueError(
                    "exponential residence needs an explicit random generator (one stochastic realization)"
                )
            off[sel] = cs.t1_s[sel] + rng.exponential(float(rule["exponential_residence_s"]), int(sel.sum()))
            stochastic = True
        else:
            raise ValueError(
                f"post_end[{name!r}] must be 'remove', 'persist', {{'residence_s': x}} or {{'exponential_residence_s': x}}"
            )
    return off, stochastic


class ChargeHistories:
    """Vectorized piecewise-linear point charges with linear on/off ramps."""

    def __init__(
        self, cs, *, post_end, switch_time_s, weights="mean_field", truncate_at_s=None, handover_time_s=None, rng=None
    ):
        if not np.isfinite(switch_time_s) or switch_time_s <= 0:
            raise ValueError("switch_time_s must be positive (it is a declared approximation, A3)")
        if weights not in ("mean_field", "require_unit"):
            raise ValueError("weights must be 'mean_field' or 'require_unit'")
        if weights == "require_unit" and len(cs) and not np.allclose(cs.weight, 1.0):
            raise ValueError("weights='require_unit' but this event has weighted (downsampled) carriers")
        self.s = float(switch_time_s)
        n = len(cs)
        # Vertices: creation, optional strictly-interior first incidence, end. Pad to 3.
        interior = cs.has_arrival & (cs.ta_s > cs.t0_s) & (cs.ta_s < cs.t1_s)
        self.vt = np.column_stack([cs.t0_s, np.where(interior, cs.ta_s, cs.t1_s), cs.t1_s])
        self.vr = np.stack([cs.r0_m, np.where(interior[:, None], cs.ra_m, cs.r1_m), cs.r1_m], axis=1)
        off, self.stochastic = _off_times(cs, post_end, rng)
        self.s_off = np.full(n, self.s)
        if truncate_at_s is not None:
            # Encounter carriers: the charge is fully OFF at the hand-over time, so the
            # ramp never carries it inside the near-field sphere. The hand-over ramp has
            # its own duration (approximation A6): it must be slow on the valley scale,
            # otherwise the convention itself excites the valley.
            sh = self.s if handover_time_s is None else float(handover_time_s)
            if not np.isfinite(sh) or sh <= 0:
                raise ValueError("handover_time_s must be positive")
            tr = np.asarray(truncate_at_s, float)
            enc = np.isfinite(tr)
            start = np.maximum(tr - sh, cs.t0_s)
            take = enc & (start < off)
            off = np.where(take, start, off)
            with np.errstate(invalid="ignore"):
                self.s_off = np.where(take, np.maximum(np.where(enc, tr - start, 0.0), 1e-18), self.s_off)
        self.t_on = cs.t0_s.copy()
        self.t_off = off
        self.qw = cs.charge_e * elementary_charge * cs.weight
        self.n = n
        self.max_weight = float(cs.weight.max()) if n else 0.0

    def knots(self, t_end):
        k = [self.vt.ravel(), self.t_on + self.s, self.t_off, self.t_off + self.s_off]
        k = np.concatenate([x[np.isfinite(x)] for x in k])
        return k[(k >= 0) & (k <= t_end)]

    def _state(self, t, idx=None):
        """Positions (n, m, 3) and amplitudes (n, m) at times t (m,), optionally for a carrier subset."""
        sl = slice(None) if idx is None else idx
        vt, vr = self.vt[sl][:, :, None], self.vr[sl]
        t_on, t_off, s_off = self.t_on[sl], self.t_off[sl], self.s_off[sl]
        t = np.asarray(t, float)[None, :]
        pos = np.empty((len(vr), t.shape[1], 3))
        seg2 = t >= vt[:, 1]
        a0 = np.where(seg2, vt[:, 1], vt[:, 0])
        a1 = np.where(seg2, vt[:, 2], vt[:, 1])
        span = a1 - a0
        u = np.where(span > 0, np.clip((t - a0) / np.where(span > 0, span, 1.0), 0, 1), 1.0)
        for j in range(3):
            p0 = np.where(seg2, vr[:, 1, j][:, None], vr[:, 0, j][:, None])
            p1 = np.where(seg2, vr[:, 2, j][:, None], vr[:, 1, j][:, None])
            pos[:, :, j] = p0 + u * (p1 - p0)
        on = np.clip((t - t_on[:, None]) / self.s, 0, 1)
        with np.errstate(invalid="ignore"):
            off = np.where(np.isfinite(t_off)[:, None], np.clip(1 - (t - t_off[:, None]) / s_off[:, None], 0, 1), 1.0)
        return pos, on * off

    def static_intervals(self):
        """[a, b): carrier at rest at its end point with full charge (after motion and on-ramp, before off-ramp)."""
        a = np.maximum(self.vt[:, 2], self.t_on + self.s)
        b = self.t_off
        return a, np.where(b > a, b, a)

    def entry_time(self, dot, radius):
        """First time each bridged path enters the sphere |r - dot| < radius (inf if never)."""
        t_in = np.full(self.n, np.inf)
        for a, b in ((1, 2), (0, 1)):  # later segment first; earlier overwrites
            p0, p1 = self.vr[:, a], self.vr[:, b]
            t0, t1 = self.vt[:, a], self.vt[:, b]
            d = p1 - p0
            f = p0 - dot
            A = np.einsum("ij,ij->i", d, d)
            B = 2 * np.einsum("ij,ij->i", f, d)
            C = np.einsum("ij,ij->i", f, f) - radius**2
            inside0 = C < 0
            disc = B * B - 4 * A * C
            with np.errstate(invalid="ignore", divide="ignore"):
                u = np.where(A > 0, (-B - np.sqrt(np.maximum(disc, 0))) / (2 * np.where(A > 0, A, 1)), np.inf)
            hit = inside0 | ((disc >= 0) & (u >= 0) & (u <= 1) & (A > 0))
            tu = np.where(inside0, t0, t0 + np.clip(u, 0, 1) * (t1 - t0))
            t_in = np.where(hit, tu, t_in)
        return t_in

    def closest_approach(self, dot):
        """Minimum distance of each carrier's bridged path (while its charge is on) to the dot."""
        d = np.full(self.n, np.inf)
        for a, b in ((0, 1), (1, 2)):
            p0, p1 = self.vr[:, a], self.vr[:, b]
            live = self.vt[:, a] < self.t_off + self.s_off
            delta = p1 - p0
            dd = np.einsum("ij,ij->i", delta, delta)
            f = np.clip(np.einsum("ij,ij->i", dot - p0, delta) / np.where(dd > 0, dd, 1), 0, 1)
            dist = np.linalg.norm(dot - (p0 + f[:, None] * delta), axis=1)
            d = np.where(live, np.minimum(d, dist), d)
        return d


class ImagePlaneGeometry:
    """Dot below an infinite grounded plane z = z_plane (slab frame, metres)."""

    def __init__(self, dot_m, z_plane_m, relative_permittivity):
        self.dot = np.asarray(dot_m, float)
        self.zp = float(z_plane_m)
        self.eps = float(relative_permittivity)
        if self.dot.shape != (3,) or not self.dot[2] < self.zp or self.eps <= 0:
            raise ValueError("dot must be a 3-vector strictly below the gate plane; permittivity > 0")

    def _kernel(self, pos, w):
        """Field at the dot from charges w at pos (..., 3), summed over axis 0."""
        img = pos.copy()
        img[..., 2] = 2 * self.zp - pos[..., 2]
        dr = self.dot - pos
        di = self.dot - img
        r3 = (
            np.maximum(np.einsum("...j,...j->...", dr, dr), 1e-10**2) ** 1.5
        )  # floor at 0.1 nm: a charge on the dot gives a large finite field (saturated regime)
        ri3 = np.einsum("...j,...j->...", di, di) ** 1.5
        with np.errstate(divide="ignore", invalid="ignore"):
            contrib = w[..., None] * (dr / r3[..., None] - di / ri3[..., None])
        return contrib.sum(axis=0) / (4 * np.pi * epsilon_0 * self.eps)

    def field(self, hist: ChargeHistories, times, chunk_elems=4_000_000):
        """Field at the dot. Charges at rest are summed once with cumulative sums;
        only moving or ramping carriers are evaluated per time (same result, faster)."""
        times = np.asarray(times, float)
        out = np.zeros((len(times), 3))
        live = hist.qw != 0
        if hist.n == 0 or not np.any(live):
            return out
        if np.any(live & (hist.vr[:, :, 2].max(axis=1) >= self.zp)):
            raise ValueError("a charge vertex lies on or above the gate plane")
        a, b = hist.static_intervals()
        rest = live & (b > a)
        if np.any(rest):
            img = hist.vr[rest, 2].copy()
            img[:, 2] = 2 * self.zp - img[:, 2]
            dr = self.dot - hist.vr[rest, 2]
            di = self.dot - img
            with np.errstate(divide="ignore", invalid="ignore"):
                F = hist.qw[rest][:, None] * (
                    dr / np.linalg.norm(dr, axis=1)[:, None] ** 3 - di / np.linalg.norm(di, axis=1)[:, None] ** 3
                )
            F /= 4 * np.pi * epsilon_0 * self.eps
            oa, ob = np.argsort(a[rest]), np.argsort(b[rest])
            ca = np.vstack([np.zeros(3), np.cumsum(F[oa], axis=0)])
            cb = np.vstack([np.zeros(3), np.cumsum(F[ob], axis=0)])
            # sum over carriers with a <= t minus those with b <= t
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
            step = max(1, chunk_elems // max(len(sel), 1))
            for j in range(0, len(idx), step):
                sub = idx[j : j + step]
                pos, amp = hist._state(times[sel], sub)
                in_rest = (times[sel][None, :] >= a[sub][:, None]) & (times[sel][None, :] < b[sub][:, None])
                w = hist.qw[sub][:, None] * np.where(in_rest, 0.0, amp)
                out[sel] += self._kernel(pos, w)
        return out


def adaptive_field(
    geom,
    hist,
    t_end,
    *,
    extra_knots=(),
    rtol=1e-3,
    atol_V_m=1e-3,
    max_interval_s=None,
    max_points=200_000,
    max_rounds=40,
):
    """Field on a grid refined until linear interpolation reproduces midpoints.

    Every source knot (vertices, ramp corners, extra knots such as encounter
    pulses) is a grid point, so all kinks are resolved. The tolerance is
    rtol * max|E| over the window + atol_V_m at every midpoint.
    """
    grid = np.unique(np.r_[0.0, t_end, hist.knots(t_end), np.asarray(extra_knots, float)])
    grid = grid[(grid >= 0) & (grid <= t_end)]
    if max_interval_s is not None:
        pieces = [
            np.linspace(a, b, int(np.ceil((b - a) / max_interval_s)) + 1)[:-1] for a, b in zip(grid[:-1], grid[1:])
        ]
        grid = np.r_[np.concatenate(pieces), t_end]
    E = geom.field(hist, grid)
    rounds = 0
    while True:
        mid = 0.5 * (grid[:-1] + grid[1:])
        Em = geom.field(hist, mid)
        scale = rtol * max(float(np.max(np.linalg.norm(np.r_[E, Em], axis=1))), 0.0) + atol_V_m
        err = np.linalg.norm(Em - 0.5 * (E[:-1] + E[1:]), axis=1)
        bad = (err > scale) & (np.diff(grid) > 1e-15)
        if not np.any(bad):
            break
        rounds += 1
        if rounds > max_rounds or len(grid) + bad.sum() > max_points:
            raise RuntimeError(
                f"field refinement did not converge within {max_points} points / {max_rounds} rounds; "
                "loosen rtol/atol_V_m or shorten the window"
            )
        grid = np.r_[grid, mid[bad]]
        E = np.r_[E, Em[bad]]
        o = np.argsort(grid)
        grid, E = grid[o], E[o]
    return (
        grid,
        E,
        {
            "grid_points": len(grid),
            "refinement_rounds": rounds,
            "rtol": rtol,
            "atol_V_m": atol_V_m,
            "max_abs_field_V_m": float(np.max(np.linalg.norm(E, axis=1))),
        },
    )
