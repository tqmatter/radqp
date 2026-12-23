"""Image-plane field of point charges, and its conversion to frequency shifts and valley drive. SI units."""

from __future__ import annotations

import numpy as np
from scipy.constants import elementary_charge, epsilon_0, hbar


def _real(value, name: str, *, nonnegative=False, positive=False):
    raw = np.asarray(value)
    if np.iscomplexobj(raw) and np.any(raw.imag != 0):
        raise ValueError(f"{name} must be real")
    a = np.asarray(raw.real, dtype=float)
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} must be finite")
    if nonnegative and np.any(a < 0):
        raise ValueError(f"{name} must be nonnegative")
    if positive and np.any(a <= 0):
        raise ValueError(f"{name} must be strictly positive")
    return a


def _complex(value, name: str):
    a = np.asarray(value, dtype=complex)
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} must be finite")
    return a


def _vector3(value, name: str, *, complex_ok=False):
    a = _complex(value, name) if complex_ok else _real(value, name)
    if a.shape != (3,):
        raise ValueError(f"{name} must have shape (3,)")
    return a


def image_plane_field(
    dot_position_m,
    carrier_positions_m,
    charge_c,
    relative_permittivity,
    plane_point_m=(0.0, 0.0, 0.0),
    plane_normal=(0.0, 0.0, 1.0),
    weights=None,
    minimum_distance_m=0.0,
):
    """Electric field in V/m from charges and an infinite grounded metal plane.

    ``carrier_positions_m`` has shape ``(..., n, 3)``;
    ``charge_c`` and ``weights`` broadcast to ``(..., n)``. A single dot at
    ``dot_position_m[3]`` is used. The output has shape ``(..., 3)``. For
    example, a trajectory array with shape ``(n_times, n_carriers, 3)`` produces
    one field vector per time. Charges are signed (electron: ``-e``; hole:
    ``+e``), and weights are conditional multiplicities. Absent carriers can
    have zero weights but must still have finite placeholder coordinates.

    The normal is normalized internally. All nonzero-weight sources and the
    dot must lie strictly on the same side of the plane. The homogeneous
    dielectric approximation is enforced; this is not a multilayer solver.
    A real source coincident with the dot is rejected. ``minimum_distance_m``
    optionally rejects near encounters for which point-field/dipole projection
    is not trusted; it never softens the Coulomb kernel or clips a field.
    """
    dot = _vector3(dot_position_m, "dot_position_m")
    pos = _real(carrier_positions_m, "carrier_positions_m")
    if pos.ndim < 2 or pos.shape[-1] != 3:
        raise ValueError("carrier_positions_m must have shape (..., n, 3)")
    q = _real(charge_c, "charge_c")
    eps_r = float(_real(relative_permittivity, "relative_permittivity", positive=True))
    point = _vector3(plane_point_m, "plane_point_m")
    normal = _vector3(plane_normal, "plane_normal")
    normal_norm = np.linalg.norm(normal)
    if normal_norm == 0:
        raise ValueError("plane_normal must not be zero")
    normal = normal / normal_norm
    mind = float(_real(minimum_distance_m, "minimum_distance_m", nonnegative=True))
    try:
        q = np.broadcast_to(q, pos.shape[:-1])
        w = (
            np.ones(pos.shape[:-1])
            if weights is None
            else np.broadcast_to(_real(weights, "weights", nonnegative=True), pos.shape[:-1])
        )
    except ValueError as exc:
        raise ValueError("charges and weights must broadcast to carrier positions without xyz") from exc
    active = (w != 0) & (q != 0)
    signed_dot = float(np.dot(dot - point, normal))
    signed_source = np.einsum("...j,j->...", pos - point, normal)
    if signed_dot == 0 or np.any(active & (signed_dot * signed_source <= 0)):
        raise ValueError("dot and all active charges must be strictly in the same dielectric half-space")
    image = pos - 2 * signed_source[..., None] * normal
    real_delta = dot - pos
    image_delta = dot - image
    real_distance = np.linalg.norm(real_delta, axis=-1)
    image_distance = np.linalg.norm(image_delta, axis=-1)
    if np.any(active & (real_distance <= mind)):
        raise ValueError("active point charge is at or below minimum_distance_m from the dot")
    # Inactive placeholder charges need not have a physically meaningful field.
    r = np.where(active, real_distance, 1.0)
    ri = np.where(active, image_distance, 1.0)
    contribution = (q * w)[..., None] * (real_delta / r[..., None] ** 3 - image_delta / ri[..., None] ** 3)
    return np.sum(contribution, axis=-2) / (4 * np.pi * epsilon_0 * eps_r)


def field_to_drives(
    electric_field_v_m,
    susceptibility_hz_per_v_m,
    transition_dipole_m,
    baseline_spin_hz,
    reference_spin_hz,
):
    """Convert E histories to the canonical angular-frequency drive columns.

    ``E`` has shape ``(..., 3)``; susceptibilities have shape ``(2, 3)``;
    the potentially complex dipole is ``<1|r|0>`` with shape ``(3,)``; and
    baseline spin frequencies have shape ``(2,)``. This gives
    ``nu_v=2*pi*(f_v-f_ref+a_v.E)`` and ``zeta=e*d10.E``. No conjugation is
    applied to the supplied dipole. The Hamiltonian contains zeta below the
    valley diagonal and its complex conjugate above it.

    Returned fields: ``nu0_rad_s``, ``nu1_rad_s``, ``zeta_re_rad_s``,
    ``zeta_im_rad_s``, and ``zeta_j``. The zeta angular-frequency columns are
    zeta/hbar, not zeta/h.
    """
    field = _real(electric_field_v_m, "electric_field_v_m")
    if field.ndim < 1 or field.shape[-1] != 3:
        raise ValueError("electric_field_v_m must have final dimension 3")
    a = _real(susceptibility_hz_per_v_m, "susceptibility_hz_per_v_m")
    f = _real(baseline_spin_hz, "baseline_spin_hz")
    if a.shape != (2, 3) or f.shape != (2,):
        raise ValueError("susceptibility must have shape (2,3), baseline frequencies (2,)")
    ref = float(_real(reference_spin_hz, "reference_spin_hz"))
    d10 = _vector3(transition_dipole_m, "transition_dipole_m", complex_ok=True)
    nu = 2 * np.pi * (f - ref + np.einsum("...j,vj->...v", field, a))
    zeta = elementary_charge * np.einsum("...j,j->...", field, d10)
    return {
        "nu0_rad_s": nu[..., 0],
        "nu1_rad_s": nu[..., 1],
        "zeta_re_rad_s": zeta.real / hbar,
        "zeta_im_rad_s": zeta.imag / hbar,
        "zeta_j": zeta,
    }
