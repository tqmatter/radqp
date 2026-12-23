"""Read simulated carriers, one set per gamma event, in SI units. The file format is described in docs/DATA_FORMAT.md.

The simulation frame has its origin at the center of the die, with the device face at z = +0.175 mm. Time zero is the
first interaction of the gamma. No path is invented between recorded points here; that happens in ``histories.py``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import numpy as np

from .hdf5_tables import _h5py, json_attr, read_table, require_columns

MM, NS = 1e-3, 1e-9
STATUS = {0: "device_face", 1: "other_surface", 2: "bulk_trap", 3: "escaped", 4: "other"}
CARRIER_COLUMNS = (
    "uid",
    "type",
    "run",
    "event_id",
    "x0_mm",
    "y0_mm",
    "z0_mm",
    "t0_ns",
    "status",
    "weight",
    "x1_mm",
    "y1_mm",
    "z1_mm",
    "t1_ns",
)
INCIDENCE_COLUMNS = (
    "uid",
    "run",
    "event_id",
    "type",
    "outcome",
    "x_mm",
    "y_mm",
    "t_ns",
    "ke_eV",
    "vx_mps",
    "vy_mps",
    "vz_mps",
    "weight",
)
EVENT_COLUMNS = ("event_uid", "t_ref_ns")
_ALIASES = {
    "e": "e",
    "e-": "e",
    "electron": "e",
    "g4cmpdriftelectron": "e",
    "h": "h",
    "h+": "h",
    "hole": "h",
    "g4cmpdrifthole": "h",
}


def event_uid(run, event_id):
    return (np.asarray(run, dtype=np.int64) << 32) | np.asarray(event_id, dtype=np.int64)


def decode_type_codes(raw) -> dict[int, str]:
    """Accept {code: name}, {name: code} or [name0, name1, ...]; names -> 'e'/'h'."""
    if raw is None:
        raise ValueError("Carrier type codes are not stored in the file; pass type_codes={code: 'e'|'h'} explicitly")
    pairs = enumerate(raw) if isinstance(raw, (list, tuple)) else raw.items()
    out = {}
    for a, b in pairs:
        code, name = (a, b) if not isinstance(a, str) or a.lstrip("-").isdigit() else (b, a)
        key = str(name).strip().lower()
        first = key.split()[0] if key else key  # stored names can read: "electron (charge -1)", "hole (charge +1)"
        if key in _ALIASES:
            out[int(code)] = _ALIASES[key]
        elif first in _ALIASES:
            out[int(code)] = _ALIASES[first]
        # other codes (if any) are not drift carriers
    if sorted(out.values()) != ["e", "h"]:
        raise ValueError(f"Type codes must identify exactly one electron and one hole code; decoded {out} from {raw}")
    return out


@dataclass
class CarrierSet:
    """All simulated carriers of one gamma event, SI units, die frame, t=0 at t_ref."""

    event_uid: int
    t_ref_s: float
    uid: np.ndarray
    species: np.ndarray  # 'e' or 'h'
    charge_e: np.ndarray  # -1 electron, +1 hole
    weight: np.ndarray  # physical carriers per simulated carrier (nPairsTrue/nPairsGen)
    r0_m: np.ndarray
    t0_s: np.ndarray
    r1_m: np.ndarray
    t1_s: np.ndarray
    status: np.ndarray
    has_arrival: np.ndarray  # first incidence on the device face exists
    ra_m: np.ndarray
    ta_s: np.ndarray
    ke_arrival_eV: np.ndarray
    v_arrival_mps: np.ndarray
    arrival_outcome: np.ndarray
    provenance: dict = field(default_factory=dict)

    def __len__(self):
        return len(self.uid)


def _empty_like_set(uid, t_ref, prov):
    z3 = np.zeros((0, 3))
    z = np.zeros(0)
    return CarrierSet(
        int(uid),
        float(t_ref),
        np.zeros(0, np.int64),
        np.zeros(0, "<U1"),
        z,
        z,
        z3,
        z,
        z3,
        z,
        np.zeros(0, int),
        np.zeros(0, bool),
        z3,
        z,
        z,
        z3,
        np.zeros(0, int),
        prov,
    )


def load_events(path, *, face_z_mm: float, type_codes=None, face_tolerance_mm=1e-6):
    """Read one simulation file.

    Returns ``(events, carrier_sets, metadata)``: ``events`` is the B_events
    table, ``carrier_sets`` maps event_uid -> CarrierSet for every B_events row
    (events with no carriers get an empty set; quiet primaries have no row and
    must be supplied as a count, see ``assemble.per_incident_ensemble``).

    ``face_z_mm`` is required (documented value +0.175) and is checked against
    the recorded end points of carriers absorbed at the device face.
    """
    h5py = _h5py()
    path = Path(path)
    with h5py.File(path, "r") as f:
        for group in ("B_events", "C_carriers", "D_device_incidence/first"):
            if group not in f:
                raise ValueError(f"{path.name}: missing {group}")
        events = read_table(f["B_events"])
        carriers = read_table(f["C_carriers"])
        first = read_table(f["D_device_incidence/first"])
        stored_codes = json_attr(f["I_index"], "type_codes") if "I_index" in f else None
        root = {
            k: json_attr(f, k)
            for k in (
                "schema",
                "configuration",
                "energy_keV",
                "frozen_release",
                "frames_units_json",
                "p2_record_version",
            )
            if k in f.attrs
        }
    require_columns(events, EVENT_COLUMNS, "B_events")
    require_columns(carriers, CARRIER_COLUMNS, "C_carriers")
    require_columns(first, INCIDENCE_COLUMNS, "D_device_incidence/first")
    codes = decode_type_codes(type_codes if type_codes is not None else stored_codes)
    unknown = set(np.unique(carriers["type"]).tolist()) - set(codes)
    if unknown:
        raise ValueError(f"C_carriers contains type codes {sorted(unknown)} not in the decoded table {codes}")
    weights = np.asarray(carriers["weight"], float)
    if np.any(~np.isfinite(weights)) or np.any(weights < 0):
        raise ValueError("Carrier weights must be finite and nonnegative")
    status = np.asarray(carriers["status"], int)
    if not set(np.unique(status).tolist()) <= set(STATUS):
        raise ValueError(f"Unknown carrier status codes {sorted(set(np.unique(status)) - set(STATUS))}")
    end_z = np.asarray(carriers["z1_mm"], float)
    at_face = status == 0
    if np.any(at_face) and np.max(abs(end_z[at_face] - face_z_mm)) > face_tolerance_mm:
        raise ValueError(
            f"Device-face carriers end at z up to {np.max(abs(end_z[at_face]-face_z_mm)):.3g} mm from face_z_mm={face_z_mm}; check the frame"
        )
    if np.max(np.r_[carriers["z0_mm"], end_z]) > face_z_mm + face_tolerance_mm:
        raise ValueError("Carrier vertices lie above the device face; check face_z_mm and the frame")

    t_ref = dict(
        zip(np.asarray(events["event_uid"], np.int64).tolist(), np.asarray(events["t_ref_ns"], float).tolist())
    )
    c_uid_ev = event_uid(carriers["run"], carriers["event_id"])
    missing_events = set(np.unique(c_uid_ev).tolist()) - set(t_ref)
    if missing_events:
        raise ValueError(f"{len(missing_events)} carrier events have no B_events row (no t_ref); file is incomplete")
    # first-incidence join by carrier uid (one first incidence per carrier at most)
    inc_uid = np.asarray(first["uid"], np.int64)
    if len(np.unique(inc_uid)) != len(inc_uid):
        raise ValueError("D_device_incidence/first holds more than one record for some carrier uid")
    inc_index = {u: i for i, u in enumerate(inc_uid.tolist())}
    prov = {
        "source_file": str(path.resolve()),
        "root": root,
        "type_codes": {str(k): v for k, v in codes.items()},
        "conversions": "mm->m, ns->s, t -> t - t_ref_ns (primary's first interaction), die frame unchanged",
        "face_z_mm": face_z_mm,
    }
    sets = {}
    order = np.argsort(c_uid_ev, kind="stable")
    bounds = np.searchsorted(c_uid_ev[order], list(t_ref), side="left"), np.searchsorted(
        c_uid_ev[order], list(t_ref), side="right"
    )
    for (ev, tr), lo, hi in zip(t_ref.items(), *bounds):
        idx = order[lo:hi]
        if not len(idx):
            sets[ev] = _empty_like_set(ev, tr * NS, prov)
            continue
        species = np.array([codes[int(c)] for c in np.asarray(carriers["type"])[idx]])
        uid = np.asarray(carriers["uid"], np.int64)[idx]
        n = len(idx)
        has = np.zeros(n, bool)
        ra = np.zeros((n, 3))
        ta = np.zeros(n)
        ke = np.zeros(n)
        va = np.zeros((n, 3))
        outc = np.full(n, -1)
        for j, u in enumerate(uid.tolist()):
            k = inc_index.get(u)
            if k is None:
                continue
            has[j] = True
            ra[j] = [first["x_mm"][k] * MM, first["y_mm"][k] * MM, face_z_mm * MM]
            ta[j] = (first["t_ns"][k] - tr) * NS
            ke[j] = first["ke_eV"][k]
            va[j] = [first["vx_mps"][k], first["vy_mps"][k], first["vz_mps"][k]]
            outc[j] = first["outcome"][k]
        col = lambda name: np.asarray(carriers[name], float)[idx]
        cs = CarrierSet(
            ev,
            tr * NS,
            uid,
            species,
            np.where(species == "e", -1.0, 1.0),
            weights[idx],
            np.column_stack([col("x0_mm"), col("y0_mm"), col("z0_mm")]) * MM,
            (col("t0_ns") - tr) * NS,
            np.column_stack([col("x1_mm"), col("y1_mm"), col("z1_mm")]) * MM,
            (col("t1_ns") - tr) * NS,
            status[idx],
            has,
            ra,
            ta,
            ke,
            va,
            outc,
            prov,
        )
        if np.any(cs.t1_s < cs.t0_s):
            raise ValueError(f"event {ev}: some carriers end before they are created")
        if np.any(cs.has_arrival & ((cs.ta_s < cs.t0_s) | (cs.ta_s > cs.t1_s))):
            raise ValueError(f"event {ev}: a first incidence lies outside the carrier's lifetime")
        sets[ev] = cs
    meta = {
        "n_event_rows": len(t_ref),
        "n_carriers": len(carriers["uid"]),
        "n_first_incidences": len(inc_uid),
        "provenance": prov,
    }
    return events, sets, meta
