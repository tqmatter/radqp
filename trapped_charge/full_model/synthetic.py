"""Write a small invented file in the simulation format, for tests and demonstrations only."""

from __future__ import annotations

import json
import numpy as np
from .hdf5_tables import _h5py


def write_synthetic_events(
    path,
    *,
    layout="columns",
    n_pairs=40,
    weight=20.0,
    seed=3,
    encounter_at_mm=(0.0, 0.0),
    quiet_rows=1,
    face_z_mm=0.175,
):
    h5py = _h5py()
    rng = np.random.default_rng(seed)
    run, ev = 7, 11
    t_ref = 5.0  # ns after primary generation
    vertex = np.array([0.30, 0.10, -0.05])
    rows, inc = [], []
    uid = 1000
    for p in range(n_pairs):
        for typ in (0, 1):  # 0 electron, 1 hole (declared in I_index/type_codes)
            uid += 1
            to_face = rng.random() < 0.8
            xy = vertex[:2] + rng.normal(0, 0.15, 2)
            if p == 0 and typ == 0:
                xy = np.array(encounter_at_mm, float)  # one electron lands on the dot patch
            z1 = face_z_mm if to_face else -face_z_mm
            t1 = t_ref + 50 + 400 * rng.random()
            rows.append(
                dict(
                    uid=uid,
                    type=typ,
                    run=run,
                    event_id=ev,
                    x0_mm=vertex[0],
                    y0_mm=vertex[1],
                    z0_mm=vertex[2],
                    t0_ns=t_ref + 0.01 * p,
                    status=0 if to_face else 1,
                    weight=weight,
                    x1_mm=xy[0],
                    y1_mm=xy[1],
                    z1_mm=z1,
                    t1_ns=t1,
                    ke0_eV=0.05,
                    ke1_eV=0.002,
                )
            )
            if to_face:
                d = np.r_[xy, z1] - vertex
                v = 1e5 * d / np.linalg.norm(d)
                inc.append(
                    dict(
                        uid=uid,
                        run=run,
                        event_id=ev,
                        track_id=uid,
                        type=typ,
                        outcome=0,
                        valley=0,
                        inc_index=1,
                        surf_index=0,
                        refl_before=0,
                        x_mm=xy[0],
                        y_mm=xy[1],
                        t_ns=t1,
                        ke_eV=0.002,
                        vx_mps=v[0],
                        vy_mps=v[1],
                        vz_mps=v[2],
                        vg_speed_mps=1e5,
                        weight=weight,
                        e_rel_eV=0.585,
                    )
                )
    events = [dict(event_uid=(run << 32) | ev, t_ref_ns=t_ref, interacted=1, edep_si_eV=2 * n_pairs * weight * 3.8)]
    for q in range(quiet_rows):  # interacting events whose carriers all were stack-rejected: rows without carriers
        events.append(dict(event_uid=(run << 32) | (ev + 1 + q), t_ref_ns=2.0, interacted=1, edep_si_eV=0.0))

    def write(group, recs):
        keys = list(recs[0])
        if layout == "columns":
            g = f.create_group(group)
            for k in keys:
                g.create_dataset(k, data=np.array([r[k] for r in recs]))
        else:
            dtype = [(k, np.asarray([r[k] for r in recs]).dtype) for k in keys]
            f.create_dataset(group, data=np.array([tuple(r[k] for k in keys) for r in recs], dtype=dtype))

    with h5py.File(path, "w") as f:
        f.attrs["schema"] = "SYNTHETIC"
        write("B_events", events)
        write("C_carriers", rows)
        write("D_device_incidence/first", inc)
        g = f.create_group("I_index")
        g.attrs["type_codes"] = json.dumps({"0": "e", "1": "h"})
    return path
