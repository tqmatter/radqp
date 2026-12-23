# Input format for simulated carriers

`run_exposure.py` and `compare_full_and_reduced.py` read HDF5 files whose names end in `.p2part.h5`, one or more per gamma
energy. Any charge-transport simulation can be used if its output is written in this form. `write_synthetic_events` in
`trapped_charge/full_model/synthetic.py` writes a small example.

**Frame and units.** The origin is at the center of the die and z points along the surface normal. The device face is at
z = +0.175 mm. Positions are in mm, times in ns, energies in eV, and velocities in m/s.

**File attribute.** `event_id_range`: a JSON string `[first, last]` with the numbers of the gammas fired in this file, including
those that did not interact.

Each table below is an HDF5 group with one array per column. An event is identified by `run` and `event_id`, and
`event_uid = run * 2^32 + event_id`.

## `C_carriers`: one row per simulated carrier

| Column | Meaning |
|---|---|
| `uid` | unique number of the carrier |
| `run`, `event_id` | event it belongs to |
| `type` | 0 electron, 1 hole |
| `weight` | number of real carriers it stands for |
| `x0_mm`, `y0_mm`, `z0_mm`, `t0_ns` | creation point and time |
| `x1_mm`, `y1_mm`, `z1_mm`, `t1_ns` | end point and time |
| `status` | 0 ended on the device face, 1 on another surface, 2 trapped in the bulk, 3 escaped, 4 other |
| `path_mm` | track length, needed only for bulk trapping losses |

## `B_events`: one row per gamma that interacted (full model only)

| Column | Meaning |
|---|---|
| `event_uid` | event number as defined above |
| `t_ref_ns` | time of the first interaction, used as time zero |

## `D_device_incidence/first`: first arrival of each carrier at the device face (full model only)

| Column | Meaning |
|---|---|
| `uid`, `run`, `event_id`, `type`, `weight` | as above |
| `x_mm`, `y_mm`, `t_ns` | position and time of arrival |
| `ke_eV` | kinetic energy on arrival |
| `vx_mps`, `vy_mps`, `vz_mps` | velocity on arrival |
| `outcome` | stored, but not used here |
