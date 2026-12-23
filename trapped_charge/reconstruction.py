"""From simulated charge carriers to trapped unit charges (Appendix D, "Carrier reconstruction").

G4CMP follows one carrier in 20 and gives it weight 20. Placing all 20 at the recorded landing point would create
artificial clusters. Each recorded carrier that reaches the device face is therefore kept, and weight - 1 siblings are
added. A sibling starts at the same creation point and lands at a lateral displacement drawn from simulated carriers of
the same sign and similar creation depth, rotated by a random angle.

Optional losses: a carrier escapes prompt recombination with probability ``free_fraction`` and survives bulk trapping
with probability exp(-path/trapping_length), where path is its track length.

The input format is described in docs/DATA_FORMAT.md. The simulation output itself is not part of this repository.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DEVICE_FACE = 0  # status code of a carrier that ends on the device face
HALF_THICKNESS_MM = 0.175
DEPTH_BINS = 14


@dataclass
class Strikes:
    """Trapped unit charges of all simulated strikes at one gamma energy, relative to the beam position."""

    x_um: np.ndarray
    y_um: np.ndarray
    sign: np.ndarray  # +1 hole, -1 electron
    start: np.ndarray  # charges of strike i are start[i]:start[i + 1], sorted by x
    n_incident: int  # gammas fired, including those that did not interact
    kappa: float  # surviving fraction of the charge

    @property
    def n_strikes(self):
        return len(self.start) - 1


@dataclass
class Carriers:
    """Recorded carriers that reached the device face. Positions in mm."""

    event: np.ndarray
    x0: np.ndarray
    y0: np.ndarray
    z0: np.ndarray
    x1: np.ndarray
    y1: np.ndarray
    path: np.ndarray
    weight: np.ndarray
    sign: np.ndarray
    n_incident: int


def find_files(folder):
    """Simulation files in a folder, one per sub-run.

    Some sub-runs exist in two record versions with identical carriers. The older one has no track lengths, so the
    newer one (name ending in _rv2) is used wherever it exists.
    """
    files = sorted(Path(folder).rglob("*.p2part.h5"))
    newer = {f.name.replace("_rv2", "") for f in files if "_rv2" in f.name}
    files = [f for f in files if "_rv2" in f.name or f.name not in newer]
    if not files:
        raise FileNotFoundError(f"no *.p2part.h5 files found in {folder}")
    return files


def load_carriers(files) -> Carriers:
    """Read the carriers that ended on the device face."""
    import h5py

    columns, n_incident = [], 0
    for f in files:
        with h5py.File(f, "r") as h:
            c = h["C_carriers"]
            face = c["status"][:] == DEVICE_FACE
            get = lambda name: c[name][:][face].astype(float)
            event = (c["run"][:][face].astype(np.int64) << 32) | c["event_id"][:][face].astype(np.int64)
            sign = np.where(c["type"][:][face] == 0, -1, 1)
            columns.append(
                (event, *(get(k) for k in ("x0_mm", "y0_mm", "z0_mm", "x1_mm", "y1_mm", "path_mm", "weight")), sign)
            )
            first, last = json.loads(str(h.attrs["event_id_range"]))
            n_incident += last - first + 1
    arrays = [np.concatenate(a) for a in zip(*columns)]
    order = np.argsort(arrays[0], kind="stable")
    return Carriers(*(a[order] for a in arrays), n_incident)


def reconstruct(c: Carriers, rng, free_fraction=1.0, trapping_length_um=np.inf) -> Strikes:
    """One random realization of the trapped unit charges."""
    if np.isfinite(trapping_length_um) and not np.isfinite(c.path).all():
        raise ValueError("some carriers have no track length, so bulk trapping cannot be applied")
    survival = np.full(len(c.path), float(free_fraction))
    if np.isfinite(trapping_length_um):
        survival *= np.exp(-c.path * 1e3 / trapping_length_um)

    # Pools of similar carriers, from which the siblings draw their displacement and track length.
    edges = np.linspace(0, 2 * HALF_THICKNESS_MM, DEPTH_BINS + 1)
    depth_bin = np.clip(np.digitize(HALF_THICKNESS_MM - c.z0, edges) - 1, 0, DEPTH_BINS - 1)
    group = depth_bin + DEPTH_BINS * (c.sign > 0)
    pools = {}
    for g in np.unique(group):
        pool = np.flatnonzero(group == g)
        if len(pool) <= 20:  # too few carriers at this depth: use all of the same sign
            pool = np.flatnonzero((c.sign > 0) == (g >= DEPTH_BINS))
        pools[g] = pool

    copies = np.maximum(np.round(c.weight).astype(int), 1)
    dx, dy = c.x1 - c.x0, c.y1 - c.y0
    first = np.r_[np.flatnonzero(np.r_[True, np.diff(c.event) != 0]), len(c.event)]  # carriers are sorted by event
    xs, ys, signs, counts = [], [], [], []
    for a, b in zip(first[:-1], first[1:]):  # one strike at a time, to save memory
        recorded = np.arange(a, b)
        parent = np.repeat(recorded, copies[a:b] - 1)
        donor = np.empty(len(parent), int)
        sibling_group = group[parent]
        for g in np.unique(sibling_group):
            chosen = sibling_group == g
            donor[chosen] = rng.choice(pools[g], size=int(chosen.sum()))
        angle = np.r_[np.zeros(b - a), 2 * np.pi * rng.random(len(parent))]
        parent, donor = np.r_[recorded, parent], np.r_[recorded, donor]
        keep = rng.random(len(parent)) < survival[donor]
        parent, donor, angle = parent[keep], donor[keep], angle[keep]
        x = (c.x0[parent] + np.cos(angle) * dx[donor] - np.sin(angle) * dy[donor]) * 1e3
        y = (c.y0[parent] + np.sin(angle) * dx[donor] + np.cos(angle) * dy[donor]) * 1e3
        order = np.argsort(x)
        xs.append(x[order].astype(np.float32))
        ys.append(y[order].astype(np.float32))
        signs.append(c.sign[parent][order].astype(np.int8))
        counts.append(len(order))
    return Strikes(
        np.concatenate(xs),
        np.concatenate(ys),
        np.concatenate(signs),
        np.r_[0, np.cumsum(counts)],
        c.n_incident,
        sum(counts) / copies.sum(),
    )
