"""Read HDF5 tables without assuming one storage layout.

A "table" may be stored either as one compound dataset or as a group holding
one 1-D dataset per column. Both are returned as ``dict[str, ndarray]``.
Nothing is renamed, rescaled or filled here; unit and frame conversion happen
in ``carriers.py`` where they are recorded.
"""

from __future__ import annotations

import json
import numpy as np


def _h5py():
    try:
        import h5py
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise ImportError("Reading simulation files requires h5py: python -m pip install h5py") from exc
    return h5py


def read_table(node) -> dict[str, np.ndarray]:
    """Return the columns of a compound dataset or a group of column datasets."""
    h5py = _h5py()
    if isinstance(node, h5py.Dataset):
        data = node[()]
        if data.dtype.names is None:
            raise ValueError(f"{node.name}: a plain dataset is not a table (no named fields)")
        return {name: np.asarray(data[name]) for name in data.dtype.names}
    if isinstance(node, h5py.Group):
        columns = {}
        length = None
        for name, item in node.items():
            if not isinstance(item, h5py.Dataset) or item.ndim != 1:
                continue
            columns[name] = np.asarray(item[()])
            if length is None:
                length = len(columns[name])
            elif len(columns[name]) != length:
                raise ValueError(f"{node.name}: column {name!r} has length {len(columns[name])}, expected {length}")
        if not columns:
            raise ValueError(f"{node.name}: group holds no 1-D column datasets")
        return columns
    raise TypeError(f"Unsupported HDF5 node {node!r}")


def require_columns(table: dict, names, where: str):
    missing = [n for n in names if n not in table]
    if missing:
        raise ValueError(f"{where}: missing required columns {missing}; available {sorted(table)}")


def json_attr(node, name, default=None):
    """Decode a JSON string attribute; absent attributes return ``default``."""
    if name not in node.attrs:
        return default
    raw = node.attrs[name]
    if isinstance(raw, bytes):
        raw = raw.decode()
    if isinstance(raw, np.ndarray) and raw.dtype.kind in "SUO" and raw.size == 1:
        raw = raw.item()
        raw = raw.decode() if isinstance(raw, bytes) else raw
    if isinstance(raw, str):
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return raw
    return raw
