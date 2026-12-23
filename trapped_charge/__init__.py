"""Trapped charge from ionizing radiation in silicon spin-qubit devices."""

from .devices import Device, SI_MOS, SI_SIGE, DEVICES
from .damage import damage_area, infidelity, threshold_dose, threshold_phase, threshold_time

__version__ = "1.0.0"
__all__ = [
    "Device",
    "SI_MOS",
    "SI_SIGE",
    "DEVICES",
    "damage_area",
    "infidelity",
    "threshold_dose",
    "threshold_phase",
    "threshold_time",
]
