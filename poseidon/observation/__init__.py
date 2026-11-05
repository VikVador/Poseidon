r"""Idealized satellite observations of the surface."""

__all__ = [
    "OBSERVATIONS",
    "SatelliteObservation",
]

from .operator import SatelliteObservation

# fmt: off
#
# Bias and standard deviation of the error of the Level-3 products of the Copernicus Marine Service, in physical
# units, and resolution of the grid onto which each variable is observed (Table A3 of the paper)
OBSERVATIONS = {
    "CHL"      : {"bias": 0.17,  "std": 0.40,    "shape": (128, 256)},  # [mg/m3]
    "vosaline" : {"bias": -0.07, "std": 0.91,    "shape": (13,  26)},   # [PSU]
    "votemper" : {"bias": 0.09,  "std": 0.51,    "shape": (63,  129)},  # [°C]
    "ssh"      : {"bias": 0.0,   "std": 1.22e-3, "shape": (51,  102)},  # [m]
}
