r"""Global constants for diagnostics."""

__all__ = [
    "NAMES",
    "UNITS",
    "CMAPS",
    "DEPTHS",
    "SEASONS",
]

import cmocean.cm as cmo

# fmt: off
#
NAMES = {
    "DOX"      : "Oxygen",
    "CHL"      : "Chlorophyll",
    "vosaline" : "Salinity",
    "votemper" : "Temperature",
    "ssh"      : "Sea surface height",
}

UNITS = {
    "DOX"      : r"$\mathrm{mmol\,m^{-3}}$",
    "CHL"      : r"$\mathrm{mg\,m^{-3}}$",
    "vosaline" : r"$\mathrm{PSU}$",
    "votemper" : r"$^\circ\mathrm{C}$",
    "ssh"      : r"$\mathrm{m}$",
}

CMAPS = {
    "DOX"      : cmo.deep,
    "CHL"      : cmo.algae,
    "vosaline" : cmo.haline,
    "votemper" : cmo.thermal,
    "ssh"      : cmo.balance,
}

# Depths [m] of the levels shown in the maps, the closest level being used
DEPTHS = [0.3, 5, 10, 25, 50, 100]

# Months of each season
SEASONS = {
    "winter" : [12, 1, 2],
    "spring" : [3, 4, 5],
    "summer" : [6, 7, 8],
    "fall"   : [9, 10, 11],
}
