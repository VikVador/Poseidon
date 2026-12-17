r"""Global constants for diagnostics."""

__all__ = [
    "NAMES",
    "UNITS",
    "CMAPS",
    "COLORS",
    "GREY",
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

# Colormaps of the maps and colours of the lines of each variable, as in the paper
CMAPS = {
    "DOX"      : cmo.haline,
    "CHL"      : cmo.curl_r,
    "vosaline" : cmo.balance,
    "votemper" : cmo.thermal,
    "ssh"      : cmo.diff,
}

COLORS = {
    "DOX"      : "#0077B6",
    "CHL"      : "#40C88C",
    "vosaline" : "#BF3F64",
    "votemper" : "#E67E22",
    "ssh"      : "#9C7AFF",
}

# Colour of the references (prior, second set of days of the simulation)
GREY = "#828181"

# Depths [m] of the levels shown in the maps, the closest level being used
DEPTHS = [0.3, 10, 25, 50]

# Months of each season
SEASONS = {
    "winter" : [12, 1, 2],
    "spring" : [3, 4, 5],
    "summer" : [6, 7, 8],
    "fall"   : [9, 10, 11],
}
