r"""Information about our dataset."""

__all__ = [
    "VARIABLES_CLIPPING",
    "VARIABLES_BOUNDS",
    "VARIABLES_LOG10",
    "DATASET_DATES_TRAINING",
    "DATASET_DATES_VALIDATION",
    "DATASET_DATES_TEST",
    "DATASET_DATES_EXCLUDED",
    "DATASET_REGION",
    "DATASET_VARIABLES_OCEAN",
    "DATASET_VARIABLES_SURFACE",
    "DATASET_VARIABLES",
    "C",
    "Z",
    "Y",
    "X",
]

# fmt: off
#
# ----- Preprocessing (as in Neptune)
#
VARIABLES_CLIPPING = {
    "vosaline" : (0, None),
    "CHL"      : (0, None),
    "DOX"      : (0, None),
}

# Physical bounds, outside of which a value is impossible and becomes NaN (applied after clipping)
VARIABLES_BOUNDS = {
    "ssh"      : (-2, 2),
    "votemper" : (-2, 35),
    "vosaline" : (0,  39.9),
    "CHL"      : (0,  100),
    "DOX"      : (0,  600),
}

# Log-normal variables, given as log10(x + epsilon) with epsilon below their smallest meaningful values
VARIABLES_LOG10 = {
    "CHL" : 1e-5,
}

# ----- Black Sea northwestern shelf
#
DATASET_DATES_TRAINING   = ("1998-01-01", "2017-12-31")
DATASET_DATES_VALIDATION = ("2018-01-01", "2020-12-31")
DATASET_DATES_TEST       = ("2021-01-01", "2022-12-31")

# Empty outputs of NEMO filled with a copy of a neighbouring day
DATASET_DATES_EXCLUDED = [
    "1999-02-17", "2000-01-21", "2000-06-02", "2001-08-02", "2003-06-16", "2004-11-24", "2006-11-16",
    "2007-04-07", "2007-10-19", "2009-04-18", "2010-01-12", "2014-10-04", "2015-04-05", "2016-12-25",
    "2017-02-23", "2018-09-15", "2020-01-12", "2021-07-14", "2021-07-27", "2021-08-29", "2021-09-06",
]

# Indices on the grid of NEMO: 43.500 to 46.675 °N, 28.025 to 34.400 °E and 0.25 to 125 m
DATASET_REGION = {
    "x": slice(25,  281),
    "y": slice(104, 232),
    "z": slice(0,   32),
}

DATASET_VARIABLES_OCEAN = [
    "DOX",
    "CHL",
    "vosaline",
    "votemper",
]

DATASET_VARIABLES_SURFACE = [
    "ssh",
]

DATASET_VARIABLES = DATASET_VARIABLES_OCEAN + DATASET_VARIABLES_SURFACE

# ----- Dimensions
#
X = DATASET_REGION["x"].stop - DATASET_REGION["x"].start  # Longitudes
Y = DATASET_REGION["y"].stop - DATASET_REGION["y"].start  # Latitudes
Z = DATASET_REGION["z"].stop - DATASET_REGION["z"].start  # Depth levels

# Channels of a state, the levels of each ocean variable followed by the surface variables
C = len(DATASET_VARIABLES_OCEAN) * Z + len(DATASET_VARIABLES_SURFACE)
