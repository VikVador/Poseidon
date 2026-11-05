r"""Global paths and configuration helpers."""

__all__ = [
    "SIMULATION",
    "SIMULATION_DATA",
    "PATH_MAIN_PROJECT",
    "PATH_MAIN_SCRATCH",
    "PATH_POS_PROJECT",
    "PATH_POS_SCRATCH",
    "PATH_DAYS",
    "PATH_MODELS",
    "PATH_DIAGNOSTICS",
    "PATH_GRID_T",
    "PATH_PTRC",
    "PATH_MASK",
    "PATH_STATS",
]

from pathlib import Path

# fmt: off
#
SIMULATION      = Path("/gpfs/projects/acad/bsmfc/nemo4.2.0/")
SIMULATION_DATA = SIMULATION / "BSFS_BIO" / "output_HR001"

# Project (non-wiping) and scratch (wiped at the May and November maintenances)
PATH_MAIN_PROJECT = Path("/gpfs/projects/acad/bsmfc/Obs/mastdb/vmangele/")
PATH_MAIN_SCRATCH = Path("/gpfs/scratch/acad/bsmfc/vmangele/")

# ----- Main Folders
#
PATH_POS_PROJECT = PATH_MAIN_PROJECT / "poseidon"
PATH_POS_SCRATCH = PATH_MAIN_SCRATCH / "poseidon"

# ----- Subfolders
#
PATH_DAYS        = PATH_POS_PROJECT / "datasets" / "days"
PATH_MODELS      = PATH_POS_PROJECT / "models"
PATH_DIAGNOSTICS = PATH_POS_PROJECT / "diagnostics"

# ----- Shared with Neptune
#
# Paths of the NEMO files of each month, the cleaned land/sea mask and the statistics of the states (1998-2017)
PATH_NEP_PROJECT = PATH_MAIN_PROJECT / "neptune"
PATH_GRID_T      = PATH_NEP_PROJECT / "paths" / "grid_T.txt"
PATH_PTRC        = PATH_NEP_PROJECT / "paths" / "ptrc_T.txt"
PATH_MASK        = PATH_NEP_PROJECT / "datasets" / "structure"  / "black_sea_phys_bio_hr001_mask_cleaned.zarr"
PATH_STATS       = PATH_NEP_PROJECT / "datasets" / "statistics" / "black_sea_phys_bio_hr001_statistics_states_cleaned.zarr"
