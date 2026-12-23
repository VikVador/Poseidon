#!/bin/bash
# Download the Argo floats of the Black Sea (temperature, salinity, oxygen) from Copernicus Marine, one file per float.
# Usage: bash scripts/download_profiles.sh <output folder>   (needs copernicusmarine, already logged in)

copernicusmarine get \
    --dataset-id cmems_obs-ins_blk_phybgcwav_mynrt_na_irr --dataset-part history \
    --filter "*PR_PF*" \
    --output-directory "$1" --no-directories \
    --skip-existing --disable-progress-bar --log-level WARN
