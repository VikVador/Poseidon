#!/bin/bash
# Download the along-track sea level (L3, 1 Hz) of 2018-2022 from Copernicus Marine, one file per day and mission.
# Usage: bash scripts/download_altimetry.sh <output folder>   (needs copernicusmarine, already logged in)

for mission in alg c2 c2n h2ag h2b j3 j3n s3a s3b s6a-lr; do
    copernicusmarine get \
        --dataset-id "cmems_obs-sl_eur_phy-ssh_my_${mission}-l3-duacs_PT1S" \
        --regex ".*/20(18|19|20|21|22)/[0-9]{2}/.*" \
        --output-directory "$1" \
        --skip-existing --disable-progress-bar --log-level WARN
    echo "$mission: $(find "$1" -path "*_${mission}-l3*" -name '*.nc' | wc -l) files"
done
