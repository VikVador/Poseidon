# Diagnostics

One job generates one ensemble (one date, one kind of observations), writes its summary and discards its members.

```bash
python run_ensembles.py -c configs/posterior-y.yml --dry               # number of dates left to compute
python run_ensembles.py -c configs/posterior-y.yml -d 2021-07-15      # one date, to test
python run_ensembles.py -c configs/posterior-y.yml                    # every date, one job per date
```

Launching again only computes the dates that have no `summary.npz`.

## Experiments

| Name | Observations | Dates | Members |
| --- | --- | --- | --- |
| `prior` | none | 191 days of the year (MM-DD) | 128 |
| `posterior-y` | `y`: drawn from the simulation, grid and noise of each satellite product | 188 days of 2021-2022 | 128 |
| `posterior-ystar` | `ystar`: the same noise, on the grid of the simulation | 188 days of 2021-2022 | 128 |
| `posterior-L3` | real satellite products, with their gaps | days of 2018-2022 with an in situ profile | 64 |
| `posterior-L4` | real satellite products, without gaps | days of 2018-2022 with an in situ profile | 64 |

The solver of the posteriors makes 2 iterations on observations divided by their noise (`iterations`, `whiten`). The mean of
the real sea surface height is removed from the observations and from the states of the model (`centered`): the mean level
of the basin varies from day to day in the satellite, up to 18 cm away from the simulation.

One job needs 1 GPU (21.5 GB), 4 CPUs and 6.4 GB of memory: about 18 min for the prior, 72 min for `y` and `ystar` and 36 min
for `L3` and `L4`.

## From the results to the figures

```bash
export PYTHONPATH=<this repository>
python gather.py                          # numbers of the figures, in PATH_RESULTS/gathered
python figures.py --only m05_skill        # one or several figures, all of them without --only
```

## Results

`PATH_RESULTS/<name>/<date>/summary.npz`, in physical units (mmol/m³, mg/m³, psu, °C, m). Channels C = 129: oxygen,
chlorophyll, salinity, temperature (32 levels each), sea surface height. M members, R days of the simulation compared
with the ensemble, T = 9 thresholds, level 33 = seafloor.

| Array | Shape | Content |
| --- | --- | --- |
| `mean`, `std` | (C, Y, X) | mean and standard deviation of the members, NaN on land |
| `truth` | (R) | days of the simulation compared (the prior: the same day of 2021 and 2022) |
| `hypoxic` | (T, 33, Y, X) | number of members below each threshold |
| `true_positive`, `false_positive` | (R, M, 2, T, 33) | cells, per day, member, region (domain, shelf), threshold and level |
| `positive`, `cells` | (R, 2, 33) | hypoxic cells and valid cells of the simulation |
| `spectra`, `wavelengths` | (C, K), (K) | mean power spectrum of the members [km] |
| `wasserstein` | (C) | prior only: distance to the same day of 1998-2017, in standard deviations |
| `columns`, `profile` | (P, M, 4, 32), (P) | water columns at the in situ profiles, index in the table of profiles |
| `misfit`, `observed` | (M, V), (V) | posteriors only: squared distance to each product, in units of its noise |
| `members`, `seconds` | () | number of members and duration of the generation |

`observations.npz` holds the observations that were used. `members.npy` holds 16 members, only on the dates kept for
the figures of samples.
