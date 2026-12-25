# ERA5 climatology prior provenance

Regime-binned climatological means, standard deviations and **joint** correlations of
`[T, ln VMR_H₂O, ln VMR_O₃, T_skin]`, consumed by `climatology_regime` and
`climatology_prior` in `src/Estimation/climatology.jl`.

`build_sa` (`src/Estimation/sa_builder.jl`) builds `Sₐ` parametrically — a fixed
correlation in log-pressure with a scalar σ per field and **no cross-field covariance**.
These tables supply what that construction cannot: temperature variance that varies with
height, and the T–H₂O correlation.

68 of a possible 72 files, `era5_clim_b<1..6>_<djf|mam|jja|son>_<low|mid|high>.csv`,
19–45 kB each (~2.3 MB total). They **ship with the package** — no download, no account, no API key.

## Files

One per regime: 6 latitude bands × 4 calendar seasons × 3 surface classes.

| Band | Latitude range | | Season | Months |
|------|----------------|-|--------|--------|
| 1 | 90°S – 60°S | | `djf` | 12, 1, 2 |
| 2 | 60°S – 30°S | | `mam` | 3, 4, 5 |
| 3 | 30°S – 0° | | `jja` | 6, 7, 8 |
| 4 | 0° – 30°N | | `son` | 9, 10, 11 |
| 5 | 30°N – 60°N | | | |
| 6 | 60°N – 90°N | | | |

### Surface classes

Latitude alone mixes atmospheres that share nothing but a parallel. Band 1 is 43 %
Southern Ocean at a median 999 hPa and 57 % Antarctic plateau at a median 704 hPa — two
populations 300 hPa apart whose blended mean describes neither and whose variance is
inflated by the gap between them. Greenland does the same to band 6, Tibet and the
Cordillera to band 5.

So a regime is `(band, season, surface class)`, where the class is a half-open
surface-pressure bin and **its lower edge is also the table's pressure floor**:

| Class | `p_sfc` bin | floor | levels | state dim |
|-------|-------------|-------|--------|-----------|
| `low`  | ≥ 950 hPa    | 950 | 35 | 106 |
| `mid`  | 800 – 950 hPa | 800 | 29 |  88 |
| `high` | 500 – 800 hPa | 500 | 22 |  67 |

Because every column in a bin has `p_sfc` at or above the bin's lower edge, every level
in the table is above ground for every column that contributed to it. No level is ever
filled by ERA5's below-ground extrapolation, and — unlike a global surface-pressure cut —
no weather is excluded to achieve that. Columns below 500 hPa (Himalayan and Andean
summits) are dropped; nothing in the IASI workflow sounds them.

An elevated table is **withheld** when its sample cannot support a covariance, and
`climatology_regime` then falls back to a coarser class, which is always safe — a coarser
class has a *lower* floor, so its grid is a subset of the finer one's. Two guards:

- **Profile count** under `3 ×` the table's dimension. At `n/dim` near 1 the sample
  correlation is full rank on paper and numerically singular in fact (measured: λ_min
  between 4.8e-07 and −3.0e-15 below `n/dim` 1.5, against ≥ 1.1e-04 above it).
- **Effective sample** — independent grid columns, `n_eff = n / n_time` — under 10, or a
  Ledoit-Wolf shrinkage `alpha_lw` above 0.5. The profile count alone overstates
  independence: band 2 is almost all ocean, and `b2_*_high` held 540 profiles (clearing
  `3 × 67 = 201`) from just **three** columns seen 180 times, with `alpha_lw = 1.0` —
  "discard the sample correlation entirely". Those four tables are withheld and fall
  back to `b2_*_mid`.

Some written tables are still thin — `b3_*_high` and `b4_*_high` rest on 22–27 columns,
`b2_*_mid` on about 30, fewer than their 67 or 88 state elements — and carry `alpha_lw`
of 0.16–0.47. They passed every physical check and are shipped, but their headers record
`n_eff` and `alpha_lw`. That advisory is more cautious than the held-out scores: on ERA5
2021–22 these twelve tables did best at `α` = 0.001–0.02, like the well-sampled ones, so
`climatology_prior` uses one default (0.02) throughout. Those years test new times at the
same grid columns, not new places, so a larger `α` is still reasonable for a scene far
from the few columns a thin table rests on.

Seasons are by **calendar month in both hemispheres**, never flipped. The latitude band
already carries the hemisphere, so southern summer is `(band ≤ 3, :djf)`. Flipping would
make the `(lat, month) → regime` lookup non-obvious and is a classic source of silent
sign errors.

## Format

Sectioned plain text, parsed by `_read_climatology`. A `#` header carries provenance,
then `[LEVELS]` (one row per pressure level), `[SCALARS]` (T_skin), and `[CORR]` — the
lower triangle of the joint correlation, row-major, as integers scaled by `corr_scale`.

Block order within the correlation is `T(n), lnH₂O(n), lnO₃(n), T_skin(1)`, where `n` is
the class's level count — so the state dimension is 106, 88 or 67, not a fixed 112. The
header carries `surface_class`, `p_sfc_lo`/`p_sfc_hi`, `pressure_floor_hPa` and
`n_levels`; the loader checks that no level lies below the declared floor.

`corr_scale` is **1e6, and that matters**. At 1e4 the rounding perturbs a 112×112
correlation by roughly `√n·5e-5 ≈ 1e-3` in spectral norm; atmospheric profiles correlate
at ρ > 0.99 between adjacent levels, so their smallest eigenvalues are genuinely tiny and
the round-trip lands *non-positive-semidefinite* — which makes `Sₐ` non-invertible in
`optimal_estimation`. The loader additionally clips any residual negative tail and errors
if the required correction exceeds what quantization can explain.

## Source

ARCO-ERA5, the analysis-ready cloud-optimized copy of ERA5 on Google Cloud Public Data:

    gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3

**It must be this store.** Verified against the bucket on 2026-09-20:

- `ar/1959-2023_01_10-full_37-1h-0p25deg-chunk-1.zarr` carries **neither ozone nor skin
  temperature** — its 3-D variables are geopotential, potential vorticity, humidity,
  temperature and the three wind components. It also declares its coordinate arrays in
  consolidated `.zmetadata` while never writing the chunk data, so `level` and `time`
  read back as fill value (all zeros) **with no error raised**, which selects zero
  timesteps from an all-zero axis.
- `ar/1959-2022-full_37-1h-0p25deg-chunk-1.zarr-v2` has working coordinates but is
  missing the same two variables.
- `-v3` is the only store carrying all five. Its time axis is preallocated
  1900-01-01 … 2050-12-31 and does return fill values outside the real record (2050 is
  non-finite), but that is harmless here because timesteps are selected **by year**, and
  an all-fill read would be caught by the finiteness mask and the sample-count guard.

Variables used: `temperature`, `specific_humidity`, `ozone_mass_mixing_ratio` (37 pressure
levels), plus `skin_temperature` and `surface_pressure`.

Levels are **not** regridded. ERA5's own 37 pressure levels are shipped as-is, because
each AFGL atmosphere has its own pressure grid and a user's base profile may be anything;
the loader regrids as a congruence `W C W'`, which preserves positive-definiteness.

## Derivation

    python3 scripts/provenance/build_era5_climatology.py --years 1991 2020

Run it with `--dry-run` first: it opens the store and reports the time selection without
reading any data. Each timestep costs a full global field (~470 MB; the chunk shape is
`[1, 37, 721, 1440]`), so the cost scales with the number of **timesteps**, not with how
aggressively the sample is thinned in space. The default run reads 720 training and 48
held-out timesteps, about 360 GB, **streamed**: nothing is cached on disk.

The run is **resumable**. The 720 training timesteps are split into 10 interleaved
segments of 72 (`--segments`), each spanning all 30 years and every season, and the
running sums are checkpointed to `--state-dir` (default
`~/.cache/IRSounderLBL/era5_climatology`, ~5 MB per segment) after every timestep. Stop
it at any point and re-run the same command to carry on; at most one read is repeated.

    build_era5_climatology.py --segment 1     # one segment (~34 GB), then stop
    build_era5_climatology.py --status        # progress, offline
    build_era5_climatology.py                 # every unfinished segment, then the
                                              # held-out pass (~23 GB), then the tables

Segments may be run in any order, or on different machines sharing the state directory,
but never two processes on the same segment. They are merged in a fixed order at the end,
so the tables are byte-identical however the run was split or interrupted.
`scripts/provenance/test_build_era5_climatology.py` checks exactly that against a
synthetic store, with no network. Changing a training option (years, strides, segment
count) on an existing state directory is refused rather than mixed in. Transient read
failures are retried three times (15 s, 1 min, 4 min) before the run stops.

You do not need to run this — the outputs are committed. It needs a scientific Python
stack (`pip install xarray zarr gcsfs dask numpy`), unlike the other provenance scripts.

Reference period **1991–2020**, the WMO climate normal. Two timesteps per month (the 1st
at 12 UTC, the 15th at 00 UTC), spatially thinned to every 8th latitude and longitude
(≈2°, beyond the synoptic decorrelation scale) so samples are near-independent. The
store's time chunk is 1, so each read costs a full global field; the sample is therefore
small in time and thinned in space after reading.

Unit conversions, stated explicitly because a wet/dry mixing-ratio slip is nearly
invisible in testing and surfaces as a systematic 6 µm bias:

    r       = q / (1 − q)                                  # dry mass mixing ratio
    vmr_H2O = r·(M_dry/M_H2O) / (1 + r·(M_dry/M_H2O))       # moist basis
    vmr_O3  = mmr_O3·(M_dry/M_O3)·(1 − vmr_H2O)             # same moist basis

with `M_dry = 28.9644`, `M_H2O = 18.01528`, `M_O3 = 47.9982` g/mol. Using `q` directly in
place of `r` is a +0.06 % error in dry air, +1.0 % at tropical surface humidity and
+1.8 % in the wettest columns.

## Two means per gas — they are not interchangeable

Each gas carries both `mean_ln*` and a linear `mean_*`. The retrieval state is `log VMR`,
so `xa` must use the log mean — but `exp(mean(ln q))` is the **geometric** mean, about
`exp(−σ²/2)` below the arithmetic mean, ≈12 % dry at σ = 0.5. Anything feeding the forward
model wants the arithmetic `mean_H2O`. This is the same trap `interp_vmr`
(`src/Utils/interpolation.jl`) already documents, where log-VMR interpolation cost a
+0.4 K bias.

## Known limitations

- **ERA5 stops at 1 hPa.** About 30 % of a 50-level retrieval grid lies above it and has
  no climatology at all; the parametric prior carries the whole mesosphere there.
- **Elevated regimes are coarser and thinner.** High terrain is a small fraction of the
  globe, so `mid` and `high` tables rest on fewer profiles than `low` ones and stop
  lower (800 and 500 hPa), leaving more of the column to the parametric prior. Within a
  class, terrain on different continents is pooled: `b5_high` blends Tibet with the high
  Rockies and Andes. Same latitude, season and elevation, different continent — check
  the header's held-out `d²/n` before relying on one.
- **No level below a class floor.** Even the `low` class starts at 950 hPa, so the 1000
  and 975 hPa levels have no climatology and are filled by the parametric prior,
  conditionally extended from 950 hPa where the correlation is ρ > 0.95. That is the
  price of never using ERA5's below-ground extrapolation.
- **1991–2020 excludes recent trend** — the mean is biased cold in the troposphere
  relative to the present. σ is barely affected.
- **Effective sample size is conservative.** `n_eff` is the thinned column count, which
  understates independence loss rather than overstating it — the safe direction.
- **Clear-sky only.** No cloud or aerosol climatology, and no surface-emissivity
  climatology; ERA5 provides no basis for ε.
- **ERA5 ozone is weaker than its temperature and humidity**, and tropospheric O₃ is
  strongly skewed, so a Gaussian prior in log space is a stretch there.
- **Open water in polar winter is atypical of its own table.** `b6_djf_low` pools sea ice,
  snow-covered lowland and open sea, so `T_skin` averages 252.7 K and correlates 0.85 with
  950 hPa temperature (about 0.6 K of air per K of skin). Over ice-free sea that link can
  pull the lowest air too warm. In one clear IASI scene (Baffin Bay, December, 272 K sea under
  255 K air) the retrieved temperature below 700 hPa was 4.4 K RMS from the NOAA analysis,
  against 3.2 K with `build_sa` around the AFGL subarctic-winter profile; above 700 hPa it
  was equal or closer. Prefer a forecast first guess with `build_sa` for the boundary layer
  in such scenes.

## License

ERA5 is distributed as Copernicus Climate Change Service information under the ECMWF
Copernicus Licence, which permits redistribution and vests ownership of derived products
in their creator. These tables are derived statistics, not ERA5 fields. Attribution is
mandatory and is reproduced verbatim in every table header:

```
Contains modified Copernicus Climate Change Service information [Year].
Neither the European Commission nor ECMWF is responsible for any use that
may be made of the Copernicus information or data it contains.
```

See `LICENSES/LicenseRef-Copernicus.txt` and the `REUSE.toml` annotation.

## Citation

> Hersbach, H., Bell, B., Berrisford, P., Hirahara, S., Horányi, A., Muñoz-Sabater, J.,
> … Thépaut, J-N. (2020). *The ERA5 global reanalysis.* Quarterly Journal of the Royal
> Meteorological Society, 146(730), 1999–2049. <https://doi.org/10.1002/qj.3803>

For the analysis-ready cloud-optimized copy:

> Carver, R. W., and Merose, A. (2023). *ARCO-ERA5: An Analysis-Ready Cloud-Optimized
> Reanalysis Dataset.* 22nd Conference on AI for Env. Science, AMS.

Licence terms: <https://apps.ecmwf.int/datasets/licences/copernicus/>
Store: <https://github.com/google-research/arco-era5>
