# ERA5 climatology prior provenance

Regime-binned climatological means, standard deviations and **joint** correlations of
`[T, ln VMR_H₂O, ln VMR_O₃, T_skin]`, consumed by `climatology_regime` and
`climatology_prior` in `src/Estimation/climatology.jl`.

`build_sa` (`src/Estimation/sa_builder.jl`) builds `Sₐ` parametrically — a Matérn
correlation in log-pressure with a scalar σ per field and **no cross-field covariance**.
These tables supply what that construction cannot: temperature variance that varies with
height, and the T–H₂O correlation.

24 files, `era5_clim_b<1..6>_<djf|mam|jja|son>.csv`, ~32 kB each (~0.8 MB total). They
**ship with the package** — no download, no account, no API key.

## Files

One per regime: 6 latitude bands × 4 calendar seasons.

| Band | Latitude range | | Season | Months |
|------|----------------|-|--------|--------|
| 1 | 90°S – 60°S | | `djf` | 12, 1, 2 |
| 2 | 60°S – 30°S | | `mam` | 3, 4, 5 |
| 3 | 30°S – 0° | | `jja` | 6, 7, 8 |
| 4 | 0° – 30°N | | `son` | 9, 10, 11 |
| 5 | 30°N – 60°N | | | |
| 6 | 60°N – 90°N | | | |

Seasons are by **calendar month in both hemispheres**, never flipped. The latitude band
already carries the hemisphere, so southern summer is `(band ≤ 3, :djf)`. Flipping would
make the `(lat, month) → regime` lookup non-obvious and is a classic source of silent
sign errors.

## Format

Sectioned plain text, parsed by `_read_climatology`. A `#` header carries provenance,
then `[LEVELS]` (one row per pressure level), `[SCALARS]` (T_skin), and `[CORR]` — the
lower triangle of the joint correlation, row-major, as integers scaled by `corr_scale`.

Block order within the correlation is `T(37), lnH₂O(37), lnO₃(37), T_skin(1)` = 112.

`corr_scale` is **1e6, and that matters**. At 1e4 the rounding perturbs a 112×112
correlation by roughly `√n·5e-5 ≈ 1e-3` in spectral norm; atmospheric profiles correlate
at ρ > 0.99 between adjacent levels, so their smallest eigenvalues are genuinely tiny and
the round-trip lands *non-positive-semidefinite* — which makes `Sₐ` non-invertible in
`optimal_estimation`. The loader additionally clips any residual negative tail and errors
if the required correction exceeds what quantization can explain.

## Source

ARCO-ERA5, the analysis-ready cloud-optimized copy of ERA5 on Google Cloud Public Data:

    gs://gcp-public-data-arco-era5/ar/1959-2023_01_10-full_37-1h-0p25deg-chunk-1.zarr

The **frozen dated** store, deliberately. The rolling `...chunk-1.zarr-v3` store
preallocates its time axis out to 2051-01-01 and returns fill values past the real data,
so index-based slicing of it silently yields garbage.

Variables used: `temperature`, `specific_humidity`, `ozone_mass_mixing_ratio` (37 pressure
levels), plus `skin_temperature` and `surface_pressure`.

Levels are **not** regridded. ERA5's own 37 pressure levels are shipped as-is, because
each AFGL atmosphere has its own pressure grid and a user's base profile may be anything;
the loader regrids as a congruence `W C W'`, which preserves positive-definiteness.

## Derivation

    python3 scripts/provenance/build_era5_climatology.py --years 1991 2020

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
- **Marine and lowland bias.** Columns with surface pressure below 1000 hPa are excluded
  (`--min-surface-pressure`), because ERA5 extrapolates pressure levels below ground and
  that is badly behaved for specific humidity. The prior is correspondingly less
  appropriate over high terrain.
- **1991–2020 excludes recent trend** — the mean is biased cold in the troposphere
  relative to the present. σ is barely affected.
- **Effective sample size is conservative.** `n_eff` is the thinned column count, which
  understates independence loss rather than overstating it — the safe direction.
- **Clear-sky only.** No cloud or aerosol climatology, and no surface-emissivity
  climatology; ERA5 provides no basis for ε.
- **ERA5 ozone is weaker than its temperature and humidity**, and tropospheric O₃ is
  strongly skewed, so a Gaussian prior in log space is a stretch there.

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
