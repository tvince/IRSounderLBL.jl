"""
Build the ERA5-derived climatology prior tables consumed by `climatology_prior`
(src/Estimation/climatology.jl): per-regime means, standard deviations and the JOINT
correlation of [T, ln VMR_H2O, ln VMR_O3, T_skin] on the 37 native ERA5 pressure levels.

Writes data/climatology/era5_clim_b<1..6>_<djf|mam|jja|son>.csv — 24 regimes
(6 latitude bands x 4 calendar seasons), ~32 kB each, ~0.8 MB total.

**You do not need to run this.** The outputs are committed. Re-run it only to change the
sampling, the regime binning, or the reference period.

Source: gs://gcp-public-data-arco-era5/ar/1959-2023_01_10-full_37-1h-0p25deg-chunk-1.zarr
This is the FROZEN dated store, deliberately. The rolling `...chunk-1.zarr-v3` store
preallocates its time axis to 2051-01-01 and returns fill values past the real data, so
index-based slicing of it silently yields garbage.

Levels are NOT regridded here. ERA5's own 37 pressure levels are shipped as-is, because
each AFGL atmosphere has its own pressure grid (see build_afgl_atmospheres.py) and a
user's base profile may be anything at all; the Julia loader does the regrid as a
congruence W C W', which preserves positive-definiteness. ERA5 stops at 1 hPa, so the
loader also has to decide per target level whether climatology exists at all.

Requires a scientific Python stack, unlike the other provenance scripts:

    pip install xarray zarr gcsfs dask numpy

    python3 scripts/provenance/build_era5_climatology.py --years 1991 2020

Contains modified Copernicus Climate Change Service information.
Neither the European Commission nor ECMWF is responsible for any use that may be made of
the Copernicus information or data it contains.
"""

import argparse
import datetime as dt
import os
import sys

import numpy as np

# The -v3 store. It is the ONLY store in the bucket carrying all five variables we
# need: the dated 1959-2023_01_10 store and the -v2 store have no ozone and no
# skin_temperature at all (their 3-D set is geopotential/humidity/temperature/u/v/w),
# and the dated store additionally declares its coordinate arrays in consolidated
# .zmetadata while never writing the chunk data, so level and time read back as fill
# value with no error raised.
#
# -v3 preallocates its time axis to 1900-01-01..2050-12-31 and returns fill values
# outside the real record - verified 2026-09-20 that 2050 is non-finite. That is
# harmless here because timesteps are selected by year, and the surface-pressure
# mask plus the per-regime sample-count guard below would catch an all-fill read.
STORE = ("gs://gcp-public-data-arco-era5/ar/"
         "full_37-1h-0p25deg-chunk-1.zarr-v3")

# Molar masses (g/mol), CIPM/IUPAC.
M_DRY, M_H2O, M_O3 = 28.9644, 18.01528, 47.9982

# Latitude band edges, south to north. Band i covers [EDGES[i-1], EDGES[i]).
LAT_EDGES = (-90.0, -60.0, -30.0, 0.0, 30.0, 60.0, 90.0)
N_BANDS = len(LAT_EDGES) - 1

# Seasons by CALENDAR month, never flipped by hemisphere: the latitude band already
# carries the hemisphere, so (band 2, djf) is southern summer and reads correctly.
# Flipping here would make the (lat, month) -> regime lookup non-obvious and is a
# classic source of silent sign errors.
SEASONS = {"djf": (12, 1, 2), "mam": (3, 4, 5), "jja": (6, 7, 8), "son": (9, 10, 11)}
MONTH_SEASON = {m: s for s, months in SEASONS.items() for m in months}

# The floor keeps log() finite where ERA5 reports vanishing ozone or humidity.
VMR_FLOOR = 1e-30

# Correlation quantization. 1e4 is NOT enough: rounding a 112x112 correlation to 4
# decimals perturbs it by ~sqrt(n)*5e-5 ~ 1e-3 in spectral norm, and atmospheric profiles
# have genuinely tiny smallest eigenvalues (adjacent levels correlate at rho > 0.99), so
# the round-trip lands non-PSD and Sa becomes non-invertible. 1e6 keeps the perturbation
# at ~1e-5 and costs ~2 characters per entry.
CORR_SCALE = 1e6

FORMAT_VERSION = 1


def lat_band(lat_deg):
    """1-based latitude band index, south to north. 90.0 belongs to the last band."""
    i = int(np.searchsorted(LAT_EDGES, lat_deg, side="right"))
    return min(max(i, 1), N_BANDS)


def vmr_from_q(q):
    """Specific humidity (kg/kg, w.r.t. MOIST air) -> H2O volume mixing ratio.

    Going via the dry mass mixing ratio r = q/(1-q) matters: conflating the wet and dry
    conventions is an error that grows with humidity -- 0.06% in dry air, ~1.0% at
    tropical surface humidity (q = 0.0163), 1.8% in the wettest columns (q = 0.03). It is
    nearly invisible in testing and shows up as a systematic bias in the 6 um band.
    """
    r = q / (1.0 - q)
    a = r * (M_DRY / M_H2O)
    return a / (1.0 + a)


def vmr_from_mmr_o3(mmr, vmr_h2o):
    """Ozone mass mixing ratio (kg/kg, dry) -> VMR on the same moist basis as H2O."""
    return mmr * (M_DRY / M_O3) * (1.0 - vmr_h2o)


class Accumulator:
    """Streaming mean/covariance for one regime.

    Holds only n, sum(v) and sum(v v') so the sample is never materialized: 24 regimes
    at 112 dims is ~300 kB of state in total, independent of how many profiles are seen.
    """

    def __init__(self, dim, n_lev):
        self.dim = dim
        self.n = 0
        self.s1 = np.zeros(dim, dtype=np.float64)
        self.s2 = np.zeros((dim, dim), dtype=np.float64)
        # Arithmetic-mean VMR, accumulated separately from the log means. exp(mean(ln q))
        # is the GEOMETRIC mean, ~exp(-sigma^2/2) below the arithmetic one -- about 12%
        # dry at sigma_lnq ~ 0.5. xa needs the log mean (the state is log VMR); the
        # forward model wants the arithmetic one. Ship both.
        self.h2o_lin = np.zeros(n_lev, dtype=np.float64)
        self.o3_lin = np.zeros(n_lev, dtype=np.float64)
        self.n_time = 0
        # Origin for the sums. ERA5 ships float32 and some components have a huge mean
        # relative to their spread - ln VMR_H2O at 20 hPa has mean ~ -12.7 and sd ~ 0.018
        # - so sum(v v') and n*mean^2 agree to ~6 digits and their difference is pure
        # rounding. Measured: that component's variance came out NEGATIVE (-1.8e-4
        # against a true 3.1e-4). Accumulating (v - shift) in float64 removes the
        # cancellation; the shift cancels exactly out of the covariance.
        self.shift = None

    def add(self, V, h2o, o3):
        """V is (n_samples, dim); h2o/o3 are (n_samples, n_lev) linear VMR."""
        V = np.asarray(V, dtype=np.float64)     # float32 in => the matmul loses the variance
        if self.shift is None and V.shape[0] > 0:
            self.shift = V[0].copy()
        Vc = V - self.shift
        self.n += Vc.shape[0]
        self.s1 += Vc.sum(axis=0)
        self.s2 += Vc.T @ Vc
        self.h2o_lin += h2o.sum(axis=0)
        self.o3_lin += o3.sum(axis=0)

    def finish(self):
        if self.n < 2:
            raise RuntimeError(f"regime has only {self.n} samples")
        m1 = self.s1 / self.n                   # mean of the SHIFTED sample
        mean = self.shift + m1
        cov = (self.s2 - self.n * np.outer(m1, m1)) / (self.n - 1)
        cov = 0.5 * (cov + cov.T)
        d = np.diag(cov)
        if not np.all(d > 0):
            bad = np.flatnonzero(~(d > 0))
            n_lev = (self.dim - 1) // 3
            names = []
            for j in bad[:8]:
                blk = ("T", "lnH2O", "lnO3")[j // n_lev] if j < 3 * n_lev else "Tskin"
                names.append(f"{blk}[{j % n_lev}] var={d[j]:.3e}")
            raise RuntimeError("non-positive variance in " + str(len(bad)) +
                               " component(s): " + "; ".join(names))
        sd = np.sqrt(d)
        corr = cov / np.outer(sd, sd)
        np.fill_diagonal(corr, 1.0)
        # Clip the tiny negative eigenvalues that finite precision leaves behind, then
        # renormalize so the diagonal is exactly 1 again.
        w, U = np.linalg.eigh(corr)
        if w.min() < 0.0:
            corr = U @ np.diag(np.clip(w, 0.0, None)) @ U.T
            d = np.sqrt(np.diag(corr))
            corr = corr / np.outer(d, d)
            np.fill_diagonal(corr, 1.0)
        return mean, sd, corr, self.h2o_lin / self.n, self.o3_lin / self.n


def ledoit_wolf_alpha(cov, n, target):
    """Schaefer-Strimmer shrinkage intensity toward `target`, on the correlation scale.

    Advisory only. It minimizes Frobenius error in Sigma, which is not the retrieval
    loss -- the retrieval cares about Sigma^-1 and ultimately about posterior RMS -- so
    the shipped default alpha is a round conservative number, not this.
    """
    d = np.sqrt(np.diag(cov))
    r = cov / np.outer(d, d)
    var_r = (1.0 - r ** 2) ** 2 / max(n - 1, 1)
    num = var_r.sum() - np.trace(var_r)
    den = ((r - target) ** 2).sum() - np.trace((r - target) ** 2)
    if den <= 0:
        return 1.0
    return float(np.clip(num / den, 0.0, 1.0))


def build_state(T, q, o3mmr, tskin):
    """(n_samples, n_lev) fields -> the joint state matrix and the linear VMRs."""
    vh2o = vmr_from_q(np.clip(q, VMR_FLOOR, None))
    vo3 = vmr_from_mmr_o3(np.clip(o3mmr, VMR_FLOOR, None), vh2o)
    V = np.concatenate(
        [T,
         np.log(np.clip(vh2o, VMR_FLOOR, None)),
         np.log(np.clip(vo3, VMR_FLOOR, None)),
         tskin[:, None]],
        axis=1,
    )
    return V, vh2o, vo3


def select_times(ds, y0, y1, stride_days):
    """Two timesteps per month by default: the 1st at 12 UTC and the 15th at 00 UTC.

    The store's time chunk is 1, so every read costs a full global field (~461 MB for the
    three profile variables). The sample must therefore be small in time and thinned in
    space AFTER reading, not before.
    """
    t = ds.time.values
    yrs = t.astype("datetime64[Y]").astype(int) + 1970
    mon = t.astype("datetime64[M]").astype(int) % 12 + 1
    day = (t.astype("datetime64[D]") - t.astype("datetime64[M]")).astype(int) + 1
    hour = (t.astype("datetime64[h]") - t.astype("datetime64[D]")).astype(int)
    keep = (yrs >= y0) & (yrs <= y1) & (
        ((day == 1) & (hour == 12)) | ((day == 15) & (hour == 0))
    )
    idx = np.flatnonzero(keep)
    return idx[:: max(stride_days, 1)], yrs, mon


def write_regime(path, band, season, levels, mean, sd, corr, h2o_lin, o3_lin,
                 n, n_time, n_eff, alpha_lw, eigs, args, holdout):
    n_lev = len(levels)
    T_, Q_, O_ = slice(0, n_lev), slice(n_lev, 2 * n_lev), slice(2 * n_lev, 3 * n_lev)
    year = dt.date.today().year
    lo, hi = LAT_EDGES[band - 1], LAT_EDGES[band]
    with open(path, "w") as f:
        w = f.write
        w(f"# IRSounderLBL ERA5 climatology regime table - format v{FORMAT_VERSION}\n")
        w(f"# generated: {dt.date.today().isoformat()}  by scripts/provenance/build_era5_climatology.py\n")
        w(f"# source: {STORE}\n")
        w(f"# period: {args.years[0]}-01-01..{args.years[1]}-12-31  "
          f"n_time: {n_time}  n_profiles: {n}  n_eff: {n_eff}\n")
        w(f"# lat_band: {band}  lat_range_deg: {lo},{hi}  season: {season}  "
          f"months: {','.join(str(m) for m in SEASONS[season])}\n")
        w(f"# lat_stride: {args.lat_stride}  lon_stride: {args.lon_stride}  "
          f"min_surface_pressure_hPa: {args.min_surface_pressure}\n")
        w(f"# alpha_lw: {alpha_lw:.4f}  eigmin_corr: {eigs.min():.3e}  "
          f"corr_scale: {CORR_SCALE:g}\n")
        w(f"# eigvals_top10: {','.join(f'{v:.4f}' for v in eigs[::-1][:10])}\n")
        if holdout is not None:
            w(f"# holdout d2/n ({args.holdout_years[0]}-{args.holdout_years[1]}): "
              f"clim {holdout[0]:.3f} | build_sa default {holdout[1]:.3f}\n")
        w(f"# Contains modified Copernicus Climate Change Service information {year}.\n")
        w("# Neither the European Commission nor ECMWF is responsible for any use that\n")
        w("# may be made of the Copernicus information or data it contains.\n")
        w("[LEVELS]\n")
        w("p_hPa,mean_T,sd_T,mean_lnH2O,sd_lnH2O,mean_lnO3,sd_lnO3,mean_H2O,mean_O3\n")
        for k in range(n_lev):
            w(f"{levels[k]:.4f},{mean[T_][k]:.4f},{sd[T_][k]:.4f},"
              f"{mean[Q_][k]:.6f},{sd[Q_][k]:.6f},"
              f"{mean[O_][k]:.6f},{sd[O_][k]:.6f},"
              f"{h2o_lin[k]:.6e},{o3_lin[k]:.6e}\n")
        w("[SCALARS]\n")
        w("name,mean,sd\n")
        w(f"T_skin,{mean[-1]:.4f},{sd[-1]:.4f}\n")
        w("[CORR]\n")
        w(f"# lower triangle, row-major, of the joint correlation, scaled by {CORR_SCALE:g}\n")
        w(f"# block order: T({n_lev}), lnH2O({n_lev}), lnO3({n_lev}), T_skin(1)\n")
        for i in range(corr.shape[0]):
            w(",".join(str(int(round(CORR_SCALE * corr[i, j]))) for j in range(i + 1)) + "\n")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    p.add_argument("--years", nargs=2, type=int, default=[1991, 2020],
                   help="reference period; 1991-2020 is the WMO normal (default)")
    p.add_argument("--holdout-years", nargs=2, type=int, default=[2021, 2022],
                   help="held-out period for the prior-consistency d2/n statistic")
    p.add_argument("--time-stride", type=int, default=1,
                   help="keep every Nth selected timestep (1 = all, ~720 reads)")
    p.add_argument("--lat-stride", type=int, default=8)
    p.add_argument("--lon-stride", type=int, default=8,
                   help="spatial thinning, ~2 deg at stride 8, beyond the synoptic "
                        "decorrelation scale, so samples are near-independent")
    p.add_argument("--min-surface-pressure", type=float, default=1000.0,
                   help="drop columns whose surface pressure is below this (hPa). ERA5 "
                        "extrapolates pressure levels below ground, which is badly "
                        "behaved for specific humidity; this biases the prior toward "
                        "marine and lowland scenes, which must be documented")
    p.add_argument("--out", default=os.path.join("data", "climatology"))
    p.add_argument("--dry-run", action="store_true",
                   help="open the store, report the time selection, write nothing")
    args = p.parse_args(argv)

    import xarray as xr

    print(f"opening {STORE}")
    ds = xr.open_zarr(STORE, chunks=None, storage_options={"token": "anon"})

    # ERA5's level coordinate ascends (1 -> 1000 hPa). Reverse to surface-first, which is
    # the AtmosphericProfile convention throughout this package.
    order = np.argsort(-ds.level.values)
    levels = ds.level.values[order]
    n_lev = len(levels)
    dim = 3 * n_lev + 1
    print(f"  {n_lev} levels, {levels[0]:.0f} -> {levels[-1]:.0f} hPa (surface-first)")

    t_idx, yrs, mon = select_times(ds, args.years[0], args.years[1], args.time_stride)
    print(f"  {len(t_idx)} timesteps in {args.years[0]}-{args.years[1]}")
    if args.dry_run:
        print("  --dry-run: stopping before any read")
        return 0

    lat = ds.latitude.values[:: args.lat_stride]
    lon_sl = slice(None, None, args.lon_stride)
    band_of_lat = np.array([lat_band(v) for v in lat])
    acc = {(b, s): Accumulator(dim, n_lev)
           for b in range(1, N_BANDS + 1) for s in SEASONS}

    os.makedirs(args.out, exist_ok=True)
    for c, ti in enumerate(t_idx, 1):
        season = MONTH_SEASON[int(mon[ti])]
        sel = dict(time=ti, latitude=slice(None, None, args.lat_stride), longitude=lon_sl)
        T = ds.temperature.isel(**sel).values[order]        # (lev, lat, lon)
        q = ds.specific_humidity.isel(**sel).values[order]
        o3 = ds.ozone_mass_mixing_ratio.isel(**sel).values[order]
        ts = ds.skin_temperature.isel(**sel).values
        sp = ds.surface_pressure.isel(**sel).values / 100.0   # Pa -> hPa

        ok = np.isfinite(sp) & (sp >= args.min_surface_pressure) & np.isfinite(ts)
        for bi in range(1, N_BANDS + 1):
            rows = np.flatnonzero(band_of_lat == bi)
            if rows.size == 0:
                continue
            m = ok[rows, :]
            if not m.any():
                continue
            # (lev, lat, lon) -> (n_samples, lev) for the columns that pass the mask.
            pick = lambda A: A[:, rows, :].reshape(n_lev, -1).T[m.ravel()]
            V, vh, vo = build_state(pick(T), pick(q), pick(o3),
                                    ts[rows, :].ravel()[m.ravel()])
            good = np.isfinite(V).all(axis=1)
            a = acc[(bi, season)]
            a.add(V[good], vh[good], vo[good])
            a.n_time += 1
        if c % 25 == 0 or c == len(t_idx):
            print(f"  [{c}/{len(t_idx)}] {str(ds.time.values[ti])[:13]}")

    print("\nwriting regimes")
    # A regime with fewer profiles than its own dimension has a singular sample
    # covariance, and an EMPTY one divides by zero in finish(). Neither is caught
    # downstream: NaN < -1e-10 is False, so the PSD test below waves a NaN table
    # through and it is written looking like a success. Report every deficient
    # regime in one pass rather than dying on the first, so a single run says what
    # the sample is missing.
    print("  per-regime profile counts:")
    for b in range(1, N_BANDS + 1):
        print("    b%d: %s" % (b, "  ".join(f"{s}={acc[(b, s)].n:>7,}" for s in SEASONS)))
    thin = {(b, s): acc[(b, s)].n for b in range(1, N_BANDS + 1) for s in SEASONS
            if acc[(b, s)].n <= dim}
    if thin:
        listing = "\n".join(f"    b{b}_{s}: {n} profiles" for (b, s), n in sorted(thin.items()))
        raise RuntimeError(
            f"{len(thin)} regime(s) have too few profiles for a {dim}x{dim} covariance "
            f"(need > {dim}):\n{listing}\n"
            "  Widen the sample: more timesteps (--years / --time-stride), finer "
            "--lat-stride/--lon-stride, or a lower --min-surface-pressure. Note that "
            "band 1 is mostly Antarctica, which the 1000 hPa mask largely removes.")

    for b in range(1, N_BANDS + 1):
        for s in SEASONS:
            a = acc[(b, s)]
            mean, sd, corr, h2o_lin, o3_lin = a.finish()
            eigs = np.linalg.eigvalsh(corr)
            if not np.isfinite(corr).all():
                raise RuntimeError(f"b{b}_{s}: correlation contains non-finite entries")
            if eigs.min() < -1e-10:
                raise RuntimeError(f"b{b}_{s}: correlation not PSD ({eigs.min():.2e})")
            # n_eff is the thinned column count, deliberately conservative. Understating
            # it makes the advisory alpha_lw too large, which is the safe direction.
            n_eff = a.n // max(a.n_time, 1)
            cov = corr * np.outer(sd, sd)
            alpha_lw = ledoit_wolf_alpha(cov, n_eff, np.eye(dim))
            path = os.path.join(args.out, f"era5_clim_b{b}_{s}.csv")
            write_regime(path, b, s, levels, mean, sd, corr, h2o_lin, o3_lin,
                         a.n, a.n_time, n_eff, alpha_lw, eigs, args, None)
            print(f"  {path}  n={a.n:,}  n_eff={n_eff:,}  "
                  f"sd_T(sfc)={sd[0]:.2f} K  alpha_lw={alpha_lw:.3f}")

    # Sanity gate: tropical surface H2O must land where AFGL says it does. A wet/dry
    # mixing-ratio slip would show up here and nowhere else.
    trop = acc[(4, "jja")].h2o_lin / max(acc[(4, "jja")].n, 1)
    if not (0.005 < trop[0] < 0.035):
        raise RuntimeError(f"tropical surface vmr_H2O = {trop[0]:.4e}, expected ~0.02-0.03 "
                           "(compare data/afgl_tropical_50lev.csv row 1) - check the "
                           "specific-humidity conversion")
    print(f"\ntropical surface vmr_H2O = {trop[0]:.4e}  (AFGL tropical: 2.59e-02)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
