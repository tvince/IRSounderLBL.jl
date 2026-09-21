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

# Surface-pressure classes. A regime is (latitude band, season, surface class), because
# latitude alone mixes atmospheres that share nothing but a parallel: band 1 is 43%
# Southern Ocean at ~999 hPa and 57% Antarctic plateau at ~704 hPa, two populations 300
# hPa apart whose blended mean describes neither.
#
# Each class is a half-open surface-pressure bin, and its LOWER EDGE is also its
# pressure floor: every column in the bin has p_sfc >= that edge, so every level at or
# above it is real air for every contributing column. That is what removes the need for
# a global --min-surface-pressure cut, and with it the conditional-sampling bias the cut
# introduced (keeping only the anticyclonic tail of a stormy region).
#
#   name    p_sfc bin (hPa)    floor   levels   dim
#   low     >= 950             950     35       106
#   mid     800 - 950          800     29        88
#   high    500 - 800          500     22        67
#
# Columns below 500 hPa (Himalayan and Andean summits) are dropped: too few for their own
# covariance, and nothing in the IASI workflow sounds them.
# A covariance needs more than n > dim. At n/dim just above 1 the sample correlation is
# full rank on paper and numerically singular in fact: measured on the trial set, the
# four tables with n/dim < 1.5 had lambda_min between 4.8e-07 and -3.0e-15, while every
# table at n/dim >= 1.5 had lambda_min >= 1.1e-04 - three orders of magnitude apart, a
# sharp cliff. Require 3x so the empirical block carries information rather than noise.
# Every class clears this at full-run volume; it only bites on short trial runs.
MIN_SAMPLE_RATIO = 3.0

SURFACE_CLASSES = (("low", 950.0, float("inf")),
                   ("mid", 800.0, 950.0),
                   ("high", 500.0, 800.0))

FORMAT_VERSION = 2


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


def matern_prior(levels, sigma_T=2.0, sigma_vmr=0.5, L_T=1.0, L_vmr=1.0, sigma_tsfc=2.0,
                 jitter=1e-6):
    """build_sa's default prior on `levels`: Matern-5/2 in log-pressure, scalar sigma per
    field, no cross-field covariance.

    This duplicates `_corr(Val(:matern52), r)` and `_corr_block` from
    src/Estimation/sa_builder.jl. The duplication is deliberate - the holdout statistic
    has to be computable by the generator alone, with no Julia in the loop - but it is a
    second copy of a formula, so keep it in step with the Julia one.
    """
    x = np.log(np.asarray(levels, dtype=np.float64))
    n = len(x)

    def block(sig, L):
        r = np.abs(x[:, None] - x[None, :]) / L
        c = (1.0 + np.sqrt(5.0) * r + 5.0 * r ** 2 / 3.0) * np.exp(-np.sqrt(5.0) * r)
        return (sig ** 2) * c

    dim = 3 * n + 1
    S = np.zeros((dim, dim))
    S[0:n, 0:n] = block(sigma_T, L_T)
    S[n:2 * n, n:2 * n] = block(sigma_vmr, L_vmr)
    S[2 * n:3 * n, 2 * n:3 * n] = block(sigma_vmr, L_vmr)
    S[-1, -1] = sigma_tsfc ** 2

    # Jitter is NOT cosmetic here. Matern-5/2 at L=1 on 35 levels is condition 1.5e10
    # (lambda_min 4.7e-09) - it declares fine vertical structure essentially impossible,
    # so any real residual with a component in those directions sends d2 to ~3e4. That
    # measures the kernel's near-null space, not its physics, and scoring the
    # climatology against it would be a strawman win. build_sa exposes `jitter` for
    # exactly this; 1e-6 brings the condition number to ~2e7 and the comparison then
    # reflects calibration. Note this is a DEPARTURE from build_sa's own default of 0 -
    # the shipped default really is the badly conditioned one.
    if jitter > 0:
        S[np.diag_indices_from(S)] *= (1.0 + jitter)
    return S


class Holdout:
    """Streaming prior-consistency statistics for one regime.

    Two numbers, because one is not enough.

    **d2/n.** For a calibrated Gaussian prior a held-out truth gives
    d2 = (x-xa)' Sa^-1 (x-xa) ~ chi2_n, so E[d2]/n = 1. With z = L^-1 (x-xa),

        E[d2]/n = ||mean(z)||^2 / n  +  mean(var(z))
                   the mean is off       the spread is wrong

    and the two want different fixes, so the split is reported. The identity is exact:
    E[z_i^2] = var(z_i) + mean(z_i)^2.

    **But d2/n is blind to correlation.** E[d2]/n = tr(Sa^-1 Sigma)/n, and any Sa with
    the right diagonal gives tr(D^-1 Sigma) = sum_i Sigma_ii/Sigma_ii = n exactly, however
    wrong its off-diagonals are. Measured: a diagonal prior scored 1.0008 on a sample with
    strong correlations. Since the cross-field blocks are the entire point of these
    tables, d2/n alone would grade them on the one thing they are not for.

    **nll/n.** The proper score, (d2 + logdet Sa)/n, dropping the constant n*log(2*pi).
    Hadamard: det Sa <= prod Sa_ii with equality only when Sa is diagonal, so among priors
    sharing a diagonal the one that captures real correlation has the smaller logdet and
    wins. Not self-normalizing - compare priors on the same sample, lower is better.
    """

    def __init__(self, dim, Lc, Lm):
        self.dim = dim
        self.Lc, self.Lm = Lc, Lm
        self.logdet_c = 2.0 * float(np.log(np.diag(Lc)).sum())
        self.logdet_m = 2.0 * float(np.log(np.diag(Lm)).sum())
        # Condition of each prior, reported so a reader can tell a calibration result
        # from a conditioning artefact.
        self.cond_c = float(np.linalg.cond(Lc)) ** 2
        self.cond_m = float(np.linalg.cond(Lm)) ** 2
        self.n = 0
        self.sz = np.zeros(dim)
        self.sz2 = np.zeros(dim)
        self.d2 = 0.0            # climatology prior
        self.d2_par = 0.0        # flat-sigma Matern baseline, SAME mean

    def add(self, R):
        """R is (n_samples, dim) of x - xa."""
        z = np.linalg.solve(self.Lc, R.T).T
        self.n += z.shape[0]
        self.sz += z.sum(axis=0)
        self.sz2 += (z ** 2).sum(axis=0)
        self.d2 += float((z ** 2).sum())
        zm = np.linalg.solve(self.Lm, R.T).T
        self.d2_par += float((zm ** 2).sum())

    def report(self):
        if self.n == 0:
            return None
        mean_z = self.sz / self.n
        var_z = self.sz2 / self.n - mean_z ** 2
        d2n = self.d2 / (self.n * self.dim)
        d2n_par = self.d2_par / (self.n * self.dim)
        return dict(n=self.n, d2n=d2n,
                    cond=self.cond_c, cond_par=self.cond_m,
                    bias=float(mean_z @ mean_z) / self.dim,
                    spread=float(var_z.mean()),
                    d2n_par=d2n_par,
                    nll=d2n + self.logdet_c / self.dim,
                    nll_par=d2n_par + self.logdet_m / self.dim)


def write_regime(path, band, season, levels, mean, sd, corr, h2o_lin, o3_lin,
                 n, n_time, n_eff, alpha_lw, eigs, args, holdout,
                 sclass="low", p_lo=950.0, p_hi=float("inf")):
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
        w(f"# surface_class: {sclass}  p_sfc_lo: {p_lo:g}  p_sfc_hi: {p_hi:g}  "
          f"pressure_floor_hPa: {p_lo:g}  n_levels: {n_lev}\n")
        w(f"# lat_stride: {args.lat_stride}  lon_stride: {args.lon_stride}  "
          f"min_surface_pressure_hPa: {args.min_surface_pressure}\n")
        w(f"# alpha_lw: {alpha_lw:.4f}  eigmin_corr: {eigs.min():.3e}  "
          f"corr_scale: {CORR_SCALE:g}\n")
        w(f"# eigvals_top10: {','.join(f'{v:.4f}' for v in eigs[::-1][:10])}\n")
        if holdout is not None:
            w(f"# holdout: years {args.holdout_years[0]}-{args.holdout_years[1]}  "
              f"n_holdout: {holdout['n']}\n")
            w(f"# holdout d2_over_n: {holdout['d2n']:.4f}  bias: {holdout['bias']:.4f}  "
              f"spread: {holdout['spread']:.4f}  matern_flat_d2_over_n: "
              f"{holdout['d2n_par']:.4f}\n")
            w(f"# holdout nll_over_n: {holdout['nll']:.4f}  matern_flat_nll_over_n: "
              f"{holdout['nll_par']:.4f}   (proper score, lower is better; d2 alone is "
              f"blind to correlation)\n")
            w(f"# holdout cond_Sa: {holdout['cond']:.3e}  matern_flat_cond_Sa: "
              f"{holdout['cond_par']:.3e}  (matern baseline carries jitter=1e-6; "
              f"build_sa's own default of 0 is condition ~1.5e10)\n")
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
    p.add_argument("--min-surface-pressure", type=float, default=500.0,
                   help="hard floor (hPa): columns below it are dropped entirely. This is "
                        "NOT the old lowland filter - surface classes now carry their own "
                        "pressure floors, so no column contributes to a level that is "
                        "below its own ground. Only extreme terrain is excluded")
    p.add_argument("--out", default=os.path.join("data", "climatology"))
    p.add_argument("--skip-holdout", action="store_true",
                   help="do not read the held-out years; tables then ship without the "
                        "prior-consistency statistic")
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
    # Level subset per class: every level at or above the class's floor. `levels` is
    # surface-first descending, so these are contiguous tails of the axis.
    lev_sel = {c: np.flatnonzero(levels <= p_lo) for c, p_lo, _ in SURFACE_CLASSES}
    for c, p_lo, _ in SURFACE_CLASSES:
        print(f"  class {c:>4}: floor {p_lo:6.0f} hPa -> {len(lev_sel[c])} levels, "
              f"dim {3 * len(lev_sel[c]) + 1}")
    acc = {(b, s, c): Accumulator(3 * len(lev_sel[c]) + 1, len(lev_sel[c]))
           for b in range(1, N_BANDS + 1) for s in SEASONS
           for c, _, _ in SURFACE_CLASSES}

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
            spb, tsb, okb = sp[rows, :], ts[rows, :], ok[rows, :]
            for cname, p_lo, p_hi in SURFACE_CLASSES:
                m = okb & (spb >= p_lo) & (spb < p_hi)
                if not m.any():
                    continue
                ksel = lev_sel[cname]
                nlc = len(ksel)
                # (lev, lat, lon) -> (n_samples, lev) on this class's levels only.
                pick = lambda A: A[ksel][:, rows, :].reshape(nlc, -1).T[m.ravel()]
                V, vh, vo = build_state(pick(T), pick(q), pick(o3),
                                        tsb.ravel()[m.ravel()])
                good = np.isfinite(V).all(axis=1)
                a = acc[(bi, season, cname)]
                a.add(V[good], vh[good], vo[good])
                a.n_time += 1
        if c % 25 == 0 or c == len(t_idx):
            print(f"  [{c}/{len(t_idx)}] {str(ds.time.values[ti])[:13]}")

    print("\nwriting regimes")
    print("  profile counts by band x season x surface class:")
    for b in range(1, N_BANDS + 1):
        for cname, _, _ in SURFACE_CLASSES:
            row = "  ".join(f"{s}={acc[(b, s, cname)].n:>7,}" for s in SEASONS)
            print(f"    b{b} {cname:>4}: {row}")

    # A regime with fewer profiles than its own dimension has a singular sample
    # covariance, and an EMPTY one divides by zero in finish(). Neither is caught
    # downstream: NaN < -1e-10 is False, so the PSD test below waves a NaN table
    # through and it is written looking like a success.
    #
    # An absent elevated class is LEGITIMATE - band 2 is almost all ocean, so there is
    # no mid or high terrain to sample - so those are skipped with a note. A thin `low`
    # class is a real failure: every band has lowland.
    written, skipped, thin_low = [], {}, {}
    for b in range(1, N_BANDS + 1):
        for s_ in SEASONS:
            for cname, p_lo, p_hi in SURFACE_CLASSES:
                a = acc[(b, s_, cname)]
                d = a.dim
                if a.n < MIN_SAMPLE_RATIO * d:
                    (thin_low if cname == "low" else skipped).setdefault((b, s_, cname), a.n)
    if thin_low:
        listing = "\n".join(f"    b{b}_{s_}_{c}: {n} profiles"
                             for (b, s_, c), n in sorted(thin_low.items()))
        raise RuntimeError(
            f"{len(thin_low)} LOW-class regime(s) have fewer than "
            f"{MIN_SAMPLE_RATIO:g}x their dimension in profiles:\n{listing}\n"
            "  Every band has lowland, so this is a sampling failure, not absent "
            "terrain. Widen the sample: more timesteps (--years / --time-stride) or "
            "finer --lat-stride/--lon-stride.")
    if skipped:
        print(f"\n  {len(skipped)} elevated regime(s) skipped - absent terrain, or "
              f"fewer than {MIN_SAMPLE_RATIO:g}x dim profiles:")
        for (b, s_, c), n in sorted(skipped.items()):
            print(f"    b{b}_{s_}_{c}: {n} profiles")

    # Finish every kept regime BEFORE the holdout pass: scoring a held-out profile
    # needs that regime's Cholesky factor, which only exists once training is done.
    print()
    fin = {}
    for b in range(1, N_BANDS + 1):
        for s_ in SEASONS:
            for cname, p_lo, p_hi in SURFACE_CLASSES:
                key = (b, s_, cname)
                if key in skipped:
                    continue
                a = acc[key]
                d = a.dim
                klev = levels[lev_sel[cname]]
                mean, sd, corr, h2o_lin, o3_lin = a.finish()
                eigs = np.linalg.eigvalsh(corr)
                if not np.isfinite(corr).all():
                    raise RuntimeError(f"b{b}_{s_}_{cname}: correlation has non-finite entries")
                if eigs.min() < -1e-10:
                    raise RuntimeError(f"b{b}_{s_}_{cname}: correlation not PSD ({eigs.min():.2e})")
                cov = corr * np.outer(sd, sd)
                try:
                    Lc = np.linalg.cholesky(cov)
                except np.linalg.LinAlgError as exc:
                    raise RuntimeError(
                        f"b{b}_{s_}_{cname}: covariance is not positive-definite, so the "
                        f"holdout statistic cannot be computed ({exc})") from exc
                fin[key] = dict(mean=mean, sd=sd, corr=corr, h2o=h2o_lin, o3=o3_lin,
                                eigs=eigs, klev=klev, cov=cov, d=d, n=a.n,
                                n_time=a.n_time, p_lo=p_lo, p_hi=p_hi,
                                Lc=Lc, Lm=np.linalg.cholesky(matern_prior(klev)))

    # ---- held-out prior consistency -------------------------------------------------
    # E[d2]/n = 1 for a calibrated prior. Scored against the SAME mean for both priors,
    # so the number isolates the covariance: does the climatological covariance describe
    # the real spread better than build_sa's flat-sigma Matern?
    hold = {}
    if args.holdout_years and not args.skip_holdout:
        h_idx, _, h_mon = select_times(ds, args.holdout_years[0], args.holdout_years[1],
                                       args.time_stride)
        print(f"  holdout {args.holdout_years[0]}-{args.holdout_years[1]}: "
              f"{len(h_idx)} timesteps")
        hold = {k: Holdout(v["d"], v["Lc"], v["Lm"]) for k, v in fin.items()}
        for c, ti in enumerate(h_idx, 1):
            season = MONTH_SEASON[int(h_mon[ti])]
            sel = dict(time=ti, latitude=slice(None, None, args.lat_stride), longitude=lon_sl)
            T = ds.temperature.isel(**sel).values[order]
            q = ds.specific_humidity.isel(**sel).values[order]
            o3 = ds.ozone_mass_mixing_ratio.isel(**sel).values[order]
            ts = ds.skin_temperature.isel(**sel).values
            sp = ds.surface_pressure.isel(**sel).values / 100.0
            ok = np.isfinite(sp) & (sp >= args.min_surface_pressure) & np.isfinite(ts)
            for bi in range(1, N_BANDS + 1):
                rows = np.flatnonzero(band_of_lat == bi)
                if rows.size == 0:
                    continue
                spb, tsb, okb = sp[rows, :], ts[rows, :], ok[rows, :]
                for cname, p_lo, p_hi in SURFACE_CLASSES:
                    key = (bi, season, cname)
                    if key not in fin:
                        continue
                    m = okb & (spb >= p_lo) & (spb < p_hi)
                    if not m.any():
                        continue
                    ksel = lev_sel[cname]
                    nlc = len(ksel)
                    pick = lambda A: A[ksel][:, rows, :].reshape(nlc, -1).T[m.ravel()]
                    V, _, _ = build_state(pick(T), pick(q), pick(o3), tsb.ravel()[m.ravel()])
                    V = np.asarray(V, dtype=np.float64)
                    V = V[np.isfinite(V).all(axis=1)]
                    if V.shape[0]:
                        hold[key].add(V - fin[key]["mean"])
            if c % 25 == 0 or c == len(h_idx):
                print(f"  [holdout {c}/{len(h_idx)}]")

    print()
    for key in sorted(fin):
        b, s_, cname = key
        v = fin[key]
        d, klev = v["d"], v["klev"]
        # n_eff is the thinned column count, deliberately conservative. Understating
        # it makes the advisory alpha_lw too large, which is the safe direction.
        n_eff = v["n"] // max(v["n_time"], 1)
        alpha_lw = ledoit_wolf_alpha(v["cov"], n_eff, np.eye(d))
        rep = hold[key].report() if key in hold else None
        path = os.path.join(args.out, f"era5_clim_b{b}_{s_}_{cname}.csv")
        write_regime(path, b, s_, klev, v["mean"], v["sd"], v["corr"], v["h2o"], v["o3"],
                     v["n"], v["n_time"], n_eff, alpha_lw, v["eigs"], args, rep,
                     sclass=cname, p_lo=v["p_lo"], p_hi=v["p_hi"])
        written.append(path)
        extra = (f"  d2/n={rep['d2n']:.2f}(m {rep['d2n_par']:.2f})  "
                 f"nll/n={rep['nll']:.2f}(m {rep['nll_par']:.2f})") if rep else ""
        print(f"  b{b}_{s_}_{cname:<4} n={v['n']:>8,}  dim {d:>3}  "
              f"sd_T(sfc)={v['sd'][0]:5.2f} K  a_lw={alpha_lw:.3f}{extra}")
    print(f"\n  {len(written)} tables written to {args.out}")

    # Sanity gate: tropical surface H2O must land where AFGL says it does. A wet/dry
    # mixing-ratio slip would show up here and nowhere else.
    # Use the LOW class: its first level is 950 hPa, near enough the surface for the
    # AFGL comparison, and it is the only class guaranteed to be populated.
    ta = acc[(4, "jja", "low")]
    trop = ta.h2o_lin / max(ta.n, 1)
    if not (0.005 < trop[0] < 0.035):
        raise RuntimeError(f"tropical vmr_H2O at 950 hPa = {trop[0]:.4e}, expected "
                           "~0.015-0.03 (compare data/afgl_tropical_50lev.csv) - check "
                           "the specific-humidity conversion")
    print(f"\ntropical vmr_H2O at 950 hPa = {trop[0]:.4e}  (AFGL tropical surface: 2.59e-02)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
