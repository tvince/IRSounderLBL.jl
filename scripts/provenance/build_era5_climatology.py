"""
Build the ERA5-derived climatology prior tables consumed by `climatology_prior`
(src/Estimation/climatology.jl): per-regime means, standard deviations and the JOINT
correlation of [T, ln VMR_H2O, ln VMR_O3, T_skin] on the 37 native ERA5 pressure levels.

Writes data/climatology/era5_clim_b<1..6>_<djf|mam|jja|son>_<low|mid|high>.csv - up to
72 regimes (6 latitude bands x 4 calendar seasons x 3 surface-pressure classes), 19-45 kB
each, ~2.3 MB total. Absent or thin elevated classes are skipped, not written.

**You do not need to run this.** The outputs are committed. Re-run it only to change the
sampling, the regime binning, or the reference period.

Source: gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3 - the only
store in the bucket with all five variables; see STORE below for why the others fail.

Resumable. A full run reads ~770 global fields (~360 GB, streamed - nothing is cached on
disk). The training years are split into --segments (default 10) interleaved segments, and
the running sums are checkpointed to --state-dir after EVERY timestep, so the run can be
stopped at any moment (Ctrl-C, sleep, network loss) and resumed by re-running the same
command; at most one ~470 MB read is repeated. Segments are interleaved in time (segment
k takes every 10th timestep starting at the k-th), so each one spans all 30 years and all
seasons. They can be run in any order, one at a time with --segment K, or on different
machines that share the state directory (never two processes on the SAME segment). The
held-out years and the table writing run once every segment is complete, and the
held-out pass is checkpointed the same way. The result is identical however the run was
split or interrupted: segments are merged in a fixed order at the end.

    python3 scripts/provenance/build_era5_climatology.py --dry-run      # plan, no reads
    python3 scripts/provenance/build_era5_climatology.py --segment 1    # one segment
    python3 scripts/provenance/build_era5_climatology.py --status       # offline progress
    python3 scripts/provenance/build_era5_climatology.py --export-holdout  # ~23 GB, moments only
    python3 scripts/provenance/build_era5_climatology.py                # everything left

Levels are NOT regridded here. ERA5's own 37 pressure levels are shipped as-is, because
each AFGL atmosphere has its own pressure grid (see build_afgl_atmospheres.py) and a
user's base profile may be anything at all; the Julia loader does the regrid as a
congruence W C W', which preserves positive-definiteness. ERA5 stops at 1 hPa, so the
loader also has to decide per target level whether climatology exists at all.

Requires a scientific Python stack, unlike the other provenance scripts:

    pip install xarray zarr gcsfs dask numpy

    python3 scripts/provenance/build_era5_climatology.py --years 1991 2020

The self-test (numpy only, no network) is scripts/provenance/test_build_era5_climatology.py.

Contains modified Copernicus Climate Change Service information.
Neither the European Commission nor ECMWF is responsible for any use that may be made of
the Copernicus information or data it contains.
"""

import argparse
import datetime as dt
import json
import os
import sys
import time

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

# ...but the profile count above overstates independence: a regime seen as the same few
# grid columns at every timestep has n in the hundreds and almost no spatial information.
# Measured on the 1991-2020 run: b2_*_high (the southern-midlatitude high class) held 540
# profiles - clearing 3x dim = 201 - from just THREE columns, and its Ledoit-Wolf
# shrinkage came out at 1.0, i.e. "discard the sample correlation entirely". Two guards
# on the effective sample, n_eff = n / n_time (independent columns, conservative):
#   - fewer than MIN_EFF_COLUMNS columns cannot describe a regional covariance at all;
#   - alpha_lw > MAX_ALPHA_LW means the sample correlation is more noise than signal.
# A skipped elevated class falls back to the coarser class in the loader, which is safe.
MIN_EFF_COLUMNS = 10
MAX_ALPHA_LW = 0.5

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

    # ---- checkpointing --------------------------------------------------------------
    def to_arrays(self, prefix):
        """Exact float64 state under `prefix/...` keys, for np.savez."""
        shift = self.shift if self.shift is not None else np.full(self.dim, np.nan)
        return {f"{prefix}/n": np.int64(self.n), f"{prefix}/n_time": np.int64(self.n_time),
                f"{prefix}/s1": self.s1, f"{prefix}/s2": self.s2,
                f"{prefix}/h2o_lin": self.h2o_lin, f"{prefix}/o3_lin": self.o3_lin,
                f"{prefix}/shift": shift}

    @classmethod
    def from_arrays(cls, z, prefix, dim, n_lev):
        a = cls(dim, n_lev)
        if z[f"{prefix}/s2"].shape != (dim, dim):
            raise RuntimeError(f"checkpoint {prefix}: dim {z[f'{prefix}/s2'].shape} != {dim}")
        a.n, a.n_time = int(z[f"{prefix}/n"]), int(z[f"{prefix}/n_time"])
        a.s1, a.s2 = z[f"{prefix}/s1"].copy(), z[f"{prefix}/s2"].copy()
        a.h2o_lin, a.o3_lin = z[f"{prefix}/h2o_lin"].copy(), z[f"{prefix}/o3_lin"].copy()
        shift = z[f"{prefix}/shift"]
        a.shift = None if np.isnan(shift).all() else shift.copy()
        return a

    def merge(self, other):
        """Fold another accumulator's sample into this one.

        Each segment chose its own shift (its first sample), so the other's sums are
        re-expressed about THIS shift before adding. With Vc_o = V - shift_o and
        delta = shift_o - shift_self, V - shift_self = Vc_o + delta, so

            sum(V - shift_self)                = s1_o + n_o delta
            sum((V - shift_self)(V - shift_self)') = s2_o + s1_o delta' + delta s1_o' + n_o delta delta'

        delta is a difference of two profiles from the same regime - spread-sized, not
        mean-sized - so this does not reintroduce the float cancellation the shift exists
        to remove.
        """
        self.n_time += other.n_time
        self.h2o_lin += other.h2o_lin
        self.o3_lin += other.o3_lin
        if other.n == 0:
            return
        if self.n == 0:
            self.n, self.shift = other.n, other.shift.copy()
            self.s1, self.s2 = other.s1.copy(), other.s2.copy()
            return
        delta = other.shift - self.shift
        self.s2 += (other.s2 + np.outer(other.s1, delta) + np.outer(delta, other.s1)
                    + other.n * np.outer(delta, delta))
        self.s1 += other.s1 + other.n * delta
        self.n += other.n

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
    """build_sa's default prior up to v0.1.1 on `levels`: Matern-5/2 in log-pressure, scalar sigma per
    field, no cross-field covariance.

    This duplicates `_corr(Val(:matern52), r)` and `_corr_block` from
    src/Estimation/sa_builder.jl. The duplication is deliberate - the holdout statistic
    has to be computable by the generator alone, with no Julia in the loop - but it is a
    second copy of a formula, so keep it in step with the Julia one.

    build_sa's default is `:exponential` since then (see compare_sa_kernels.py). This stays
    Matern-5/2 because it is the baseline the shipped table headers were scored against.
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
    # reflects calibration. Note this is a DEPARTURE from build_sa's own default of 0.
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

    def to_arrays(self, prefix):
        return {f"{prefix}/n": np.int64(self.n), f"{prefix}/sz": self.sz,
                f"{prefix}/sz2": self.sz2, f"{prefix}/d2": np.float64(self.d2),
                f"{prefix}/d2_par": np.float64(self.d2_par)}

    def load_arrays(self, z, prefix):
        self.n = int(z[f"{prefix}/n"])
        self.sz, self.sz2 = z[f"{prefix}/sz"].copy(), z[f"{prefix}/sz2"].copy()
        self.d2, self.d2_par = float(z[f"{prefix}/d2"]), float(z[f"{prefix}/d2_par"])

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


# ---- resumable run: plan, checkpoints, segments ---------------------------------------

DEFAULT_STATE_DIR = os.path.join(os.path.expanduser("~"), ".cache", "IRSounderLBL",
                                 "era5_climatology")
STATE_VERSION = 1
GB_PER_READ = 0.47      # five variables of one global timestep; chunks are [1,37,721,1440]
RETRY_DELAYS_S = (15, 60, 240)

REGIMES = [(b, s, c) for b in range(1, N_BANDS + 1) for s in SEASONS
           for c, _, _ in SURFACE_CLASSES]


def regime_name(key):
    b, s, c = key
    return f"b{b}_{s}_{c}"


class Plan:
    """Everything derived from the store and the arguments, before any field is read."""

    def __init__(self, ds, args):
        # ERA5's level coordinate ascends (1 -> 1000 hPa). Reverse to surface-first, the
        # AtmosphericProfile convention throughout this package.
        self.order = np.argsort(-ds.level.values)
        self.levels = ds.level.values[self.order]
        self.t_idx, _, self.mon = select_times(ds, args.years[0], args.years[1],
                                               args.time_stride)
        if args.holdout_years:
            self.h_idx, _, _ = select_times(ds, args.holdout_years[0],
                                            args.holdout_years[1], args.time_stride)
        else:
            self.h_idx = np.array([], dtype=int)
        lat = ds.latitude.values[:: args.lat_stride]
        self.band_of_lat = np.array([lat_band(v) for v in lat])
        # Level subset per class: every level at or above the class's floor. `levels` is
        # surface-first descending, so these are contiguous tails of the axis.
        self.lev_sel = {c: np.flatnonzero(self.levels <= p_lo)
                        for c, p_lo, _ in SURFACE_CLASSES}
        self.n_seg = args.segments

    def dims(self, cname):
        n = len(self.lev_sel[cname])
        return 3 * n + 1, n

    def segment_times(self, k):
        """Interleaved: segment k (1-based) takes every n_seg-th timestep from the k-th, so
        each segment spans the whole period and every season."""
        return [int(t) for t in self.t_idx[k - 1:: self.n_seg]]

    def season(self, ti):
        return MONTH_SEASON[int(self.mon[ti])]

    def new_accumulators(self):
        return {key: Accumulator(*self.dims(key[2])) for key in REGIMES}


def _config(args, plan):
    """What a checkpoint depends on. Any change here invalidates the saved sums."""
    return dict(state_version=STATE_VERSION, format_version=FORMAT_VERSION, store=STORE,
                years=list(args.years),
                holdout_years=list(args.holdout_years) if args.holdout_years else None,
                time_stride=args.time_stride, lat_stride=args.lat_stride,
                lon_stride=args.lon_stride,
                min_surface_pressure=float(args.min_surface_pressure),
                segments=args.segments, levels=[float(v) for v in plan.levels],
                t_idx=[int(t) for t in plan.t_idx], h_idx=[int(t) for t in plan.h_idx])


HOLDOUT_KEYS = ("holdout_years", "h_idx")


def _manifest_path(state_dir):
    return os.path.join(state_dir, "manifest.json")


def _segment_path(state_dir, k):
    return os.path.join(state_dir, f"segment_{k:02d}.npz")


def _holdout_path(state_dir):
    return os.path.join(state_dir, "holdout.npz")


def _moments_path(state_dir, ti):
    return os.path.join(state_dir, "holdout_moments", f"t{int(ti):07d}.npz")


def check_manifest(state_dir, cfg):
    """Create the manifest, or refuse to mix sums from a different configuration."""
    os.makedirs(state_dir, exist_ok=True)
    path = _manifest_path(state_dir)
    if not os.path.exists(path):
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(dict(cfg, created=dt.datetime.now().isoformat(timespec="seconds")),
                      f, indent=1)
        os.replace(tmp, path)
        return
    with open(path) as f:
        old = json.load(f)
    # The holdout settings do not touch the training sums, so changing them (or adding
    # --skip-holdout) is allowed; holdout.npz guards its own consistency.
    diff = [k for k in cfg if k not in HOLDOUT_KEYS and old.get(k) != cfg[k]]
    if not diff and any(old.get(k) != cfg[k] for k in HOLDOUT_KEYS):
        old.update({k: cfg[k] for k in HOLDOUT_KEYS})
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(old, f, indent=1)
        os.replace(tmp, path)
    if diff:
        raise SystemExit(
            f"error: {state_dir} holds a run with different settings ({', '.join(diff)}).\n"
            "  Its saved sums cannot be combined with this run. Either repeat the original\n"
            "  options, or pass a fresh --state-dir (or delete that directory) to start over.")


def _atomic_savez(path, arrays):
    """Write-then-rename, so an interruption leaves the previous checkpoint intact."""
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        np.savez(f, **arrays)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def save_segment(path, acc, done):
    arrays = {"state_version": np.int64(STATE_VERSION),
              "done": np.asarray(done, dtype=np.int64)}
    for key, a in acc.items():
        arrays.update(a.to_arrays(regime_name(key)))
    _atomic_savez(path, arrays)


def load_segment(path, plan):
    """(accumulators, done timestep list) - fresh if no checkpoint exists yet."""
    if not os.path.exists(path):
        return plan.new_accumulators(), []
    with np.load(path) as z:
        if int(z["state_version"]) != STATE_VERSION:
            raise SystemExit(f"error: {path} is from an incompatible version of this script")
        acc = {key: Accumulator.from_arrays(z, regime_name(key), *plan.dims(key[2]))
               for key in REGIMES}
        done = [int(t) for t in z["done"]]
    return acc, done


def _segment_done_count(state_dir, k):
    path = _segment_path(state_dir, k)
    if not os.path.exists(path):
        return 0
    with np.load(path) as z:
        return len(z["done"])


def read_fields(ds, ti, plan, args, sleep=time.sleep):
    """One global timestep, thinned. Retries transient network failures - a multi-hour
    streaming run WILL see some - before giving up (the checkpoint survives either way)."""
    sel = dict(time=ti, latitude=slice(None, None, args.lat_stride),
               longitude=slice(None, None, args.lon_stride))
    for attempt in range(len(RETRY_DELAYS_S) + 1):
        try:
            T = ds.temperature.isel(**sel).values[plan.order]        # (lev, lat, lon)
            q = ds.specific_humidity.isel(**sel).values[plan.order]
            o3 = ds.ozone_mass_mixing_ratio.isel(**sel).values[plan.order]
            ts = ds.skin_temperature.isel(**sel).values
            sp = ds.surface_pressure.isel(**sel).values / 100.0      # Pa -> hPa
            return T, q, o3, ts, sp
        except Exception as exc:                 # KeyboardInterrupt is not an Exception
            if attempt == len(RETRY_DELAYS_S):
                raise
            wait = RETRY_DELAYS_S[attempt]
            print(f"    read of timestep {ti} failed ({type(exc).__name__}: {exc}); "
                  f"retry {attempt + 1}/{len(RETRY_DELAYS_S)} in {wait} s", flush=True)
            sleep(wait)


def regime_samples(fields, plan, args, want=None):
    """Yield (band, class, V, vmr_h2o, vmr_o3) for every regime with columns in this
    timestep. Rows with any non-finite component are dropped; a regime with columns but
    no finite rows still yields (empty), so n_time counts it as before."""
    T, q, o3, ts, sp = fields
    ok = np.isfinite(sp) & (sp >= args.min_surface_pressure) & np.isfinite(ts)
    for bi in range(1, N_BANDS + 1):
        rows = np.flatnonzero(plan.band_of_lat == bi)
        if rows.size == 0:
            continue
        spb, tsb, okb = sp[rows, :], ts[rows, :], ok[rows, :]
        for cname, p_lo, p_hi in SURFACE_CLASSES:
            if want is not None and not want(bi, cname):
                continue
            m = okb & (spb >= p_lo) & (spb < p_hi)
            if not m.any():
                continue
            ksel = plan.lev_sel[cname]
            nlc = len(ksel)
            mr = m.ravel()
            # (lev, lat, lon) -> (n_samples, lev) on this class's levels only.
            pick = lambda A: A[ksel][:, rows, :].reshape(nlc, -1).T[mr]
            V, vh, vo = build_state(pick(T), pick(q), pick(o3), tsb.ravel()[mr])
            good = np.isfinite(V).all(axis=1)
            yield bi, cname, V[good], vh[good], vo[good]


def _fmt_eta(seconds):
    seconds = int(seconds)
    return f"{seconds // 3600}h{(seconds % 3600) // 60:02d}m"


def run_segment(k, ds, plan, args, sleep=time.sleep):
    path = _segment_path(args.state_dir, k)
    todo = plan.segment_times(k)
    acc, done = load_segment(path, plan)
    stray = set(done) - set(todo)
    if stray:
        raise SystemExit(f"error: {path} holds timesteps outside segment {k}")
    done_set = set(done)
    remaining = [ti for ti in todo if ti not in done_set]
    if not remaining:
        print(f"segment {k}/{plan.n_seg}: complete ({len(todo)} timesteps)")
        return
    print(f"segment {k}/{plan.n_seg}: {len(done)}/{len(todo)} done, {len(remaining)} to "
          f"read (~{len(remaining) * GB_PER_READ:.0f} GB)", flush=True)
    t0 = time.monotonic()
    for j, ti in enumerate(remaining, 1):
        season = plan.season(ti)
        for bi, cname, V, vh, vo in regime_samples(read_fields(ds, ti, plan, args, sleep),
                                                   plan, args):
            a = acc[(bi, season, cname)]
            a.add(V, vh, vo)
            a.n_time += 1
        done.append(ti)
        save_segment(path, acc, done)
        if j % 5 == 0 or j == len(remaining):
            rate = (time.monotonic() - t0) / j
            print(f"  segment {k}: {len(done)}/{len(todo)}  "
                  f"(~{_fmt_eta(rate * (len(remaining) - j))} left in this segment)",
                  flush=True)


def print_status(state_dir):
    path = _manifest_path(state_dir)
    if not os.path.exists(path):
        print(f"no run in {state_dir} yet")
        return
    with open(path) as f:
        cfg = json.load(f)
    n_seg, t_idx, h_idx = cfg["segments"], cfg["t_idx"], cfg["h_idx"]
    print(f"run in {state_dir} (started {cfg.get('created', '?')}), "
          f"years {cfg['years'][0]}-{cfg['years'][1]}")
    left = 0
    for k in range(1, n_seg + 1):
        total = len(t_idx[k - 1:: n_seg])
        n = _segment_done_count(state_dir, k)
        left += total - n
        mark = "complete" if n == total else ("not started" if n == 0 else "partial")
        print(f"  segment {k:2d}: {n:3d}/{total:3d}  {mark}")
    h_done = 0
    if os.path.exists(_holdout_path(state_dir)):
        with np.load(_holdout_path(state_dir)) as z:
            h_done = len(z["done"])
    if h_idx:
        print(f"  holdout   : {h_done:3d}/{len(h_idx):3d}  (runs after all segments)")
        left += len(h_idx) - h_done
        m_done = sum(os.path.exists(_moments_path(state_dir, t)) for t in h_idx)
        if m_done:                 # optional extra pass, so not counted as remaining
            print(f"  moments   : {m_done:3d}/{len(h_idx):3d}  (--export-holdout)")
    print(f"  remaining : {left} reads, ~{left * GB_PER_READ:.0f} GB")


def merged_training(plan, args):
    """Merge every segment, in segment order, so the result does not depend on the order
    in which segments were run or how often they were interrupted."""
    missing = [k for k in range(1, plan.n_seg + 1)
               if _segment_done_count(args.state_dir, k) < len(plan.segment_times(k))]
    if missing:
        raise SystemExit("error: segment(s) " + ", ".join(map(str, missing)) +
                         " not complete; run them before the tables can be written")
    acc = plan.new_accumulators()
    for k in range(1, plan.n_seg + 1):
        seg, _ = load_segment(_segment_path(args.state_dir, k), plan)
        for key in REGIMES:
            acc[key].merge(seg[key])
    return acc


def main(argv=None, ds=None, sleep=time.sleep):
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
    p.add_argument("--state-dir", default=DEFAULT_STATE_DIR,
                   help="where checkpoints live (~5 MB per segment); default %(default)s")
    p.add_argument("--segments", type=int, default=10,
                   help="number of interleaved training segments (default 10)")
    p.add_argument("--segment", type=int, nargs="+", metavar="K",
                   help="run only these segments (1-based), then stop without writing "
                        "tables. Without it, every unfinished segment runs, then the "
                        "holdout pass, then the tables are written")
    p.add_argument("--status", action="store_true",
                   help="print progress from --state-dir and exit (no network)")
    p.add_argument("--skip-holdout", action="store_true",
                   help="do not read the held-out years; tables then ship without the "
                        "prior-consistency statistic")
    p.add_argument("--export-holdout", action="store_true",
                   help="read the held-out years and save their per-timestep, per-regime "
                        "second moments to --state-dir/holdout_moments, then stop. Those "
                        "score ANY Gaussian prior offline; tables are not touched")
    p.add_argument("--dry-run", action="store_true",
                   help="open the store, report the plan, read and write nothing")
    args = p.parse_args(argv)
    if args.export_holdout and (args.skip_holdout or args.segment):
        p.error("--export-holdout cannot be combined with --skip-holdout or --segment")
    if args.skip_holdout:
        args.holdout_years = None

    if args.status:
        print_status(args.state_dir)
        return 0
    if args.segments < 1:
        p.error("--segments must be >= 1")
    if args.segment and not all(1 <= k <= args.segments for k in args.segment):
        p.error(f"--segment values must be between 1 and {args.segments}")

    if ds is None:
        import xarray as xr
        print(f"opening {STORE}")
        ds = xr.open_zarr(STORE, chunks=None, storage_options={"token": "anon"})

    plan = Plan(ds, args)
    print(f"  {len(plan.levels)} levels, {plan.levels[0]:.0f} -> {plan.levels[-1]:.0f} hPa "
          f"(surface-first)")
    print(f"  {len(plan.t_idx)} timesteps in {args.years[0]}-{args.years[1]}, "
          f"{plan.n_seg} segments of ~{len(plan.t_idx) // plan.n_seg} "
          f"(~{len(plan.t_idx) / plan.n_seg * GB_PER_READ:.0f} GB each)")
    if args.holdout_years:
        print(f"  {len(plan.h_idx)} holdout timesteps in {args.holdout_years[0]}-"
              f"{args.holdout_years[1]} (~{len(plan.h_idx) * GB_PER_READ:.0f} GB, after "
              f"the segments)")
    for c, p_lo, _ in SURFACE_CLASSES:
        d, n = plan.dims(c)
        print(f"  class {c:>4}: floor {p_lo:6.0f} hPa -> {n} levels, dim {d}")
    if args.dry_run:
        print("  --dry-run: stopping before any read")
        return 0

    check_manifest(args.state_dir, _config(args, plan))
    print(f"  checkpoints: {args.state_dir}")
    try:
        if args.export_holdout:
            export_holdout(ds, plan, args, sleep)
            return 0
        for k in (args.segment or range(1, plan.n_seg + 1)):
            run_segment(k, ds, plan, args, sleep)
        if args.segment:
            print()
            print_status(args.state_dir)
            return 0
        return finish(ds, plan, args, sleep)
    except KeyboardInterrupt:
        print("\ninterrupted - progress is saved through the last completed timestep.\n"
              "Re-run the same command to resume.")
        return 130


def finish(ds, plan, args, sleep=time.sleep):
    acc = merged_training(plan, args)
    levels = plan.levels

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
    for key in REGIMES:
        a = acc[key]
        if a.n < MIN_SAMPLE_RATIO * a.dim:
            (thin_low if key[2] == "low" else skipped).setdefault(key, a.n)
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
    fin, thin_eff = {}, {}
    for key in REGIMES:
        if key in skipped:
            continue
        b, s_, cname = key
        p_lo, p_hi = next((lo, hi) for c, lo, hi in SURFACE_CLASSES if c == cname)
        a = acc[key]
        klev = levels[plan.lev_sel[cname]]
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
        # n_eff is the thinned column count, deliberately conservative. Understating
        # it makes the advisory alpha_lw too large, which is the safe direction.
        n_eff = a.n // max(a.n_time, 1)
        alpha_lw = ledoit_wolf_alpha(cov, n_eff, np.eye(a.dim))
        if n_eff < MIN_EFF_COLUMNS or alpha_lw > MAX_ALPHA_LW:
            why = (f"n_eff={n_eff} columns (n={a.n:,}), alpha_lw={alpha_lw:.2f}; need "
                   f">= {MIN_EFF_COLUMNS} columns and alpha_lw <= {MAX_ALPHA_LW:g}")
            if cname == "low":
                raise RuntimeError(f"b{b}_{s_}_low: {why}. Every band has lowland, so "
                                   "this is a sampling failure - widen the sample.")
            thin_eff[key] = why
            continue
        fin[key] = dict(mean=mean, sd=sd, corr=corr, h2o=h2o_lin, o3=o3_lin,
                        eigs=eigs, klev=klev, cov=cov, d=a.dim, n=a.n,
                        n_time=a.n_time, p_lo=p_lo, p_hi=p_hi, n_eff=n_eff,
                        alpha_lw=alpha_lw,
                        Lc=Lc, Lm=np.linalg.cholesky(matern_prior(klev)))
    if thin_eff:
        print(f"  {len(thin_eff)} elevated regime(s) skipped - too few independent columns:")
        for (b, s_, c), why in sorted(thin_eff.items()):
            print(f"    b{b}_{s_}_{c}: {why}")

    # A regime that is no longer written must not leave its old table behind: the
    # loader would pick the stale file up in preference to its class fallback.
    for (b, s_, c) in sorted(set(skipped) | set(thin_eff)):
        stale = os.path.join(args.out, f"era5_clim_b{b}_{s_}_{c}.csv")
        if os.path.exists(stale):
            os.remove(stale)
            print(f"  removed stale {stale}")

    # ---- held-out prior consistency -------------------------------------------------
    # E[d2]/n = 1 for a calibrated prior. Scored against the SAME mean for both priors,
    # so the number isolates the covariance: does the climatological covariance describe
    # the real spread better than build_sa's flat-sigma Matern?
    hold = run_holdout(ds, plan, args, fin, acc, sleep) if args.holdout_years else {}

    print()
    for key in sorted(fin):
        b, s_, cname = key
        v = fin[key]
        d, klev = v["d"], v["klev"]
        n_eff, alpha_lw = v["n_eff"], v["alpha_lw"]
        rep = hold[key].report() if key in hold else None
        path = os.path.join(args.out, f"era5_clim_b{b}_{s_}_{cname}.csv")
        os.makedirs(args.out, exist_ok=True)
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


def run_holdout(ds, plan, args, fin, acc, sleep=time.sleep):
    """Score the held-out years against the finished priors, checkpointed per timestep.

    The checkpoint is fingerprinted with the training sample counts, so held-out sums
    scored against one set of priors can never be resumed against another."""
    path = _holdout_path(args.state_dir)
    hold = {k: Holdout(v["d"], v["Lc"], v["Lm"]) for k, v in fin.items()}
    fingerprint = np.array([acc[key].n for key in REGIMES], dtype=np.int64)
    h_idx = np.asarray(plan.h_idx, dtype=np.int64)
    done = []
    if os.path.exists(path):
        with np.load(path) as z:
            if not np.array_equal(z["train_n"], fingerprint):
                raise SystemExit(f"error: {path} was scored against different training "
                                 "sums; delete it to redo the holdout pass")
            if not np.array_equal(z["h_idx"], h_idx):
                raise SystemExit(f"error: {path} is for different holdout years; delete "
                                 "it to redo the holdout pass")
            done = [int(t) for t in z["done"]]
            for key, h in hold.items():
                h.load_arrays(z, regime_name(key))
    done_set = set(done)
    remaining = [int(ti) for ti in plan.h_idx if int(ti) not in done_set]
    print(f"  holdout {args.holdout_years[0]}-{args.holdout_years[1]}: {len(done)}/"
          f"{len(plan.h_idx)} done, {len(remaining)} to read", flush=True)
    hmon = plan.mon     # select_times returns the month of EVERY store index
    t0 = time.monotonic()
    for j, ti in enumerate(remaining, 1):
        season = MONTH_SEASON[int(hmon[ti])]
        want = lambda bi, cname: (bi, season, cname) in fin
        for bi, cname, V, _, _ in regime_samples(read_fields(ds, ti, plan, args, sleep),
                                                 plan, args, want):
            if V.shape[0]:
                key = (bi, season, cname)
                hold[key].add(np.asarray(V, dtype=np.float64) - fin[key]["mean"])
        done.append(ti)
        arrays = {"train_n": fingerprint, "h_idx": h_idx,
                  "done": np.asarray(done, dtype=np.int64)}
        for key, h in hold.items():
            arrays.update(h.to_arrays(regime_name(key)))
        _atomic_savez(path, arrays)
        if j % 5 == 0 or j == len(remaining):
            rate = (time.monotonic() - t0) / j
            print(f"  [holdout {len(done)}/{len(plan.h_idx)}]  "
                  f"(~{_fmt_eta(rate * (len(remaining) - j))} left)", flush=True)
    return hold


def export_holdout(ds, plan, args, sleep=time.sleep):
    """Save the held-out years' sums, one Accumulator per regime per timestep.

    holdout.npz holds scores against the priors as they were when it was written, so it
    cannot answer "and at another alpha, or kernel?". The Gaussian score of ANY (xa, Sa)
    depends on the sample only through n, mean and scatter, so these sums answer that
    exactly, over every column, without another ~23 GB read. Kept per timestep because
    columns within one global field are not independent: timesteps are the resampling unit
    for error bars. What is lost is anything beyond second moments (e.g. d2 tails).

    Independent of the training sums. One file per timestep, written atomically, so the
    set of files present IS the checkpoint. Load with `load_holdout_moments`."""
    os.makedirs(os.path.dirname(_moments_path(args.state_dir, 0)), exist_ok=True)
    todo = [int(t) for t in plan.h_idx]
    remaining = [t for t in todo if not os.path.exists(_moments_path(args.state_dir, t))]
    print(f"exporting holdout moments: {len(todo) - len(remaining)}/{len(todo)} done, "
          f"{len(remaining)} to read (~{len(remaining) * GB_PER_READ:.0f} GB)", flush=True)
    t0 = time.monotonic()
    for j, ti in enumerate(remaining, 1):
        season = plan.season(ti)
        arrays = {"state_version": np.int64(STATE_VERSION), "t_idx": np.int64(ti),
                  "levels": np.asarray(plan.levels, dtype=np.float64)}
        for bi, cname, V, vh, vo in regime_samples(read_fields(ds, ti, plan, args, sleep),
                                                   plan, args):
            if V.shape[0]:
                a = Accumulator(*plan.dims(cname))
                a.add(V, vh, vo)
                a.n_time = 1
                arrays.update(a.to_arrays(regime_name((bi, season, cname))))
        _atomic_savez(_moments_path(args.state_dir, ti), arrays)
        if j % 5 == 0 or j == len(remaining):
            rate = (time.monotonic() - t0) / j
            print(f"  [moments {len(todo) - len(remaining) + j}/{len(todo)}]  "
                  f"(~{_fmt_eta(rate * (len(remaining) - j))} left)", flush=True)


def load_holdout_moments(state_dir, t_idx):
    """{regime name: [Accumulator, ...]}, one per timestep that has columns there."""
    out = {}
    for ti in t_idx:
        with np.load(_moments_path(state_dir, ti)) as z:
            if int(z["state_version"]) != STATE_VERSION:
                raise SystemExit(f"error: holdout moments for timestep {ti} are from an "
                                 "incompatible version of this script")
            for name in sorted(k[:-3] for k in z.files if k.endswith("/s2")):
                dim = z[f"{name}/s2"].shape[0]
                out.setdefault(name, []).append(
                    Accumulator.from_arrays(z, name, dim, (dim - 1) // 3))
    return out


if __name__ == "__main__":
    sys.exit(main())
