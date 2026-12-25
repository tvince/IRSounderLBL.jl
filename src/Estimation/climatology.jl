"""
ERA5-derived climatology priors.

[`build_sa`](@ref) builds `Sₐ` parametrically: a fixed correlation kernel in log-pressure with a
scalar σ per field, and **no cross-field covariance at all**. That is a deliberate, safe
default, but it throws away two things the atmosphere actually gives you — temperature
variance that is strongly height-dependent (large near the surface and the tropopause,
small in the mid-troposphere), and the T–H₂O correlation, which matters in a band where
both modulate the same channels.

This module supplies both from reanalysis.
`data/climatology/era5_clim_b<band>_<season>_<class>.csv` holds, for 6 latitude bands ×
4 calendar seasons × 3 surface-pressure classes, the mean, standard deviation and
**joint** correlation of

    [ T(L levels) ; ln VMR_H₂O(L) ; ln VMR_O₃(L) ; T_skin ]

on the ERA5 pressure levels above that class's floor (L = 35, 29 or 22). The tables are generated offline by
`scripts/provenance/build_era5_climatology.py` and ship with the package; see
`data/climatology/SOURCE.md` for provenance and the Copernicus attribution.

**ERA5 stops at 1 hPa.** Roughly 30 % of a 50-level retrieval grid sits above that and has
no climatology at all, so the parametric prior is not a corner case here — it carries the
whole mesosphere. Callers get that blend from `climatology_prior`.
"""

using LinearAlgebra: Symmetric, Diagonal, eigen, diag

# Latitude band edges, south to north; band i covers [edge[i], edge[i+1]).
const CLIM_LAT_EDGES = (-90.0, -60.0, -30.0, 0.0, 30.0, 60.0, 90.0)
const CLIM_N_BANDS = length(CLIM_LAT_EDGES) - 1
const CLIM_SEASONS = (:djf, :mam, :jja, :son)

# Surface-pressure classes. A regime is (band, season, surface class): latitude alone
# mixes atmospheres sharing nothing but a parallel — band 1 is 43 % Southern Ocean at
# ~999 hPa and 57 % Antarctic plateau at ~704 hPa, two populations 300 hPa apart whose
# blended mean describes neither. Each class is a half-open surface-pressure bin whose
# LOWER EDGE is also its pressure floor, so every level in a table is above ground for
# every column that contributed to it.
const CLIM_SURFACE_CLASSES = ((:low, 950.0, Inf), (:mid, 800.0, 950.0), (:high, 500.0, 800.0))
const CLIM_CLASS_NAMES = (:low, :mid, :high)

"""
    _surface_class(p_sfc) -> Symbol

The surface class whose pressure bin contains `p_sfc` (hPa). Below 500 hPa — Himalayan
and Andean summits — there is no climatology and the caller gets `:high` with a warning
from [`climatology_regime`](@ref) rather than a silent extrapolation.
"""
function _surface_class(p_sfc::Real)
    for (name, lo, hi) in CLIM_SURFACE_CLASSES
        lo <= p_sfc < hi && return name
    end
    return :high
end

# Seasons are by CALENDAR month and are never flipped by hemisphere: the latitude band
# already carries the hemisphere, so (band 2, :djf) is southern summer and reads correctly.
const CLIM_MONTH_SEASON = (:djf, :djf, :mam, :mam, :mam, :jja,
                           :jja, :jja, :son, :son, :son, :djf)

"""
    ClimatologyRegime

Climatological mean state and joint covariance structure for one latitude band and season,
on ERA5's native pressure levels (surface-first, hPa).

Both an arithmetic and a log mean are carried for each gas. They are not interchangeable:
the retrieval state is `log VMR`, so `xa` needs `mean_lnH2O`, but `exp(mean_lnH2O)` is the
*geometric* mean — about 12 % below the arithmetic mean at σ = 0.5 — so anything feeding the
forward model wants `mean_H2O` instead. Interpolating VMR linearly rather than in log is the
same lesson `interp_vmr` already records.

# Fields
- `lat_band`, `lat_range`, `season`  : which regime this is
- `surface_class`, `p_sfc_range`      : `:low`/`:mid`/`:high` and its surface-pressure bin.
  The bin's lower edge is the table's pressure floor, so `pressure[1]` is 950, 800 or
  500 hPa rather than 1000 — levels below it are below ground for this class and are
  left to the parametric prior.
- `pressure`                          : ERA5 levels (hPa), descending (surface-first)
- `mean_T`, `sd_T`                    : temperature (K)
- `mean_lnH2O`, `sd_lnH2O`            : log VMR — use for `xa`
- `mean_lnO3`, `sd_lnO3`
- `mean_H2O`, `mean_O3`               : arithmetic-mean VMR — use for forward-model profiles
- `mean_Tskin`, `sd_Tskin`            : skin temperature (K)
- `corr`                              : 112×112 joint correlation, block order T, lnH₂O, lnO₃, T_skin
- `n_profiles`, `n_eff`, `alpha_lw`   : sample size, effective sample size, advisory shrinkage
- `period`, `source`, `generated`     : provenance, verbatim from the file header
"""
struct ClimatologyRegime
    lat_band::Int
    lat_range::Tuple{Float64, Float64}
    season::Symbol
    surface_class::Symbol
    p_sfc_range::Tuple{Float64, Float64}
    pressure::Vector{Float64}
    mean_T::Vector{Float64};     sd_T::Vector{Float64}
    mean_lnH2O::Vector{Float64}; sd_lnH2O::Vector{Float64}
    mean_lnO3::Vector{Float64};  sd_lnO3::Vector{Float64}
    mean_H2O::Vector{Float64}
    mean_O3::Vector{Float64}
    mean_Tskin::Float64;         sd_Tskin::Float64
    corr::Symmetric{Float64, Matrix{Float64}}
    n_profiles::Int
    n_eff::Int
    alpha_lw::Float64
    period::String
    source::String
    generated::String
end

n_levels(r::ClimatologyRegime) = length(r.pressure)

Base.show(io::IO, r::ClimatologyRegime) = print(io,
    "ClimatologyRegime(band $(r.lat_band) [$(r.lat_range[1]),$(r.lat_range[2])]°, " *
    "$(r.season), $(r.surface_class), $(length(r.pressure)) levels " *
    "$(r.pressure[1])–$(r.pressure[end]) hPa, " *
    "n_eff=$(r.n_eff), $(r.period))")

# ── Regime identification ────────────────────────────────────────────────────

"""
    _lat_band(lat_deg) -> Int

1-based latitude band, south to north. ±90° belong to the end bands.
"""
function _lat_band(lat_deg::Real)
    -90.0 <= lat_deg <= 90.0 ||
        error("latitude $lat_deg is outside [-90, 90]")
    for i in 1:CLIM_N_BANDS
        lat_deg < CLIM_LAT_EDGES[i + 1] && return i
    end
    return CLIM_N_BANDS
end

"""
    _season_of_month(month) -> Symbol

Calendar season (`:djf`, `:mam`, `:jja`, `:son`). Not hemisphere-flipped — see the note on
[`CLIM_MONTH_SEASON`](@ref).
"""
function _season_of_month(month::Integer)
    1 <= month <= 12 || error("month must be in 1:12, got $month")
    return CLIM_MONTH_SEASON[month]
end

_clim_relpath(band::Integer, season::Symbol, sclass::Symbol = :low) =
    joinpath("climatology", "era5_clim_b$(band)_$(season)_$(sclass).csv")

# ── Parsing ──────────────────────────────────────────────────────────────────

# Pull `key: value` out of the `#`-comment header. Values may themselves contain `:`
# (the store URL does), so only the first separator is honoured.
function _header_field(header::Vector{String}, key::AbstractString)
    pre = key * ":"
    for line in header
        body = strip(lstrip(line, ['#', ' ']))
        if startswith(body, pre)
            return strip(body[(ncodeunits(pre) + 1):end])
        end
    end
    return ""
end

# The header packs several fields per line ("period: ...  n_time: 720  n_profiles: ...").
# Take the token immediately after `key:` rather than the rest of the line.
function _header_token(header::Vector{String}, key::AbstractString)
    for line in header
        toks = split(strip(lstrip(line, ['#', ' '])))
        for (i, t) in enumerate(toks)
            t == key * ":" && i < length(toks) && return toks[i + 1]
        end
    end
    return ""
end

# Largest negative eigenvalue we are willing to attribute to the file's decimal
# quantization. At `corr_scale = 1e6` each entry is accurate to 5e-7, so a 112×112
# symmetric perturbation moves the spectrum by ~√n·5e-7 ≈ 5e-6; 1e-4 leaves two orders of
# headroom while still catching a genuinely corrupt table.
const CLIM_PSD_TOL = 1e-4

"""
    _psd_project!(C, path) -> Matrix

Force a parsed correlation matrix to be positive semidefinite.

Correlations are stored as scaled integers, and that rounding perturbs the spectrum.
Atmospheric profiles correlate at ρ > 0.99 between adjacent levels, so their smallest
eigenvalues are genuinely tiny and the round-trip can land just below zero — which would
make `Sₐ` non-invertible in `optimal_estimation`. Clip the negative tail and renormalize
the diagonal back to one.

Errors rather than repairing when the correction is larger than quantization can explain,
so a corrupt table is caught here instead of surfacing as a mysterious singular `Sₐ`.
"""
function _psd_project!(C::Matrix{Float64}, path::AbstractString)
    F = eigen(Symmetric(C))
    λmin = minimum(F.values)
    λmin >= 0 && return C
    λmin > -CLIM_PSD_TOL || error("""
        $path: correlation matrix is not positive semidefinite (λ_min = $λmin).
        That is far beyond the $(CLIM_PSD_TOL) tolerance for storage rounding — the file \
        is corrupt or was written by an incompatible generator.""")
    C .= F.vectors * Diagonal(max.(F.values, 0.0)) * F.vectors'
    d = sqrt.(diag(C))
    C .= C ./ (d * d')
    for i in axes(C, 1)
        C[i, i] = 1.0
    end
    return C
end

"""
    _read_climatology(path) -> ClimatologyRegime

Parse one regime table. The format is sectioned — `[LEVELS]`, `[SCALARS]`, `[CORR]` — with a
`#` header carrying provenance. Hand-rolled for the same reason `_read_afgl_50lev` is: the
package takes no CSV dependency, and the layout is fixed by our own generator.
"""
function _read_climatology(path::AbstractString)
    header = String[]
    section = :none
    levels = Float64[]
    cols = [Float64[] for _ in 1:8]     # mean_T … mean_O3
    mean_Tskin = NaN; sd_Tskin = NaN
    tri = Vector{Float64}[]

    for raw in eachline(path)
        line = strip(raw)
        isempty(line) && continue
        if startswith(line, '#')
            section === :none && push!(header, line)
            continue
        elseif line == "[LEVELS]"
            section = :levels; continue
        elseif line == "[SCALARS]"
            section = :scalars; continue
        elseif line == "[CORR]"
            section = :corr; continue
        end

        if section === :levels
            startswith(line, "p_hPa") && continue
            f = split(line, ',')
            length(f) == 9 || error("$path: [LEVELS] row has $(length(f)) fields, expected 9")
            push!(levels, parse(Float64, f[1]))
            for k in 1:8
                push!(cols[k], parse(Float64, f[k + 1]))
            end
        elseif section === :scalars
            startswith(line, "name") && continue
            f = split(line, ',')
            if f[1] == "T_skin"
                mean_Tskin = parse(Float64, f[2]); sd_Tskin = parse(Float64, f[3])
            end
        elseif section === :corr
            push!(tri, [parse(Float64, s) for s in split(line, ',')])
        end
    end

    n_lev = length(levels)
    n_lev > 0 || error("$path: no [LEVELS] rows")
    dim = 3 * n_lev + 1
    length(tri) == dim ||
        error("$path: [CORR] has $(length(tri)) rows, expected $dim for $n_lev levels")
    isnan(mean_Tskin) && error("$path: [SCALARS] is missing T_skin")

    scale = something(tryparse(Float64, _header_token(header, "corr_scale")), 1.0e6)
    C = Matrix{Float64}(undef, dim, dim)
    for i in 1:dim
        length(tri[i]) == i ||
            error("$path: [CORR] row $i has $(length(tri[i])) entries, expected $i")
        for j in 1:i
            C[i, j] = tri[i][j] / scale
            C[j, i] = C[i, j]
        end
    end
    C = _psd_project!(C, path)

    band = tryparse(Int, _header_token(header, "lat_band"))
    isnothing(band) && error("$path: header is missing lat_band")
    rng = split(_header_token(header, "lat_range_deg"), ',')
    season = Symbol(_header_token(header, "season"))
    season in CLIM_SEASONS || error("$path: bad season '$season'")

    sclass = Symbol(_header_token(header, "surface_class"))
    sclass in CLIM_CLASS_NAMES || error("$path: bad surface_class '$sclass'")
    p_lo = something(tryparse(Float64, _header_token(header, "p_sfc_lo")), NaN)
    p_hi = something(tryparse(Float64, _header_token(header, "p_sfc_hi")), NaN)
    isnan(p_lo) && error("$path: header is missing p_sfc_lo")
    # The bin's lower edge is the pressure floor, so the table must not carry a level
    # below it — that level would be underground for some contributing column.
    maximum(levels) <= p_lo + 1e-6 || error("""
        $path: lowest level $(maximum(levels)) hPa is below the class floor $p_lo hPa.
        Every level must be above ground for every column in the bin.""")

    return ClimatologyRegime(
        band, (parse(Float64, rng[1]), parse(Float64, rng[2])), season,
        sclass, (p_lo, p_hi),
        levels, cols[1], cols[2], cols[3], cols[4], cols[5], cols[6], cols[7], cols[8],
        mean_Tskin, sd_Tskin, Symmetric(C),
        something(tryparse(Int, _header_token(header, "n_profiles")), 0),
        something(tryparse(Int, _header_token(header, "n_eff")), 0),
        something(tryparse(Float64, _header_token(header, "alpha_lw")), NaN),
        _header_token(header, "period"),
        _header_field(header, "source"),
        _header_token(header, "generated"))
end

# One lazy memo per regime: constructing these is cheap (file resolution is deferred to
# first `get_table`), so only the regimes a run actually touches are ever parsed.
const _CLIM_TABLES = Dict{Tuple{Int, Symbol, Symbol}, DataTable}(
    (b, s, c) => DataTable(_clim_relpath(b, s, c), _read_climatology)
    for b in 1:CLIM_N_BANDS, s in CLIM_SEASONS, c in CLIM_CLASS_NAMES)

"""
    climatology_regime(lat_deg, month) -> ClimatologyRegime
    climatology_regime(band, season)   -> ClimatologyRegime

The climatology for a location and time of year, or for an explicit band and season.

Regime selection is a hard lookup, so it steps discontinuously at band edges and season
boundaries. Seasons are by calendar month in both hemispheres — southern summer is
`(band ≤ 3, :djf)`, not `:jja`.
"""
function climatology_regime(band::Integer, season::Symbol, sclass::Symbol = :low)
    1 <= band <= CLIM_N_BANDS || error("band must be in 1:$CLIM_N_BANDS, got $band")
    season in CLIM_SEASONS ||
        error("season must be one of $(CLIM_SEASONS), got :$season")
    sclass in CLIM_CLASS_NAMES ||
        error("surface class must be one of $(CLIM_CLASS_NAMES), got :$sclass")
    # An elevated class is legitimately absent where the band has no such terrain —
    # band 2 is almost all ocean — so fall back down the classes rather than failing.
    # Falling back is a widening of the surface bin, never a level below ground: the
    # coarser class always has a LOWER floor, so its grid is a subset of this one's.
    order = CLIM_CLASS_NAMES[1:something(findfirst(==(sclass), CLIM_CLASS_NAMES), 1)]
    for c in reverse(order)
        r = get_table(_CLIM_TABLES[(Int(band), season, c)])
        isnothing(r) || return r
    end
    error("""
        No climatology table for band $band, $season, class :$sclass or any coarser
        class. Expected $(_clim_relpath(band, season, sclass)); these ship with the
        package — run `data_status()` to see the search path.""")
end

climatology_regime(lat_deg::Real, month::Integer, p_sfc::Real = 1013.25) =
    climatology_regime(_lat_band(lat_deg), _season_of_month(month), _surface_class(p_sfc))

# ── Full-level state layout ──────────────────────────────────────────────────
#
# `spec` may carry reduced VMR blocks, but climatology is natural on levels. So the prior
# is assembled in an UNREDUCED layout that parallels `spec` — every VMR block full length —
# and then pushed through a single reduction operator. One congruence covers every
# parameterization, every cross-block and every mixture of full and reduced blocks.

struct _FullLayout
    n_levels::Int
    n::Int
    temp_range::UnitRange{Int}
    vmr_ranges::Vector{Pair{GasSpecies, UnitRange{Int}}}
    tsfc_index::Int
    emis_index::Int
end

function _full_layout(spec::StateVectorSpec)
    n = spec.n_levels
    idx = 0
    tr = 1:0
    if spec.include_temperature
        tr = (idx + 1):(idx + n); idx += n
    end
    vr = Pair{GasSpecies, UnitRange{Int}}[]
    for b in spec.vmr_blocks
        push!(vr, b.species => (idx + 1):(idx + n)); idx += n
    end
    ti = 0; ei = 0
    spec.include_tsfc && (ti = (idx += 1))
    spec.include_emissivity && (ei = (idx += 1))
    return _FullLayout(n, idx, tr, vr, ti, ei)
end

"""
    _reduction_operator(spec, L) -> Matrix

`M` (`spec.n × L.n`) mapping the full-level layout onto the state `spec` describes.

Identity rows for temperature, full-profile VMR blocks and the scalars; for a reduced
block with basis `B` (`n_levels × m`) the rows are the least-squares projector
`P = (BᵀB)⁻¹Bᵀ`.

`P`, **not** `Bᵀ`. `Bᵀ S B` is wrong by a factor `(BᵀB)²`: for `ColumnScale`, `BᵀB = n`,
so it overstates the variance by `n²` — 1225× on a 35-level grid. The projected θ is a
*mean* log-VMR anomaly, so `S = σ²I` must reduce to `σ²/n` and `S = σ²11ᵀ` to `σ²`; only
`P S Pᵀ` gives both.

Every `B` has full column rank (`ColumnScale` is `ones(n,1)`; `partial_column_basis` is a
partition of unity), so `M` has full row rank and `M S Mᵀ` is positive-definite whenever
`S` is.
"""
function _reduction_operator(spec::StateVectorSpec, L::_FullLayout)
    M = zeros(Float64, spec.n, L.n)
    if spec.include_temperature
        for (k, i) in enumerate(spec.temp_range)
            M[i, L.temp_range[k]] = 1.0
        end
    end
    for (b, (_, frange)) in zip(spec.vmr_blocks, L.vmr_ranges)
        if b.basis === nothing
            for (k, i) in enumerate(b.range)
                M[i, frange[k]] = 1.0
            end
        else
            B = b.basis                      # n_levels × m
            P = (B' * B) \ B'                # m × n_levels
            for (r, i) in enumerate(b.range), (c, j) in enumerate(frange)
                M[i, j] = P[r, c]
            end
        end
    end
    spec.include_tsfc       && (M[spec.tsfc_index, L.tsfc_index] = 1.0)
    spec.include_emissivity && (M[spec.emis_index, L.emis_index] = 1.0)
    return M
end

# ── Regridding ───────────────────────────────────────────────────────────────

"""
    _interp_weights(p_src, p_tgt) -> Matrix

Linear-in-log-pressure interpolation weights, `length(p_tgt) × length(p_src)`, clamped at
both ends. Same scheme as [`interp_profile`](@ref), but as an explicit matrix `W` so a
covariance can be carried across grids as the congruence `W C Wᵀ`, which is PSD-preserving.
"""
function _interp_weights(p_src::AbstractVector{<:Real}, p_tgt::AbstractVector{<:Real})
    xs = log.(collect(Float64, p_src))
    ord = sortperm(xs)                       # profiles are surface-first ⇒ log p descends
    xs = xs[ord]
    W = zeros(Float64, length(p_tgt), length(p_src))
    for (i, p) in enumerate(p_tgt)
        x = log(Float64(p))
        if x <= xs[1]
            W[i, ord[1]] = 1.0
        elseif x >= xs[end]
            W[i, ord[end]] = 1.0
        else
            j = searchsortedlast(xs, x)
            j == length(xs) && (j -= 1)
            t = (x - xs[j]) / (xs[j + 1] - xs[j])
            W[i, ord[j]]     = 1.0 - t
            W[i, ord[j + 1]] = t
        end
    end
    return W
end

"""
    _conditional_extend(C_emp, C_par, ic, ir) -> Matrix

Extend an empirical correlation defined on the index set `ic` to the full space, filling
`ir` from the parametric correlation *conditionally* rather than with an identity block.

Padding with identity would decorrelate levels that straddle ERA5's 1 hPa ceiling — the
0.85 hPa and 1.09 hPa temperatures correlate at ρ ≈ 0.95 physically, but identity padding
drops them to `α·c_par` — licensing a kink at the seam that no real profile has.

With `R = C_par[ir,ic]·C_par[ic,ic]⁻¹` and `Q = C_par[ir,ir] − R·C_par[ic,ir]`:

    C_ext = [ C_emp     C_emp Rᵀ        ]
            [ R C_emp   R C_emp Rᵀ + Q  ]

which is manifestly PSD, being `Cov([u; Ru + w])` for independent `u ~ C_emp`, `w ~ Q`.
Since `C_par` has no cross-field blocks, `R` only ever regresses a level onto covered
levels of its own field, and anything uncorrelated under `C_par` (emissivity, species with
no climatology) simply keeps its parametric block.
"""
function _conditional_extend(C_emp::AbstractMatrix{<:Real}, C_par::AbstractMatrix{<:Real},
                             ic::Vector{Int}, ir::Vector{Int})
    n = size(C_par, 1)
    C = Matrix{Float64}(undef, n, n)
    isempty(ir) && return Matrix{Float64}(C_emp)
    R = C_par[ir, ic] / Symmetric(C_par[ic, ic])
    Q = Symmetric(C_par[ir, ir] - R * C_par[ic, ir])
    RC = R * C_emp
    C[ic, ic] .= C_emp
    C[ir, ic] .= RC
    C[ic, ir] .= RC'
    C[ir, ir] .= RC * R' .+ Q
    C .= 0.5 .* (C .+ C')
    d = sqrt.(max.(diag(C), eps()))          # the extended diagonal is only ≈1
    C .= C ./ (d * d')
    for i in 1:n
        C[i, i] = 1.0
    end
    return C
end

# ── Prior assembly ───────────────────────────────────────────────────────────

# Fields the ERA5 tables actually carry. Every other retrieved species (CO₂, CH₄)
# and ε have no climatology and keep their parametric block untouched.
const CLIM_FIELDS = (H2O, O3)

# The same spec with every reduced block expanded back to a full profile. This is
# exactly the `_full_layout` ordering, so `build_sa` on it lands on the full layout
# directly — which is what lets the α = 1 identity hold by *reuse* rather than by
# reimplementing the kernels and hoping the two copies stay in step.
_mirror_full_spec(spec::StateVectorSpec) =
    StateVectorSpec(spec.n_levels, [FullProfile(b.species) for b in spec.vmr_blocks];
                    include_temperature = spec.include_temperature,
                    include_tsfc        = spec.include_tsfc,
                    include_emissivity  = spec.include_emissivity,
                    log_vmr             = spec.log_vmr)

"""
    _clim_coverage(spec, L, p_tgt, regime) -> (ic, ir, covered)

Split the full layout into the indices climatology covers (`ic`) and those it does
not (`ir`).

Coverage is an **interval**, not a half-line. ERA5 stops at 1 hPa, so on a 50-level
AFGL grid ~15 levels × 3 fields fall off the top; and the regime's surface class
carries a pressure floor (950, 800 or 500 hPa) below which its levels would be
underground, so a few fall off the bottom too. Both ends are handed to the
parametric prior and stitched across by [`_conditional_extend`](@ref). Every species
with no table, and ε, are uncovered everywhere.

`ic` comes out ascending and block-ordered, which `_conditional_extend` relies on to
line up with the empirical block.
"""
function _clim_coverage(spec::StateVectorSpec, L::_FullLayout,
                        p_tgt::Vector{Float64}, r::ClimatologyRegime)
    covered = (p_tgt .>= minimum(r.pressure)) .&     # above ERA5's 1 hPa ceiling
              (p_tgt .<= maximum(r.pressure))        # below this class's floor
    ic = Int[]
    spec.include_temperature && append!(ic, L.temp_range[covered])
    for (sp, rng) in L.vmr_ranges
        sp in CLIM_FIELDS && append!(ic, rng[covered])
    end
    L.tsfc_index > 0 && push!(ic, L.tsfc_index)      # T_skin is in the table
    issorted(ic) || error("internal: climatology coverage indices are out of layout order")
    return ic, setdiff(1:L.n, ic), covered
end

"""
    _clim_empirical_corr(spec, L, regime, Wc, n_cov) -> Matrix

`regime.corr` carried onto the covered part of the full layout as the congruence
`W C Wᵀ`, which is PSD-preserving, then renormalized to a unit diagonal —
interpolation shrinks the diagonal below one, and a correlation matrix must carry
exactly one.
"""
function _clim_empirical_corr(spec::StateVectorSpec, L::_FullLayout, r::ClimatologyRegime,
                              Wc::Matrix{Float64}, n_cov::Int)
    nE = length(r.pressure)
    blocks = UnitRange{Int}[]                        # regime columns, in layout order
    spec.include_temperature && push!(blocks, 1:nE)
    for (sp, _) in L.vmr_ranges
        sp === H2O && push!(blocks, (nE + 1):(2nE))
        sp === O3  && push!(blocks, (2nE + 1):(3nE))
    end
    ntot = length(blocks) * n_cov + (L.tsfc_index > 0 ? 1 : 0)
    Wbig = zeros(Float64, ntot, 3nE + 1)
    for (k, cols) in enumerate(blocks)
        Wbig[((k - 1) * n_cov + 1):(k * n_cov), cols] .= Wc
    end
    L.tsfc_index > 0 && (Wbig[end, 3nE + 1] = 1.0)
    Ce = Wbig * Matrix(r.corr) * Wbig'
    Ce .= 0.5 .* (Ce .+ Ce')
    d = sqrt.(max.(diag(Ce), eps()))
    Ce ./= (d * d')
    for i in axes(Ce, 1)
        Ce[i, i] = 1.0
    end
    return Ce
end

"""
    _clim_sigma_vector(spec, L, regime, Wc, covered, σ_source, σ_par) -> Vector

σ elementwise on the full layout: climatology where ERA5 reaches, parametric above
the ceiling and for every field with no table.

α blends **correlation**; `σ_source` selects **variance**. Keeping them apart is what
preserves the height-dependent σ_T — large in the boundary layer and at the
tropopause, small in the mid-troposphere — that a scalar `σ_T` cannot express, while
still allowing an exact parametric fallback.
"""
function _clim_sigma_vector(spec::StateVectorSpec, L::_FullLayout, r::ClimatologyRegime,
                            Wc::Matrix{Float64}, covered::BitVector, σ_source::Symbol,
                            σ_par::Vector{Float64})
    σ = copy(σ_par)
    σ_source === :parametric && return σ
    spec.include_temperature && (σ[L.temp_range[covered]] .= Wc * r.sd_T)
    for (sp, rng) in L.vmr_ranges
        sp === H2O && (σ[rng[covered]] .= Wc * r.sd_lnH2O)
        sp === O3  && (σ[rng[covered]] .= Wc * r.sd_lnO3)
    end
    L.tsfc_index > 0 && (σ[L.tsfc_index] = r.sd_Tskin)
    all(>(0.0), σ) || error("non-positive σ in the climatology prior — check the table")
    return σ
end

"""
    _clim_seam(covered, C_par, rng) -> Vector{Tuple{Int,Int,Float64}}

For every level of one field (full-layout index range `rng`) that the climatology does
not cover, the triple `(k, e, ρ)`: the level, the covered level nearest to it (the class
floor below, the 1 hPa ceiling above), and their correlation under `C_par`.

This drives the mean and σ across both seams by a **single-edge regression** — the
departure from the base profile at the edge, carried by ρ — rather than a regression on
every covered level. Under a smooth (Matérn-5/2) kernel the multi-level weights act like
polynomial extrapolation and can overshoot; the nearest edge cannot.
"""
function _clim_seam(covered::BitVector, C_par::AbstractMatrix{<:Real}, rng::AbstractVector{Int})
    out = Tuple{Int, Int, Float64}[]
    any(covered) || return out
    ib, it = findfirst(covered), findlast(covered)   # surface-first: ib = floor, it = ceiling
    for k in eachindex(covered)
        covered[k] && continue
        e = k < ib ? ib : it
        push!(out, (k, e, Float64(C_par[rng[k], rng[e]])))
    end
    return out
end

# σ across the seams: σ² = ρ²·σ_edge² + (1−ρ²)·σ_par². Continuous at the seam — so σ_T
# does not jump from a climatological 8 K to a parametric 2 K between adjacent levels —
# and relaxing to the parametric value as the correlation with the edge decays.
function _clim_seam_sigma!(σ::Vector{Float64}, spec::StateVectorSpec, L::_FullLayout,
                           covered::BitVector, C_par::AbstractMatrix{<:Real})
    ranges = UnitRange{Int}[]
    spec.include_temperature && push!(ranges, L.temp_range)
    for (sp, rng) in L.vmr_ranges
        sp in CLIM_FIELDS && push!(ranges, rng)
    end
    for rng in ranges, (k, e, ρ) in _clim_seam(covered, C_par, rng)
        σ[rng[k]] = sqrt(ρ^2 * σ[rng[e]]^2 + (1 - ρ^2) * σ[rng[k]]^2)
    end
    return σ
end

# Mean across the seams: base + ρ·(σ_par[k]/σ_par[e])·(clim[e] − base[e]). Below a class
# floor this keeps the BASE profile's lapse rate but moves it onto the climatology,
# instead of leaving the base profile's absolute values glued under a climatological
# column (a 1013→904 hPa drop of 11 K, superadiabatic, on AFGL tropical under b3_jja_low).
function _clim_seam_mean!(v::Vector{Float64}, ref::Vector{Float64}, covered::BitVector,
                          C_par::AbstractMatrix{<:Real}, σ_par::Vector{Float64},
                          rng::AbstractVector{Int})
    for (k, e, ρ) in _clim_seam(covered, C_par, rng)
        v[k] = ref[k] + ρ * (σ_par[rng[k]] / σ_par[rng[e]]) * (v[e] - ref[e])
    end
    return v
end

"""
    climatology_prior(spec, base_prof, regime;   α=0.02, σ_source=:climatology, ...)
    climatology_prior(spec, base_prof, lat_deg, month; ...)
    climatology_prior(spec, base_prof, band, season; ...)

`(xa, Sa)` for [`optimal_estimation`](@ref) from an ERA5 climatology regime.

Assembly runs on the unreduced full layout and comes down through one congruence, so
a single path covers every parameterization and every cross-block:

1. `C_par` — the parametric correlation, from [`build_sa`](@ref) itself on a mirrored
   full-profile spec with unit σ.
2. `C_emp` — `regime.corr` regridded onto the covered levels by congruence.
3. `C_ext` — [`_conditional_extend`](@ref) across the 1 hPa seam, rather than an
   identity pad that would decorrelate levels a few tenths of a hPa apart.
4. `C = (1−α)·C_ext + α·C_par`, then `Sa = M·Diagonal(σ)·C·Diagonal(σ)·Mᵀ`.

Both operands in step 4 are correlation matrices, so `λ_min(C) ≥ α·λ_min(C_par) > 0`
— positive-definiteness is a bound that holds by construction, not a hope. `α = 0` is
rejected for that reason: `optimal_estimation` inverts `Sa` directly.

# Example
```julia
prof   = afgl_atmosphere(:subarctic_winter)       # grid, and the shape above 1 hPa
spec   = StateVectorSpec(n_levels(prof), [H2O, O3]; include_temperature = true,
                         include_tsfc = true, include_emissivity = false)
xa, Sa = climatology_prior(spec, prof, 70.8, 12)  # latitude (°N), month
```
Pass `xa` and `Sa` to [`optimal_estimation`](@ref). If the scene's surface pressure is
known, put it in `prof`: it selects the surface class.

# Relationship to `build_sa`
At `α = 1` with `σ_source = :parametric` this reproduces `build_sa` exactly, and with
`σ_source = :climatology` it reproduces `build_sa`'s per-level vector-σ path — on a
**full-profile** spec and for the same `kernel` (the defaults differ, see below). It
deliberately does *not* agree on reduced blocks: `build_sa`
gives them a bare diagonal `σ_col²`, an independent knob rather than the projection of
its own profile prior, so the two differ at every α. Supplying a *correlated* reduced
block is one of the reasons this prior exists.

# Arguments
- `α`          : correlation shrinkage toward the parametric kernel, in `(0, 1]`.
                 Defaults to 0.02. Scored on ERA5 years the tables never saw (2021–22), the
                 best α was between 0.001 and 0.05 in all 68 regimes, thin high-terrain ones
                 included, and 0.25 was worse than the best in every one. Smaller values
                 score about the same but condition `Sa` worse (cond ∝ 1/α, roughly); raise
                 α if a much denser vertical grid makes `Sa` hard to invert. Each table also
                 ships an advisory `alpha_lw`.
- `σ_source`   : `:climatology` (height-dependent, the point of the exercise) or
                 `:parametric`.
- `ε_a`        : prior emissivity, purely parametric (no climatology). Default 0.98.
- `σ_T`, `L_T`, `σ_vmr`, `L_vmr`, `σ_tsfc`, `σ_emis`, `kernel` — as [`build_sa`](@ref),
  used for the parametric σ and for `C_par`. `kernel` defaults to `:matern52` here, not
  to `build_sa`'s `:exponential`: the tables supply the correlation, so the kernel mostly
  carries mean and σ across the coverage seams, where a smooth one leaves smaller steps
  (largest σ_T jump at 1 hPa 1.4 K against 4.6 K). There is no `σ_col`: reduced blocks are
  projected from the profile prior rather than given a variance of their own.

# Outside the tables' coverage
Levels below the class floor (950, 800 or 500 hPa) and above ERA5's 1 hPa ceiling are
stitched on by single-edge regression from the nearest covered level, with ρ from
`C_par`: the mean is `base + ρ·(σ_par ratio)·(climatology − base at the edge)` and the
variance `ρ²·σ_edge² + (1−ρ²)·σ_par²`. So both are continuous across each seam, the base
profile's own shape is kept below the floor, and far from the seam everything relaxes to
the base profile and the parametric σ.

!!! note "Surface classes"
    Each table carries only levels above its class's pressure floor, so ERA5's
    below-ground extrapolation never enters the statistics. The class is picked from
    `maximum(base_prof.pressure)` in the `lat, month` method. See
    `data/climatology/SOURCE.md`.
"""
function climatology_prior(spec::StateVectorSpec, base_prof::AtmosphericProfile,
                           r::ClimatologyRegime;
                           α::Real = 0.02, σ_source::Symbol = :climatology,
                           σ_T = 2.0, L_T::Real = 1.0, σ_vmr = 0.5, L_vmr = 1.0,
                           σ_tsfc::Real = 2.0, σ_emis::Real = 0.02,
                           kernel::Symbol = :matern52, ε_a::Real = 0.98)
    0 < α <= 1 || error("""
        α must be in (0, 1]; got $α. optimal_estimation inverts Sₐ directly
        (optimal_estimation.jl:175), so α = 0 cannot be allowed to produce a prior
        whose positive-definiteness rests on the empirical block alone.""")
    σ_source in (:climatology, :parametric) ||
        error("σ_source must be :climatology or :parametric; got :$σ_source")
    length(base_prof.pressure) == spec.n_levels ||
        error("base_prof has $(length(base_prof.pressure)) levels, spec expects $(spec.n_levels)")

    p_tgt = collect(Float64, base_prof.pressure)
    L     = _full_layout(spec)
    sfull = _mirror_full_spec(spec)
    sa_kw = (; L_T = L_T, L_vmr = L_vmr, kernel = kernel)

    # Unit σ ⇒ build_sa returns pure correlation; the same call with the real σ gives
    # the parametric σ vector. Reusing build_sa for both is what makes the α = 1
    # identity exact rather than merely close.
    C_par = Matrix(build_sa(sfull, base_prof; σ_T = 1.0, σ_vmr = 1.0,
                            σ_tsfc = 1.0, σ_emis = 1.0, sa_kw...))
    σ_par = sqrt.(diag(Matrix(build_sa(sfull, base_prof; σ_T = σ_T, σ_vmr = σ_vmr,
                                       σ_tsfc = σ_tsfc, σ_emis = σ_emis, sa_kw...))))

    ic, ir, covered = _clim_coverage(spec, L, p_tgt, r)
    Wc = _interp_weights(r.pressure, p_tgt[covered])
    C  = (1 - α) .* _conditional_extend(
             _clim_empirical_corr(spec, L, r, Wc, count(covered)), C_par, ic, ir) .+
         α .* C_par
    σ  = _clim_sigma_vector(spec, L, r, Wc, covered, σ_source, σ_par)
    σ_source === :climatology && _clim_seam_sigma!(σ, spec, L, covered, C_par)

    M  = _reduction_operator(spec, L)
    Sa = Symmetric(M * (Diagonal(σ) * C * Diagonal(σ)) * M')

    # xa. Note the asymmetry: a full VMR block carries ABSOLUTE log-VMR, while a
    # reduced block carries an ANOMALY about base_prof (θ = 0 ⇒ the reference,
    # state_vector.jl:363). So M cannot be applied to one absolute vector — a reduced
    # block must have its reference removed before projection, or its prior lands
    # around log(VMR) ≈ −18 instead of 0.
    xa = zeros(Float64, spec.n)
    if spec.include_temperature
        T = collect(Float64, base_prof.temperature)
        Tref = copy(T)
        T[covered] .= Wc * r.mean_T
        _clim_seam_mean!(T, Tref, covered, C_par, σ_par, L.temp_range)
        xa[spec.temp_range] .= T
    end
    for (ib, b) in enumerate(spec.vmr_blocks)
        haskey(base_prof.vmr, b.species) ||
            error("base_prof is missing retrieved species $(SPECIES_NAME[b.species])")
        lnref = log.(max.(collect(Float64, base_prof.vmr[b.species]), _VMR_FLOOR))
        lnv   = copy(lnref)
        b.species === H2O && (lnv[covered] .= Wc * r.mean_lnH2O)
        b.species === O3  && (lnv[covered] .= Wc * r.mean_lnO3)
        b.species in CLIM_FIELDS &&
            _clim_seam_mean!(lnv, lnref, covered, C_par, σ_par, L.vmr_ranges[ib].second)
        if b.basis === nothing
            xa[b.range] .= spec.log_vmr ? lnv : exp.(lnv)
        else
            B = b.basis
            xa[b.range] .= ((B' * B) \ B') * (lnv .- lnref)
        end
    end
    spec.include_tsfc       && (xa[spec.tsfc_index] = r.mean_Tskin)
    spec.include_emissivity && (xa[spec.emis_index] = Float64(ε_a))
    return xa, Sa
end

# The profile knows its own surface pressure, so the surface class selects itself:
# a plateau scene gets the plateau regime without the caller having to ask for it.
climatology_prior(spec::StateVectorSpec, base_prof::AtmosphericProfile,
                  lat_deg::Real, month::Integer; kwargs...) =
    climatology_prior(spec, base_prof,
                      climatology_regime(lat_deg, month,
                                         maximum(base_prof.pressure)); kwargs...)

climatology_prior(spec::StateVectorSpec, base_prof::AtmosphericProfile,
                  band::Integer, season::Symbol, sclass::Symbol = :low; kwargs...) =
    climatology_prior(spec, base_prof, climatology_regime(band, season, sclass); kwargs...)
