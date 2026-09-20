"""
ERA5-derived climatology priors.

[`build_sa`](@ref) builds `Sₐ` parametrically: a Matérn correlation in log-pressure with a
scalar σ per field, and **no cross-field covariance at all**. That is a deliberate, safe
default, but it throws away two things the atmosphere actually gives you — temperature
variance that is strongly height-dependent (large near the surface and the tropopause,
small in the mid-troposphere), and the T–H₂O correlation, which is the single most useful
piece of prior information in a band where both modulate the same channels.

This module supplies both from reanalysis. `data/climatology/era5_clim_b<band>_<season>.csv`
holds, for each of 6 latitude bands × 4 calendar seasons, the mean, standard deviation and
**joint** correlation of

    [ T(37 levels) ; ln VMR_H₂O(37) ; ln VMR_O₃(37) ; T_skin ]     — a 112-vector

on ERA5's own 37 pressure levels. The tables are generated offline by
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
    "$(r.season), $(length(r.pressure)) levels $(r.pressure[1])–$(r.pressure[end]) hPa, " *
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

_clim_relpath(band::Integer, season::Symbol) =
    joinpath("climatology", "era5_clim_b$(band)_$(season).csv")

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

    return ClimatologyRegime(
        band, (parse(Float64, rng[1]), parse(Float64, rng[2])), season,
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
const _CLIM_TABLES = Dict{Tuple{Int, Symbol}, DataTable}(
    (b, s) => DataTable(_clim_relpath(b, s), _read_climatology)
    for b in 1:CLIM_N_BANDS, s in CLIM_SEASONS)

"""
    climatology_regime(lat_deg, month) -> ClimatologyRegime
    climatology_regime(band, season)   -> ClimatologyRegime

The climatology for a location and time of year, or for an explicit band and season.

Regime selection is a hard lookup, so it steps discontinuously at band edges and season
boundaries. Seasons are by calendar month in both hemispheres — southern summer is
`(band ≤ 3, :djf)`, not `:jja`.
"""
function climatology_regime(band::Integer, season::Symbol)
    1 <= band <= CLIM_N_BANDS || error("band must be in 1:$CLIM_N_BANDS, got $band")
    season in CLIM_SEASONS ||
        error("season must be one of $(CLIM_SEASONS), got :$season")
    r = get_table(_CLIM_TABLES[(Int(band), season)])
    isnothing(r) && error("""
        Climatology table missing: $(_clim_relpath(band, season))
        These ship with the package — run `data_status()` to see the search path.""")
    return r
end

climatology_regime(lat_deg::Real, month::Integer) =
    climatology_regime(_lat_band(lat_deg), _season_of_month(month))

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
drops them to `α·c_par` — licensing exactly the kink the Matérn kernel exists to prevent.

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
