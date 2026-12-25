using Test
using IRSounderLBL
using LinearAlgebra
using Aqua

# `verbose=true` prints a per-testset row with its own Time column. Without it
# the suite emits nothing between precompilation and the final summary, which
# made the Julia 1.12/ubuntu slowdown (8.2× its 1.10 twin on the same runner,
# 3h08m in the first public CI run) impossible to localise from the logs.
@testset "IRSounderLBL.jl" verbose=true begin

    # ── Aqua.jl package-quality checks ────────────────────────────────────
    @testset "Aqua quality" begin
        # ambiguities across the dep tree are noisy and largely out of our
        # control; the rest (stale deps, compat bounds, exports, piracy, the
        # weakdep/extension wiring) are what we want enforced.
        Aqua.test_all(IRSounderLBL; ambiguities = false)
    end

    # ── Managed data files ────────────────────────────────────────────────
    @testset "Data files" begin
        # Search path is non-empty, ends at the download dir, and the in-repo
        # data dir is on it (that is where the bundled tables live).
        roots = data_search_path()
        @test !isempty(roots)
        @test data_download_dir() in roots
        @test normpath(joinpath(pkgdir(IRSounderLBL), "data")) in normpath.(roots)

        # Bundled, redistributable tables must resolve on a fresh clone.
        @test !isnothing(find_data_file("afgl_us_standard_50lev.csv"))
        @test !isnothing(find_data_file(joinpath("mt_ckd_h2o", "mt_ckd43_h2o_coeffs.csv")))
        @test !isnothing(find_data_file(joinpath("mt_ckd_co2", "mt_ckd_co2_coeffs.csv")))
        @test isnothing(find_data_file("no_such_file_anywhere.csv"))

        # Registry integrity: every entry is a real URL with a 64-hex SHA-256, and
        # a present file must actually match its pin (catches a stale checksum or a
        # hand-placed wrong file long before it silently corrupts a retrieval).
        for (group, files) in IRSounderLBL.DATASETS
            @test !isempty(files)
            for f in files
                @test startswith(f.url, "https://")
                @test occursin(r"^[0-9a-f]{64}$", f.sha256)
                @test f.bytes > 0
                path = find_data_file(f.relpath)
                if !isnothing(path)
                    @test IRSounderLBL._sha256_file(path) == f.sha256
                    @test filesize(path) == f.bytes
                end
            end
        end

        # data_available agrees with per-file resolution; unknown groups are false.
        @test data_available(:cia) ==
              all(!isnothing(find_data_file(f.relpath)) for f in IRSounderLBL.DATASETS[:cia])
        @test !data_available(:no_such_dataset)
        @test_throws ErrorException download_data(:no_such_dataset)

        # Line-list naming must match what load_linelist(base, isos) expects:
        # iso 1 is "<base>.par", the rest "<base>_iso<n>.par".
        b = linelist_base(CO2)
        @test b == joinpath("linelists", "co2_620_825")
        @test IRSounderLBL._linelist_file(b, 1) == b * ".par"
        @test IRSounderLBL._linelist_file(b, 4) == b * "_iso4.par"
        @test linelist_base(H2O; ν_min = 645.0, ν_max = 2760.0) ==
              joinpath("linelists", "h2o_645_2760")
        # Every default species has an ASCII filename tag (SPECIES_NAME is Unicode).
        for (sp, _) in IRSounderLBL.LINELIST_DEFAULT_SPECIES
            @test haskey(IRSounderLBL._SPECIES_TAG, sp)
        end

        # Missing line lists must error naming the files, not return a partial set:
        # a silently-absent isotopologue is a physics error (cf. CO2 iso 4 / 665 cm⁻¹).
        if !all(!isnothing(find_data_file(IRSounderLBL._linelist_file(linelist_base(sp), iso)))
                for (sp, isos) in IRSounderLBL.LINELIST_DEFAULT_SPECIES for iso in isos)
            @test_throws ErrorException default_linelists()
        end

        # hitran_api_key_available reflects ENV without leaking the key.
        withenv("HITRAN_API_KEY" => nothing) do
            @test !hitran_api_key_available()
            # Something actually missing must error before any network call. The
            # ν-range is deliberately absurd so no search-path root can satisfy
            # it — otherwise this test passes or fails on machine state (whether
            # anyone has run download_data(:linelists) here yet).
            @test_throws ErrorException download_linelists(;
                dir = mktempdir(), species = [CO2 => 1:1],
                ν_min = 1234.5, ν_max = 1234.6, verbose = false)
            # Conversely, a fully populated data directory needs no key at all:
            # nothing is fetched, so nothing needs authenticating.
            if all(!isnothing(find_data_file(IRSounderLBL._linelist_file(linelist_base(sp), iso)))
                   for (sp, isos) in IRSounderLBL.LINELIST_DEFAULT_SPECIES for iso in isos)
                @test download_linelists(; verbose = false) isa String
            end
        end
        withenv("HITRAN_API_KEY" => "dummy") do
            @test hitran_api_key_available()
        end

        # Manual (account-gated) datasets are advertised with a usable URL.
        @test !isempty(IRSounderLBL.MANUAL_DATASETS)
        for m in IRSounderLBL.MANUAL_DATASETS
            @test occursin("http", m.url)
            @test !isempty(m.name) && !isempty(m.used_for) && !isempty(m.probe)
        end

        # data_status is the documented entry point: it must render the whole
        # checklist without touching the network, whatever is or isn't present.
        io = IOBuffer()
        withenv("HITRAN_API_KEY" => nothing) do
            data_status(io)
        end
        s = String(take!(io))
        @test occursin("BUNDLED", s)
        @test occursin("✓ ERA5 climatology priors", s)
        @test occursin("AUTOMATIC DOWNLOAD", s)
        @test occursin("LINE LISTS", s)
        @test occursin("MANUAL", s)
        @test occursin("cia", s)
        @test occursin("Search path", s)
        # With no key set it must tell the user how to get one.
        @test occursin("hitran.org/register", s)
        for m in IRSounderLBL.MANUAL_DATASETS
            @test occursin(m.name, s)
        end
    end

    # ── WavenumberGrid ────────────────────────────────────────────────────
    @testset "WavenumberGrid" begin
        g = wavenumber_grid(645.0, 2760.0, 0.25)
        @test g.n == 8461
        @test g.Δν ≈ 0.25
        @test g.ν[1] ≈ 645.0
        @test g.ν[end] ≈ 2760.0
        @test length(g) == g.n

        g2 = wavenumber_grid(1000.0, 2000.0; n=101)
        @test g2.n == 101
        @test g2.ν[1] ≈ 1000.0
        @test g2.ν[end] ≈ 2000.0
        @test g2.Δν ≈ 10.0
    end

    # ── Atmosphere ───────────────────────────────────────────────────────
    @testset "Standard Atmospheres" begin
        us = us_standard_atmosphere()
        @test length(us.pressure) == 43
        @test us.pressure[1] ≈ 1013.25
        @test us.temperature[1] ≈ 288.15
        @test haskey(us.vmr, H2O)
        @test haskey(us.vmr, CO2)
        @test all(us.vmr[CO2] .≈ 4.15e-4)

        tr = tropical_atmosphere()
        @test tr.temperature[1] > us.temperature[1]   # tropics warmer at surface
        @test tr.vmr[H2O][1] > us.vmr[H2O][1]         # tropics wetter

        sa = subarctic_atmosphere()
        @test sa.temperature[1] < us.temperature[1]   # subarctic cooler
    end

    @testset "AFGL 50-level model atmospheres" begin
        names = (:us_standard, :tropical, :midlatitude_summer,
                 :midlatitude_winter, :subarctic_summer, :subarctic_winter)
        atm = Dict(n => afgl_atmosphere(n) for n in names)
        for (n, a) in atm
            @test n_levels(a) == 50
            @test a.pressure[1] > a.pressure[end]         # surface-first
            for sp in (H2O, CO2, O3, N2O, CH4, CO)
                @test haskey(a.vmr, sp)
            end
            @test a.vmr[CO2][1] ≈ 4.15e-4 rtol=1e-3       # CO2 scaled to 415 ppm surface
        end
        # physical ordering of surface temperature
        @test atm[:tropical].temperature[1] > atm[:us_standard].temperature[1] > atm[:subarctic_winter].temperature[1]
        # tropical O3: lower column but higher-altitude peak than US standard
        o3col(a) = sum(a.vmr[O3][1:end-1] .* abs.(diff(a.pressure)))
        @test o3col(atm[:tropical]) < o3col(atm[:us_standard])   # tropics: lower O3 column
        # named wrappers agree with the generic form
        @test afgl_tropical_50lev().temperature == atm[:tropical].temperature
        @test afgl_us_standard_50lev().temperature == atm[:us_standard].temperature
        # string form (hyphen or underscore) and error path
        @test afgl_atmosphere("midlatitude-summer").temperature == atm[:midlatitude_summer].temperature
        @test_throws ErrorException afgl_atmosphere(:bogus)
    end

    @testset "Layer Properties" begin
        prof = us_standard_atmosphere()
        layers = layer_properties(prof)
        @test length(layers.p_mid) == 42
        @test length(layers.T_mid) == 42
        @test length(layers.Δp)    == 42
        @test all(layers.Δp .> 0)
        @test all(layers.T_mid .> 0)
    end

    # ── Planck Function ───────────────────────────────────────────────────
    @testset "Planck & Brightness Temperature" begin
        ν  = 1000.0   # cm⁻¹
        T  = 300.0    # K
        B  = planck_radiance(ν, T)
        @test B > 0

        # Round-trip: BT(B(T)) ≈ T
        T_rt = brightness_temperature(ν, B)
        @test T_rt ≈ T rtol=1e-8

        # Monotonicity: hotter → brighter
        @test planck_radiance(ν, 300.0) > planck_radiance(ν, 250.0)

        # Grid method
        g = wavenumber_grid(645.0, 2760.0, 0.25)
        Bvec = planck_radiance(g, 280.0)
        @test length(Bvec) == g.n
        @test all(Bvec .> 0)

        BT = brightness_temperature(g, Bvec)
        @test all(isapprox.(BT, 280.0; rtol=1e-7))
    end

    # ── Voigt Profile ─────────────────────────────────────────────────────
    @testset "Weideman Voigt" begin
        # Test normalization: ∫V dν ≈ 1
        ν0  = 1000.0; γL = 0.05; γD = 0.02
        Δν  = 0.001
        νs  = collect((ν0 - 5.0):Δν:(ν0 + 5.0))
        Vs  = [voigt_profile(ν, ν0, γL, γD) for ν in νs]
        integral = sum(Vs) * Δν
        # Weideman ~1e-4 accuracy; ±5 cm⁻¹ wing truncation with γL=0.05
        # adds ~0.6% loss. Overall tolerance is 3%.
        @test integral ≈ 1.0 rtol=3e-2

        # Peak should be at line center
        i_peak = argmax(Vs)
        @test νs[i_peak] ≈ ν0 atol=Δν

        # Symmetry
        N = length(νs)
        mid = (N + 1) ÷ 2
        for k in 1:10
            @test Vs[mid - k] ≈ Vs[mid + k] rtol=1e-10
        end

        # Lorentz limit (γD → 0) should approach Lorentzian
        γD_small = 1e-6
        V_near_L = voigt_profile(ν0 + γL, ν0, γL, γD_small)
        L_peak   = 1.0 / (π * γL)      # Lorentzian peak
        L_half   = L_peak / 2.0        # at HWHM
        @test V_near_L ≈ L_half rtol=0.02
    end

    # ── Voigt far-wing Lorentzian shortcut (Option A) ─────────────────────
    @testset "Voigt far-wing Lorentzian (x_far)" begin
        # Past |x|=x_far the Faddeeva is replaced by the analytic Lorentzian.
        # Gate: the default x_far=_X_FAR (≈122) must reproduce exact Faddeeva
        # (x_far=Inf) to <1e-4, while forcing x_far=0 (Lorentzian everywhere,
        # incl. the core) must visibly differ — proving the branch is live.
        mk(ν, S) = HITRANLine(Int8(2), Int8(1), ν, S, 1.0,
                              Float32(0.07), Float32(0.09), 250.0,
                              Float32(0.75), Float32(0.0))
        ll = HITRANLinelist([mk(2348.0, 1e-19), mk(2350.0, 5e-20),
                             mk(2351.2, 8e-20), mk(2352.5, 2e-19)])
        g  = wavenumber_grid(2345.0, 2355.0, 0.001)
        T, p, cutoff = 230.0, 0.2, 25.0     # narrow Doppler cores + real wings
        csf(xf) = compute_voigt_cross_sections(g, ll, T, p; cutoff=cutoff,
                                               method=FullFaddeeva, x_far=xf)

        σ_exact = csf(Inf)        # all-Faddeeva = pre-Option-A behavior
        σ_optA  = csf(122.0)      # Option A default
        peak = maximum(σ_exact)

        # Lossless: absolute diff far below peak, relative diff <1e-4 worst-case
        @test maximum(abs.(σ_optA .- σ_exact)) < 1e-5 * peak
        mask = σ_exact .> 1e-6 * peak
        @test maximum(abs.((σ_optA[mask] .- σ_exact[mask]) ./ σ_exact[mask])) < 3e-4

        # Branch must actually be exercised: Lorentzian-everywhere differs in the core
        @test maximum(abs.(csf(0.0) .- σ_exact)) > 1e-3 * peak
    end

    # ── Vectorized Voigt methods agree (all run the KA kernel) ─────────────
    @testset "Voigt methods (vectorized) agree" begin
        # FullFaddeeva, Weideman, PseudoVoigt all go through the KernelAbstractions
        # kernel now. Cross-check their cross-sections against each other at their
        # documented accuracies (Weideman ~1e-4, PseudoVoigt ~1% core).
        mk(ν, S) = HITRANLine(Int8(2), Int8(1), ν, S, 1.0,
                              Float32(0.07), Float32(0.09), 250.0,
                              Float32(0.75), Float32(0.0))
        ll = HITRANLinelist([mk(2348.0, 1e-19), mk(2350.0, 5e-20),
                             mk(2351.2, 8e-20), mk(2352.5, 2e-19)])
        g  = wavenumber_grid(2345.0, 2355.0, 0.001)
        T, p, cutoff = 230.0, 0.2, 25.0
        cs(m) = compute_voigt_cross_sections(g, ll, T, p; cutoff=cutoff, method=m)
        σF = cs(FullFaddeeva); σW = cs(Weideman); σP = cs(PseudoVoigt)
        @test all(isfinite, σF) && all(σF .>= 0)
        @test all(isfinite, σW) && all(σW .>= 0)
        @test all(isfinite, σP) && all(σP .>= 0)
        peak = maximum(σF)
        mask = σF .> 1e-3 * peak                       # near cores
        # Weideman ≈ Faddeeva to ~1e-3; PseudoVoigt ~few % in the core region
        @test maximum(abs.((σW[mask] .- σF[mask]) ./ σF[mask])) < 2e-3
        @test maximum(abs.((σP[mask] .- σF[mask]) ./ σF[mask])) < 5e-2
    end

    # ── HITRANLine parsing ────────────────────────────────────────────────
    @testset "HITRANLine parsing" begin
        # Construct a synthetic .par record (160 chars)
        # Format: mol(2) iso(1) ν(12) S(10) A(10) γ_air(5) γ_self(5) E″(10) n(4) δ(8)
        record = " 11 667.37986 2.910E-19 3.510E-03 0.0602 0.4680  0.000000 0.75 0.000000" *
                 "               " *    # global quanta (15 chars)
                 "               " *    # local quanta (15 chars)
                 "      " *             # error codes (6 chars)
                 "        " *           # reference codes (12 chars — 8 here, pad)
                 "    " *               # line mixing flag (1 char + 3 pad)
                 "          "           # gpp etc.
        # The built-in parser expects exactly the column positions
        # For testing just verify the struct fields
        line = HITRANLine(1, 1, 667.37986, 2.910e-19, 3.510e-3,
                          0.0602f0, 0.4680f0, 0.0, 0.75f0, 0.0f0)
        @test line.mol_id == 1
        @test line.wavenumber ≈ 667.37986
        @test line.intensity ≈ 2.910e-19
        @test line.air_broad ≈ 0.0602f0
    end

    # ── Partition Functions ───────────────────────────────────────────────
    @testset "Partition Functions" begin
        # Q(T_ref) / Q(T_ref) = 1
        @test Q_ratio(1, 1, T_REF) ≈ 1.0
        # Higher T → lower Q ratio (more population in excited states)
        @test Q_ratio(1, 1, 350.0) < 1.0
        @test Q_ratio(1, 1, 250.0) > 1.0
    end

    # ── Broadening ────────────────────────────────────────────────────────
    @testset "Line Broadening" begin
        line = HITRANLine(1, 1, 667.0, 1e-19, 1e-3,
                          0.060f0, 0.450f0, 0.0, 0.76f0, 0.0f0)
        γL, γD = pressure_broadened_width(line, 1.0, 296.0)
        @test γL ≈ 0.060 rtol=1e-6
        @test γD > 0.0

        # Higher pressure → wider Lorentz
        γL2, _ = pressure_broadened_width(line, 0.5, 296.0)
        @test γL2 < γL

        # Higher temperature → narrower Lorentz (n>0), wider Doppler
        γL3, γD3 = pressure_broadened_width(line, 1.0, 400.0)
        @test γL3 < γL   # temp dependence reduces Lorentz
        @test γD3 > γD   # Doppler increases with T

        # Temperature-scaled intensity
        S296 = temperature_scaled_intensity(line, T_REF)
        @test S296 ≈ line.intensity rtol=1e-6
    end

    # ── Schwarzschild RTE ─────────────────────────────────────────────────
    @testset "Schwarzschild RTE" begin
        g      = wavenumber_grid(645.0, 2760.0, 0.25)
        n_lay  = 5
        # T_lev has n_lay+1 level-boundary temperatures (surface-first)
        T_lev  = fill(280.0, n_lay + 1)
        T_sfc  = 300.0
        B_sfc  = planck_radiance.(g.ν, T_sfc)

        # Optically thick: surface blocked, TOA emission ≈ B(T_top) from top layer
        τ_thick = fill(100.0, g.n, n_lay)
        I_thick = schwarzschild_rte(g, τ_thick, T_lev, T_sfc)
        B_atm   = planck_radiance.(g.ν, T_lev[end])
        @test all(isapprox.(I_thick, B_atm; rtol=1e-3))

        # Optically thin limit: τ → 0 → I ≈ B(T_sfc) (surface visible)
        τ_thin = fill(1e-10, g.n, n_lay)
        I_thin = schwarzschild_rte(g, τ_thin, T_lev, T_sfc)
        @test all(isapprox.(I_thin, B_sfc; rtol=1e-4))

        # Isothermal atmosphere at T: I ≈ B(T) regardless of τ (Kirchhoff)
        T_iso  = 280.0
        T_lev2 = fill(T_iso, n_lay + 1)
        τ_any  = fill(2.0, g.n, n_lay)
        I_iso  = schwarzschild_rte(g, τ_any, T_lev2, T_iso)
        B_iso  = planck_radiance.(g.ν, T_iso)
        @test all(isapprox.(I_iso, B_iso; rtol=1e-6))
    end

    # ── CIM source function (LBLRTM Padé) — guards the 4.3 µm +7 K comb fix ─
    # The comb was caused by a wrong layer source-function anchoring. The fix
    # (commit "Fix CG-consistent source function") folds em into the per-layer
    # accumulator as  I += B_avg·ΔT_k + (B_top − B_avg)·ΔT_k·f_cim(s), i.e. the
    # correction term C_k carries the SAME (1 − e^{−s}) factor as ΔT_k. These
    # tests pin both the _cim_correction shape and that folded algebra against
    # the canonical LBLRTM EMIN form, so the comb cannot silently return.
    @testset "Schwarzschild RTE — CIM source function" begin
        # ── _cim_correction f(s) = 1 − 2·(e^{−s}/(e^{−s}−1) + 1/s) ──────────
        cimf = IRSounderLBL._cim_correction
        # Thin limit f(s) → s/6 (series branch is exact below 0.06)
        @test cimf(0.03)  ≈ 0.03 / 6.0            # s/6, series branch
        @test cimf(1e-9)  ≈ 1e-9 / 6.0 rtol=1e-6  # thin limit
        # Reference value at s = 1 (independent hand calc)
        @test cimf(1.0)   ≈ 0.16395341373865302 rtol=1e-12
        # Distinct from the Toon (:toon) correction at the same s
        @test !isapprox(cimf(1.0), IRSounderLBL._lit_correction(1.0); rtol=1e-3)
        # Large-s asymptote f(s) → 1 − 2/s (slow saturation toward 1)
        @test cimf(1000.0) ≈ 1.0 - 2.0/1000.0 rtol=1e-3
        @test cimf(1e7)    ≈ 1.0 rtol=1e-6
        # Continuity across the series/closed-form branch at s = 0.06
        @test cimf(0.06 - 1e-9) ≈ cimf(0.06 + 1e-9) rtol=1e-3

        g     = wavenumber_grid(645.0, 805.0, 10.0)   # small grid, 17 points
        n_lay = 5
        T_lev = [300.0, 290.0, 280.0, 270.0, 260.0, 250.0]  # surface-first
        T_sfc = 305.0
        # Mass-weighted layer T, deliberately ≠ the level midpoints so the test
        # actually exercises the T_AVE anchoring (not just (T_bot+T_top)/2).
        T_ave = [296.0, 285.0, 274.0, 263.0, 252.0]
        τ     = fill(0.7, g.n, n_lay)                  # moderate s ~ O(1)

        # Independent reference: the canonical LBLRTM EMIN per-layer form,
        # computed via a different algebra path (explicit tr, em assembled
        # before the 𝒯[k+1] weighting) than schwarzschild_rte's folded loop.
        function cim_reference(g, τ, T_lev, T_sfc, T_ave; μ=1.0, ε=1.0)
            n_ν, n_l = size(τ)
            𝒯 = level_transmittances(τ, μ)
            I = [ε * planck_radiance(g.ν[i], T_sfc) * 𝒯[i, 1] for i in 1:n_ν]
            for k in 1:n_l, i in 1:n_ν
                s     = τ[i, k] / μ
                tr    = exp(-s)
                B_avg = planck_radiance(g.ν[i], T_ave[k])
                B_top = planck_radiance(g.ν[i], T_lev[k + 1])
                em    = (1 - tr) * (B_avg + (B_top - B_avg) * cimf(s))
                I[i] += em * 𝒯[i, k + 1]
            end
            return I
        end

        I_cim = schwarzschild_rte(g, τ, T_lev, T_sfc;
                                  source_function=:cim, T_ave=T_ave)
        I_ref = cim_reference(g, τ, T_lev, T_sfc, T_ave)
        # The exact comb-fix guard: folded form must equal the canonical form.
        @test I_cim ≈ I_ref rtol=1e-12

        # CIM and Toon must give genuinely different answers for a T-gradient,
        # moderate-τ atmosphere (guards against accidental aliasing of the two).
        I_toon = schwarzschild_rte(g, τ, T_lev, T_sfc; source_function=:toon)
        @test !all(isapprox.(I_cim, I_toon; rtol=1e-3))

        # Physical limits with :cim.
        # Optically thick + T gradient: TOA emission → B(T_top) of the top layer.
        τ_thick = fill(100.0, g.n, n_lay)
        I_thick = schwarzschild_rte(g, τ_thick, T_lev, T_sfc;
                                    source_function=:cim, T_ave=T_ave)
        @test all(isapprox.(I_thick, planck_radiance.(g.ν, T_lev[end]); rtol=1e-3))
        # Optically thin: surface visible → B(T_sfc).
        τ_thin = fill(1e-10, g.n, n_lay)
        I_thin = schwarzschild_rte(g, τ_thin, T_lev, T_sfc;
                                   source_function=:cim, T_ave=T_ave)
        @test all(isapprox.(I_thin, planck_radiance.(g.ν, T_sfc); rtol=1e-4))
        # Isothermal (T_lev ≡ T_ave ≡ T): I → B(T) for any τ (Kirchhoff).
        T_iso   = 280.0
        I_iso   = schwarzschild_rte(g, fill(2.0, g.n, n_lay),
                                    fill(T_iso, n_lay + 1), T_iso;
                                    source_function=:cim, T_ave=fill(T_iso, n_lay))
        @test all(isapprox.(I_iso, planck_radiance.(g.ν, T_iso); rtol=1e-6))

        # Error handling: :cim requires a correctly sized T_ave; bad symbol errors.
        @test_throws ErrorException schwarzschild_rte(g, τ, T_lev, T_sfc;
                                                      source_function=:cim)
        @test_throws ErrorException schwarzschild_rte(g, τ, T_lev, T_sfc;
                            source_function=:cim, T_ave=fill(280.0, n_lay + 1))
        @test_throws ErrorException schwarzschild_rte(g, τ, T_lev, T_sfc;
                                                      source_function=:bogus)
    end

    # ── ILS (sinc ⊗ Gaussian default; Norton-Beer optional) ───────────────
    @testset "ILS kernel" begin
        # Default kernel (Gaussian apodization) is area-normalised
        δν_arr, kern = ils_kernel(0.25, 2.0, 0.5)
        @test sum(kern) * 0.25 ≈ 1.0 rtol=1e-2

        # Kernel is symmetric
        @test kern ≈ reverse(kern) rtol=1e-6

        # Peak is at centre (δν = 0)
        @test argmax(kern) == (length(kern) + 1) ÷ 2

        # High-res kernel also normalises correctly
        δν_hi, kern_hi = ils_kernel(0.0625, 2.0, 0.5)
        @test sum(kern_hi) * 0.0625 ≈ 1.0 rtol=1e-2

        # Norton-Beer variants are area-normalised, symmetric, peak-centred
        for style in (:norton_beer_weak, :norton_beer_medium, :norton_beer_strong)
            δν_nb, kern_nb = ils_kernel(0.25, 2.0, 0.5; apodization=style)
            @test sum(kern_nb) * 0.25 ≈ 1.0 rtol=1e-2
            @test kern_nb ≈ reverse(kern_nb) rtol=1e-6
            @test argmax(kern_nb) == (length(kern_nb) + 1) ÷ 2
        end

        # Default == :gaussian — passing the symbol explicitly matches the default
        _, kern_def = ils_kernel(0.25, 2.0, 0.5)
        _, kern_gau = ils_kernel(0.25, 2.0, 0.5; apodization=:gaussian)
        @test kern_def ≈ kern_gau

        # Gaussian and Norton-Beer Medium produce different kernels
        _, kern_nbm = ils_kernel(0.25, 2.0, 0.5; apodization=:norton_beer_medium)
        @test !(kern_def ≈ kern_nbm)

        # Unknown apodization symbol errors
        @test_throws ErrorException ils_kernel(0.25, 2.0, 0.5; apodization=:bogus)
    end

    # ── Hamming apodization (the CrIS convention) ─────────────────────────
    @testset "Hamming ILS" begin
        # CrIS FSR geometry: OPD 0.8 cm, channel spacing 0.625 cm⁻¹.
        opd, Δν_hi = 0.8, 0.01
        _, kern_h = ils_kernel(Δν_hi, opd, 0.0; apodization=:hamming)

        # Area-normalised, symmetric, peak-centred, like every other taper
        @test sum(kern_h) * Δν_hi ≈ 1.0 rtol=1e-2
        @test kern_h ≈ reverse(kern_h) rtol=1e-6
        @test argmax(kern_h) == (length(kern_h) + 1) ÷ 2

        # Distinct from the tapers it is most likely to be confused with
        _, kern_g = ils_kernel(Δν_hi, opd, 0.0; apodization=:gaussian)
        _, kern_n = ils_kernel(Δν_hi, opd, 0.0; apodization=:norton_beer_medium)
        @test !(kern_h ≈ kern_g)
        @test !(kern_h ≈ kern_n)

        # The point of Hamming: the side lobes are crushed relative to the bare
        # sinc.  fwhm_gauss = 0 makes :gaussian the unapodized sinc, so that is
        # the reference.  Measure each taper beyond ITS OWN main lobe — Hamming
        # doubles the null-to-null width, so the sinc's first zero at
        # δν = 1/(2·opd) still falls inside Hamming's main lobe.
        δν, _ = ils_kernel(Δν_hi, opd, 0.0; apodization=:gaussian)
        peak_sidelobe(k, first_zero) =
            maximum(abs.(k[abs.(δν) .> 1.15 * first_zero])) / maximum(k)
        sinc_lobe = peak_sidelobe(kern_g, 1.0 / (2.0 * opd))
        hamm_lobe = peak_sidelobe(kern_h, 1.0 / opd)

        # Textbook values: −13.3 dB for the rectangular window, −42.7 dB for
        # Hamming.  Bracket both rather than pinning them exactly.
        @test 0.20 < sinc_lobe < 0.23          # ≈ −13.3 dB
        @test 0.005 < hamm_lobe < 0.012        # ≈ −42   dB
        @test hamm_lobe < sinc_lobe / 20

        # Hamming widens the main lobe, so the area-normalised peak is lower.
        @test maximum(kern_h) < maximum(kern_g)

        # Taper endpoints: A(0) = 1, A(opd_max) = 0.08 (the 0.54/0.46 cosine)
        @test HAMMING_A0 + (1 - HAMMING_A0) * cos(0.0) ≈ 1.0
        @test HAMMING_A0 + (1 - HAMMING_A0) * cos(π) ≈ 0.08 atol=1e-12

        # Equivalence with the [0.23, 0.54, 0.23] three-point spectral kernel
        # that CrIS SDR users apply.  The transform of that kernel is
        # 0.54 + 0.46 cos(2π L Δν); at FSR (Δν = 1/(2·opd)) it is the taper.
        Δν_ch = 1.0 / (2.0 * opd)
        for L in range(0.0, opd; length=17)
            @test 0.54 + 2 * 0.23 * cos(2π * L * Δν_ch) ≈
                  HAMMING_A0 + (1 - HAMMING_A0) * cos(π * L / opd) atol=1e-12
        end
    end

    # ── Norton-Beer (kept for reference) ──────────────────────────────────
    @testset "Norton-Beer Apodization" begin
        for style in keys(NORTON_BEER_COEFFS)
            @test norton_beer_apodization(0.0, style) ≈ 1.0
        end
        for (style, c) in NORTON_BEER_COEFFS
            @test norton_beer_apodization(1.0, style) ≈ c.C0
        end
        @test norton_beer_apodization(1.5) == 0.0
    end

    # ── IASI Instrument ───────────────────────────────────────────────────
    @testset "IASI Instrument" begin
        iasi = IASIInstrument()
        @test iasi.n_channels == 8461
        @test iasi.ν_min == 645.0
        @test iasi.ν_max == 2760.0
        @test iasi.Δν == 0.25

        g = iasi_grid(iasi)
        @test g.n == iasi.n_channels
    end

    # ── IASI L1C reader (EPS-native, synthetic round-trip) ────────────────
    @testset "IASI L1C reader — synthetic .nat round-trip" begin
        M = IRSounderLBL
        put_i4!(b,o,v) = (b[o+1:o+4] = reinterpret(UInt8, [hton(Int32(v))]))
        put_i2!(b,o,v) = (b[o+1:o+2] = reinterpret(UInt8, [hton(Int16(v))]))
        put_u4!(b,o,v) = (b[o+1:o+4] = reinterpret(UInt8, [hton(UInt32(v))]))
        function grh(class, subclass, rsize)
            gg = zeros(UInt8, 20)
            gg[1] = UInt8(class); gg[2] = UInt8(class); gg[3] = UInt8(subclass)
            put_u4!(gg, 4, rsize); return gg
        end

        mphr_p = Vector{UInt8}(codeunits("INSTRUMENT_ID = IASI\nSPACECRAFT_ID = M02\n"))
        mphr = vcat(grh(1, 0, 20 + length(mphr_p)), mphr_p)
        giadr = vcat(grh(5, 1, 84), zeros(UInt8, 64))
        put_i2!(giadr, 20, 1); put_i2!(giadr, 22, 1); put_i2!(giadr, 42, 8700); put_i2!(giadr, 62, 7)

        MDR_SIZE = 2728908
        mdr = zeros(UInt8, MDR_SIZE); mdr[1:20] = grh(8, 2, MDR_SIZE)
        put_i4!(mdr, M._OFF_NSFIRST, 1); put_i4!(mdr, M._OFF_NSLAST, 8461)
        for s in 0:29, p in 0:3
            q = s*4 + p
            put_i4!(mdr, M._OFF_GEOLOC  + (q*2  )*4, round(Int, (-120.0 - q*0.001)/1e-6))
            put_i4!(mdr, M._OFF_GEOLOC  + (q*2+1)*4, round(Int, ( 30.0 + q*0.002)/1e-6))
            put_i4!(mdr, M._OFF_ANG_SAT + (q*2  )*4, round(Int, (5.0 + p)/1e-6))      # sat zenith
            put_i4!(mdr, M._OFF_ANG_SAT + (q*2+1)*4, round(Int, (100.0 + q*0.05)/1e-6)) # sat azimuth
            put_i4!(mdr, M._OFF_ANG_SUN + (q*2  )*4, round(Int, (40.0 + s*0.1)/1e-6))  # sun zenith
            put_i4!(mdr, M._OFF_ANG_SUN + (q*2+1)*4, round(Int, (160.0 - q*0.1)/1e-6))  # sun azimuth
            mdr[M._OFF_CLDFRAC + q + 1] = UInt8(q % 101)
            mdr[M._OFF_LNDFRAC + q + 1] = UInt8(50)
            base = M._OFF_SPEC + q*8700*2
            for n in 0:8460
                put_i2!(mdr, base + n*2, 7000)   # rad = 7000·1e-7·1e5 = 70.0 mW/(m²·sr·cm⁻¹)
            end
        end

        path = tempname() * ".nat"
        open(path, "w") do io; write(io, mphr); write(io, giadr); write(io, mdr); end
        try
            g = read_iasi_l1c(path)
            @test nfov(g) == 120
            @test g.mph["INSTRUMENT_ID"] == "IASI"
            @test length(g.wno) == 8461 && g.wno[1] == 645.0 && g.wno[end] == 2760.0
            @test all(≈(70.0), g.spc)                       # de-scaling exact
            i = findfirst(k -> g.step[k]==1 && g.pix[k]==1, 1:nfov(g))
            @test isapprox(g.lat[i], 30.0; atol=1e-6) && isapprox(g.lon[i], -120.0; atol=1e-6)
            @test isapprox(g.zen[i], 5.0; atol=1e-6) && isapprox(g.sza[i], 40.0; atol=1e-6)
            @test isapprox(g.azi[i], 100.0; atol=1e-6) && isapprox(g.saa[i], 160.0; atol=1e-6)

            # Solar reflection angle φᵣ (Eq. 2.4): formula round-trip + special cases.
            φexp = acosd(cosd(g.sza[i])*cosd(g.zen[i]) -
                         sind(g.sza[i])*sind(g.zen[i])*cosd(g.saa[i]-g.azi[i]))
            @test isapprox(g.sra[i], φexp; atol=1e-6)
            # specular ⇒ glint (φᵣ≈0; acosd near 1 amplifies ~1e-16 round-off to ~1e-6°)
            @test isapprox(M._solar_reflection_angle(30.0, 200.0, 30.0, 20.0), 0.0; atol=1e-3)
            @test isapprox(M._solar_reflection_angle(30.0, 20.0, 30.0, 20.0), 60.0; atol=1e-9)  # anti-specular ⇒ 2θ
            @test solar_reflection_angle(g) === g.sra

            gc = read_iasi_l1c(path; cldlim=(0, 20))         # AVHRR cloud screening
            @test 0 < nfov(gc) < nfov(g)
            @test all(c -> 0 <= c <= 20, gc.cld)

            lo, hi = extrema(g.sra)                          # sun-glint screening
            @test lo < hi
            mid = (lo + hi) / 2
            gg = read_iasi_l1c(path; sralim=(0, mid))
            @test 0 < nfov(gg) < nfov(g)
            @test all(a -> a <= mid, gg.sra)

            gw = read_iasi_l1c(path; wnolim=(700.0, 710.0), bright=true)
            @test gw.wno[1] == 700.0 && gw.wno[end] == 710.0
            @test gw.is_bt && all(bt -> 100 < bt < 400, gw.spc)

            ν, R = measurement(g, i)                         # OE-measurement adapter
            @test length(ν) == length(R) == 8461
        finally
            rm(path; force=true)
        end
    end

    # ── ViewingGeometry ───────────────────────────────────────────────────
    @testset "Viewing Geometry" begin
        nadir = nadir_geometry()
        @test nadir.μ ≈ 1.0
        @test airmass_factor(nadir) ≈ 1.0

        g48 = ViewingGeometry(48.33)
        @test g48.μ ≈ cosd(48.33) rtol=1e-10
        @test airmass_factor(g48) ≈ 1.0 / cosd(48.33) rtol=1e-10

        @test_throws ErrorException ViewingGeometry(90.0)
        @test_throws ErrorException ViewingGeometry(-1.0)

        angles = iasi_scan_angles()
        @test length(angles) == 30
        @test maximum(abs.(angles)) ≈ 48.33 rtol=1e-2

        # Scan angle → local zenith conversion (MetOp, h=817 km)
        @test scan_angle_to_local_zenith(0.0) ≈ 0.0 atol=1e-12
        @test scan_angle_to_local_zenith(48.33) ≈ 57.46 atol=0.05
        @test scan_angle_to_local_zenith(-48.33) ≈ 57.46 atol=0.05  # symmetric

        # Limb-violating angle should error
        @test_throws ErrorException scan_angle_to_local_zenith(80.0)

        zen = iasi_zenith_angles()
        @test length(zen) == 30
        @test all(abs.(zen) .> abs.(iasi_scan_angles()))   # local > scan everywhere off-nadir
        @test zen[1] ≈ -zen[end] atol=1e-12                # antisymmetric across nadir
    end

    # ── MT-CKD Continuum ─────────────────────────────────────────────────
    @testset "MT-CKD Continuum" begin
        g = wavenumber_grid(645.0, 2760.0, 0.25)
        k_h2o = h2o_continuum(g, 0.01, 1013.25, 296.0)
        @test length(k_h2o) == g.n
        @test all(k_h2o .>= 0)

        # CO₂ CIA (HITRAN) should peak in the 1200-1500 cm⁻¹ window. The HITRAN CIA
        # tables are not redistributable, so they may be absent (see download_data());
        # the shape assertion only makes sense when the data is actually there.
        k_co2_cia = co2_cia(g, 4.15e-4, 1013.25, 296.0)
        @test length(k_co2_cia) == g.n
        @test all(k_co2_cia .>= 0)
        if data_available(:cia)
            idx_1350 = argmin(abs.(g.ν .- 1350.0))
            idx_2000 = argmin(abs.(g.ν .- 2000.0))
            @test k_co2_cia[idx_1350] > k_co2_cia[idx_2000]
        else
            @info "HITRAN CIA data absent — skipping CIA shape test (run download_data())"
            @test all(iszero, k_co2_cia)      # documented graceful degradation
        end

        # MT-CKD CO₂ continuum: positive, and decays from the ν₂ band toward
        # the window (S peaks near band center).
        k_co2 = co2_continuum(g, 4.15e-4, 1013.25, 296.0)
        @test length(k_co2) == g.n
        @test all(k_co2 .>= 0)
        idx_700 = argmin(abs.(g.ν .- 700.0))
        idx_790 = argmin(abs.(g.ν .- 790.0))
        @test k_co2[idx_700] > k_co2[idx_790] > 0

        # Bandhead temperature correction (2386–2434 cm⁻¹): the continuum gets
        # an extra (T/246)^tdep factor there (tdep=0.73 at 2400), and none at
        # 15 µm (tdep=0). Isolate it with a cross-T ratio so S·xfac cancel;
        # divide out the density (∝1/T²) and radiation-field temperature
        # dependence that the base formula also carries.
        T1, T2 = 296.0, 246.0
        k1 = co2_continuum(g, 4.15e-4, 1013.25, T1)
        k2 = co2_continuum(g, 4.15e-4, 1013.25, T2)
        _rad(ν, T) = (x = 1.4387769 * ν / T; ν * (1 - exp(-x)) / (1 + exp(-x)))
        _base(ν, T) = _rad(ν, T) / T^2
        i2400 = argmin(abs.(g.ν .- 2400.0))
        r_bh = (k1[i2400] / _base(g.ν[i2400], T1)) /
               (k2[i2400] / _base(g.ν[i2400], T2))
        @test r_bh ≈ (T1 / T2)^0.73 rtol = 1e-3
        i714 = argmin(abs.(g.ν .- 714.0))
        r_15 = (k1[i714] / _base(g.ν[i714], T1)) /
               (k2[i714] / _base(g.ν[i714], T2))
        @test r_15 ≈ 1.0 rtol = 1e-3
    end

    # ── Transmittance ─────────────────────────────────────────────────────
    @testset "Level Transmittances" begin
        n_ν, n_lay = 100, 5
        # Zero optical depth → all transmittances = 1
        τ_zero = zeros(Float64, n_ν, n_lay)
        T = level_transmittances(τ_zero)
        @test size(T) == (n_ν, n_lay + 1)
        @test all(T .≈ 1.0)

        # Very thick → surface transmittance ≈ 0
        τ_thick = fill(1000.0, n_ν, n_lay)
        T2 = level_transmittances(τ_thick)
        @test all(T2[:, end] .≈ 1.0)    # TOA = 1
        @test all(T2[:, 1] .< 1e-10)    # surface blocked
    end

    # ── Compute Backend ───────────────────────────────────────────────────
    @testset "Compute Backend" begin
        cb = detect_backend(verbose=false)
        @test cb isa ComputeBackend
        @test cb.n_threads >= 1
        @test cb.gpu_backend in (:metal, :cuda, :none)
    end

    @testset "Line mixing — band_modes no-coupling limit" begin
        RL = IRSounderLBL.RelmatLine
        RB = IRSounderLBL.RelmatBand
        WT = IRSounderLBL.W0B0Table

        # Two synthetic lines, isotopologue 1, identical broadening, separated by 10 cm⁻¹.
        # Empty WTfit table ⇒ no off-diagonal coupling ⇒ M = diag(ν₀ + i·p·γ_L).
        # Expect poles at the line centres (modulo eigen ordering), amplitudes = S(T).
        line1 = RL(Int8(1), 700.0, Int16(0), Int8(0), 0.07, Float32(0.7), Float32(0.0),
                   200.0, 1.0, 0.5, 1.0)
        line2 = RL(Int8(1), 710.0, Int16(2), Int8(0), 0.07, Float32(0.7), Float32(0.0),
                   220.0, 1.0, 0.45, 1.0)
        band  = RB("TEST01", Int8(1), Int8(1), Int8(1), 700.0, 710.0, [line1, line2])

        T     = 296.0
        p_atm = 0.5
        modes = IRSounderLBL.band_modes(band, WT(), T, p_atm)

        @test length(modes.poles) == 2
        @test length(modes.amplitudes) == 2

        # Sort poles by real part (eigen may reorder)
        idx = sortperm(real.(modes.poles))
        λ1, λ2 = modes.poles[idx[1]], modes.poles[idx[2]]
        A1, A2 = modes.amplitudes[idx[1]], modes.amplitudes[idx[2]]

        γ_L = 0.07   # at T=T_REF, exponent 0.7 gives factor 1.0
        @test real(λ1) ≈ 700.0 atol = 1e-10
        @test real(λ2) ≈ 710.0 atol = 1e-10
        @test imag(λ1) ≈ p_atm * γ_L atol = 1e-10
        @test imag(λ2) ≈ p_atm * γ_L atol = 1e-10

        # In no-coupling limit Aₖ should be real and equal Sₖ(T=T_REF) = DipoT²·PopuT0·ν·stim(T_REF)
        S1 = line1.DipoT^2 * line1.PopuT0 * line1.ν * (1 - exp(-1.4388 * line1.ν / T))
        S2 = line2.DipoT^2 * line2.PopuT0 * line2.ν * (1 - exp(-1.4388 * line2.ν / T))
        @test real(A1) ≈ S1 rtol = 1e-12
        @test real(A2) ≈ S2 rtol = 1e-12
        @test abs(imag(A1)) < 1e-12 * abs(real(A1))
        @test abs(imag(A2)) < 1e-12 * abs(real(A2))

        # Doppler scaling sanity: γ_D ≈ 3.58e-7 · 705 · √(296/44) ≈ 6.5e-4
        γ_D_expected = 3.5812e-7 * 705.0 * sqrt(T / 43.98983)
        @test modes.f ≈ sqrt(log(2.0)) / γ_D_expected rtol = 1e-12
    end

    @testset "Line mixing — VP_W evaluator vs Voigt baseline (no coupling)" begin
        using SpecialFunctions: erfcx
        RL = IRSounderLBL.RelmatLine
        RB = IRSounderLBL.RelmatBand
        WT = IRSounderLBL.W0B0Table

        # Two-line synthetic band, empty WTfit ⇒ M is diagonal.
        # Poles = ν₀ + i·p·γ_L exactly; amplitudes = S(T) exactly.
        # `compute_vpw_band_xsec` must reproduce the band-uniform-γ_D Voigt sum.
        line1 = RL(Int8(1), 700.00, Int16(0), Int8(0), 0.07, Float32(0.7), Float32(0.0),
                   200.0, 1.0, 0.5, 1.0)
        line2 = RL(Int8(1), 700.05, Int16(2), Int8(0), 0.07, Float32(0.7), Float32(0.0),
                   220.0, 1.0, 0.45, 1.0)
        band  = RB("TEST02", Int8(1), Int8(1), Int8(1), 700.0, 700.05, [line1, line2])

        T     = 296.0
        p_atm = 0.5
        modes = IRSounderLBL.band_modes(band, WT(), T, p_atm)

        ν_grid = wavenumber_grid(699.5, 700.5, 0.005)
        # x_far=Inf: this test's reference uses exact erfcx everywhere, so disable
        # the far-wing shortcut to keep the 1e-12 machine-precision comparison valid.
        σ_vpw  = IRSounderLBL.compute_vpw_band_xsec(ν_grid, modes; cutoff=10.0, x_far=Inf)

        # Reference: pure Voigt sum at band-uniform γ_D (same as modes.f)
        γ_L     = 0.07 * p_atm   # T = T_REF
        f_band  = modes.f
        σ_ref   = zeros(ν_grid.n)
        for line in (line1, line2)
            stim = 1.0 - exp(-1.4388 * line.ν / T)
            S_T  = line.DipoT^2 * line.PopuT0 * line.ν * stim   # T = T_REF
            for i in 1:ν_grid.n
                x  = (ν_grid.ν[i] - line.ν) * f_band
                y  = γ_L * f_band
                wz = erfcx(complex(y, -x))
                σ_ref[i] += S_T * f_band * (1.0 / sqrt(π)) * real(wz)
            end
        end

        rel = maximum(abs.(σ_vpw .- σ_ref)) / maximum(abs, σ_ref)
        @test rel < 1e-12

        # Cutoff sanity: poles outside the window contribute zero
        ν_far = wavenumber_grid(800.0, 800.5, 0.005)
        σ_far = IRSounderLBL.compute_vpw_band_xsec(ν_far, modes; cutoff=10.0)
        @test all(==(0.0), σ_far)
    end

    # ── LM far-wing Lorentzian/dispersion shortcut (x_far) ────────────────
    @testset "Line mixing — far-wing shortcut (x_far) is lossless" begin
        # Past |x|=x_far both LM evaluators replace the complex erfcx with the
        # analytic w(z) limit (Re w = y/√π(x²+y²), Im w = x/√π(x²+y²)). Gate:
        # the default x_far=_X_FAR must reproduce exact Faddeeva (x_far=Inf) to
        # <1e-6·peak, while x_far=0 (analytic everywhere, incl. core) must differ.
        RL = IRSounderLBL.RelmatLine
        RB = IRSounderLBL.RelmatBand
        WT = IRSounderLBL.W0B0Table
        XF = IRSounderLBL._X_FAR

        # Two coupled Q lines: a populated qq entry gives nonzero off-diagonal W,
        # so VP_W amplitudes go complex (Re+Im branches) AND VP_Y Y is nonzero.
        # Small p + modest γ_air keep y≈O(5) so a real Gaussian core survives and
        # the x_far=0 "branch live" check has signal.
        line1 = RL(Int8(1), 667.00, Int16(20), Int8(0), 0.03, Float32(0.7), Float32(0.0),
                   300.0, 1.0, 1.0, 1.0)
        line2 = RL(Int8(1), 667.05, Int16(18), Int8(0), 0.03, Float32(0.7), Float32(0.0),
                   260.0, 1.0, 0.8, 1.0)
        band  = RB("TESTQ", Int8(1), Int8(1), Int8(1), 667.0, 667.05, [line1, line2])
        wt = WT(); wt.qq[(20, 18)] = (log(0.03), 0.5)   # one off-diagonal coupling

        T, p_atm, cutoff = 250.0, 0.1, 25.0
        g = wavenumber_grid(665.0, 669.0, 0.002)        # ±2 cm⁻¹ ≫ x_far window

        # VP_W evaluator (exercises Re + Im far-wing via complex amplitudes)
        modes = IRSounderLBL.band_modes(band, wt, T, p_atm)
        @test any(a -> imag(a) != 0.0, modes.amplitudes)            # coupling present
        σw_exact = IRSounderLBL.compute_vpw_band_xsec(g, modes; cutoff=cutoff, x_far=Inf)
        σw_optA  = IRSounderLBL.compute_vpw_band_xsec(g, modes; cutoff=cutoff, x_far=XF)
        σw_lor   = IRSounderLBL.compute_vpw_band_xsec(g, modes; cutoff=cutoff, x_far=0.0)
        pkw = maximum(abs, σw_exact)
        @test maximum(abs.(σw_optA .- σw_exact)) < 1e-5 * pkw        # lossless (matches Option-A gate)
        @test maximum(abs.(σw_lor  .- σw_exact)) > 1e-3 * pkw        # branch live

        # VP_Y dispersive kernel (purely Im[w] → gates the Im far-wing form)
        σy_exact = IRSounderLBL._lm_band_dispersive(g, band, wt, T, p_atm; cutoff=cutoff, x_far=Inf)
        σy_optA  = IRSounderLBL._lm_band_dispersive(g, band, wt, T, p_atm; cutoff=cutoff, x_far=XF)
        σy_lor   = IRSounderLBL._lm_band_dispersive(g, band, wt, T, p_atm; cutoff=cutoff, x_far=0.0)
        pky = maximum(abs, σy_exact)
        @test pky > 0                                                # nonzero dispersive signal
        @test maximum(abs.(σy_optA .- σy_exact)) < 1e-5 * pky        # lossless (matches Option-A gate)
        @test maximum(abs.(σy_lor  .- σy_exact)) > 1e-3 * pky        # branch live
    end

    # ── #4 band-strength cutoff (min_band_strength) ───────────────────────
    @testset "Line mixing — band-strength cutoff (min_band_strength)" begin
        # The #4 cutoff skips coupled bands whose integrated intensity
        # (_band_eff_strength) is below `min_band_strength`. Gate: a threshold
        # set between a strong and a weak band drops EXACTLY the weak band — the
        # dispersive result must equal computing with only the strong band, and
        # must differ from the no-cutoff (both-bands) result.
        RL = IRSounderLBL.RelmatLine
        RB = IRSounderLBL.RelmatBand
        WT = IRSounderLBL.W0B0Table
        RD = IRSounderLBL.HITRANRelmatData

        # Strong Q-band near 700; weak Q-band near 720 (DipoT 1e-3 ⇒ ~1e6× weaker).
        s1 = RL(Int8(1), 700.00, Int16(20), Int8(0), 0.03, Float32(0.7), Float32(0.0),
                300.0, 1.0, 1.0, 1.0)
        s2 = RL(Int8(1), 700.05, Int16(18), Int8(0), 0.03, Float32(0.7), Float32(0.0),
                260.0, 1.0, 0.8, 1.0)
        w1 = RL(Int8(1), 720.00, Int16(4),  Int8(0), 0.03, Float32(0.7), Float32(0.0),
                300.0, 1.0e-3, 1.0, 1.0e-3)
        w2 = RL(Int8(1), 720.05, Int16(2),  Int8(0), 0.03, Float32(0.7), Float32(0.0),
                260.0, 1.0e-3, 0.8, 1.0e-3)
        bStrong = RB("STRONG", Int8(1), Int8(1), Int8(1), 700.0, 700.05, [s1, s2])
        bWeak   = RB("WEAK",   Int8(1), Int8(1), Int8(1), 720.0, 720.05, [w1, w2])

        wt = WT()                       # shared (li,lf)=(1,1) coupling table
        wt.qq[(20, 18)] = (log(0.03), 0.5)
        wt.qq[(4, 2)]   = (log(0.03), 0.5)
        wtfit = Dict{NTuple{2,Int8}, typeof(wt)}((Int8(1), Int8(1)) => wt)

        relmat_both   = RD([bStrong, bWeak], wtfit)
        relmat_strong = RD([bStrong],        wtfit)

        sS = IRSounderLBL._band_eff_strength(bStrong)
        sW = IRSounderLBL._band_eff_strength(bWeak)
        @test sS > sW
        thr = sqrt(sS * sW)             # geometric mean ⇒ strictly between the two

        T, p_atm = 250.0, 0.5
        g = wavenumber_grid(695.0, 725.0, 0.01)

        σ_full   = IRSounderLBL.compute_lm_dispersive_correction(g, relmat_both,   T, p_atm; min_band_strength=0.0)
        σ_cut    = IRSounderLBL.compute_lm_dispersive_correction(g, relmat_both,   T, p_atm; min_band_strength=thr)
        σ_strong = IRSounderLBL.compute_lm_dispersive_correction(g, relmat_strong, T, p_atm; min_band_strength=0.0)

        # Cutoff drops exactly the weak band ⇒ identical to strong-only.
        @test σ_cut == σ_strong
        # ...and the weak band really did contribute, so the cutoff changed the result.
        @test maximum(abs.(σ_full .- σ_cut)) > 0.0
        # min_band_strength=0.0 is exact (no band dropped).
        @test IRSounderLBL.compute_lm_dispersive_correction(g, relmat_both, T, p_atm; min_band_strength=0.0) == σ_full

        # Guard the abundance-double-count fix: _band_eff_strength must NOT depend
        # on isotopologue (S-file DipoT/PopuT0 already include abundance). Same
        # lines under a different isot ⇒ identical effective strength.
        bWeak_iso2 = RB("WEAK2", Int8(1), Int8(1), Int8(2), 720.0, 720.05, [w1, w2])
        @test IRSounderLBL._band_eff_strength(bWeak_iso2) == sW
    end

    # ── species generalization (CH4 plumbing) ─────────────────────────────
    @testset "Line mixing — species generalization (CH4 plumbing)" begin
        RL = IRSounderLBL.RelmatLine
        RB = IRSounderLBL.RelmatBand
        WT = IRSounderLBL.W0B0Table
        RD = IRSounderLBL.HITRANRelmatData

        # Per-species mass/abundance lookups select the right molecule; CO2 unchanged.
        @test IRSounderLBL._lm_mass_amu(6, 1)  == 16.031300       # ¹²CH₄
        @test IRSounderLBL._lm_iso_abund(6, 1) == 0.988274
        @test IRSounderLBL._lm_mass_amu(2, 1)  == 43.98983        # CO2 unchanged
        @test IRSounderLBL._lm_mass_amu(99, 1) == 44.0            # unknown ⇒ fallback

        # Back-compat constructors default to CO2 (molecule 2 / species CO2).
        bco2 = RB("C", Int8(1), Int8(1), Int8(1), 700.0, 700.1, RL[])
        @test bco2.molecule == Int8(2)
        @test RD(RelmatBand[], Dict{NTuple{2,Int8}, WT}()).species == CO2

        # A CH4 ν₄ Q-branch band (molecule 6) routes Q(T) through CH4 TIPS and runs
        # the dispersive kernel end to end — finite, nonzero LM perturbation.
        l1 = RL(Int8(1), 1306.00, Int16(6), Int8(0), 0.05, Float32(0.75), Float32(0.0),
                220.0, 1.0, 1.0, 1.0)
        l2 = RL(Int8(1), 1306.05, Int16(5), Int8(0), 0.05, Float32(0.75), Float32(0.0),
                200.0, 1.0, 0.9, 1.0)
        bch4 = RB("CH4Q", Int8(1), Int8(1), Int8(1), 1306.0, 1306.05, [l1, l2], Int8(6))
        wt = WT(); wt.qq[(6, 5)] = (log(0.04), 0.5)
        relmat = RD([bch4], Dict((Int8(1), Int8(1)) => wt), CH4)

        g = wavenumber_grid(1304.0, 1308.0, 0.01)
        σ = IRSounderLBL.compute_lm_dispersive_correction(g, relmat, 250.0, 0.5)
        @test all(isfinite, σ)
        @test maximum(abs.(σ)) > 0.0

        # Dispatch gate keys on the relmat's species, not a hardcoded CO2.
        @test IRSounderLBL.VPYLineMixing(relmat).data.species == CH4
    end

    # ── JLD2 linelist cache ───────────────────────────────────────────────
    @testset "Linelist cache (JLD2)" begin
        # 67-char .par records with exact fixed-width columns the parser expects.
        mk = (mol, iso, ν, S) -> string(
            lpad(mol, 2), iso, lpad(string(ν), 12), lpad(string(S), 10),
            lpad("0.0", 10), lpad("0.05", 5), lpad("0.07", 5),
            lpad("0.0", 10), lpad("0.75", 4), lpad("0.0", 8))

        mktempdir() do dir
            par = joinpath(dir, "synthetic.par")
            open(par, "w") do io
                println(io, mk(2, 1, 700.0, 1.0e-21))
                println(io, mk(2, 1, 710.0, 2.0e-21))
                println(io, mk(2, 1, 720.0, 3.0e-21))
            end
            cachedir = joinpath(dir, "cache")

            # Isolate the cache via the env override so we never touch Scratch.
            withenv("IRSOUNDER_LINELIST_CACHE" => cachedir) do
                @test linelist_cache_dir() == cachedir

                # First load parses + writes a cache; second reads it back.
                ll1 = load_linelist(par)
                @test length(ll1) == 3
                @test count(f -> endswith(f, ".jld2"), readdir(cachedir)) == 1

                ll2 = load_linelist(par)
                @test ll2.lines == ll1.lines          # roundtrip is exact

                # Windowing is applied in memory, not baked into the cache.
                w = load_linelist(par; ν_min = 705.0, ν_max = 715.0)
                @test length(w) == 1
                @test w.lines[1].wavenumber ≈ 710.0

                # cache=false and rebuild=true agree with the cached result.
                @test load_linelist(par; cache = false).lines == ll1.lines
                @test load_linelist(par; rebuild = true).lines == ll1.lines

                # Editing the .par changes size/mtime -> a fresh cache key.
                sleep(0.01)
                open(par, "a") do io
                    println(io, mk(2, 1, 730.0, 4.0e-21))
                end
                @test length(load_linelist(par)) == 4
                @test count(f -> endswith(f, ".jld2"), readdir(cachedir)) == 2

                @test clear_linelist_cache() == 2
                @test count(f -> endswith(f, ".jld2"), readdir(cachedir)) == 0
            end
        end
    end

    # ── Jacobian Phase 0: state vector + finite-difference reference harness ──
    @testset "Jacobian — state vector layout & pack/unpack" begin
        spec = StateVectorSpec(4, [CO2, H2O];
                               include_temperature=true, include_tsfc=true,
                               include_emissivity=true, log_vmr=true)
        # Layout: 4 T + 4 CO2 + 4 H2O + T_sfc + ε = 14
        @test spec.n == 14
        @test length(spec) == 14
        @test spec.temp_range == 1:4
        @test spec.vmr_ranges[1] == (CO2 => 5:8)
        @test spec.vmr_ranges[2] == (H2O => 9:12)
        @test spec.tsfc_index == 13
        @test spec.emis_index == 14

        labels = state_labels(spec)
        @test length(labels) == 14
        @test labels[1] == "T[1]"
        @test labels[5] == "logVMR_CO₂[1]"
        @test labels[13] == "T_sfc"
        @test labels[14] == "emissivity"

        prof = AtmosphericProfile(
            [1000.0, 700.0, 400.0, 100.0],            # hPa
            [288.0, 270.0, 250.0, 230.0],             # K
            [0.0, 3.0, 7.0, 16.0],                    # km
            Dict(CO2 => fill(4.0e-4, 4), H2O => [1.0e-2, 5.0e-3, 1.0e-3, 1.0e-4]))

        x = pack_state(spec, prof; T_sfc=295.0, ε_sfc=0.98)
        @test x[spec.temp_range] == prof.temperature
        @test x[5:8] ≈ log.(fill(4.0e-4, 4))          # log-VMR storage
        @test x[13] == 295.0
        @test x[14] == 0.98

        # Round-trip: unpack reproduces the state-bearing fields exactly.
        p2, Ts2, ε2 = unpack_state(spec, x, prof)
        @test p2.temperature == prof.temperature
        @test p2.vmr[CO2] ≈ prof.vmr[CO2]
        @test p2.vmr[H2O] ≈ prof.vmr[H2O]
        @test p2.pressure == prof.pressure            # fixed field carried from base
        @test Ts2 == 295.0
        @test ε2 == 0.98

        # T_sfc not in state ⇒ follows (perturbed) T[1]; ε not in state ⇒ 1.0.
        spec2 = StateVectorSpec(4, GasSpecies[]; include_tsfc=false,
                                include_emissivity=false)
        @test spec2.n == 4
        x2 = pack_state(spec2, prof)
        x2[1] = 301.0
        _, Ts3, ε3 = unpack_state(spec2, x2, prof)
        @test Ts3 == 301.0
        @test ε3 == 1.0
    end

    @testset "Jacobian — finite-difference harness (synthetic CO₂ band)" begin
        # Synthetic, data-free: a couple of CO₂ lines in a narrow window, a tiny
        # profile, ILS/continuum off so the harness exercises only LBL + RTE.
        mk(ν0, S) = HITRANLine(Int8(2), Int8(1), ν0, S, 1.0,
                               Float32(0.08), Float32(0.10), 250.0,
                               Float32(0.75), Float32(0.0))
        ll = HITRANLinelist([mk(700.5, 3.0e-23), mk(702.0, 1.0e-23)])
        linelists = Dict(CO2 => ll)

        prof = AtmosphericProfile(
            [1000.0, 600.0, 200.0],
            [288.0, 255.0, 225.0],
            [0.0, 4.0, 12.0],
            Dict(CO2 => fill(4.0e-4, 3)))

        # Narrow 6 cm⁻¹ band at 0.5 cm⁻¹ sampling (13 channels).
        iasi = IASIInstrument(699.0, 705.0, 0.5, 13, 2.0, 0.5)
        fm = (iasi=iasi, apply_continuum=false, with_ils=false)

        spec = StateVectorSpec(3, [CO2]; include_temperature=true,
                               include_tsfc=true, include_emissivity=true)
        @test spec.n == 3 + 3 + 1 + 1          # T + CO2 + T_sfc + ε

        jac = finite_difference_jacobian(prof, linelists, spec;
                                         T_sfc=290.0, ε_sfc=0.98,
                                         observable=:bt, fm_kwargs=fm)

        @test size(jac.K) == (13, spec.n)
        @test all(isfinite, jac.K)
        @test length(jac.ν) == 13
        @test length(jac.y0) == 13

        # Identify the most transparent channel (warmest BT ≈ closest to surface).
        i_window = argmax(jac.y0)
        # Most opaque (coldest) channel sits on a line core.
        i_line   = argmin(jac.y0)

        # ∂BT/∂T_sfc in a window channel ≈ 1 (surface fully seen through thin air).
        dTsfc = column(jac, "T_sfc")
        @test 0.7 < dTsfc[i_window] < 1.05
        @test all(dTsfc .>= -1e-6)            # warming the surface never cools any channel

        # ∂BT/∂(log VMR_CO₂): adding absorber over a colder atmosphere cools the
        # line-core channel ⇒ the summed CO₂ column sensitivity there is negative.
        co2_block = jac.K[:, spec.vmr_ranges[1][2]]
        @test sum(co2_block[i_line, :]) < 0.0

        # Emissivity sensitivity is positive in the window (more surface emission).
        dε = column(jac, "emissivity")
        @test dε[i_window] > 0.0

        # Central vs forward differences agree to FD truncation order on T_sfc.
        jac_fwd = finite_difference_jacobian(prof, linelists, spec;
                                             T_sfc=290.0, ε_sfc=0.98,
                                             observable=:bt, method=:forward,
                                             fm_kwargs=fm)
        @test isapprox(column(jac_fwd, "T_sfc")[i_window], dTsfc[i_window];
                       rtol=1e-3, atol=1e-3)
    end

    # ── Jacobian Phase 1: analytic RTE Jacobian vs finite differences ────────
    @testset "Jacobian — source-correction derivatives" begin
        cim  = IRSounderLBL._cim_correction
        cimd = IRSounderLBL._cim_correction_deriv
        lit  = IRSounderLBL._lit_correction
        litd = IRSounderLBL._lit_correction_deriv
        h = 1e-6
        # Points either side of the series/closed-form branches (cim 0.06, lit
        # 1e-4) — deliberately NOT straddling a branch with the ±h step, where the
        # forward function's tiny series/closed-form mismatch would corrupt the FD.
        for s in (0.02, 0.05, 0.059, 0.07, 0.1, 0.5, 1.0, 3.0, 10.0)
            @test cimd(s) ≈ (cim(s + h) - cim(s - h)) / (2h) rtol=1e-5
            @test litd(s) ≈ (lit(s + h) - lit(s - h)) / (2h) rtol=1e-5
        end
    end

    @testset "Jacobian — analytic RTE Jacobian (vs FD, :cim & :toon)" begin
        g     = wavenumber_grid(700.0, 740.0, 5.0)              # 9 channels
        n_lay = 5
        T_lev = [300.0, 288.0, 272.0, 258.0, 244.0, 230.0]     # surface-first
        T_sfc = 305.0
        ε     = 0.97
        μ     = 0.85
        p_lev = [1000.0, 700.0, 450.0, 250.0, 100.0, 20.0]
        τ     = [0.2 + 0.15*k + 0.05*i for i in 1:g.n, k in 1:n_lay]  # cols differ

        for src in (:cim, :toon)
            Tave = src == :cim ?
                [IRSounderLBL.cg_temperature_mass(T_lev[k], T_lev[k+1], p_lev[k], p_lev[k+1])
                 for k in 1:n_lay] : nothing
            run(τ2, Tl2, Ts2, ε2) = schwarzschild_rte(g, τ2, Tl2, Ts2;
                μ=μ, ε_sfc=ε2, source_function=src,
                T_ave = src == :cim ?
                    [IRSounderLBL.cg_temperature_mass(Tl2[k], Tl2[k+1], p_lev[k], p_lev[k+1])
                     for k in 1:n_lay] : nothing)

            I, dτ, dTl, dTs, dε = schwarzschild_rte_jacobian(g, τ, T_lev, T_sfc;
                μ=μ, ε_sfc=ε, source_function=src, p_levels=p_lev)

            # Forward radiance matches the non-Jacobian solver.
            @test I ≈ run(τ, T_lev, T_sfc, ε) rtol=1e-12

            # dI/dτ (central FD per layer)
            hτ = 1e-6
            for m in 1:n_lay
                τp = copy(τ); τp[:, m] .+= hτ
                τm = copy(τ); τm[:, m] .-= hτ
                fd = (run(τp, T_lev, T_sfc, ε) .- run(τm, T_lev, T_sfc, ε)) ./ (2hτ)
                @test maximum(abs.(fd .- dτ[:, m])) < 1e-6
            end

            # dI/dT_lev (central FD per level)
            hT = 1e-3
            for j in 1:(n_lay + 1)
                Tp = copy(T_lev); Tp[j] += hT
                Tm = copy(T_lev); Tm[j] -= hT
                fd = (run(τ, Tp, T_sfc, ε) .- run(τ, Tm, T_sfc, ε)) ./ (2hT)
                @test maximum(abs.(fd .- dTl[:, j])) < 1e-7
            end

            # dI/dT_sfc and dI/dε
            fds = (run(τ, T_lev, T_sfc + 1e-3, ε) .- run(τ, T_lev, T_sfc - 1e-3, ε)) ./ 2e-3
            @test maximum(abs.(fds .- dTs)) < 1e-7
            fde = (run(τ, T_lev, T_sfc, ε + 1e-5) .- run(τ, T_lev, T_sfc, ε - 1e-5)) ./ 2e-5
            @test maximum(abs.(fde .- dε)) < 1e-7
        end

        # Isothermal Kirchhoff: dI/dτ ≡ 0 (adding opacity in an isothermal column
        # at the surface T cannot change TOA radiance).
        T_iso = fill(285.0, n_lay + 1)
        _, dτ0, _, _, _ = schwarzschild_rte_jacobian(g, τ, T_iso, 285.0;
            μ=μ, ε_sfc=1.0, source_function=:cim, p_levels=p_lev)
        @test maximum(abs.(dτ0)) < 1e-9

        # :cim without p_levels errors.
        @test_throws ErrorException schwarzschild_rte_jacobian(g, τ, T_lev, T_sfc;
            source_function=:cim)
    end

    # ── Jacobian Phase 2: analytic VMR (+ surface) Jacobian vs FD harness ─────
    @testset "Jacobian — CG column-VMR gradient & ∂BT/∂R" begin
        cg   = IRSounderLBL.cg_column_vmr
        grad = IRSounderLBL._cg_column_vmr_grad
        # Closed-form ∂(CG column VMR)/∂(level VMR) vs scalar central FD.
        for (v1, v2, p1, p2) in [(4.0e-4, 4.0e-4, 1000.0, 600.0),
                                 (1.0e-2, 3.0e-3, 1000.0, 600.0),
                                 (3.0e-3, 1.0e-2, 600.0, 200.0),
                                 (5.0e-4, 4.9e-4, 850.0, 700.0)]
            g1, g2 = grad(v1, v2, p1, p2)
            h1 = v1 * 1e-6; h2 = v2 * 1e-6
            @test g1 ≈ (cg(v1+h1, v2, p1, p2) - cg(v1-h1, v2, p1, p2)) / (2h1) rtol=1e-6
            @test g2 ≈ (cg(v1, v2+h2, p1, p2) - cg(v1, v2-h2, p1, p2)) / (2h2) rtol=1e-6
        end
        # Well-mixed limit reduces to the cg_temperature_mass weight, sums to 1.
        fr = IRSounderLBL._cg_mass_frac(1000.0, 600.0)
        g1, g2 = grad(4.0e-4, 4.0e-4, 1000.0, 600.0)
        @test g1 ≈ 1.0 - fr
        @test g2 ≈ fr
        @test g1 + g2 ≈ 1.0
        # Nonpositive VMR → forward returns ½(v1+v2) → gradient (0.5, 0.5).
        @test all(grad(0.0, 4.0e-4, 1000.0, 600.0) .≈ (0.5, 0.5))
        # ∂BT/∂R vs FD of the inverse Planck function.
        for (ν, T) in [(700.0, 250.0), (2300.0, 290.0)]
            R = planck_radiance(ν, T); h = R * 1e-6
            @test IRSounderLBL._dBT_dR(ν, R) ≈
                (brightness_temperature(ν, R+h) - brightness_temperature(ν, R-h)) / (2h) rtol=1e-6
        end
    end

    @testset "Jacobian — analytic VMR Jacobian (vs FD harness)" begin
        mk(ν0, S) = HITRANLine(Int8(2), Int8(1), ν0, S, 1.0,
                               Float32(0.08), Float32(0.10), 250.0,
                               Float32(0.75), Float32(0.0))
        ll = HITRANLinelist([mk(700.5, 3.0e-23), mk(702.0, 1.0e-23)])
        linelists = Dict(CO2 => ll)
        iasi = IASIInstrument(699.0, 705.0, 0.5, 13, 2.0, 0.5)

        build(nlev) = let p = collect(range(1000.0, 200.0; length=nlev))
            T = 288.0 .+ (225.0 - 288.0) .* (1000.0 .- p) ./ 800.0
            z = (1000.0 .- p) ./ 66.0
            AtmosphericProfile(p, T, z, Dict(CO2 => fill(4.0e-4, nlev)))
        end
        # VMR-block max |Δ| between analytic and FD Jacobians at a given layering.
        function vmr_block_diff(nlev; vmr_coupling=true)
            prof = build(nlev)
            spec = StateVectorSpec(nlev, [CO2]; include_temperature=false,
                                   include_tsfc=true, include_emissivity=true)
            fm = (iasi=iasi, apply_continuum=false, with_ils=true)
            fd = finite_difference_jacobian(prof, linelists, spec;
                                            T_sfc=290.0, ε_sfc=0.98,
                                            observable=:bt, fm_kwargs=fm)
            an = analytic_jacobian(prof, linelists, spec; iasi=iasi,
                                   T_sfc=290.0, ε_sfc=0.98, observable=:bt,
                                   apply_continuum=false, with_ils=true,
                                   vmr_coupling=vmr_coupling)
            co2 = spec.vmr_ranges[1][2]
            return (fd=fd, an=an, spec=spec,
                    rel = maximum(abs.(an.K[:, co2] .- fd.K[:, co2])) /
                          (maximum(abs.(fd.K[:, co2])) + 1e-30))
        end

        r6  = vmr_block_diff(6)                          # coupling ON (default)
        r11 = vmr_block_diff(11)

        # Radiance/BT reproduced to round-off (analytic forward rebuild ≡ FM).
        @test maximum(abs.(r6.an.y0 .- r6.fd.y0)) < 1e-9

        # Exact columns: T_sfc and ε have no τ-coupling, match FD to FD precision.
        @test maximum(abs.(r6.an.K[:, r6.spec.tsfc_index] .-
                           r6.fd.K[:, r6.spec.tsfc_index])) < 1e-4
        @test maximum(abs.(r6.an.K[:, r6.spec.emis_index] .-
                           r6.fd.K[:, r6.spec.emis_index])) < 1e-4

        # Phase 2b — full VMR coupling: matches FD to FD precision, like T columns.
        @test r6.rel  < 1e-5
        @test r11.rel < 1e-5

        # Phase 2 — dominant term only: ~few-% residual that is the deferred §2.1
        # coupling, scaling O(Δz) (shrinks with finer layering — physics, not a bug).
        off6  = vmr_block_diff(6;  vmr_coupling=false)
        off11 = vmr_block_diff(11; vmr_coupling=false)
        @test off6.rel  < 0.06
        @test off11.rel < off6.rel
        @test off6.rel  > 100 * r6.rel        # coupling demonstrably tightens it

        # VMR sensitivity sign: adding CO₂ over a colder atmosphere cools the
        # band, so the summed column response is negative on opaque channels.
        i_line = argmin(r6.an.y0)
        co2blk = r6.an.K[:, r6.spec.vmr_ranges[1][2]]
        @test sum(co2blk[i_line, :]) < 0.0
    end

    # ── Jacobian Phase 3: analytic temperature Jacobian (∂σ/∂T) vs FD ─────────
    @testset "Jacobian — ∂σ/∂T cross-section derivative (vs FD)" begin
        mk(ν0, S, E) = HITRANLine(Int8(2), Int8(1), ν0, S, 1.0,
                                  Float32(0.07), Float32(0.08), E,
                                  Float32(0.75), Float32(-0.003))
        ll = HITRANLinelist([mk(700.3, 2.0e-21, 250.0), mk(701.4, 8.0e-22, 600.0),
                             mk(702.6, 1.5e-21, 120.0)])
        g = wavenumber_grid(698.0, 705.0, 0.002)
        p_atm = 0.5
        for T in (220.4, 260.3, 295.6)      # mid-1K-cell (avoid TIPS staircase straddle)
            σ, dσ = compute_voigt_cross_sections_dT(g, ll, T, p_atm)
            σ_fwd = compute_voigt_cross_sections(g, ll, T, p_atm)
            @test maximum(abs.(σ .- σ_fwd)) < 1e-30          # σ reproduces forward
            h  = 0.05                                        # stays within the 1 K cell
            fd = (compute_voigt_cross_sections(g, ll, T+h, p_atm) .-
                  compute_voigt_cross_sections(g, ll, T-h, p_atm)) ./ (2h)
            nz = findall(>(maximum(σ) * 1e-6), σ)
            @test maximum(abs.(dσ[nz] .- fd[nz])) /
                  (maximum(abs.(fd[nz])) + 1e-300) < 1e-5
        end
        # Component derivatives vs FD (mid-cell T).
        line = ll.lines[1]; T = 260.3; h = 0.02
        S, dS = IRSounderLBL.temperature_scaled_intensity_deriv(line, T)
        fdS = (IRSounderLBL.temperature_scaled_intensity(line, T+h) -
               IRSounderLBL.temperature_scaled_intensity(line, T-h)) / (2h)
        @test dS ≈ fdS rtol=1e-4
        gl, gd, dgl, dgd = IRSounderLBL.pressure_broadened_width_deriv(line, 0.5, T)
        glp, gdp = IRSounderLBL.pressure_broadened_width(line, 0.5, T+h)
        glm, gdm = IRSounderLBL.pressure_broadened_width(line, 0.5, T-h)
        @test dgl ≈ (glp - glm) / (2h) rtol=1e-6
        @test dgd ≈ (gdp - gdm) / (2h) rtol=1e-6
    end

    # ── Phase 2b: ∂σ/∂p and ∂σ/∂vmr_self (VMR-coupling atoms) vs FD ───────────
    @testset "Jacobian — ∂σ/∂p & ∂σ/∂vmr_self (vs FD)" begin
        mkC(ν0, S, E) = HITRANLine(Int8(2), Int8(1), ν0, S, 1.0,
                                   Float32(0.07), Float32(0.08), E, Float32(0.75), Float32(-0.006))
        mkW(ν0, S, E) = HITRANLine(Int8(1), Int8(1), ν0, S, 1.0,   # H2O: self-broadening on
                                   Float32(0.09), Float32(0.45), E, Float32(0.70), Float32(0.005))
        g = wavenumber_grid(698.0, 705.0, 0.002)
        relnz(σ, a, fd) = let nz = findall(>(maximum(σ)*1e-6), σ)
            maximum(abs.(a[nz] .- fd[nz])) / (maximum(abs.(fd[nz])) + 1e-300)
        end
        # CO₂ (no self): ∂σ/∂p; H₂O: ∂σ/∂p and ∂σ/∂vmr_self.
        for (ll, T, p, vs) in ((HITRANLinelist([mkC(700.3, 2.0e-21, 250.0), mkC(701.4, 8.0e-22, 600.0)]), 260.0, 0.5, 0.0),
                               (HITRANLinelist([mkW(700.6, 3.0e-21, 200.0), mkW(702.3, 1.2e-21, 450.0)]), 285.0, 0.9, 0.03))
            gr = compute_voigt_cross_sections_grad(g, ll, T, p; vmr_self=vs)
            @test maximum(abs.(gr.σ .- compute_voigt_cross_sections(g, ll, T, p; vmr_self=vs))) < 1e-30
            hp = 1e-4
            fdp = (compute_voigt_cross_sections(g, ll, T, p+hp; vmr_self=vs) .-
                   compute_voigt_cross_sections(g, ll, T, p-hp; vmr_self=vs)) ./ (2hp)
            @test relnz(gr.σ, gr.dp, fdp) < 1e-5
            if vs > 0
                hv = 1e-5
                fdv = (compute_voigt_cross_sections(g, ll, T, p; vmr_self=vs+hv) .-
                       compute_voigt_cross_sections(g, ll, T, p; vmr_self=vs-hv)) ./ (2hv)
                @test relnz(gr.σ, gr.dself, fdv) < 1e-5
            end
        end
    end

    @testset "Jacobian — analytic temperature Jacobian (vs FD harness)" begin
        mk(ν0, S, E) = HITRANLine(Int8(2), Int8(1), ν0, S, 1.0,
                                  Float32(0.07), Float32(0.08), E,
                                  Float32(0.75), Float32(-0.003))
        ll = HITRANLinelist([mk(700.5, 2.0e-21, 250.0), mk(702.0, 8.0e-22, 600.0)])
        linelists = Dict(CO2 => ll)
        iasi = IASIInstrument(699.0, 705.0, 0.5, 13, 2.0, 0.5)
        p = collect(range(1000.0, 200.0; length=6))
        T = 288.0 .+ (225.0 - 288.0) .* (1000.0 .- p) ./ 800.0
        z = (1000.0 .- p) ./ 66.0
        prof = AtmosphericProfile(p, T, z, Dict(CO2 => fill(4.0e-4, 6)))

        spec = StateVectorSpec(6, [CO2]; include_temperature=true,
                               include_tsfc=true, include_emissivity=true)
        fm = (iasi=iasi, apply_continuum=false, with_ils=true)
        # Small in-cell T steps so the FD doesn't straddle the 1 K TIPS quantization.
        steps = default_fd_steps(spec; δT=0.1, δlogvmr=1e-3, δtsfc=0.1, δε=1e-3)
        fd = finite_difference_jacobian(prof, linelists, spec; T_sfc=290.0, ε_sfc=0.98,
                                        observable=:bt, steps=steps, fm_kwargs=fm)
        an = analytic_jacobian(prof, linelists, spec; iasi=iasi, T_sfc=290.0, ε_sfc=0.98,
                               observable=:bt, apply_continuum=false, with_ils=true)

        @test size(an.K) == size(fd.K)
        @test maximum(abs.(an.y0 .- fd.y0)) < 1e-9

        tr = spec.temp_range
        tblk_rel = maximum(abs.(an.K[:, tr] .- fd.K[:, tr])) /
                   (maximum(abs.(fd.K[:, tr])) + 1e-30)
        @test tblk_rel < 1e-3          # measured ~3e-6; bound leaves staircase headroom
        # Surface columns stay exact.
        @test maximum(abs.(an.K[:, spec.tsfc_index] .- fd.K[:, spec.tsfc_index])) < 1e-4
        @test maximum(abs.(an.K[:, spec.emis_index] .- fd.K[:, spec.emis_index])) < 1e-4
        # Warming the near-surface level warms the band-centre channel.
        i_line = argmin(an.y0)
        @test an.K[i_line, spec.temp_range[1]] > 0.0
    end

    # ── Phase 2c: continuum/CIA derivatives in the VMR & temperature columns ──
    @testset "Jacobian — continuum coupling (apply_continuum=true) vs FD" begin
        iasi = IASIInstrument(699.0, 705.0, 0.5, 13, 2.0, 0.5)
        nlev = 6
        p = collect(range(1000.0, 200.0; length=nlev))
        T = 288.0 .+ (225.0 - 288.0) .* (1000.0 .- p) ./ 800.0
        z = (1000.0 .- p) ./ 66.0
        mkW(ν0, S, E) = HITRANLine(Int8(1), Int8(1), ν0, S, 1.0,
                                   Float32(0.09), Float32(0.45), E, Float32(0.70), Float32(0.005))
        mkC(ν0, S, E) = HITRANLine(Int8(2), Int8(1), ν0, S, 1.0,
                                   Float32(0.07), Float32(0.08), E, Float32(0.75), Float32(-0.006))

        function check(sp, ll, vmr, conts)
            prof = AtmosphericProfile(p, T, z, vmr)
            spec = StateVectorSpec(nlev, [sp]; include_temperature=true,
                                   include_tsfc=true, include_emissivity=true)
            fm = (iasi=iasi, apply_continuum=true, continua=conts, with_ils=true)
            fd = finite_difference_jacobian(prof, ll, spec; T_sfc=290.0, ε_sfc=0.98,
                    observable=:bt,
                    steps=default_fd_steps(spec; δT=0.1, δtsfc=0.1, δlogvmr=1e-3, δε=1e-3),
                    fm_kwargs=fm)
            an_on = analytic_jacobian(prof, ll, spec; iasi=iasi, T_sfc=290.0, ε_sfc=0.98,
                        observable=:bt, apply_continuum=true, continua=conts, with_ils=true)
            # vmr_coupling=false drops the continuum VMR derivative too → larger residual.
            an_off = analytic_jacobian(prof, ll, spec; iasi=iasi, T_sfc=290.0, ε_sfc=0.98,
                        observable=:bt, apply_continuum=true, continua=conts, with_ils=true,
                        vmr_coupling=false)
            vcol = spec.vmr_ranges[1][2]; tr = spec.temp_range
            rel(an, c) = maximum(abs.(an.K[:,c] .- fd.K[:,c])) / (maximum(abs.(fd.K[:,c])) + 1e-30)
            @test maximum(abs.(an_on.y0 .- fd.y0)) < 1e-9
            @test rel(an_on, vcol) < 1e-5             # VMR column FD-exact with continuum
            @test rel(an_on, tr)   < 1e-5             # T column FD-exact with continuum
            @test maximum(abs.(an_on.K[:,spec.tsfc_index] .- fd.K[:,spec.tsfc_index])) < 1e-4
            @test maximum(abs.(an_on.K[:,spec.emis_index] .- fd.K[:,spec.emis_index])) < 1e-4
            @test rel(an_off, vcol) > 10 * rel(an_on, vcol)   # continuum VMR term matters
        end

        h2o = [0.01 * exp(-3.0*(1000.0-pk)/800.0) for pk in p]
        check(H2O, Dict(H2O => HITRANLinelist([mkW(700.6,3.0e-21,200.0), mkW(702.3,1.2e-21,450.0)])),
              Dict(H2O=>h2o), (:h2o,))
        check(CO2, Dict(CO2 => HITRANLinelist([mkC(700.5,2.0e-21,250.0), mkC(702.0,8.0e-22,600.0)])),
              Dict(CO2=>fill(4.0e-4,nlev)), (:co2,))
    end

    # ── Jacobian Phase 6.4: line-mixing-aware ∂σ/∂{T,p} (VP_Y & VP_W) vs FD ──
    @testset "Jacobian — line mixing (VP_Y & VP_W) vs FD harness" begin
        RL = IRSounderLBL.RelmatLine; RB = IRSounderLBL.RelmatBand
        WT = IRSounderLBL.W0B0Table;  RD = IRSounderLBL.HITRANRelmatData

        # Coupled CO₂ Q-branch near 700 cm⁻¹. DipoT/PopuT0 are scaled so the S-file
        # intensity S0 = DipoT²·PopuT0·ν·stim ≈ 2e-24 matches the Voigt baseline lines
        # below — the LM term is then a true perturbation (~Y·p of the baseline), not a
        # term that swamps the baseline and saturates the column (which would make the
        # comparison degenerate rather than a real test of the derivative).
        dipo = 1.7e-13
        l1 = RL(Int8(1), 700.40, Int16(20), Int8(0), 0.09, Float32(0.75), Float32(-0.004), 250.0, dipo, 0.10, dipo)
        l2 = RL(Int8(1), 700.55, Int16(18), Int8(0), 0.09, Float32(0.75), Float32(-0.004), 240.0, dipo, 0.09, dipo)
        l3 = RL(Int8(1), 701.30, Int16(16), Int8(0), 0.085, Float32(0.75), Float32(-0.004), 300.0, 0.9dipo, 0.08, 0.9dipo)
        band = RB("CO2Q", Int8(1), Int8(1), Int8(1), 700.4, 701.3, [l1, l2, l3])
        wt = WT()
        wt.qq[(20,18)] = (log(0.035), 0.5); wt.qq[(20,16)] = (log(0.025), 0.5); wt.qq[(18,16)] = (log(0.030), 0.5)
        relmat = RD([band], Dict{NTuple{2,Int8}, typeof(wt)}((Int8(1), Int8(1)) => wt))

        iasi = IASIInstrument(699.0, 703.0, 0.5, 9, 2.0, 0.5)
        nlev = 6
        p = collect(range(1000.0, 200.0; length=nlev))
        T = 288.0 .+ (225.0 - 288.0) .* (1000.0 .- p) ./ 800.0
        z = (1000.0 .- p) ./ 66.0
        mkC(ν0, S, E) = HITRANLine(Int8(2), Int8(1), ν0, S, 1.0,
                                   Float32(0.09), Float32(0.08), E, Float32(0.75), Float32(-0.004))
        # Weak baseline (S~1e-24) → moderately thick, unsaturated band.
        ll = Dict(CO2 => HITRANLinelist([mkC(700.40,2.0e-24,250.0), mkC(700.55,1.8e-24,240.0),
                                         mkC(701.30,1.4e-24,300.0), mkC(700.95,9.0e-25,500.0)]))
        prof = AtmosphericProfile(p, T, z, Dict(CO2 => fill(4.0e-4, nlev)))
        spec = StateVectorSpec(nlev, [CO2]; include_temperature=true,
                               include_tsfc=true, include_emissivity=true)

        function check_lm(lm)
            fm = (iasi=iasi, apply_continuum=false, with_ils=true, line_mixing=lm)
            fd = finite_difference_jacobian(prof, ll, spec; T_sfc=290.0, ε_sfc=0.98,
                    observable=:bt,
                    steps=default_fd_steps(spec; δT=0.1, δtsfc=0.1, δlogvmr=1e-3, δε=1e-3),
                    fm_kwargs=fm)
            an = analytic_jacobian(prof, ll, spec; iasi=iasi, T_sfc=290.0, ε_sfc=0.98,
                    observable=:bt, apply_continuum=false, with_ils=true, line_mixing=lm)
            vcol = spec.vmr_ranges[1][2]; tr = spec.temp_range
            rel(c) = maximum(abs.(an.K[:,c] .- fd.K[:,c])) / (maximum(abs.(fd.K[:,c])) + 1e-30)
            @test maximum(abs.(an.y0 .- fd.y0)) < 1e-9
            @test rel(vcol) < 1e-5      # VMR column FD-exact with LM perturbation in ∂σ/∂{p}
            @test rel(tr)   < 5e-5      # T column FD-exact (∂σ/∂T incl. LM perturbation)
            @test maximum(abs.(an.K[:,spec.tsfc_index] .- fd.K[:,spec.tsfc_index])) < 1e-4
            @test maximum(abs.(an.K[:,spec.emis_index] .- fd.K[:,spec.emis_index])) < 1e-4
        end

        check_lm(VPYLineMixing(relmat))                                  # first-order dispersive
        check_lm(VPWLineMixing(relmat; whitelist=Set(["CO2Q"])))         # full-matrix eigendecomp
    end

    # ── ColumnScale reduced parameterization: FD-exact + projection identity ──
    @testset "ColumnScale reduced VMR parameterization" begin
        iasi = IASIInstrument(699.0, 703.0, 0.5, 9, 2.0, 0.5)
        nlev = 6
        p = collect(range(1000.0, 200.0; length=nlev))
        T = 288.0 .+ (225.0 - 288.0) .* (1000.0 .- p) ./ 800.0
        z = (1000.0 .- p) ./ 66.0
        mkC(ν0, S, E) = HITRANLine(Int8(2), Int8(1), ν0, S, 1.0,
                                   Float32(0.09), Float32(0.08), E, Float32(0.75), Float32(-0.004))
        ll = Dict(CO2 => HITRANLinelist([mkC(700.40, 2.0e-24, 250.0), mkC(701.30, 1.4e-24, 300.0)]))
        prof = AtmosphericProfile(p, T, z, Dict(CO2 => fill(4.0e-4, nlev)))

        specF = StateVectorSpec(nlev, [CO2];
                    include_temperature=false, include_tsfc=false, include_emissivity=false)
        specC = StateVectorSpec(nlev, [ColumnScale(CO2)];
                    include_temperature=false, include_tsfc=false, include_emissivity=false)

        # Layout: one param, basis present (vs identity for the full profile).
        @test specC.n == 1
        @test length(specF.vmr_ranges[1].second) == nlev
        @test state_labels(specC) == ["logVMRscale_$(SPECIES_NAME[CO2])"]
        @test specC.vmr_blocks[1].basis !== nothing && specF.vmr_blocks[1].basis === nothing

        # pack/unpack: θ=0 ⇒ the reference shape; θ ⇒ uniform multiplicative scale.
        @test pack_state(specC, prof) == [0.0]
        pr0, _, _ = unpack_state(specC, [0.0], prof)
        @test pr0.vmr[CO2] ≈ prof.vmr[CO2]
        prS, _, _ = unpack_state(specC, [log(1.1)], prof)
        @test prS.vmr[CO2] ≈ 1.1 .* prof.vmr[CO2]

        fmkw = (iasi=iasi, apply_continuum=false, with_ils=true)
        anF = analytic_jacobian(prof, ll, specF; iasi=iasi, observable=:bt,
                                apply_continuum=false, with_ils=true)
        anC = analytic_jacobian(prof, ll, specC; iasi=iasi, observable=:bt,
                                apply_continuum=false, with_ils=true)

        # Projection identity: a uniform column scale is the sum of the per-level
        # log-VMR columns (ILS linearity ⇒ project-then-convolve == convolve-then-sum).
        colsum = vec(sum(anF.K[:, specF.vmr_ranges[1].second]; dims=2))
        @test size(anC.K, 2) == 1
        @test maximum(abs.(anC.K[:, 1] .- colsum)) / (maximum(abs.(colsum)) + 1e-30) < 1e-10

        # FD-exact against the reduced state.
        fdC = finite_difference_jacobian(prof, ll, specC; observable=:bt,
                  steps=default_fd_steps(specC; δlogvmr=1e-3), fm_kwargs=fmkw)
        @test maximum(abs.(anC.y0 .- fdC.y0)) < 1e-9
        @test maximum(abs.(anC.K[:, 1] .- fdC.K[:, 1])) / (maximum(abs.(fdC.K[:, 1])) + 1e-30) < 1e-5

        # Sa reduced block: diagonal σ_col² (independent, no correlation length).
        Sa = build_sa(specC, prof; σ_col=0.2)
        @test size(Sa) == (1, 1) && isapprox(Sa[1, 1], 0.04)

        # Mixed spec: full-profile + column in one state vector, ranges contiguous.
        specM = StateVectorSpec(nlev, [H2O, ColumnScale(CO2)];
                    include_temperature=false, include_tsfc=false, include_emissivity=false)
        @test specM.n == nlev + 1
        @test specM.vmr_ranges[1].second == 1:nlev && specM.vmr_ranges[2].second == (nlev+1):(nlev+1)
    end

    # ── PartialColumns ("bulk layers") + dfs_partition ────────────────────────
    @testset "PartialColumns reduced VMR parameterization" begin
        iasi = IASIInstrument(699.0, 703.0, 0.5, 9, 2.0, 0.5)
        nlev = 6
        p = collect(range(1000.0, 200.0; length=nlev))
        T = 288.0 .+ (225.0 - 288.0) .* (1000.0 .- p) ./ 800.0
        z = (1000.0 .- p) ./ 66.0
        mkC(ν0, S, E) = HITRANLine(Int8(2), Int8(1), ν0, S, 1.0,
                                   Float32(0.09), Float32(0.08), E, Float32(0.75), Float32(-0.004))
        ll = Dict(CO2 => HITRANLinelist([mkC(700.40, 2.0e-24, 250.0), mkC(701.30, 1.4e-24, 300.0)]))
        prof = AtmosphericProfile(p, T, z, Dict(CO2 => fill(4.0e-4, nlev)))

        # ── basis builders: partition of unity, correct block count ──
        Bbox = partial_column_basis(p; n_blocks=3, taper=:boxcar)
        Bten = partial_column_basis(p; n_blocks=3, taper=:tent)
        @test size(Bbox) == (nlev, 3) && size(Bten) == (nlev, 3)
        @test all(≈(1.0), vec(sum(Bbox; dims=2)))          # partition of unity
        @test all(≈(1.0), vec(sum(Bten; dims=2)))
        @test all(x -> x == 0.0 || x == 1.0, Bbox)          # boxcar ∈ {0,1}
        # edges_hPa maps pressure boundaries → contiguous blocks
        Bed = partial_column_basis(p; edges_hPa=[500.0, 300.0])
        @test size(Bed, 2) == 3 && all(≈(1.0), vec(sum(Bed; dims=2)))
        @test_throws ErrorException partial_column_basis(p; n_blocks=2, edges_hPa=[500.0])
        @test_throws ErrorException partial_column_basis(p; n_blocks=nlev + 1)

        # ── dfs_partition: cut each time ~target DOF accrues ──
        @test dfs_partition([0.9, 0.4, 0.5, 0.3, 0.7, 0.2]; target_dfs=1.0) == [1:2, 3:5, 6:6]
        @test dfs_partition([0.1, 0.1, 0.1]; target_dfs=1.0) == [1:3]        # < 1 DOF ⇒ one block
        @test dfs_partition(fill(1.0, 4); target_dfs=1.0) == [1:1, 2:2, 3:3, 4:4]
        # from a DFS partition → basis covering all levels
        Bdfs = partial_column_basis(nlev, dfs_partition([0.9,0.4,0.5,0.3,0.7,0.2]))
        @test size(Bdfs, 2) == 3 && all(≈(1.0), vec(sum(Bdfs; dims=2)))

        specF = StateVectorSpec(nlev, [CO2];
                    include_temperature=false, include_tsfc=false, include_emissivity=false)
        specP = StateVectorSpec(nlev, [PartialColumns(CO2, Bbox)];
                    include_temperature=false, include_tsfc=false, include_emissivity=false)
        specT = StateVectorSpec(nlev, [PartialColumns(CO2, Bten)];
                    include_temperature=false, include_tsfc=false, include_emissivity=false)
        @test specP.n == 3
        @test vmr_range(specP, CO2) == 1:3
        @test_throws ErrorException vmr_range(specP, H2O)

        anF = analytic_jacobian(prof, ll, specF; iasi=iasi, observable=:bt,
                                apply_continuum=false, with_ils=true)
        anP = analytic_jacobian(prof, ll, specP; iasi=iasi, observable=:bt,
                                apply_continuum=false, with_ils=true)

        # boxcar projection identity: block-m column = sum of that block's level columns
        for (m, blk) in enumerate((1:2, 3:4, 5:6))
            cs = vec(sum(anF.K[:, blk]; dims=2))
            @test maximum(abs.(anP.K[:, m] .- cs)) / (maximum(abs.(cs)) + 1e-30) < 1e-10
        end

        # FD-exact for the tent (overlapping) basis across all block columns
        fmkw = (iasi=iasi, apply_continuum=false, with_ils=true)
        anT = analytic_jacobian(prof, ll, specT; iasi=iasi, observable=:bt,
                                apply_continuum=false, with_ils=true)
        fdT = finite_difference_jacobian(prof, ll, specT; observable=:bt,
                  steps=default_fd_steps(specT; δlogvmr=1e-3), fm_kwargs=fmkw)
        @test maximum(abs.(anT.K .- fdT.K)) / (maximum(abs.(fdT.K)) + 1e-30) < 1e-5

        # unpack: a single block scaled by θ scales exactly those levels
        θ = zeros(3); θ[2] = log(1.2)
        prS, _, _ = unpack_state(specP, θ, prof)
        exp_vmr = copy(prof.vmr[CO2]); exp_vmr[3:4] .*= 1.2
        @test prS.vmr[CO2] ≈ exp_vmr

        # Sa: N-block diagonal at σ_col²
        Sa = build_sa(specP, prof; σ_col=0.3)
        @test size(Sa) == (3, 3) && all(i -> isapprox(Sa[i, i], 0.09), 1:3)
        @test all(==(0.0), Sa - Diagonal(diag(Sa)))       # independent blocks
    end

    # ── Jacobian Phase 5: optimal-estimation retrieval (synthetic closed loop) ──
    # ── Apodized measurement covariance (IASI L1C, thesis §3.6) ───────────
    @testset "Measurement covariance — apodized Se (IASI L1C)" begin
        ν = collect(645.0:0.25:650.0)                    # contiguous IASI channels
        Se = apodized_measurement_covariance(ν, 0.2)     # σ = 0.2, IASI defaults
        @test issymmetric(Se) && isposdef(Se)
        @test all(d -> isapprox(d, 0.2^2), diag(Se))     # diagonal = σ²
        # inter-channel correlations match the Gaussian-apodization autocorrelation
        σ2 = 0.2^2
        @test isapprox(Se[1,2]/σ2, 0.705; atol=0.02)     # lag 1 ≈ 0.70
        @test isapprox(Se[1,3]/σ2, 0.250; atol=0.02)     # lag 2 ≈ 0.25
        @test isapprox(Se[1,4]/σ2, 0.044; atol=0.01)     # lag 3 ≈ 0.04
        @test Se[1,5]/σ2 < 0.006                          # lag 4 ≈ 0.4% (thesis: >3 ⇒ <0.4%)
        @test Se[1,6] == 0.0                              # lag 5 > max_lag ⇒ 0
        # sparse channel selection (≥ max_lag apart) ⇒ effectively diagonal
        Ssp = apodized_measurement_covariance([645.0, 647.0, 649.0], 0.2)
        @test Ssp[1,2] == 0.0 && Ssp[1,3] == 0.0
        # per-channel σ vector sets the diagonal; fwhm=0 ⇒ purely diagonal
        σv = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
        Sv = apodized_measurement_covariance(collect(645.0:0.25:646.5), σv)
        @test all(i -> isapprox(Sv[i,i], σv[i]^2), 1:7)
        Sd = apodized_measurement_covariance(ν, 0.2; fwhm_gauss=0.0)
        @test Sd[1,2] == 0.0 && all(d -> isapprox(d, 0.04), diag(Sd))
    end

    # ── Scene-specific NEΔT (thesis Eq. 2.3) ──────────────────────────────
    @testset "Scene NEΔT — Eq. 2.3" begin
        # at the reference temperature the conversion is the identity
        @test isapprox(scene_nedt([720.0], [280.0]; nedt_280K=0.25)[1], 0.25; atol=1e-12)
        # cold scene ⇒ larger BT noise; warm ⇒ smaller; strictly monotone in Tb
        Tb = [215.0, 240.0, 270.0, 295.0]
        σ  = scene_nedt(fill(720.0, 4), Tb; nedt_280K=0.25)
        @test issorted(σ; rev=true)                       # colder → noisier
        @test σ[1] > 0.4 && σ[end] < 0.25                 # ~0.47 K cold, < ref warm
        # explicit ratio form: NEΔTₛ = NEΔT_ref · dB_dT(ν,Tref)/dB_dT(ν,Tb)
        ν0 = 700.0; Tb0 = 230.0
        @test isapprox(scene_nedt([ν0],[Tb0]; nedt_280K=0.3)[1],
                       0.3*dB_dT(ν0,280.0)/dB_dT(ν0,Tb0); rtol=1e-12)
        # per-channel NEΔT_ref vector + vector-driven convenience covariance
        νv = collect(660.0:0.25:661.0); Tbv = fill(230.0, length(νv))
        Se = scene_measurement_covariance(νv, Tbv; nedt_280K=0.25)
        @test issymmetric(Se) && isposdef(Se)
        @test isapprox(sqrt(Se[1,1]), scene_nedt(νv, Tbv; nedt_280K=0.25)[1]; rtol=1e-12)
    end

    @testset "A-priori covariance — build_sa (vertical correlation)" begin
        nlev = 8
        p = collect(range(1000.0, 100.0; length=nlev))
        T = 288.0 .+ (220.0 - 288.0) .* (1000.0 .- p) ./ 900.0
        z = (1000.0 .- p) ./ 66.0
        base = AtmosphericProfile(p, T, z, Dict(CO2 => fill(4.0e-4, nlev), H2O => fill(1e-3, nlev)))
        spec = StateVectorSpec(nlev, [CO2, H2O]; include_temperature=true,
                               include_tsfc=true, include_emissivity=true)

        Sa = build_sa(spec, base; σ_T=2.0, σ_vmr=0.5, L_T=1.0, L_vmr=1.5,
                      σ_tsfc=3.0, σ_emis=0.02)
        @test size(Sa) == (spec.n, spec.n)
        @test issymmetric(Sa) && isposdef(Sa)

        # diagonals = σ² per block (c(0)=1); scalars set exactly.
        @test all(i -> isapprox(Sa[i,i], 2.0^2), spec.temp_range)
        for (_, r) in spec.vmr_ranges
            @test all(i -> isapprox(Sa[i,i], 0.5^2), r)
        end
        @test isapprox(Sa[spec.tsfc_index, spec.tsfc_index], 9.0)
        @test isapprox(Sa[spec.emis_index, spec.emis_index], 0.02^2)

        # cross-field blocks are zero (T vs CO₂, CO₂ vs H₂O, profile vs scalars).
        rT  = spec.temp_range
        rC  = last(spec.vmr_ranges[1])
        rH  = last(spec.vmr_ranges[2])
        @test all(==(0.0), Sa[rT, rC]) && all(==(0.0), Sa[rC, rH])
        @test all(==(0.0), Sa[rT, spec.tsfc_index]) && Sa[spec.tsfc_index, spec.emis_index] == 0.0

        # correlation decays monotonically with log-pressure separation within a block.
        i0 = first(rT)
        cors = [Sa[i0, j] / (2.0^2) for j in rT]
        @test cors[1] ≈ 1.0
        @test all(diff(cors) .< 1e-12)                   # non-increasing away from the diagonal
        @test 0.0 < cors[end] < cors[2] < 1.0

        # per-species Dict control: O₃ gets its own σ/L.
        spec2 = StateVectorSpec(nlev, [CO2, O3]; include_tsfc=false, include_emissivity=false)
        base2 = AtmosphericProfile(p, T, z, Dict(CO2=>fill(4e-4,nlev), O3=>fill(1e-6,nlev)))
        Sa2 = build_sa(spec2, base2; σ_vmr=Dict(CO2=>0.3, O3=>0.8),
                       L_vmr=Dict(CO2=>2.0, O3=>0.5), kernel=:matern52)
        @test all(i -> isapprox(Sa2[i,i], 0.3^2), spec2.vmr_ranges[1].second)
        @test all(i -> isapprox(Sa2[i,i], 0.8^2), spec2.vmr_ranges[2].second)
        # shorter L (O₃) ⇒ faster decay than CO₂ at the same lag.
        c1 = first(spec2.vmr_ranges[1].second); c2 = first(spec2.vmr_ranges[2].second)
        @test Sa2[c2, c2+1]/0.8^2 < Sa2[c1, c1+1]/0.3^2

        # missing per-species Dict entry is an error; bad sizes/values caught.
        @test_throws ErrorException build_sa(spec2, base2; σ_vmr=Dict(CO2=>0.3))
        @test_throws ErrorException build_sa(spec, base; σ_T=fill(2.0, nlev-1))
        @test_throws ErrorException build_sa(spec, base; kernel=:bogus)

        # The default kernel is pinned: the package is registered, so changing it moves
        # every user's prior. Adjacent-level correlation is exp(−Δln p / L).
        @test Matrix(build_sa(spec, base)) == Matrix(build_sa(spec, base; kernel=:exponential))
        @test Matrix(build_sa(spec, base)) != Matrix(build_sa(spec, base; kernel=:matern52))
        @test build_sa(spec, base; σ_T=1.0, L_T=1.0)[rT[1], rT[2]] ≈ p[2] / p[1]

        # Smoothness: Matérn-5/2 is continuous to 2nd order (parabolic, zero-slope top
        # ⇒ no kink), unlike the C⁰ exponential cusp.
        ε = 1e-4
        @test abs(IRSounderLBL._corr(Val(:matern52), ε) - 1.0) / ε < ε   # slope→0 (smooth)
        @test abs(IRSounderLBL._corr(Val(:sqexp),    ε) - 1.0) / ε < ε   # slope→0 (smooth)
        @test (1.0 - IRSounderLBL._corr(Val(:exponential), ε)) / ε > 0.5 # cusp: slope→1
        for k in (:matern52, :matern32, :exponential, :sqexp)
            @test IRSounderLBL._corr(Val(k), 0.0) == 1.0
            @test 0.0 < IRSounderLBL._corr(Val(k), 1.0) < 1.0
            @test IRSounderLBL._corr(Val(k), 50.0) < 1e-3
        end

        # build_sa output drives optimal_estimation (shape/posdef compatible).
        @test isposdef(Symmetric(Matrix(inv(Sa))))
    end

    # ── ERA5 climatology prior: table loader ──────────────────────────────
    #
    # The 24 shipped tables are generated offline from a ~330 GB ERA5 pull, so the
    # parser is exercised here against a synthetic table written in exactly the
    # format scripts/provenance/build_era5_climatology.py emits. That keeps the
    # suite data-free while still pinning the real layout: a format change in the
    # generator that the loader does not follow fails here.
    @testset "ERA5 climatology — table loader" begin

        # A physically-shaped joint correlation that is PSD by construction:
        # kron(F₃, K) for a PD field-correlation F₃ and an exponential-in-log-p
        # level kernel K, then T_skin appended as a*T(surface) + noise (PSD for
        # any |a| < 1). Adjacent levels land at ρ ≈ 0.996, the stiffness that
        # made the original 1e-4 correlation quantization write out a table whose
        # round-trip was no longer positive-definite.
        function clim_fixture_parts(n_lev = 6)
            p  = collect(range(950.0, 1.0; length = n_lev))   # :low class floor
            x  = log.(p)
            K  = [exp(-abs(x[i] - x[j]) / 50.0) for i in 1:n_lev, j in 1:n_lev]
            F3 = [1.0 0.55 -0.25; 0.55 1.0 -0.15; -0.25 -0.15 1.0]
            M  = kron(F3, K)
            a  = 0.9
            c  = a .* M[:, 1]
            C  = [M c; c' 1.0]
            return p, C
        end

        # Byte-for-byte the generator's layout: `#` header, [LEVELS]/[SCALARS]/[CORR],
        # lower-triangle correlation as integers scaled by 1e6.
        function clim_fixture_text(; n_lev = 6)
            p, C = clim_fixture_parts(n_lev)
            dim  = 3 * n_lev + 1
            io   = IOBuffer()
            println(io, "# IRSounderLBL ERA5 climatology regime table - format v2")
            println(io, "# generated: 2026-09-13  by scripts/provenance/build_era5_climatology.py")
            println(io, "# source: gs://gcp-public-data-arco-era5/ar/1959-2023_01_10-full_37-1h-0p25deg-chunk-1.zarr")
            println(io, "# period: 1991-01-01..2020-12-31  n_time: 720  n_profiles: 12345  n_eff: 617")
            println(io, "# lat_band: 4  lat_range_deg: 0.0,30.0  season: jja  months: 6,7,8")
            println(io, "# surface_class: low  p_sfc_lo: 950  p_sfc_hi: inf  " *
                        "pressure_floor_hPa: 950  n_levels: $n_lev")
            println(io, "# lat_stride: 8  lon_stride: 8  min_surface_pressure_hPa: 1000.0")
            println(io, "# alpha_lw: 0.2500  eigmin_corr: 1.234e-06  corr_scale: 1e+06")
            println(io, "# eigvals_top10: 9.1234,4.5678,2.3456,1.2345,0.9876,0.5432,0.3210,0.2109,0.1098,0.0987")
            println(io, "# Contains modified Copernicus Climate Change Service information 2026.")
            println(io, "# Neither the European Commission nor ECMWF is responsible for any use that")
            println(io, "# may be made of the Copernicus information or data it contains.")
            println(io, "[LEVELS]")
            println(io, "p_hPa,mean_T,sd_T,mean_lnH2O,sd_lnH2O,mean_lnO3,sd_lnO3,mean_H2O,mean_O3")
            for k in 1:n_lev
                mT   = 288.0 - 60.0 * (k - 1) / max(n_lev - 1, 1)
                sT   = 1.5 + 0.5 * k
                mlnq = log(1.0e-2) - 1.2 * (k - 1)
                mlno = log(1.0e-7) + 0.9 * (k - 1)
                println(io, join((
                    string(round(p[k]; digits = 4)),
                    string(round(mT; digits = 4)),   string(round(sT; digits = 4)),
                    string(round(mlnq; digits = 6)), "0.500000",
                    string(round(mlno; digits = 6)), "0.300000",
                    string(exp(mlnq)), string(exp(mlno))), ","))
            end
            println(io, "[SCALARS]")
            println(io, "name,mean,sd")
            println(io, "T_skin,290.5000,2.7500")
            println(io, "[CORR]")
            println(io, "# lower triangle, row-major, of the joint correlation, scaled by 1e+06")
            println(io, "# block order: T($n_lev), lnH2O($n_lev), lnO3($n_lev), T_skin(1)")
            for i in 1:dim
                println(io, join((string(round(Int, 1.0e6 * C[i, j])) for j in 1:i), ","))
            end
            return String(take!(io))
        end

        function write_fixture(dir, txt; name = "clim.csv")
            path = joinpath(dir, name)
            write(path, txt)
            return path
        end

        dir = mktempdir()
        txt = clim_fixture_text()
        r   = IRSounderLBL._read_climatology(write_fixture(dir, txt))
        p_ref, C_ref = clim_fixture_parts()

        # Provenance survives the header, including a value that itself contains ':'.
        @test r.lat_band == 4
        @test r.season == :jja
        @test r.lat_range == (0.0, 30.0)
        @test r.surface_class == :low
        @test r.p_sfc_range[1] == 950.0
        @test r.period == "1991-01-01..2020-12-31"
        @test r.n_profiles == 12345
        @test r.n_eff == 617
        @test r.alpha_lw ≈ 0.25
        @test r.generated == "2026-09-13"
        @test occursin("gcp-public-data-arco-era5", r.source)   # _header_field, not _header_token
        @test occursin("Copernicus", txt)                       # mandatory attribution travels with the data

        # Level block: surface-first, descending pressure, all eight columns.
        @test IRSounderLBL.n_levels(r) == 6
        @test r.pressure ≈ p_ref
        @test issorted(r.pressure; rev = true)
        @test r.mean_T[1] ≈ 288.0 && r.mean_T[end] ≈ 228.0
        # A class may not carry a level below its own floor: that level is underground
        # for some column that contributed to the table.
        @test maximum(r.pressure) <= r.p_sfc_range[1]
        @test r.sd_T[1] ≈ 2.0
        @test all(r.sd_lnH2O .≈ 0.5) && all(r.sd_lnO3 .≈ 0.3)
        @test r.mean_Tskin ≈ 290.5 && r.sd_Tskin ≈ 2.75

        # The two gas means are NOT interchangeable: mean_H2O is arithmetic, and
        # exp(mean_lnH2O) is the geometric mean, which is the smaller of the two
        # whenever the distribution has any spread (the 12%-dry trap).
        @test r.mean_H2O[1] ≈ exp(r.mean_lnH2O[1]) rtol = 1e-5
        @test all(r.mean_H2O .> 0) && all(r.mean_O3 .> 0)

        # Correlation round-trips through 1e6 integer quantization, stays symmetric
        # with a unit diagonal, and comes back positive-definite — the failure this
        # storage scale exists to prevent is inv(Sa) throwing inside optimal_estimation.
        Cr = Matrix(r.corr)
        @test size(Cr) == (19, 19)
        @test issymmetric(Cr)
        @test all(i -> Cr[i, i] == 1.0, 1:19)
        @test maximum(abs.(Cr .- C_ref)) < 1e-5
        @test eigmin(Symmetric(Cr)) > 0
        @test isposdef(Symmetric(Matrix(inv(Symmetric(Cr)))))

        # The scientific point of a joint table: cross-field blocks are non-zero.
        @test Cr[1, 7] > 0.5        # T(sfc) – lnH2O(sfc), positive
        @test Cr[1, 19] ≈ 0.9 atol = 1e-5   # T(sfc) – T_skin

        # Corrupt tables must be caught at parse, not surface later as a strange Sa.
        mangle(f) = write_fixture(dir, join(f(split(txt, '\n')), '\n'); name = "bad.csv")
        badparse(f) = @test_throws ErrorException IRSounderLBL._read_climatology(mangle(f))

        badparse(L -> replace.(L, "season: jja" => "season: winter"))
        badparse(L -> replace.(L, "surface_class: low" => "surface_class: sealevel"))
        badparse(L -> replace.(L, "p_sfc_lo: 950" => "p_sfc_lo: 800"))   # floor below a level
        badparse(L -> replace.(L, "T_skin," => "T_surf,"))
        badparse(L -> [occursin(r"^950\.0", l) ? join(split(l, ',')[1:8], ',') : l for l in L])
        badparse(L -> filter(l -> !occursin(r"^\d+\.\d+,2", l), L))          # no [LEVELS] rows
        badparse(L -> L[1:(end - 2)])                                        # [CORR] short one row
        badparse(L -> [l == last(filter(!isempty, L)) ? "1000000,0" : l for l in L])  # bad row length

        # Quantization repair, and its limit. Adjacent atmospheric levels correlate
        # at ρ > 0.99, so a rounded table can land microscopically negative and must
        # be projected back; anything larger is a corrupt file, not rounding.
        Cq = [1.0 1.00005; 1.00005 1.0]                 # λ_min = -5e-5, inside tolerance
        IRSounderLBL._psd_project!(Cq, "fixture")
        @test eigmin(Symmetric(Cq)) > -1e-12
        @test Cq[1, 1] == 1.0 && Cq[2, 2] == 1.0
        @test_throws ErrorException IRSounderLBL._psd_project!([1.0 1.79; 1.79 1.0], "fixture")
        Cok = [1.0 0.5; 0.5 1.0]                        # already PSD ⇒ untouched
        @test IRSounderLBL._psd_project!(copy(Cok), "fixture") == Cok

        # Regime lookup. Seasons are calendar, never hemisphere-flipped: southern
        # summer is (band ≤ 3, :djf), and a 45°S January must not come back :jja.
        @test IRSounderLBL._lat_band(-90.0) == 1
        @test IRSounderLBL._lat_band(-60.0) == 2
        @test IRSounderLBL._lat_band(-45.0) == 2
        @test IRSounderLBL._lat_band(-0.001) == 3
        @test IRSounderLBL._lat_band(0.0) == 4
        @test IRSounderLBL._lat_band(89.9) == 6
        @test IRSounderLBL._lat_band(90.0) == 6
        @test_throws ErrorException IRSounderLBL._lat_band(-90.1)
        @test_throws ErrorException IRSounderLBL._lat_band(91.0)
        @test IRSounderLBL._season_of_month(1) == :djf
        @test IRSounderLBL._season_of_month(12) == :djf
        @test IRSounderLBL._season_of_month(7) == :jja
        @test_throws ErrorException IRSounderLBL._season_of_month(0)
        @test_throws ErrorException IRSounderLBL._season_of_month(13)
        @test_throws ErrorException IRSounderLBL.climatology_regime(0, :djf)
        @test_throws ErrorException IRSounderLBL.climatology_regime(7, :djf)
        @test_throws ErrorException IRSounderLBL.climatology_regime(1, :winter)
        @test_throws ErrorException IRSounderLBL.climatology_regime(1, :djf, :sealevel)

        # Surface class from surface pressure: the bins are half-open, lower edge is
        # also the table's pressure floor.
        @test IRSounderLBL._surface_class(1013.25) == :low
        @test IRSounderLBL._surface_class(950.0)   == :low
        @test IRSounderLBL._surface_class(949.9)   == :mid
        @test IRSounderLBL._surface_class(800.0)   == :mid
        @test IRSounderLBL._surface_class(704.0)   == :high   # Antarctic plateau
        @test IRSounderLBL._surface_class(300.0)   == :high   # below every bin

        # The 24 shipped tables, when present. Until the ERA5 pull has been run this
        # asks instead for the actionable "table missing" error rather than a
        # MethodError from a nothing table.
        if isnothing(find_data_file(IRSounderLBL._clim_relpath(4, :jja, :low)))
            @test_throws ErrorException IRSounderLBL.climatology_regime(4, :jja, :low)
        else
            for b in 1:6, s in IRSounderLBL.CLIM_SEASONS, c in IRSounderLBL.CLIM_CLASS_NAMES
                # An elevated class is legitimately absent where the band has no such
                # terrain, and the lookup falls back to a coarser one; only assert on
                # the class we actually got.
                rr = IRSounderLBL.climatology_regime(b, s, c)
                @test issorted(rr.pressure; rev = true)
                @test size(rr.corr, 1) == 3 * IRSounderLBL.n_levels(rr) + 1
                @test eigmin(Symmetric(Matrix(rr.corr))) >= 0
                @test maximum(rr.pressure) <= rr.p_sfc_range[1] + 1e-6
                @test 150.0 < rr.mean_T[1] < 330.0
                @test 0.0 < rr.mean_H2O[1] < 0.05
            end
        end
    end

    # ── ERA5 climatology prior: full layout, reduction, regrid, extension ─
    @testset "ERA5 climatology — layout & reduction" begin
        nlev = 8
        p = collect(range(1000.0, 10.0; length = nlev))

        # The prior is assembled in an UNREDUCED layout that parallels `spec` — every
        # VMR block full length — then pushed through one reduction operator. So the
        # full layout is indexed by levels even where `spec` is indexed by parameters.
        specF = StateVectorSpec(nlev, [H2O, O3]; include_temperature = true,
                                include_tsfc = true, include_emissivity = true)
        LF = IRSounderLBL._full_layout(specF)
        @test LF.n == 3 * nlev + 2
        @test LF.n == specF.n                       # nothing reduced ⇒ layouts coincide
        @test LF.temp_range == 1:nlev
        @test LF.vmr_ranges[1].second == (nlev + 1):(2 * nlev)
        @test LF.vmr_ranges[2].second == (2 * nlev + 1):(3 * nlev)
        @test LF.tsfc_index == 3 * nlev + 1 && LF.emis_index == 3 * nlev + 2
        @test IRSounderLBL._reduction_operator(specF, LF) == Matrix(1.0I, specF.n, specF.n)

        specR = StateVectorSpec(nlev, [H2O, ColumnScale(O3)]; include_temperature = true,
                                include_tsfc = true, include_emissivity = false)
        LR = IRSounderLBL._full_layout(specR)
        @test specR.n == 2 * nlev + 2               # T + H2O profile + 1 scale + Tsfc
        @test LR.n == 3 * nlev + 1                  # still full-length in the layout
        @test LR.emis_index == 0
        @test all(length(LR.vmr_ranges[i].second) == nlev for i in 1:2)

        # A pure column scale: P = (BᵀB)⁻¹Bᵀ = (1/n)·1ᵀ, NOT Bᵀ.
        specC = StateVectorSpec(nlev, [ColumnScale(O3)]; include_temperature = false,
                                include_tsfc = false, include_emissivity = false)
        LC = IRSounderLBL._full_layout(specC)
        M  = IRSounderLBL._reduction_operator(specC, LC)
        @test size(M) == (1, nlev)
        @test M ≈ fill(1 / nlev, 1, nlev)

        # The two closed forms that pin the projection, and the bug they guard.
        # θ is a MEAN log-VMR anomaly, so independent levels average down by n and
        # a perfectly correlated profile keeps its variance exactly.
        σ² = 0.36
        S_ind = σ² * Matrix(1.0I, nlev, nlev)
        S_com = σ² * ones(nlev, nlev)
        @test (M * S_ind * M')[1, 1] ≈ σ² / nlev
        @test (M * S_com * M')[1, 1] ≈ σ²
        # BᵀSB inflates by (BᵀB)² = n²; assert we are not off by n or n² in either direction.
        B = specC.vmr_blocks[1].basis
        @test (B' * S_ind * B)[1, 1] ≈ σ² * nlev
        @test (B' * S_ind * B)[1, 1] / (M * S_ind * M')[1, 1] ≈ nlev^2
        @test !isapprox((M * S_ind * M')[1, 1], σ² * nlev)
        @test !isapprox((M * S_ind * M')[1, 1], σ² * nlev^2)

        # A pure multiplicative scaling of the reference profile must project onto
        # θ = log c exactly — the same convention pack_state/unpack_state use.
        c = 1.37
        @test (M * fill(log(c), nlev))[1] ≈ log(c)

        # PartialColumns: a boxcar partition of unity averages within each block, so
        # independent levels average down by that block's own width.
        blocks = [1:3, 4:5, 6:8]
        Bp = partial_column_basis(nlev, blocks)
        @test vec(sum(Bp; dims = 2)) ≈ ones(nlev)          # partition of unity
        specP = StateVectorSpec(nlev, [PartialColumns(O3, Bp)]; include_temperature = false,
                                include_tsfc = false, include_emissivity = false)
        LP = IRSounderLBL._full_layout(specP)
        Mp = IRSounderLBL._reduction_operator(specP, LP)
        @test size(Mp) == (3, nlev)
        @test diag(Mp * S_ind * Mp') ≈ [σ² / length(b) for b in blocks]
        @test (Mp * S_com * Mp') ≈ fill(σ², 3, 3)
        @test Mp * fill(log(c), nlev) ≈ fill(log(c), 3)
        # Full row rank ⇒ M S Mᵀ inherits positive-definiteness from S.
        @test rank(Mp) == 3
        @test isposdef(Symmetric(Mp * S_ind * Mp'))

        # Regrid weights: a congruence W C Wᵀ, so it must be a proper interpolation
        # (rows sum to one, exact on anything linear in log p) and clamp like
        # interp_profile rather than extrapolate off the end of the climatology.
        p_tgt = [900.0, 500.0, 50.0]
        W = IRSounderLBL._interp_weights(p, p_tgt)
        @test size(W) == (3, nlev)
        @test vec(sum(W; dims = 2)) ≈ ones(3)
        @test IRSounderLBL._interp_weights(p, p) ≈ Matrix(1.0I, nlev, nlev)
        f_src = 2.5 .+ 0.75 .* log.(p)
        @test W * f_src ≈ 2.5 .+ 0.75 .* log.(p_tgt)
        Wc = IRSounderLBL._interp_weights(p, [5000.0, 0.01])       # outside both ends
        @test Wc[1, 1] == 1.0 && Wc[2, nlev] == 1.0                 # clamped, not extrapolated
        Cs = [exp(-abs(log(p[i]) - log(p[j])) / 2.0) for i in 1:nlev, j in 1:nlev]
        @test eigmin(Symmetric(W * Cs * W')) > -1e-12               # congruence preserves PSD

        # Conditional extension across the 1 hPa seam. The exact identity: if the
        # empirical block equals the parametric one there, extending must reproduce
        # C_par everywhere — no kink, no rescaling.
        ic = collect(1:5)
        ir = collect(6:nlev)
        Cext = IRSounderLBL._conditional_extend(Cs[ic, ic], Cs, ic, ir)
        @test Cext ≈ Cs rtol = 1e-12

        # With a genuinely different empirical block it must still be a correlation
        # matrix, and must carry correlation across the seam instead of decorrelating
        # there the way an identity pad would.
        Cemp = [exp(-abs(log(p[i]) - log(p[j])) / 6.0) for i in ic, j in ic]
        Cx = IRSounderLBL._conditional_extend(Cemp, Cs, ic, ir)
        @test issymmetric(Cx)
        @test all(i -> Cx[i, i] ≈ 1.0, 1:nlev)
        @test eigmin(Symmetric(Cx)) > -1e-12
        @test Cx[5, 6] > 0.5                                        # identity padding would give 0 here
        @test IRSounderLBL._conditional_extend(Cs, Cs, collect(1:nlev), Int[]) ≈ Cs
    end

    # ── ERA5 climatology prior: xa / Sa assembly ──────────────────────────
    #
    # Driven by a synthetic ClimatologyRegime rather than a shipped table, so the
    # whole gate runs without the ERA5 pull. The headline checks are the two α = 1
    # identities against build_sa, which hold by REUSE — C_par comes from build_sa
    # itself on a mirrored full-profile spec with unit σ — not by reimplementing
    # the kernels and hoping the copies stay in step. The two functions' DEFAULT kernels
    # differ (:matern52 here, :exponential in build_sa), so build_sa is told which.
    @testset "ERA5 climatology — prior assembly" begin

        function mkregime(p; o3_mean = nothing, ref = nothing)
            n = length(p); x = log.(p)
            K = [exp(-abs(x[i] - x[j]) / 8.0) for i in 1:n, j in 1:n]
            F3 = [1.0 0.55 -0.25; 0.55 1.0 -0.15; -0.25 -0.15 1.0]
            Mk = kron(F3, K); c = 0.9 .* Mk[:, 1]; C = [Mk c; c' 1.0]
            IRSounderLBL.ClimatologyRegime(4, (0.0, 30.0), :jja, :low, (950.0, Inf),
                collect(Float64, p),
                288.0 .- 60.0 .* (0:(n - 1)) ./ (n - 1), 1.5 .+ 0.5 .* (1:n),
                log.(1e-2 .* exp.(-0.9 .* (0:(n - 1)))), 0.4 .+ 0.02 .* (1:n),
                isnothing(o3_mean) ? log.(1e-7 .* exp.(0.8 .* (0:(n - 1)))) : o3_mean,
                0.25 .+ 0.01 .* (1:n),
                1e-2 .* exp.(-0.9 .* (0:(n - 1))), 1e-7 .* exp.(0.8 .* (0:(n - 1))),
                290.5, 2.75, Symmetric(C), 12345, 617, 0.25, "1991..2020", "era5", "2026-09-13")
        end

        nlev = 8
        p = collect(range(1000.0, 5.0; length = nlev))      # wholly inside the climatology
        T = 288.0 .+ (220.0 - 288.0) .* (1000.0 .- p) ./ 995.0
        z = (1000.0 .- p) ./ 66.0
        prof = AtmosphericProfile(p, T, z, Dict(H2O => fill(1e-3, nlev), O3 => fill(1e-6, nlev)))
        spec = StateVectorSpec(nlev, [H2O, O3]; include_temperature = true,
                               include_tsfc = true, include_emissivity = true)
        r = mkregime(p)

        # Identity 1 — α=1 with parametric σ IS build_sa. Same code path, so this is
        # bit-identical rather than merely close.
        _, Sa1 = IRSounderLBL.climatology_prior(spec, prof, r; α = 1.0, σ_source = :parametric,
                                                σ_T = 2.0, σ_vmr = 0.5, σ_tsfc = 3.0, σ_emis = 0.02)
        @test Matrix(Sa1) ≈ Matrix(build_sa(spec, prof; σ_T = 2.0, σ_vmr = 0.5,
                                            σ_tsfc = 3.0, σ_emis = 0.02,
                                            kernel = :matern52)) rtol = 1e-12

        # Identity 2 — α=1 with climatology σ IS build_sa's per-level vector-σ path.
        xa2, Sa2 = IRSounderLBL.climatology_prior(spec, prof, r; α = 1.0,
                                                  σ_source = :climatology, σ_emis = 0.02)
        @test Matrix(Sa2) ≈ Matrix(build_sa(spec, prof; σ_T = r.sd_T,
                                            σ_vmr = Dict(H2O => r.sd_lnH2O, O3 => r.sd_lnO3),
                                            σ_tsfc = r.sd_Tskin, σ_emis = 0.02,
                                            kernel = :matern52)) rtol = 1e-12

        # Height-dependent σ is the practical win: climatology σ_T varies with level
        # where build_sa's scalar cannot.
        @test !all(≈(first(sqrt.(diag(Matrix(Sa2))[spec.temp_range]))),
                   sqrt.(diag(Matrix(Sa2))[spec.temp_range]))

        # Positive-definiteness by construction: λ_min(C) ≥ α·λ_min(C_par). Unit σ
        # makes Sa the correlation itself, so the bound is directly checkable.
        unit = (σ_T = 1.0, σ_vmr = 1.0, σ_tsfc = 1.0, σ_emis = 1.0, σ_source = :parametric)
        _, Cc = IRSounderLBL.climatology_prior(spec, prof, r; α = 0.25, unit...)
        _, Cp = IRSounderLBL.climatology_prior(spec, prof, r; α = 1.0, unit...)
        @test isposdef(Cc) && isposdef(Symmetric(Matrix(inv(Cc))))
        @test eigmin(Cc) >= 0.25 * eigmin(Cp) - 1e-12
        @test all(i -> isapprox(Cc[i, i], 1.0), 1:spec.n)

        # The T–H₂O cross-block, which build_sa hard-zeros. This is the scientific point.
        _, Sx = IRSounderLBL.climatology_prior(spec, prof, r; α = 0.25)
        iT, iQ = spec.temp_range[1], spec.vmr_ranges[1].second[1]
        @test abs(Sx[iT, iQ]) > 0
        @test build_sa(spec, prof)[iT, iQ] == 0.0
        @test isposdef(Sx) && isposdef(Symmetric(Matrix(inv(Sx))))

        # xa: climatology mean where covered, log-VMR for the state, ε parametric.
        @test xa2[spec.temp_range] ≈ r.mean_T
        @test xa2[spec.vmr_ranges[1].second] ≈ r.mean_lnH2O
        @test xa2[spec.tsfc_index] ≈ r.mean_Tskin
        @test xa2[spec.emis_index] ≈ 0.98

        @test_throws ErrorException IRSounderLBL.climatology_prior(spec, prof, r; α = 0.0)

        # The default α is a measured choice (held-out ERA5 years), so pin it — and check
        # that so little shrinkage still leaves an Sa that inverts accurately.
        _, Sd = IRSounderLBL.climatology_prior(spec, prof, r)
        @test Matrix(Sd) == Matrix(IRSounderLBL.climatology_prior(spec, prof, r; α = 0.02)[2])
        @test isposdef(Symmetric(Matrix(Sd)))
        @test maximum(abs, inv(Matrix(Sd)) * Matrix(Sd) - I) < 1e-5
        @test_throws ErrorException IRSounderLBL.climatology_prior(spec, prof, r; α = 1.5)
        @test_throws ErrorException IRSounderLBL.climatology_prior(spec, prof, r; σ_source = :bogus)

        # ── Reduced blocks ────────────────────────────────────────────────
        # A reduced θ is an ANOMALY about base_prof, not absolute log-VMR, so a
        # climatology that is a pure 1.37× scaling of the reference must project to
        # exactly log(1.37). Getting this wrong puts the prior near log(1.37e-6) ≈ −13.5.
        cs = 1.37
        rC = mkregime(p; o3_mean = log.(cs .* prof.vmr[O3]))
        specC = StateVectorSpec(nlev, [H2O, ColumnScale(O3)]; include_temperature = true,
                                include_tsfc = true, include_emissivity = false)
        xaC, SaC = IRSounderLBL.climatology_prior(specC, prof, rC; α = 0.25)
        iO = specC.vmr_ranges[2].second[1]
        @test xaC[iO] ≈ log(cs)
        @test abs(xaC[iO] - log(cs * 1e-6)) > 10           # the failure mode, far away

        # It deliberately DIFFERS from build_sa here: build_sa gives a reduced block a
        # bare diagonal σ_col², an independent knob rather than the projection of its
        # own profile prior. A correlated reduced block is a reason this prior exists.
        Sb = build_sa(specC, prof; σ_col = 0.2)
        @test !isapprox(SaC[iO, iO], Sb[iO, iO])
        @test abs(SaC[iO, specC.temp_range[1]]) > 0
        @test Sb[iO, specC.temp_range[1]] == 0.0
        @test isposdef(SaC) && isposdef(Symmetric(Matrix(inv(SaC))))

        # ── Above the 1 hPa ceiling ───────────────────────────────────────
        # Log-spaced, as a real retrieval grid is: the seam levels are then physically
        # adjacent, which is the case _conditional_extend exists for. (A linear-in-p
        # grid puts them scale heights apart and tests nothing.)
        pm = exp.(range(log(1000.0), log(0.05); length = 12))
        Tm = 288.0 .+ (220.0 - 288.0) .* (1000.0 .- pm) ./ 999.95
        profm = AtmosphericProfile(pm, Tm, (1000.0 .- pm) ./ 66.0,
                                   Dict(H2O => fill(1e-3, 12), O3 => fill(1e-6, 12)))
        rm2 = mkregime(exp.(range(log(1000.0), log(1.0); length = 10)))
        specm = StateVectorSpec(12, [H2O, O3]; include_temperature = true,
                                include_tsfc = true, include_emissivity = true)
        Lm = IRSounderLBL._full_layout(specm)
        ic, ir, cov = IRSounderLBL._clim_coverage(specm, Lm, pm, rm2)
        @test count(cov) == 8 && length(ir) == 3 * 4 + 1   # 4 levels × 3 fields, plus ε
        @test issorted(ic)

        xam, Sam = IRSounderLBL.climatology_prior(specm, profm, rm2; α = 0.25, σ_T = 2.0)
        @test isposdef(Sam) && isposdef(Symmetric(Matrix(inv(Sam))))
        # Above the ceiling, mean and σ come by single-edge regression from the last
        # covered level, ρ from the parametric correlation (specm is full-profile, so
        # build_sa at unit σ IS the internal C_par):
        #   x[k] = base[k] + ρ·(x[e] − base[e]),   σ[k]² = ρ²·σ[e]² + (1−ρ²)·σ_par²
        # Before this rule the uncovered levels kept base_prof and σ_par verbatim, which
        # put a 10 K step at 1 hPa and an 11 K/km superadiabatic layer under 950 hPa.
        Cpm = Matrix(build_sa(specm, profm; σ_T = 1.0, σ_vmr = 1.0, σ_tsfc = 1.0, σ_emis = 1.0,
                              kernel = :matern52))
        σm, Txm, trm, em = sqrt.(diag(Matrix(Sam))), xam[specm.temp_range], Lm.temp_range, findlast(cov)
        ρm = [Cpm[trm[k], trm[em]] for k in (em + 1):12]
        @test all(0 .< ρm .< 1) && issorted(ρm; rev = true)          # decays away from the seam
        for (j, k) in enumerate((em + 1):12)
            @test Txm[k] ≈ Tm[k] + ρm[j] * (Txm[em] - Tm[em])
            @test σm[trm[k]] ≈ sqrt(ρm[j]^2 * σm[trm[em]]^2 + (1 - ρm[j]^2) * 2.0^2)
        end
        @test abs(Txm[em] - Tm[em]) > 1                               # a real anomaly to carry
        @test abs(σm[trm[em + 1]] - σm[trm[em]]) < abs(2.0 - σm[trm[em]])  # σ continuous at the seam

        # ── The class pressure floor ──────────────────────────────────────
        # An elevated regime starts at its class floor, so on a sea-level grid the
        # bottom levels have no climatology and fall to the parametric prior — the
        # same mechanism as the 1 hPa ceiling, at the other end.
        pe = exp.(range(log(1000.0), log(1.0); length = 14))
        Te = 288.0 .+ (220.0 - 288.0) .* (1000.0 .- pe) ./ 999.0
        profe = AtmosphericProfile(pe, Te, (1000.0 .- pe) ./ 66.0,
                                   Dict(H2O => fill(1e-3, 14), O3 => fill(1e-6, 14)))
        rmid = mkregime(exp.(range(log(800.0), log(1.0); length = 10)))  # :mid, floor 800
        spece = StateVectorSpec(14, [H2O, O3]; include_temperature = true,
                                include_tsfc = true, include_emissivity = false)
        Le = IRSounderLBL._full_layout(spece)
        _, _, cove = IRSounderLBL._clim_coverage(spece, Le, pe, rmid)
        @test !all(cove)                                   # bottom levels excluded
        @test all(pe[cove] .<= 800.0 + 1e-9)               # nothing below the floor
        @test all(pe[.!cove] .> 800.0) || any(pe[.!cove] .< 1.0)
        xae, Sae = IRSounderLBL.climatology_prior(spece, profe, rmid; α = 0.25, σ_T = 2.0)
        @test isposdef(Sae) && isposdef(Symmetric(Matrix(inv(Sae))))
        # Below the floor: the same single-edge rule from the first covered level, so the
        # BASE profile's lapse rate is kept while its level moves onto the climatology.
        Cpe = Matrix(build_sa(spece, profe; σ_T = 1.0, σ_vmr = 1.0, σ_tsfc = 1.0,
                              kernel = :matern52))
        σe, Txe, tre, ee = sqrt.(diag(Matrix(Sae))), xae[spece.temp_range], Le.temp_range, findfirst(cove)
        @test ee > 1
        for k in 1:(ee - 1)
            ρ = Cpe[tre[k], tre[ee]]
            @test 0 < ρ < 1
            @test Txe[k] ≈ Te[k] + ρ * (Txe[ee] - Te[ee])
            @test σe[tre[k]] ≈ sqrt(ρ^2 * σe[tre[ee]]^2 + (1 - ρ^2) * 2.0^2)
            # the layer from k to the edge keeps (almost) the base lapse, not a cliff
            @test abs((Txe[k] - Txe[ee]) - (Te[k] - Te[ee])) <= (1 - ρ) * abs(Txe[ee] - Te[ee]) + 1e-9
        end
        # H2O follows the same rule in log space.
        rHe = Le.vmr_ranges[1].second
        lnb = log.(fill(1e-3, 14)); lnx = xae[spece.vmr_ranges[1].second]
        @test lnx[1] ≈ lnb[1] + Cpe[rHe[1], rHe[ee]] * (lnx[ee] - lnb[ee])

        # The seam stays correlated instead of being decorrelated by an identity pad.
        k = findlast(cov)
        _, Cm = IRSounderLBL.climatology_prior(specm, profm, rm2; α = 0.25, unit...)
        @test Cm[Lm.temp_range[k], Lm.temp_range[k + 1]] > 0.5
    end

    @testset "Optimal estimation — synthetic closed-loop retrieval" begin
        mk(ν0, S, E) = HITRANLine(Int8(2), Int8(1), ν0, S, 1.0,
                                  Float32(0.07), Float32(0.08), E,
                                  Float32(0.75), Float32(-0.003))
        ll = HITRANLinelist([mk(700.5, 2.0e-21, 250.0), mk(702.0, 8.0e-22, 600.0)])
        linelists = Dict(CO2 => ll)
        iasi = IASIInstrument(699.0, 705.0, 0.5, 13, 2.0, 0.5)
        fm   = (iasi=iasi, apply_continuum=false, with_ils=true)
        nlev = 6
        p = collect(range(1000.0, 200.0; length=nlev))
        T = 288.0 .+ (225.0 - 288.0) .* (1000.0 .- p) ./ 800.0
        z = (1000.0 .- p) ./ 66.0
        base = AtmosphericProfile(p, T, z, Dict(CO2 => fill(4.0e-4, nlev)))

        # (A) Well-posed scalar recovery: T_sfc from a 10 K-wrong guess, noiseless.
        specA = StateVectorSpec(nlev, GasSpecies[]; include_temperature=false,
                                include_tsfc=true, include_emissivity=false)
        _, _, yA = iasi_forward_model(base, linelists; T_sfc=298.0, ε_sfc=1.0, dptmn=0.0, fm...)
        SeA = Matrix(Diagonal(fill(0.2^2, length(yA))))
        rA = optimal_estimation(yA, specA, base, linelists;
                                xa=[288.0], Sa=reshape([100.0],1,1), Se=SeA, fm_kwargs=fm)
        @test rA.converged
        @test isapprox(rA.x[1], 298.0; atol=0.05)        # recovers truth
        @test isapprox(rA.dof, 1.0; atol=0.05)           # one piece of information
        @test rA.cost[end] < rA.cost[1]

        # (B) Profile + surface (ε fixed), noisy: convergence, fit, valid diagnostics.
        specB = StateVectorSpec(nlev, GasSpecies[]; include_temperature=true,
                                include_tsfc=true, include_emissivity=false)
        _, _, yclean = iasi_forward_model(base, linelists; T_sfc=296.0, ε_sfc=1.0, dptmn=0.0, fm...)
        σn = 0.2
        yB = yclean .+ σn .* [sin(13.0*i) for i in 1:length(yclean)]
        xtB = pack_state(specB, base; T_sfc=296.0, ε_sfc=1.0)
        xaB = copy(xtB); xaB[specB.temp_range] .+= 4.0; xaB[specB.tsfc_index] = 290.0
        SaB = Matrix(Diagonal([fill(25.0, nlev); 25.0]))
        SeB = Matrix(Diagonal(fill(σn^2, length(yB))))
        rB = optimal_estimation(yB, specB, base, linelists;
                                xa=xaB, Sa=SaB, Se=SeB, fm_kwargs=fm)
        @test rB.converged
        @test rB.cost[end] < rB.cost[1]
        @test maximum(abs.(rB.y_fit .- yB)) < 5σn       # fits to the noise level
        @test isapprox(rB.x[specB.tsfc_index], 296.0; atol=1.0)
        @test 0.0 < rB.dof < specB.n                     # regularised: DOF below n
        @test isapprox(rB.S_hat, rB.S_hat')              # posterior symmetric
        @test isposdef(Symmetric(rB.S_hat))              # and positive-definite
        @test size(rB.A) == (specB.n, specB.n)

        # (#2) Rodgers diagnostics + error budget.
        m = length(yB)
        @test size(rB.G) == (specB.n, m)                 # gain matrix (state × channel)
        @test isapprox(rB.dof + rB.dfn, m; rtol=1e-10)   # DFS + DFN = m
        @test rB.H ≥ 0.0 && isfinite(rB.H)               # Shannon info (bits)
        # Budget closes exactly: Ŝ = Sᵣ + Sₛ when Sf=0 and St=Sa (thesis §3.4).
        @test isapprox(rB.S_hat, rB.S_noise .+ rB.S_smoothing; rtol=1e-6)
        @test isapprox(rB.S_noise, rB.S_noise')          # both budget terms symmetric
        @test isapprox(rB.S_smoothing, rB.S_smoothing')

        # (C) VMR path through OE: recover a +20% CO₂ column, noiseless.
        specC = StateVectorSpec(nlev, [CO2]; include_temperature=false,
                                include_tsfc=false, include_emissivity=false)
        base12 = AtmosphericProfile(p, T, z, Dict(CO2 => fill(4.8e-4, nlev)))
        _, _, yC = iasi_forward_model(base12, linelists; T_sfc=288.0, ε_sfc=1.0, dptmn=0.0, fm...)
        xaC = pack_state(specC, base)                    # prior = unscaled 4.0e-4
        SeC = Matrix(Diagonal(fill(0.1^2, length(yC))))
        rC = optimal_estimation(yC, specC, base, linelists;
                                xa=xaC, Sa=Matrix(Diagonal(fill(1.0, specC.n))),
                                Se=SeC, fm_kwargs=fm, max_iter=20)
        @test rC.converged
        @test rC.cost[end] < rC.cost[1]
        @test maximum(abs.(rC.y_fit .- yC)) < 0.05       # spectrum fit (K)
        @test sum(rC.x) > sum(xaC)                       # retrieved CO₂ increased toward truth

        # (D) A non-diagonal (apodized) Se flows through the whole OE path.
        νgrid  = collect(699.0:0.5:705.0)
        SeA_ap = apodized_measurement_covariance(νgrid, 0.2; Δν_sample=0.5)
        @test isposdef(SeA_ap)
        rD = optimal_estimation(yA, specA, base, linelists;
                                xa=[288.0], Sa=reshape([100.0],1,1), Se=SeA_ap, fm_kwargs=fm)
        @test rD.converged && isapprox(rD.x[1], 298.0; atol=0.1)

        # (E) Channel blacklist: exclude_channels + channel_mask.
        maskE = exclude_channels(rB.ν, (701.5, 705.0))       # drop the upper band
        @test maskE isa Vector{Bool} && 0 < count(maskE) < length(rB.ν)
        @test all(rB.ν[.!maskE] .>= 701.5)                    # only the named range dropped
        @test count(exclude_channels(rB.ν)) == length(rB.ν)   # no ranges ⇒ keep all
        # An all-true mask reproduces the unmasked retrieval to round-off.
        rE0 = optimal_estimation(yB, specB, base, linelists;
                                 xa=xaB, Sa=SaB, Se=SeB, fm_kwargs=fm,
                                 channel_mask=trues(length(yB)))
        @test isapprox(rE0.x, rB.x; atol=1e-10)
        @test isapprox(rE0.chi2, rB.chi2; rtol=1e-10)
        @test rE0.channel_mask == trues(length(yB))
        # A real blacklist: spectra stay full-grid, diagnostics live on kept channels.
        rE = optimal_estimation(yB, specB, base, linelists;
                                xa=xaB, Sa=SaB, Se=SeB, fm_kwargs=fm, channel_mask=maskE)
        @test rE.converged
        @test length(rE.y_fit) == length(rE.ν) == length(yB)  # full-grid spectra
        @test size(rE.K) == (length(yB), specB.n)             # full-grid Jacobian
        @test rE.channel_mask == maskE
        @test size(rE.G) == (specB.n, count(maskE))           # gain over kept channels
        @test isapprox(rE.A, rE.G * rE.K[maskE, :]; rtol=1e-10)          # A == G·K[keep]
        @test isapprox(rE.dof + rE.dfn, count(maskE); rtol=1e-10)        # DFS+DFN = #kept
        @test 0.0 ≤ rE.dof ≤ rB.dof + 1e-8    # dropping channels can't add information
        # Bad masks are rejected.
        @test_throws ErrorException optimal_estimation(yB, specB, base, linelists;
                xa=xaB, Sa=SaB, Se=SeB, fm_kwargs=fm, channel_mask=falses(length(yB)))
        @test_throws ErrorException optimal_estimation(yB, specB, base, linelists;
                xa=xaB, Sa=SaB, Se=SeB, fm_kwargs=fm, channel_mask=trues(length(yB)+1))
    end

    # ── Phase 4: FFT-based ILS reproduces the direct convolution ──────────────
    @testset "ILS — FFT convolution ≡ direct apply_ils" begin
        g = wavenumber_grid(699.0, 705.0, 0.002)
        spec = [1.0 + 0.5sin(3.0*ν) + (abs(ν-702.0) < 0.05 ? -0.8 : 0.0) for ν in g.ν]
        for apod in (:gaussian, :norton_beer_medium)
            δν, kern = ils_kernel(g.Δν, 2.0, 0.5; apodization=apod)
            direct = apply_ils(g, spec, δν, kern)
            @test maximum(abs.(apply_ils_fft(g, spec, δν, kern) .- direct)) < 1e-12
            # Prebuilt convolver + in-place apply matches too, and is reusable.
            conv = ILSConvolver(g, δν, kern)
            out = similar(spec)
            ils_apply!(conv, out, spec)
            @test maximum(abs.(out .- direct)) < 1e-12
            ils_apply!(conv, out, reverse(spec))             # reuse on a different spectrum
            @test maximum(abs.(out .- apply_ils(g, reverse(spec), δν, kern))) < 1e-12
        end
    end

end
