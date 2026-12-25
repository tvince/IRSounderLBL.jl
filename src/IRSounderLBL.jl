"""
IRSounderLBL — line-by-line thermal-infrared radiance simulation and
optimal-estimation retrieval for nadir-viewing hyperspectral FTS sounders
(IASI, CrIS, IASI-NG, MTG-IRS).

Pipeline: atmospheric profile → Curtis–Godson layer quantities → HITRAN
line-by-line cross-sections (+ MT-CKD continuum, CIA, CO₂ line mixing) →
optical depth → plane-parallel Schwarzschild RTE → instrument ILS/apodization
→ analytic Jacobians and optimal estimation.

The architecture and much of the methodology follow Anu Dudhia's Reference
Forward Model (RFM; Dudhia 2017, JQSRT 186, 243–253,
doi:10.1016/j.jqsrt.2016.06.018; <http://eodg.atm.ox.ac.uk/RFM/>) — see the
README's Acknowledgements. Validated against ARTS 2.6 and LBLRTM v12.17.
"""
module IRSounderLBL

# Utils
include("Utils/datasets.jl")
include("Utils/wavenumber_grid.jl")
include("Utils/interpolation.jl")

# Atmosphere
include("Atmosphere/species.jl")
include("Atmosphere/profiles.jl")
include("Atmosphere/layers.jl")
include("Atmosphere/standard_atm.jl")

# HITRAN
include("HITRAN/linelist.jl")
include("HITRAN/fetch.jl")
include("HITRAN/cache.jl")
include("HITRAN/bootstrap.jl")
include("HITRAN/partition.jl")
include("HITRAN/broadening.jl")

# Cross Sections
include("CrossSections/voigt.jl")
include("CrossSections/continuum.jl")
include("CrossSections/optical_depth.jl")
include("CrossSections/line_mixing.jl")
include("CrossSections/cross_section_jacobian.jl")

# Solver
include("Solver/planck.jl")
include("Solver/transmittance.jl")
include("Solver/schwarzschild.jl")
include("Solver/schwarzschild_jacobian.jl")

# Sensor
include("Sensor/geometry.jl")
include("Sensor/ils.jl")
include("Sensor/ils_fft.jl")
include("Sensor/sounder.jl")
include("Sensor/noise_covariance.jl")
include("Sensor/iasi_l1c.jl")

# Parallel
include("Parallel/strategy.jl")

# Estimation (Jacobians / retrieval)
include("Estimation/state_vector.jl")
include("Estimation/jacobian_fd.jl")
include("Estimation/vmr_jacobian.jl")
include("Estimation/sa_builder.jl")
include("Estimation/climatology.jl")   # reuses sa_builder's correlation kernels
include("Estimation/covariance.jl")
include("Estimation/optimal_estimation.jl")
include("Estimation/robust_estimation.jl")

# Utils exports
export WavenumberGrid, wavenumber_grid
export download_data, data_status, data_available, data_search_path,
       data_download_dir, find_data_file, find_data_path, set_data_dir!

# Atmosphere exports
export GasSpecies, HITRAN_MOLECULE_ID, SPECIES_NAME
export H2O, CO2, O3, N2O, CO, CH4, O2, SO2, NH3
export AtmosphericProfile, n_levels, species
export pressure_layers, layer_properties
export us_standard_atmosphere, tropical_atmosphere, subarctic_atmosphere
export afgl_atmosphere, afgl_us_standard_50lev, afgl_tropical_50lev,
       afgl_midlatitude_summer_50lev, afgl_midlatitude_winter_50lev,
       afgl_subarctic_summer_50lev, afgl_subarctic_winter_50lev

# HITRAN exports
export HITRANLine, HITRANLinelist, filter_linelist
export load_hitran_par, fetch_hitran_api
export load_linelist, linelist_cache_dir, clear_linelist_cache, set_linelist_cache_dir!
export download_linelists, default_linelists, linelist_base, hitran_api_key_available
export T_REF, partition_function, Q_ratio
export pressure_broadened_width, temperature_scaled_intensity, pressure_shift

# Cross section exports
export VoigtMethod, Weideman, PseudoVoigt, FullFaddeeva
export weideman_voigt, faddeeva_voigt, pseudo_voigt_profile
export voigt_profile, compute_voigt_cross_sections, compute_voigt_cross_sections_dT
export compute_voigt_cross_sections_grad
export h2o_continuum, co2_continuum, co2_cia, n2_cia, o2_cia
export layer_optical_depth
export RelmatLine, RelmatBand, HITRANRelmatData
export load_hitran_relmat, compute_voigt_lm_cross_sections,
       compute_lm_dispersive_correction
export AbstractLineMixing, VPYLineMixing, VPWLineMixing
export BandModes, band_modes, compute_vpw_band_xsec,
       compute_vpw_band_perturbation, compute_voigt_vpw_cross_sections,
       default_vpw_whitelist

# Solver exports
export planck_radiance, brightness_temperature
export level_transmittances
export schwarzschild_rte, schwarzschild_rte_jacobian

# Sensor exports
export ViewingGeometry, airmass_factor
export nadir_geometry, iasi_scan_angles
export scan_angle_to_local_zenith, iasi_zenith_angles
export Sounder, sounder_grid
export IASIInstrument, IASINGInstrument, CrISInstrument, MTGIRSInstrument
export iasi_grid   # deprecated alias for sounder_grid
export ils_kernel, apply_ils, apply_ils_fft, ILSConvolver, ils_apply!
export NORTON_BEER_COEFFS, norton_beer_apodization, HAMMING_A0
export forward_model
export iasi_forward_model   # deprecated alias for forward_model
export SounderNoiseCovariance, read_iasi_ncm, load_noise_covariance
export measurement_covariance, subset_channels, to_bt
export read_iasi_l1c, IASIL1CGranule, nfov, measurement, cloud_fraction, solar_reflection_angle

# Parallel exports
export ComputeBackend, detect_backend

# Estimation exports
export StateVectorSpec, pack_state, unpack_state, state_labels
export VMRParameterization, FullProfile, ColumnScale, PartialColumns
export partial_column_basis, dfs_partition, vmr_range
export Jacobian, finite_difference_jacobian, default_fd_steps, column
export analytic_jacobian
export optimal_estimation, RetrievalResult, exclude_channels
# robust_estimation / RobustRetrievalResult are deliberately NOT exported: the
# adaptive-Se work still needs validation, and an export is a public-API promise
# that registration makes expensive to walk back. Reach them as
# IRSounderLBL.robust_estimation until they are tested and documented.
export apodized_measurement_covariance, scene_nedt, scene_measurement_covariance
export build_sa, climatology_prior
export dB_dT

end # module IRSounderLBL
