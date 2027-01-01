# Changelog


The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.0] - 2024-11-15

### Added
- Initial production release of pyResToolbox MCP Server
- 47 fully functional reservoir engineering tools:
  - 17 Oil PVT calculation tools
  - 11 Gas PVT calculation tools
  - 4 Inflow performance tools
  - 3 Simulation tools (relative permeability, aquifer, flash)
  - 2 Brine property calculation tools
  - 5 Layer heterogeneity tools
  - 1 Component library tool
  - 4 Configuration resources
- FastMCP framework integration for Model Context Protocol
- Comprehensive Pydantic validation models
- Docker and docker-compose deployment support
- UV package manager configuration for fast installs
- Complete test suite with 100% tool coverage
- GPL-3.0 license compliance
- Claude Desktop integration guide

### Fixed
- Standalone implementation of `gas_grad2sg` (upstream bug fix)
- Corrected 25+ parameter name mismatches with pyrestoolbox library
- Fixed oil inflow tools to auto-calculate PVT properties
- Proper array/scalar handling across all tools
- Type conversion for mpmath, numpy, and pandas objects
- Warning suppression for pkg_resources deprecation

### Documentation
- Comprehensive README with quickstart, examples, and troubleshooting
- QUICKSTART guide for new users
- TEST_RESULTS with complete coverage report
- PRODUCTION_READY deployment guide
- CONTRIBUTING guidelines
- DOCKER deployment documentation
- Example scripts (basic_usage.py verified working)

### Infrastructure
- Makefile with uv-install, uv-test, uv-server commands
- Automated testing with test_tools.py (47/47 passing)
- Docker multi-stage build optimized for production
- .gitignore for clean repository
- .dockerignore for efficient builds

### Dependencies
- pyRestoolbox >=2.1.4 (core calculations)
- FastMCP >=2.0.0 (MCP framework)
- Pydantic >=2.0.0 (validation)
- NumPy >=1.24.0 (numerical operations)
- Pandas >=2.0.0 (data tables)

## [2.0.0] - 2026-03-11

### Added — New Tool Modules (61 new tools)

**Decline Curve Analysis (9 tools)**
- `fit_decline` — Fit Arps decline parameters to rate vs time data
- `fit_decline_cumulative` — Fit decline parameters from cumulative production data
- `decline_forecast` — Generate rate forecast from decline parameters
- `arps_rate` — Calculate Arps decline rate at a given time
- `arps_cumulative` — Calculate cumulative production from Arps decline
- `estimated_ultimate_recovery` — Calculate EUR from decline parameters
- `duong_rate` — Duong decline model for tight/unconventional wells
- `fit_ratio` — Fit production ratio (WOR, GOR, WGR) trends
- `ratio_forecast` — Forecast production ratios

**Material Balance (2 tools)**
- `gas_material_balance` — P/Z gas material balance for OGIP estimation with Cole plot diagnostics
- `oil_material_balance` — Havlena-Odeh oil material balance for OOIP estimation

**Nodal Analysis / VLP (6 tools)**
- `flowing_bhp` — Calculate flowing bottom hole pressure (HB, WG, GRAY, BB correlations)
- `ipr_curve` — Generate inflow performance relationship curves
- `outflow_curve` — Generate VLP outflow curves
- `operating_point` — Find VLP/IPR operating point intersection
- `generate_vfp_prod_table` — Generate VFPPROD tables for reservoir simulators
- `generate_vfp_inj_table` — Generate VFPINJ tables for reservoir simulators

**Method Recommendation (4 tools)**
- `recommend_methods` — General method recommendation based on fluid/conditions
- `recommend_gas_methods` — Recommend gas PVT correlation methods
- `recommend_oil_methods` — Recommend oil PVT correlation methods
- `recommend_vlp_method` — Recommend VLP correlation for well conditions

**Sensitivity Analysis (2 tools)**
- `parameter_sweep` — Run parameter sweeps across any tool
- `tornado_sensitivity` — Generate tornado sensitivity analysis

**Geomechanics & Wellbore Stability (27 tools — now registered in server)**
- `geomech_vertical_stress` — Overburden stress from depth and density
- `geomech_pore_pressure_eaton` — Pore pressure from Eaton's method (sonic/resistivity)
- `geomech_effective_stress` — Terzaghi/Biot effective stress
- `geomech_horizontal_stress` — Poroelastic horizontal stress model
- `geomech_elastic_moduli_conversion` — E, K, G, λ, ν conversions
- `geomech_rock_strength_mohr_coulomb` — Mohr-Coulomb failure criterion
- `geomech_dynamic_to_static_moduli` — Dynamic to static moduli conversion
- `geomech_breakout_width` — Borehole breakout width calculation
- `geomech_fracture_gradient` — Fracture gradient estimation (Eaton, Hubbert-Willis)
- `geomech_safe_mud_weight_window` — Safe mud weight window (kick to lost circulation)
- `geomech_critical_mud_weight_collapse` — Critical mud weight for collapse prevention
- `geomech_reservoir_compaction` — Uniaxial strain compaction and subsidence
- `geomech_pore_compressibility` — Pore and bulk compressibility from elastic moduli
- `geomech_leak_off_pressure` — LOT/FIT analysis for minimum horizontal stress
- `geomech_hydraulic_fracture_width` — PKN and KGD fracture width models
- `geomech_stress_polygon` — Frictional equilibrium stress polygon constraints
- `geomech_sand_production` — Sand production risk assessment
- `geomech_fault_stability` — Coulomb failure stress and slip tendency
- `geomech_deviated_well_stress` — Stress at deviated/horizontal wellbores
- `geomech_tensile_failure` — Tensile failure and breakdown pressure
- `geomech_shear_failure_criteria` — Multiple failure criteria comparison (MC, DP, Mogi)
- `geomech_breakout_stress_inversion` — Stress inversion from breakout observations
- `geomech_breakdown_pressure` — Hydraulic fracturing initiation pressure
- `geomech_stress_path` — Stress path during depletion/injection
- `geomech_thermal_stress` — Temperature-induced stress changes
- `geomech_ucs_from_logs` — UCS estimation from logs (McNally, Horsrud, Chang, Vernik)
- `geomech_critical_drawdown` — Critical drawdown for sand production prediction

### Added — New Tools in Existing Modules

**Oil PVT (2 new tools, 19 total)**
- `oil_harmonize_pvt` — Harmonize PVT properties for consistency
- `create_oil_pvt` — Create OilPVT object for multi-property access

**Gas PVT (4 new tools, 15 total)**
- `gas_hydrate_prediction` — Predict gas hydrate formation conditions
- `gas_fws_sg` — Free-water-saturated gas specific gravity
- `gas_delta_pseudopressure` — Delta pseudopressure calculation
- `create_gas_pvt` — Create GasPVT object for multi-property access

**Simulation (8 new tools, 11 total)**
- `generate_black_oil_table_og` — Oil-gas black oil table generation
- `generate_pvtw_table` — PVTW water properties table
- `fit_relative_permeability` — Fit Corey/LET to relative permeability data
- `fit_relative_permeability_best` — Auto-select best relative permeability fit
- `evaluate_jerauld` — Evaluate Jerauld relative permeability correlation
- `check_let_physical` — Validate LET parameters for physical consistency
- `generate_rel_perm_corey_oil` — Generate Corey oil rel perm curves
- `generate_rel_perm_let_oil` — Generate LET oil rel perm curves

**Brine (1 new tool, 3 total)**
- `soreide_whitson_vle` — Soreide-Whitson VLE brine-gas equilibrium calculation

### Added — Metric Unit Support

- All Oil PVT tools now support `metric: bool` parameter (barsa, °C)
- All Gas PVT tools now support `metric: bool` parameter
- Brine properties support metric units
- DCA, Material Balance, Nodal Analysis, and Simulation tools support metric units
- Config module updated with metric constants and dual unit documentation

### Fixed

**Upstream pyResToolbox Workarounds**
- `gas_grad2sg` — Reimplemented with Newton-Raphson solver (upstream `bisect_solve` broken)
- `oil_rs` — Added list input handling (upstream only accepts scalar float)
- NumPy/mpmath serialization — Recursive `_serialize()` for deeply nested numpy arrays
- SoreideWhitson attribute extraction — Structured result extraction from VLE object

**Test Suite**
- Migrated all tests to FastMCP 3.x client pattern (`{"request": {...}}` nesting)
- Fixed `result.data` access pattern (FastMCP 3.x returns `CallToolResult` objects)
- Fixed DCA test parameter name mismatches (`t_life`→`q_min`, `t`→`time`, `q`→`rates`)
- Fixed recommend test key assertions (`z_method`→`zmethod`)
- Rewrote geomechanics tests from direct function calls to MCP client calls (21 tests)
- Registered geomech_tools in server.py (was missing from tool registration)

**Bug Fixes**
- Fixed `fit_relative_permeability_best` output validation error from nested numpy arrays
- Fixed `oil_solution_gor` TypeError when passing list of pressures
- Added `metric` parameter to `gas_grad2sg_fixed` standalone implementation

### Changed

- Upgraded pyResToolbox dependency from >=2.1.4 to >=3.0.4
- Upgraded FastMCP dependency from >=2.0.0 to >=3.0.0
- Server version bumped from 1.0.0 to 2.0.0
- Total tool count: 47 → 108
- Total test count: 8 → 52
- Config updated with new calculation method categories (vlp, decline_curve, hydrate_prediction, brine)

### Documentation

- Created UPSTREAM_FIXES.md documenting all pyResToolbox workarounds
- Updated README.md with 108 tools, new modules, dual unit support, updated architecture
- Updated CHANGELOG.md with comprehensive v2.0.0 entry
- Updated LaTeX formula reference with DCA, Material Balance, Nodal Analysis sections

## [Unreleased]

### Added
- `compare_decline_fits` tool: fits exponential, harmonic and hyperbolic decline to the same data and returns qi, di, b and R-squared for each
- `gas_rate_radial` and `gas_rate_linear` accept an optional `zmethod` (`DAK`, `HY` or `BUR`; default `DAK`)
- `holdback_decline_test` tool: fits each Arps model to the early history and reports its error against the held-back recent rates
- `auto_decline_forecast` tool: picks the model with the hold-back test, refits it on the full history and returns the future forecast in one call
- `--debug` option: logs decline curve calculation details (fitted qi/di, forecast steps) to stderr

### Removed
- `WYW` Z-factor method: pyrestoolbox 3.10 no longer provides it, so every call using it failed. It is no longer accepted by the gas and material balance tools; use `DAK`, `HY` or `BUR`

### Fixed
- `calculate_brine_properties` failed on every call with pyrestoolbox 3.10, which returns compressibility as an undersaturated/saturated pair; the tool now returns `compressibility` (undersaturated) and `compressibility_saturated`
- `calculate_brine_properties` density was the library's g/cm3 value labelled as lb/cuft or kg/m3; it is now converted to the labelled unit
- `calculate_brine_properties` accepts a list of pressures or temperatures as documented
- `examples/brine_properties_example.py` updated to the `mcp.Client` API
- `oil_rate_radial`, `oil_rate_linear`, `gas_rate_radial` and `gas_rate_linear` failed on every call with pyrestoolbox 3.10; they now pass the library the scalar or list inputs it accepts
- `oil_formation_volume_factor`, `oil_viscosity`, `oil_density` and `oil_compressibility` accept lists of pressures as documented
- `get_component_properties` called a library method that does not exist; it now uses the library's property lookup, and an unknown component is reported as a tool error
- `evolved_gas_sg` failed on every call and used a fixed solution GOR of 800 scf/stb; it now takes the separator conditions `psep`, `degf_sp` and `rsp` or a known bubble-point GOR as `rsb` (without `rsb`, solution GOR is `rsp` plus the stock tank GOR estimated from the separator conditions; the value used is returned as `rsb_scf_stb`), converts metric inputs itself, accepts pressure lists, and reports its method as McCain & Hill (1995)
- `stock_tank_gas_sg` used a fixed separator GOR (720 scf/stb) and separator temperature (100 degF); it now takes `rsp` and `degf_sp` as required inputs along with `psep`, converts metric inputs itself, and reports its method as Valko-McCain (2003). The unused `degf` and `p` inputs are removed
- `test_tools.py` called `validate_gas_gravities` with neither gravity, which the tool correctly rejects; the validator now passes a separator gravity
- `gas_hydrate_prediction` and `ratio_forecast` failed on every call because of renamed fields in pyrestoolbox 3.10
- `validate_simulation_deck` reported decks with missing INCLUDE files as valid; it now returns the missing files, resolves INCLUDE paths from each deck's directory, and returns `zip_archives`. The `console_summary` input and `found_files` output are removed
- `extract_eclipse_problem_cells` misread the library's result; it now returns the wells and cells out of tolerance per problem category with counts. The `silent` input is removed
- `ipr_curve` and `operating_point` labelled gas rates MMscf/d; the values are Mscf/d
- `geomech_ucs_from_logs` returned MPa as psi for the McNally correlation and an incorrect value for Horsrud
- `geomech_thermal_stress` had the sign reversed; cooling now gives a negative stress change
- Geomechanics formula corrections:
  - `geomech_breakout_width` never predicted a breakout (failure check had the wrong sign); the width now comes from the Kirsch hoop stress, and the critical mud weight is solved at the most compressed point of the wall
  - `geomech_critical_mud_weight_collapse` used the tensile location and the wrong sign on rock strength; stronger rock now needs a lower mud weight
  - `geomech_breakdown_pressure` permeable (Haimson-Fairhurst) case corrected; `breakdown_pressure` is now the impermeable value, not an average
  - `geomech_deviated_well_stress` hoop stress extremes now include the shear term
  - `geomech_shear_failure_criteria` Mogi-Coulomb (extra factor of sqrt 2) and Modified Lade (missing cohesion shift) corrected
  - `geomech_tensile_failure` applied thermal stress with the wrong sign; gradient and mud weight now need the new optional `depth` and are null without it
  - `geomech_pore_compressibility` and `geomech_reservoir_compaction` bulk compressibility from E and v was missing a factor of 3
  - `geomech_fracture_gradient` Matthews-Kelly method now uses the effective overburden
  - `geomech_hydraulic_fracture_width` PKN and KGD constants corrected
  - `geomech_stress_polygon` failed when actual stresses were supplied, and now checks the strike-slip limit
  - `geomech_rock_strength_mohr_coulomb` shear strength now uses the normal stress on the failure plane
  - `geomech_horizontal_stress` regime label now follows the stresses returned
  - `geomech_fault_stability` no longer takes `fault_strike` and `sigma_1_azimuth`, which it never used; it is documented as a two-dimensional analysis with sigma 1 vertical
  - `geomech_dynamic_to_static_moduli` `correlation` now defaults to the one for the lithology
- Geomechanics heuristics replaced with published relations:
  - `geomech_critical_drawdown` uses the Willson et al. (2002) critical flowing pressure and now agrees with `geomech_sand_production`; takes optional `poroelastic_constant`; `cohesion`, `friction_angle` and `wellbore_radius` are no longer used, and `q_factor` is no longer returned
  - `geomech_breakout_stress_inversion` takes `sigma_h_min` as a required input in place of `sigma_v`, where it used an assumed stress ratio; it inverts exactly what `geomech_breakout_width` predicts, and refuses inputs that give a maximum stress below the minimum
  - `geomech_breakout_width` takes `depth` as a required input, where it estimated depth from pore pressure
  - `geomech_thermal_stress` takes optional `depth`; the equivalent mud weight change is null without it, where it assumed 10,000 ft
  - `geomech_shear_failure_criteria` Modified Wiebols-Cook implemented as published (Zhou 1994)
  - `geomech_dynamic_to_static_moduli` Eissa-Kazi uses the published relation Es = 0.74 Ed - 0.82 GPa; the other options are documented as rule-of-thumb factors
  - `geomech_pore_pressure_eaton` exponent defaults to 1.2 for resistivity (3.0 for sonic)
  - `geomech_ucs_from_logs` Vernik is treated as a sandstone correlation
- All scripts in `examples/` run again: updated to the `mcp.Client` API, current result field names and valid inputs

### Changed
- Replaced the deprecated FastMCP framework with `MCPServer` from the official MCP Python SDK (`mcp>=2,<3`)
- Server is started with `pyrestoolbox-mcp`, `python -m pyrestoolbox_mcp` or `python server.py` instead of `fastmcp run server.py`
- `--transport http` now serves streamable HTTP at `/mcp`
- Clients use `mcp.Client`; results are read from `result.structured_content` and failures from `result.is_error`
- Minimum Python raised from 3.10 to 3.11
- Tests run on anyio instead of pytest-asyncio

### Planned
- Additional example workflows
- Performance optimization
- Web UI for HTTP transport
- Prometheus metrics export
- Rate limiting and authentication options

---

## Release Notes

### Version 1.0.0 - Production Release

This is the first production-ready release of the pyResToolbox MCP Server. All 47 tools have been validated and are working correctly. The server is GPL-3.0 licensed, matching the original pyResToolbox library.

**Highlights:**
- 100% test coverage - all 47 tools passing
- Standalone implementation fixes for upstream bugs
- Full Docker deployment support
- UV package manager for 10-100x faster installs
- Ready for Claude Desktop integration
- Comprehensive documentation

**For Users:**
```bash
# Quick start
cd pyrestoolbox-mcp
make uv-install
uv run python test_tools.py  # Verify
make uv-server               # Run
```

**For Contributors:**
See [CONTRIBUTING.md](CONTRIBUTING.md) for development setup and guidelines.

