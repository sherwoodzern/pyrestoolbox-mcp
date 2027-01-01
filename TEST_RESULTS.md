# Test Results

## Summary

| Metric | Value |
|--------|-------|
| **Total Pytest Tests** | 134 |
| **Passing** | 134 |
| **Failing** | 0 |
| **Test Coverage** | All 111 tools called by pytest or `test_tools.py` |
| **Python Version** | 3.11+ |
| **Framework** | pytest + anyio |

## Test Modules

| Module | Tests | Description |
|--------|-------|-------------|
| `test_oil_tools.py` | 18 | Oil PVT calculations (bubble point, Rs, Bo, viscosity, density, compressibility, black oil table, pressure lists, evolved and stock tank gas gravity, gas gravity validation, PVT harmonization, oil PVT table) |
| `test_gas_tools.py` | 13 | Gas PVT calculations (Z-factor, critical properties, Bg, viscosity, density, compressibility, pseudopressure, gas PVT tables, hydrates, full wellstream gravity) |
| `test_inflow_tools.py` | 6 | Inflow performance (oil and gas, radial and linear rates, pressure lists, Z-factor method) |
| `test_geomech_tools.py` | 53 | Geomechanics tools (stress, pore pressure, fracture gradient, wellbore stability, sand production, fault stability, failure criteria, stress path, thermal stress, etc.) |
| `test_simtools_new.py` | 11 | Simulation support tools (relative permeability, aquifer influence, flash, PVTW, black oil OG, black oil table, PRT problem cells, deck validation) |
| `test_dca_tools.py` | 11 | Decline curve analysis (Arps rate, cumulative, EUR, fit, cumulative fit, model comparison, hold-back test, one-call forecast, forecast volumes, Duong, ratio fit and forecast) |
| `test_brine_new.py` | 4 | Brine properties (CH4-saturated, CO2-brine solubility, metric units, pressure lists, compressibility) |
| `test_nodal_tools.py` | 6 | Nodal analysis (flowing BHP, IPR curves, outflow curve, operating point, VFP tables) |
| `test_matbal_tools.py` | 2 | Material balance (gas P/Z, oil) |
| `test_recommend_tools.py` | 4 | Method recommendation engine |
| `test_sensitivity_tools.py` | 2 | Sensitivity analysis (parameter sweep, tornado) |
| `test_library_tools.py` | 2 | Component library (component properties, unknown component) |
| `test_mcpserver.py` | 2 | Server behaviour (structured output on every tool, error reporting) |

## Additional Validation

The standalone validation script `test_tools.py` provides additional smoke testing of 43 tools (47 calls) via direct MCP client calls, covering tools across all categories.

## Running Tests

```bash
# Full pytest suite
uv run python -m pytest -q

# With coverage
uv run python -m pytest --cov=pyrestoolbox_mcp --cov-report=html

# Specific module
uv run python -m pytest tests/test_oil_tools.py -v

# Standalone validation
uv run python test_tools.py
```

## Last Updated

2026-12-31 - All 134 tests passing on v2.0.0
