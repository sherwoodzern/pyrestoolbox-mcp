# Test Results

## Summary

| Metric | Value |
|--------|-------|
| **Total Pytest Tests** | 78 |
| **Passing** | 78 |
| **Failing** | 0 |
| **Test Coverage** | 77 of 111 tools called by pytest or `test_tools.py` |
| **Python Version** | 3.11+ |
| **Framework** | pytest + anyio |

## Test Modules

| Module | Tests | Description |
|--------|-------|-------------|
| `test_oil_tools.py` | 16 | Oil PVT calculations (bubble point, Rs, Bo, viscosity, density, compressibility, black oil table, pressure lists, evolved and stock tank gas gravity, gas gravity validation) |
| `test_gas_tools.py` | 9 | Gas PVT calculations (Z-factor, critical properties, Bg, viscosity, density, compressibility, pseudopressure, gas PVT table) |
| `test_inflow_tools.py` | 6 | Inflow performance (oil and gas, radial and linear rates, pressure lists, Z-factor method) |
| `test_geomech_tools.py` | 21 | Geomechanics tools (stress, pore pressure, fracture gradient, wellbore stability, sand production, etc.) |
| `test_simtools_new.py` | 5 | Simulation support tools (relative permeability, aquifer influence, flash, PVTW, black oil OG) |
| `test_dca_tools.py` | 8 | Decline curve analysis (Arps rate, cumulative, EUR, fit, model comparison, hold-back test, one-call forecast, forecast volumes) |
| `test_brine_new.py` | 4 | Brine properties (CH4-saturated, CO2-brine solubility, metric units, pressure lists, compressibility) |
| `test_nodal_tools.py` | 2 | Nodal analysis (flowing BHP, IPR curves) |
| `test_matbal_tools.py` | 1 | Material balance (gas P/Z) |
| `test_recommend_tools.py` | 2 | Method recommendation engine |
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

2026-12-31 - All 78 tests passing on v2.0.0
