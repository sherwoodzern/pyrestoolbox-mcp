"""Tests for new Brine tools (SoreideWhitson)."""

import pytest


@pytest.mark.anyio
async def test_soreide_whitson_vle(mcp_client):
    """Test Soreide-Whitson VLE brine calculation."""
    result = await mcp_client.call_tool(
        "soreide_whitson_vle",
        {
            "request": {
                "pres": 3000.0,
                "temp": 180.0,
                "ppm": 50000,
                "sg": 0.65,
                "metric": False,
            }
        },
    )
    result = result.structured_content
    assert "solution_gor_by_component" in result
    assert "solution_gor_total" in result
    assert result["solution_gor_total"] > 0
    assert "densities" in result
    assert "viscosities" in result
    assert "formation_volume_factors" in result
    assert result["method"] == "Soreide-Whitson (1992) VLE"


@pytest.mark.anyio
async def test_brine_properties_with_metric(mcp_client):
    """Test brine properties with metric units."""
    result = await mcp_client.call_tool(
        "calculate_brine_properties",
        {
            "request": {
                "p": 200.0,
                "degf": 80.0,
                "wt": 5.0,
                "metric": True,
            }
        },
    )
    result = result.structured_content
    assert "formation_volume_factor" in result
    assert "density" in result
    assert "units" in result
    assert result["unit_system"] == "metric"
    assert result["units"]["density"] == "kg/m3"
    assert result["units"]["formation_volume_factor"] == "rm3/sm3"
    assert 1000 < result["density"] < 1100
    assert result["compressibility"] > 0
    assert result["compressibility_saturated"] == pytest.approx(result["compressibility"])


@pytest.mark.anyio
async def test_brine_properties_pressure_list(mcp_client):
    """A list of pressures gives one value per pressure, in lb/cuft for field units."""
    result = await mcp_client.call_tool(
        "calculate_brine_properties",
        {"request": {"p": [1000.0, 3000.0, 5000.0], "degf": 180.0, "wt": 5.0}},
    )
    result = result.structured_content
    assert result["units"]["density"] == "lb/cuft"
    density = result["density"]
    assert len(density) == len(result["viscosity"]) == len(result["compressibility"]) == 3
    assert 60 < density[0] < density[1] < density[2] < 70


@pytest.mark.anyio
async def test_brine_compressibility_with_dissolved_gas(mcp_client):
    """Dissolved gas makes the saturated compressibility higher than the undersaturated one."""
    result = await mcp_client.call_tool(
        "calculate_brine_properties",
        {"request": {"p": 3000.0, "degf": 180.0, "wt": 5.0, "ch4": 0.5}},
    )
    result = result.structured_content
    assert result["compressibility_saturated"] > result["compressibility"] > 0
