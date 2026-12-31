"""Tests for Method Recommendation tools."""

import pytest


@pytest.mark.anyio
async def test_recommend_gas_methods(mcp_client):
    """Test gas method recommendation."""
    result = await mcp_client.call_tool(
        "recommend_gas_methods",
        {
            "request": {
                "sg": 0.7,
                "co2": 0.05,
                "h2s": 0.01,
                "n2": 0.02,
            }
        },
    )
    result = result.structured_content
    assert "zmethod" in result or "cmethod" in result or "recommendations" in result


@pytest.mark.anyio
async def test_recommend_oil_methods(mcp_client):
    """Test oil method recommendation."""
    result = await mcp_client.call_tool(
        "recommend_oil_methods",
        {
            "request": {
                "api": 35.0,
                "rsb": 800.0,
                "degf": 180.0,
            }
        },
    )
    result = result.structured_content
    assert isinstance(result, dict)


@pytest.mark.anyio
async def test_recommend_methods_for_oil_well(mcp_client):
    """An oil well gets a recommendation for every method family, each from its valid choices."""
    result = await mcp_client.call_tool(
        "recommend_methods", {"request": {"gas_sg": 0.7, "api": 35.0, "well_type": "oil"}}
    )
    data = result.structured_content
    assert data["zmethod"]["recommended"] == "DAK"
    assert data["cmethod"]["recommended"] == "PMC"
    assert data["pbmethod"]["recommended"] in ("VELAR", "VALMC", "STAN")
    assert data["rsmethod"]["recommended"] in ("VELAR", "VALMC", "STAN")
    assert data["bomethod"]["recommended"] in ("MCAIN", "STAN")
    assert data["vlp_method"]["recommended"] in ("HB", "WG", "GRAY", "BB")


@pytest.mark.anyio
async def test_recommend_vlp_method_for_deviated_well(mcp_client):
    """A highly deviated well is steered to Beggs & Brill."""
    result = await mcp_client.call_tool(
        "recommend_vlp_method", {"request": {"deviation": 60.0, "well_type": "gas"}}
    )
    assert result.structured_content["vlp_method"]["recommended"] == "BB"
