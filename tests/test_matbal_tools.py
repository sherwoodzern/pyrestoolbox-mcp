"""Tests for Material Balance tools."""

import pytest


@pytest.mark.anyio
async def test_gas_material_balance(mcp_client):
    """Test gas material balance (P/Z analysis)."""
    result = await mcp_client.call_tool(
        "gas_material_balance",
        {
            "request": {
                "pressures": [5000, 4500, 4000, 3500, 3000],
                "cumulative_gas": [0, 5, 12, 21, 32],
                "temperature": 220,
                "gas_sg": 0.7,
            }
        },
    )
    result = result.structured_content
    assert "ogip" in result
    assert result["ogip"] > 0
    assert "pz_values" in result
    assert len(result["pz_values"]) == 5
    assert "slope" in result
    assert "intercept" in result


@pytest.mark.anyio
async def test_oil_material_balance(mcp_client):
    """Withdrawal starts at zero and grows with production, giving a positive oil in place."""
    result = await mcp_client.call_tool(
        "oil_material_balance",
        {
            "request": {
                "pressures": [4000.0, 3800.0, 3600.0, 3400.0],
                "cumulative_oil": [0.0, 100000.0, 220000.0, 360000.0],
                "temperature": 180.0,
                "api": 35.0,
                "sg_sp": 0.75,
                "pb": 2500.0,
            }
        },
    )
    data = result.structured_content
    assert data["ooip"] > 360000.0
    assert data["F"][0] == 0.0
    assert data["F"] == sorted(data["F"])
    assert data["Eo"] == sorted(data["Eo"])
    assert len(data["F"]) == len(data["Eo"]) == 4
