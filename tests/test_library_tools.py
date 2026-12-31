"""Tests for component library tools."""

import pytest


@pytest.mark.anyio
async def test_component_properties(mcp_client):
    """Methane properties come back from the component database."""
    result = await mcp_client.call_tool(
        "get_component_properties", {"request": {"component": "C1", "eos": "PR79"}}
    )
    data = result.structured_content
    assert data["name"] == "Methane"
    properties = data["properties"]
    assert properties["molecular_weight_lb_lbmol"] == pytest.approx(16.043)
    assert properties["critical_temperature_degR"] == pytest.approx(343.0, abs=0.1)
    assert properties["critical_pressure_psia"] == pytest.approx(667.0, abs=0.1)
    assert properties["boiling_point_degR"] == pytest.approx(200.8, abs=0.1)


@pytest.mark.anyio
async def test_unknown_component_is_an_error(mcp_client):
    """An unknown component is reported as a tool error, not as a normal result."""
    result = await mcp_client.call_tool(
        "get_component_properties", {"request": {"component": "unobtainium"}}
    )
    assert result.is_error
    assert "not in Library" in result.content[0].text
