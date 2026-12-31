"""Tests for sensitivity analysis tools."""

import pytest
from pyrestoolbox import gas, oil


@pytest.mark.anyio
async def test_parameter_sweep(mcp_client):
    """Each result is the function evaluated with the swept parameter at that value."""
    base = {"p": 3000.0, "degf": 200.0, "sg": 0.7}
    result = await mcp_client.call_tool(
        "parameter_sweep",
        {
            "request": {
                "function_module": "gas",
                "function_name": "gas_z",
                "base_parameters": base,
                "vary_parameter": "sg",
                "vary_values": [0.6, 0.7, 0.8],
            }
        },
    )
    data = result.structured_content
    assert data["values"] == [0.6, 0.7, 0.8]
    assert data["results"] == pytest.approx(
        [gas.gas_z(**{**base, "sg": sg}) for sg in (0.6, 0.7, 0.8)]
    )


@pytest.mark.anyio
async def test_tornado_sensitivity(mcp_client):
    """Parameters are ranked by the size of their swing around the base result."""
    base = {"api": 35.0, "degf": 200.0, "rsb": 800.0, "sg_sp": 0.75}
    result = await mcp_client.call_tool(
        "tornado_sensitivity",
        {
            "request": {
                "function_module": "oil",
                "function_name": "oil_pbub",
                "base_parameters": base,
                "ranges": {"api": [30.0, 40.0], "rsb": [600.0, 1000.0]},
            }
        },
    )
    data = result.structured_content
    swings = [abs(e["high_result"] - e["low_result"]) for e in data["entries"]]
    assert data["base_result"] == pytest.approx(oil.oil_pbub(**base))
    assert [e["parameter"] for e in data["entries"]] == ["rsb", "api"]
    assert swings == sorted(swings, reverse=True)
    assert data["entries"][0]["high_result"] == pytest.approx(oil.oil_pbub(**{**base, "rsb": 1000.0}))
