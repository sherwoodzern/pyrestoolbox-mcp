"""Tests for inflow performance tools."""

import pytest

OIL_WELL = {
    "pi": 4000.0,
    "pb": 3500.0,
    "api": 35.0,
    "degf": 180.0,
    "sg_g": 0.75,
    "h": 50.0,
    "k": 100.0,
    "rsb": 800.0,
}
GAS_WELL = {"pi": 4000.0, "degf": 180.0, "sg": 0.7, "h": 50.0, "k": 10.0}
RADIAL = {"re": 1000.0, "rw": 0.5, "s": 0.0}
LINEAR = {"area": 1000.0, "length": 500.0}

TOOLS = [
    ("oil_rate_radial", {**OIL_WELL, **RADIAL}),
    ("oil_rate_linear", {**OIL_WELL, **LINEAR}),
    ("gas_rate_radial", {**GAS_WELL, **RADIAL}),
    ("gas_rate_linear", {**GAS_WELL, **LINEAR}),
]


@pytest.mark.anyio
@pytest.mark.parametrize("tool, well", TOOLS)
async def test_rate_single_and_list_pressures(mcp_client, tool, well):
    """A single sandface pressure gives a float; a list gives matching rates that fall as it rises."""
    single = await mcp_client.call_tool(tool, {"request": {**well, "psd": 2000.0}})
    several = await mcp_client.call_tool(tool, {"request": {**well, "psd": [2000.0, 3000.0]}})

    rate = single.structured_content["value"]
    rates = several.structured_content["value"]
    assert isinstance(rate, float)
    assert rates[0] == pytest.approx(rate)
    assert rates[0] > rates[1] > 0


@pytest.mark.anyio
@pytest.mark.parametrize("tool, well", TOOLS[2:])
async def test_gas_rate_depends_on_z_method(mcp_client, tool, well):
    """The default method is DAK, and choosing another method changes the rate."""

    async def rate(**extra):
        result = await mcp_client.call_tool(tool, {"request": {**well, "psd": 2000.0, **extra}})
        return result.structured_content["value"]

    default = await rate()
    assert await rate(zmethod="DAK") == pytest.approx(default)
    assert await rate(zmethod="HY") != pytest.approx(default, rel=1e-6)
    assert await rate(zmethod="BUR") != pytest.approx(default, rel=1e-6)
