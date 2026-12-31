"""Tests for gas PVT calculation tools."""

import pytest


@pytest.mark.anyio
async def test_gas_z_factor(mcp_client, sample_gas_params):
    """Test gas Z-factor calculation."""
    result = await mcp_client.call_tool(
        "gas_z_factor",
        {
            "request": {
                "sg": sample_gas_params["sg"],
                "degf": sample_gas_params["degf"],
                "p": 3500.0,
                "h2s": 0.0,
                "co2": 0.0,
                "n2": 0.0,
                "method": "DAK",
            }
        },
    )
    result = result.structured_content

    assert "value" in result
    assert isinstance(result["value"], float)
    assert 0 < result["value"] <= 2.0  # Z-factor typically in this range
    assert result["method"] == "DAK"
    assert result["units"] == "dimensionless"


@pytest.mark.anyio
async def test_gas_z_factor_array(mcp_client, sample_gas_params):
    """Test gas Z-factor calculation with array input."""
    pressures = [1000.0, 2000.0, 3000.0, 4000.0]

    result = await mcp_client.call_tool(
        "gas_z_factor",
        {
            "request": {
                "sg": sample_gas_params["sg"],
                "degf": sample_gas_params["degf"],
                "p": pressures,
                "h2s": 0.0,
                "co2": 0.0,
                "n2": 0.0,
                "method": "DAK",
            }
        },
    )
    result = result.structured_content

    assert "value" in result
    assert isinstance(result["value"], list)
    assert len(result["value"]) == len(pressures)
    assert all(0 < v <= 2.0 for v in result["value"])


@pytest.mark.anyio
async def test_gas_critical_properties(mcp_client, sample_gas_params):
    """Test gas critical properties calculation."""
    result = await mcp_client.call_tool(
        "gas_critical_properties",
        {
            "request": {
                "sg": sample_gas_params["sg"],
                "h2s": 0.0,
                "co2": 0.0,
                "n2": 0.0,
                "method": "PMC",
            }
        },
    )
    result = result.structured_content

    assert "value" in result
    assert isinstance(result["value"], dict)
    assert "tc" in result["value"]
    assert "pc" in result["value"]
    assert result["value"]["tc"] > 0
    assert result["value"]["pc"] > 0
    assert result["units"]["tc"] == "degR"
    assert result["units"]["pc"] == "psia"


@pytest.mark.anyio
async def test_gas_formation_volume_factor(mcp_client, sample_gas_params):
    """Test gas FVF calculation."""
    result = await mcp_client.call_tool(
        "gas_formation_volume_factor",
        {
            "request": {
                "sg": sample_gas_params["sg"],
                "degf": sample_gas_params["degf"],
                "p": 3000.0,
                "h2s": 0.0,
                "co2": 0.0,
                "n2": 0.0,
                "zmethod": "DAK",
            }
        },
    )
    result = result.structured_content

    assert "value" in result
    assert isinstance(result["value"], float)
    assert result["value"] > 0
    assert result["units"] == "rcf/scf"


@pytest.mark.anyio
async def test_gas_viscosity(mcp_client, sample_gas_params):
    """Test gas viscosity calculation."""
    result = await mcp_client.call_tool(
        "gas_viscosity",
        {
            "request": {
                "sg": sample_gas_params["sg"],
                "degf": sample_gas_params["degf"],
                "p": 3000.0,
                "h2s": 0.0,
                "co2": 0.0,
                "n2": 0.0,
                "zmethod": "DAK",
            }
        },
    )
    result = result.structured_content

    assert "value" in result
    assert isinstance(result["value"], float)
    assert result["value"] > 0
    assert result["units"] == "cP"


@pytest.mark.anyio
async def test_gas_density(mcp_client, sample_gas_params):
    """Test gas density calculation."""
    result = await mcp_client.call_tool(
        "gas_density",
        {
            "request": {
                "sg": sample_gas_params["sg"],
                "degf": sample_gas_params["degf"],
                "p": 3000.0,
                "h2s": 0.0,
                "co2": 0.0,
                "n2": 0.0,
                "zmethod": "DAK",
            }
        },
    )
    result = result.structured_content

    assert "value" in result
    assert isinstance(result["value"], float)
    assert result["value"] > 0
    assert result["units"] == "lb/cuft"


@pytest.mark.anyio
async def test_gas_compressibility(mcp_client, sample_gas_params):
    """Test gas compressibility calculation."""
    result = await mcp_client.call_tool(
        "gas_compressibility",
        {
            "request": {
                "sg": sample_gas_params["sg"],
                "degf": sample_gas_params["degf"],
                "p": 3000.0,
                "h2s": 0.0,
                "co2": 0.0,
                "n2": 0.0,
                "zmethod": "DAK",
            }
        },
    )
    result = result.structured_content

    assert "value" in result
    assert isinstance(result["value"], float)
    assert result["value"] > 0
    assert result["units"] == "1/psi"


@pytest.mark.anyio
async def test_gas_with_impurities(mcp_client):
    """Test gas calculations with non-hydrocarbon impurities."""
    result = await mcp_client.call_tool(
        "gas_z_factor",
        {
            "request": {
                "sg": 0.7,
                "degf": 180.0,
                "p": 3000.0,
                "h2s": 0.05,
                "co2": 0.10,
                "n2": 0.02,
                "method": "DAK",
            }
        },
    )
    result = result.structured_content

    assert "value" in result
    assert isinstance(result["value"], float)
    assert result["value"] > 0


@pytest.mark.anyio
async def test_gas_z_factor_rejects_removed_wyw_method(mcp_client):
    """WYW is not in pyrestoolbox any more, so it is refused with the valid choices listed."""
    result = await mcp_client.call_tool(
        "gas_z_factor", {"request": {"sg": 0.7, "degf": 180.0, "p": 3000.0, "method": "WYW"}}
    )
    assert result.is_error
    assert "'DAK', 'HY' or 'BUR'" in result.content[0].text


@pytest.mark.anyio
async def test_gas_hydrate_prediction(mcp_client):
    """Below the hydrate formation temperature the gas is in the hydrate zone; above it is not."""

    async def hydrate(degf):
        result = await mcp_client.call_tool(
            "gas_hydrate_prediction", {"request": {"p": 1000.0, "degf": degf, "sg": 0.65}}
        )
        return result.structured_content

    cold = await hydrate(40.0)
    assert cold["hft"] == pytest.approx(62.92, abs=0.01)
    assert cold["subcooling"] == pytest.approx(cold["hft"] - 40.0)
    assert cold["in_hydrate_zone"] is True

    warm = await hydrate(90.0)
    assert warm["subcooling"] < 0
    assert warm["in_hydrate_zone"] is False


@pytest.mark.anyio
async def test_gas_fws_sg(mcp_client):
    """With no condensate the full wellstream gravity is the gas gravity; condensate raises it."""

    async def fws(cgr):
        result = await mcp_client.call_tool(
            "gas_fws_sg", {"request": {"sg_g": 0.7, "cgr": cgr, "api_st": 50.0}}
        )
        return result.structured_content["fws_gas_sg"]

    assert await fws(0.0) == pytest.approx(0.7)
    assert await fws(50.0) > 0.7


@pytest.mark.anyio
async def test_gas_delta_pseudopressure(mcp_client):
    """The integral from p1 up to p2 matches the library and changes sign when reversed."""
    from pyrestoolbox import gas

    async def delta(p1, p2):
        result = await mcp_client.call_tool(
            "gas_delta_pseudopressure",
            {"request": {"p1": p1, "p2": p2, "degf": 180.0, "sg": 0.7}},
        )
        return result.structured_content["delta_pseudopressure"]

    up = await delta(2000.0, 4000.0)
    assert up == pytest.approx(gas.gas_dmp(p1=2000.0, p2=4000.0, degf=180.0, sg=0.7))
    assert up > 0
    assert await delta(4000.0, 2000.0) == pytest.approx(-up)


@pytest.mark.anyio
async def test_create_gas_pvt(mcp_client):
    """The table's Z-factor agrees with gas_z_factor, and density rises with pressure."""
    table = await mcp_client.call_tool(
        "create_gas_pvt",
        {"request": {"sg": 0.7, "temperature": 180.0, "pressures": [1000.0, 3000.0]}},
    )
    low, high = table.structured_content["gas_pvt_properties"]
    z = await mcp_client.call_tool(
        "gas_z_factor", {"request": {"sg": 0.7, "degf": 180.0, "p": 3000.0}}
    )
    assert high["z_factor"] == pytest.approx(z.structured_content["value"])
    assert high["density"] > low["density"]
    assert high["bg"] < low["bg"]
