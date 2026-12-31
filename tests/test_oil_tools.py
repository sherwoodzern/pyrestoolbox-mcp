"""Tests for oil PVT calculation tools."""

import pytest


@pytest.mark.anyio
async def test_oil_bubble_point(mcp_client, sample_oil_params):
    """Test bubble point pressure calculation."""
    result = await mcp_client.call_tool(
        "oil_bubble_point",
        {
            "request": {
                "api": sample_oil_params["api"],
                "degf": sample_oil_params["degf"],
                "rsb": sample_oil_params["rsb"],
                "sg_g": sample_oil_params["sg_g"],
                "method": "VALMC",
            }
        },
    )
    result = result.structured_content

    assert "value" in result
    assert isinstance(result["value"], float)
    assert result["value"] > 0
    assert result["method"] == "VALMC"
    assert result["units"] == "psia"


@pytest.mark.anyio
async def test_oil_solution_gor(mcp_client, sample_oil_params):
    """Test solution GOR calculation."""
    result = await mcp_client.call_tool(
        "oil_solution_gor",
        {
            "request": {
                "api": sample_oil_params["api"],
                "degf": sample_oil_params["degf"],
                "p": 3000.0,
                "sg_g": sample_oil_params["sg_g"],
                "pb": sample_oil_params["pb"],
                "rsb": sample_oil_params["rsb"],
                "method": "VELAR",
            }
        },
    )
    result = result.structured_content

    assert "value" in result
    assert isinstance(result["value"], float)
    assert result["value"] >= 0
    assert result["units"] == "scf/stb"


@pytest.mark.anyio
async def test_oil_solution_gor_array(mcp_client, sample_oil_params):
    """Test solution GOR calculation with array input."""
    pressures = [2000.0, 3000.0, 4000.0]

    result = await mcp_client.call_tool(
        "oil_solution_gor",
        {
            "request": {
                "api": sample_oil_params["api"],
                "degf": sample_oil_params["degf"],
                "p": pressures,
                "sg_g": sample_oil_params["sg_g"],
                "pb": sample_oil_params["pb"],
                "rsb": sample_oil_params["rsb"],
                "method": "VELAR",
            }
        },
    )
    result = result.structured_content

    assert "value" in result
    assert isinstance(result["value"], list)
    assert len(result["value"]) == len(pressures)
    assert all(v >= 0 for v in result["value"])


@pytest.mark.anyio
async def test_oil_formation_volume_factor(mcp_client, sample_oil_params):
    """Test oil FVF calculation."""
    result = await mcp_client.call_tool(
        "oil_formation_volume_factor",
        {
            "request": {
                "api": sample_oil_params["api"],
                "degf": sample_oil_params["degf"],
                "p": 3000.0,
                "sg_g": sample_oil_params["sg_g"],
                "pb": sample_oil_params["pb"],
                "rs": 750.0,
                "rsb": sample_oil_params["rsb"],
                "method": "MCAIN",
            }
        },
    )
    result = result.structured_content

    assert "value" in result
    assert isinstance(result["value"], float)
    assert result["value"] >= 1.0  # Bo should be >= 1
    assert result["units"] == "rb/stb"


@pytest.mark.anyio
async def test_oil_viscosity(mcp_client, sample_oil_params):
    """Test oil viscosity calculation."""
    result = await mcp_client.call_tool(
        "oil_viscosity",
        {
            "request": {
                "api": sample_oil_params["api"],
                "degf": sample_oil_params["degf"],
                "p": 3000.0,
                "pb": sample_oil_params["pb"],
                "rs": 750.0,
                "rsb": sample_oil_params["rsb"],
                "method": "BR",
            }
        },
    )
    result = result.structured_content

    assert "value" in result
    assert isinstance(result["value"], float)
    assert result["value"] > 0
    assert result["units"] == "cP"


@pytest.mark.anyio
async def test_oil_density(mcp_client, sample_oil_params):
    """Test oil density calculation."""
    result = await mcp_client.call_tool(
        "oil_density",
        {
            "request": {
                "p": 3000.0,
                "api": sample_oil_params["api"],
                "degf": sample_oil_params["degf"],
                "rs": 750.0,
                "sg_g": sample_oil_params["sg_g"],
                "bo": 1.3,
            }
        },
    )
    result = result.structured_content

    assert "value" in result
    assert isinstance(result["value"], float)
    assert result["value"] > 0
    assert result["units"] == "lb/cuft"


@pytest.mark.anyio
async def test_oil_compressibility(mcp_client, sample_oil_params):
    """Test oil compressibility calculation."""
    result = await mcp_client.call_tool(
        "oil_compressibility",
        {
            "request": {
                "p": 4000.0,
                "api": sample_oil_params["api"],
                "degf": sample_oil_params["degf"],
                "pb": sample_oil_params["pb"],
                "sg_g": sample_oil_params["sg_g"],
                "rs": sample_oil_params["rsb"],
                "rsb": sample_oil_params["rsb"],
            }
        },
    )
    result = result.structured_content

    assert "value" in result
    assert isinstance(result["value"], float)
    assert result["value"] > 0
    assert result["units"] == "1/psi"


OIL = {"api": 35.0, "degf": 180.0, "sg_g": 0.75, "pb": 3500.0, "rsb": 800.0}
EVOLVED_GAS = {
    "api": 35.0, "degf": 180.0, "sg_g": 0.75, "psep": 100.0, "degf_sp": 100.0, "rsp": 720.0
}


@pytest.mark.anyio
async def test_evolved_gas_sg(mcp_client):
    """Evolved gas is heavier at low pressure and never lighter than separator gas."""
    result = await mcp_client.call_tool(
        "evolved_gas_sg", {"request": {**EVOLVED_GAS, "p": [500.0, 3000.0]}}
    )
    from pyrestoolbox import oil

    rsb = 720.0 + oil.oil_rs_st(psp=100.0, degf_sp=100.0, api=35.0)
    expected = oil.sg_evolved_gas(p=500.0, degf=180.0, rsb=rsb, api=35.0, sg_sp=0.75)
    low, high = result.structured_content["value"]
    assert result.structured_content["rsb_scf_stb"] == pytest.approx(rsb)
    assert low == pytest.approx(expected)
    assert low > 0.75
    assert high == pytest.approx(0.75)


@pytest.mark.anyio
async def test_evolved_gas_sg_uses_separator_gor_and_metric_units(mcp_client):
    """The result depends on rsp, and metric inputs give the same answer as field inputs."""
    field = await mcp_client.call_tool("evolved_gas_sg", {"request": {**EVOLVED_GAS, "p": 500.0}})
    other_gor = await mcp_client.call_tool(
        "evolved_gas_sg", {"request": {**EVOLVED_GAS, "rsp": 300.0, "p": 500.0}}
    )
    metric = await mcp_client.call_tool(
        "evolved_gas_sg",
        {
            "request": {
                "api": 35.0,
                "sg_g": 0.75,
                "degf": (180.0 - 32.0) / 1.8,
                "p": 500.0 * 0.0689475729,
                "psep": 100.0 * 0.0689475729,
                "degf_sp": (100.0 - 32.0) / 1.8,
                "rsp": 720.0 * 0.17810760667903522,
                "metric": True,
            }
        },
    )
    value = field.structured_content["value"]
    assert other_gor.structured_content["value"] != pytest.approx(value)
    assert metric.structured_content["value"] == pytest.approx(value)


STOCK_TANK = {"api": 35.0, "sg_g": 0.75, "psep": 100.0, "degf_sp": 100.0, "rsp": 720.0}


@pytest.mark.anyio
async def test_evolved_gas_sg_rsb_override(mcp_client):
    """A given rsb is used as is, with or without separator conditions; one of them is required."""
    from pyrestoolbox import oil

    oil_only = {"api": 35.0, "degf": 180.0, "sg_g": 0.75, "p": 500.0}
    expected = oil.sg_evolved_gas(p=500.0, degf=180.0, rsb=800.0, api=35.0, sg_sp=0.75)

    for request in ({**oil_only, "rsb": 800.0}, {**EVOLVED_GAS, "p": 500.0, "rsb": 800.0}):
        result = await mcp_client.call_tool("evolved_gas_sg", {"request": request})
        assert result.structured_content["rsb_scf_stb"] == pytest.approx(800.0)
        assert result.structured_content["value"] == pytest.approx(expected)

    metric = await mcp_client.call_tool(
        "evolved_gas_sg",
        {
            "request": {
                "api": 35.0,
                "sg_g": 0.75,
                "degf": (180.0 - 32.0) / 1.8,
                "p": 500.0 * 0.0689475729,
                "rsb": 800.0 * 0.17810760667903522,
                "metric": True,
            }
        },
    )
    assert metric.structured_content["value"] == pytest.approx(expected)

    missing = await mcp_client.call_tool(
        "evolved_gas_sg", {"request": {**oil_only, "psep": 100.0, "rsp": 720.0}}
    )
    assert missing.is_error
    assert "Provide rsb, or all of psep, degf_sp and rsp" in missing.content[0].text


@pytest.mark.anyio
async def test_stock_tank_gas_sg_uses_separator_conditions(mcp_client):
    """The result depends on the separator GOR and temperature that are passed in."""

    async def sg(**changes):
        result = await mcp_client.call_tool(
            "stock_tank_gas_sg", {"request": {**STOCK_TANK, **changes}}
        )
        return result.structured_content["value"]

    base = await sg()
    assert base == pytest.approx(1.1835, abs=1e-4)
    assert await sg(rsp=300.0) != pytest.approx(base)
    assert await sg(degf_sp=150.0) != pytest.approx(base)
    metric = await sg(
        psep=100.0 * 0.0689475729,
        degf_sp=(100.0 - 32.0) / 1.8,
        rsp=720.0 * 0.17810760667903522,
        metric=True,
    )
    assert metric == pytest.approx(base)


@pytest.mark.anyio
async def test_validate_gas_gravities_imputes_the_missing_gravity(mcp_client):
    """Given one gravity the other is calculated; given neither the tool reports an error."""
    gors = {"rst": 100.0, "rsp": 700.0, "sg_st": 1.2}
    from_sp = await mcp_client.call_tool(
        "validate_gas_gravities", {"request": {"sg_sp": 0.75, **gors}}
    )
    data = from_sp.structured_content
    assert data["sg_sp_separator"] == pytest.approx(0.75)
    assert data["sg_g_weighted_average"] == pytest.approx((0.75 * 700 + 1.2 * 100) / 800)

    from_g = await mcp_client.call_tool(
        "validate_gas_gravities", {"request": {"sg_g": data["sg_g_weighted_average"], **gors}}
    )
    assert from_g.structured_content["sg_sp_separator"] == pytest.approx(0.75)

    neither = await mcp_client.call_tool("validate_gas_gravities", {"request": gors})
    assert neither.is_error
    assert "At least one of sg_g or sg_sp must be positive" in neither.content[0].text


@pytest.mark.anyio
@pytest.mark.parametrize(
    "tool, extra, per_point",
    [
        ("oil_formation_volume_factor", {}, {"rs": [300.0, 500.0, 700.0]}),
        ("oil_viscosity", {}, {"rs": [300.0, 500.0, 700.0]}),
        ("oil_compressibility", {"rs": 500.0}, {}),
        ("oil_density", {}, {"rs": [300.0, 500.0, 700.0], "bo": [1.2, 1.3, 1.4]}),
    ],
)
async def test_oil_pvt_pressure_lists(mcp_client, tool, extra, per_point):
    """A list of pressures gives the same values as calling once per pressure."""
    pressures = [1000.0, 2000.0, 3000.0]
    several = await mcp_client.call_tool(
        tool, {"request": {**OIL, **extra, **per_point, "p": pressures}}
    )
    values = several.structured_content["value"]
    assert len(values) == 3

    for i, p in enumerate(pressures):
        point = {name: column[i] for name, column in per_point.items()}
        single = await mcp_client.call_tool(tool, {"request": {**OIL, **extra, **point, "p": p}})
        assert single.structured_content["value"] == pytest.approx(values[i])


@pytest.mark.anyio
async def test_oil_harmonize_pvt_round_trip(mcp_client):
    """The rsb found for a bubble point gives that bubble point back."""
    fluid = {"degf": 180.0, "api": 35.0, "sg_sp": 0.75}
    from_pb = await mcp_client.call_tool("oil_harmonize_pvt", {"request": {**fluid, "pb": 3500.0}})
    rsb = from_pb.structured_content["rsb"]
    assert from_pb.structured_content["bubble_point"] == pytest.approx(3500.0)
    assert rsb > 0

    from_rsb = await mcp_client.call_tool("oil_harmonize_pvt", {"request": {**fluid, "rsb": rsb}})
    assert from_rsb.structured_content["bubble_point"] == pytest.approx(3500.0, rel=1e-3)


@pytest.mark.anyio
async def test_create_oil_pvt(mcp_client):
    """Rs rises to rsb at the bubble point and stays there; Bo shrinks above it."""
    result = await mcp_client.call_tool(
        "create_oil_pvt",
        {
            "request": {
                "api": 35.0,
                "sg_sp": 0.75,
                "pb": 3500.0,
                "rsb": 800.0,
                "temperature": 180.0,
                "pressures": [1000.0, 3500.0, 5000.0],
            }
        },
    )
    below, at_pb, above = result.structured_content["oil_pvt_properties"]
    assert below["rs"] < at_pb["rs"]
    assert at_pb["rs"] == pytest.approx(800.0)
    assert above["rs"] == pytest.approx(800.0)
    assert above["bo"] < at_pb["bo"]
    assert above["density"] > at_pb["density"]
