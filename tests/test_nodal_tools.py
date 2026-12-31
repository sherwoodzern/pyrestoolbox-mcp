"""Tests for Nodal Analysis / VLP tools."""

import pytest


@pytest.fixture
def sample_completion():
    """Sample completion for testing."""
    return {
        "tubing_id": 2.441,
        "tubing_length": 10000,
        "wellhead_temp": 80,
        "bht": 250,
        "roughness": 0.0006,
    }


@pytest.fixture
def sample_reservoir():
    """Sample reservoir for testing."""
    return {
        "pr": 5000,
        "degf": 250,
        "k": 10,
        "h": 50,
        "re": 1490,
        "rw": 0.354,
        "S": 2,
        "D": 0,
    }


@pytest.mark.anyio
async def test_flowing_bhp(mcp_client, sample_completion):
    """Test flowing BHP calculation."""
    result = await mcp_client.call_tool(
        "flowing_bhp",
        {
            "request": {
                "thp": 500,
                "completion": sample_completion,
                "well_type": "gas",
                "gas_rate_mmscfd": 5.0,
                "gas_sg": 0.7,
            }
        },
    )
    result = result.structured_content
    assert "fbhp" in result
    assert result["fbhp"] > 500  # BHP should be > THP


@pytest.mark.anyio
async def test_ipr_curve(mcp_client, sample_reservoir):
    """Test IPR curve generation."""
    result = await mcp_client.call_tool(
        "ipr_curve",
        {
            "request": {
                "reservoir": sample_reservoir,
                "well_type": "gas",
                "gas_sg": 0.7,
                "n_points": 10,
            }
        },
    )
    result = result.structured_content
    assert "pwf" in result
    assert "rate" in result
    assert result["units"]["rate"] == "Mscf/d"
    assert len(result["pwf"]) == len(result["rate"])


GAS_WELL = {"thp": 500, "well_type": "gas", "gas_sg": 0.7}


@pytest.mark.anyio
async def test_outflow_curve(mcp_client, sample_completion):
    """Flowing BHP rises with rate and matches flowing_bhp at the same rate."""
    curve = await mcp_client.call_tool(
        "outflow_curve",
        {"request": {**GAS_WELL, "completion": sample_completion, "rates": [1000, 5000, 10000]}},
    )
    bhp = curve.structured_content["bhp"]
    single = await mcp_client.call_tool(
        "flowing_bhp",
        {"request": {**GAS_WELL, "completion": sample_completion, "gas_rate_mmscfd": 5.0}},
    )
    assert bhp == sorted(bhp)
    assert bhp[1] == pytest.approx(single.structured_content["fbhp"])


@pytest.mark.anyio
async def test_operating_point(mcp_client, sample_completion, sample_reservoir):
    """The operating point lies between tubing head and reservoir pressure, on the IPR."""
    result = await mcp_client.call_tool(
        "operating_point",
        {
            "request": {
                **GAS_WELL,
                "completion": sample_completion,
                "reservoir": sample_reservoir,
            }
        },
    )
    data = result.structured_content
    assert 500 < data["operating_bhp"] < sample_reservoir["pr"]
    assert 0 < data["operating_rate"] < max(data["ipr_curve"]["rate"])
    assert data["rate_units"] == "Mscf/d"
    assert len(data["vlp_curve"]["rates"]) == len(data["vlp_curve"]["bhp"])


@pytest.mark.anyio
async def test_generate_vfp_prod_table(mcp_client, sample_completion):
    """Each table entry is the flowing BHP for its tubing head pressure and rate."""
    table = await mcp_client.call_tool(
        "generate_vfp_prod_table",
        {
            "request": {
                "table_num": 1,
                "completion": sample_completion,
                "well_type": "gas",
                "gas_sg": 0.7,
                "flo_rates": [1000, 5000],
                "thp_values": [500, 1000],
                "wfr_values": [0],
                "gfr_values": [0],
                "alq_values": [0],
            }
        },
    )
    data = table.structured_content
    single = await mcp_client.call_tool(
        "flowing_bhp",
        {"request": {**GAS_WELL, "completion": sample_completion, "gas_rate_mmscfd": 5.0}},
    )
    assert data["n_failed"] == 0
    assert data["bhp"][0][0][0][0][1] == pytest.approx(single.structured_content["fbhp"])
    assert data["bhp"][1][0][0][0][1] > data["bhp"][0][0][0][0][1]
    assert "VFPPROD" in data["eclipse_string"]


@pytest.mark.anyio
async def test_generate_vfp_inj_table(mcp_client, sample_completion):
    """Injection BHP is above tubing head pressure and rises with it."""
    table = await mcp_client.call_tool(
        "generate_vfp_inj_table",
        {
            "request": {
                "table_num": 2,
                "completion": sample_completion,
                "flo_type": "WAT",
                "flo_rates": [1000, 5000],
                "thp_values": [500, 1000],
            }
        },
    )
    data = table.structured_content
    low_thp, high_thp = data["bhp"]
    assert data["n_failed"] == 0
    assert all(bhp > 500 for bhp in low_thp)
    assert all(high > low for low, high in zip(low_thp, high_thp))
    assert "VFPINJ" in data["eclipse_string"]
