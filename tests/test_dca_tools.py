"""Tests for DCA (Decline Curve Analysis) tools."""

import pytest


@pytest.mark.anyio
async def test_arps_rate(mcp_client):
    """Test Arps decline rate calculation."""
    result = await mcp_client.call_tool(
        "arps_rate",
        {
            "request": {
                "qi": 1000.0,
                "di": 0.5,
                "b": 0.5,
                "t": [0, 30, 60, 90, 120, 180, 365],
            }
        },
    )
    result = result.structured_content
    assert "rate" in result
    rates = result["rate"]
    assert len(rates) == 7


@pytest.mark.anyio
async def test_arps_cumulative(mcp_client):
    """Test Arps cumulative production calculation."""
    result = await mcp_client.call_tool(
        "arps_cumulative",
        {
            "request": {
                "qi": 1000.0,
                "di": 0.5,
                "b": 0.5,
                "t": [30, 60, 90, 180, 365],
            }
        },
    )
    result = result.structured_content
    assert "cumulative" in result
    cum = result["cumulative"]
    assert len(cum) == 5
    assert cum[-1] > cum[0]


@pytest.mark.anyio
async def test_estimated_ultimate_recovery(mcp_client):
    """Test EUR calculation."""
    result = await mcp_client.call_tool(
        "estimated_ultimate_recovery",
        {
            "request": {
                "qi": 1000.0,
                "di": 0.5,
                "b": 0.5,
                "q_min": 10.0,
            }
        },
    )
    result = result.structured_content
    assert "eur" in result
    assert result["eur"] > 0


@pytest.mark.anyio
async def test_fit_decline(mcp_client):
    """Test decline curve fitting."""
    result = await mcp_client.call_tool(
        "fit_decline",
        {
            "request": {
                "time": [1, 2, 3, 6, 12, 18, 24, 36],
                "rates": [1000, 800, 650, 400, 200, 130, 90, 50],
            }
        },
    )
    result = result.structured_content
    assert "qi" in result
    assert "di" in result
    assert result["qi"] > 0
    assert result["di"] > 0


async def test_compare_decline_fits(mcp_client):
    """All three Arps models are fitted and agree with fit_decline for the same method."""
    data = {"time": [0, 1, 2, 3, 6, 12, 18, 24], "rates": [1000, 905, 819, 741, 549, 301, 165, 91]}
    result = await mcp_client.call_tool("compare_decline_fits", {"request": data})
    compared = result.structured_content
    assert [f["method"] for f in compared["fits"]] == ["exponential", "harmonic", "hyperbolic"]
    assert compared["highest_r_squared"] == "exponential"

    single = await mcp_client.call_tool(
        "fit_decline", {"request": {**data, "method": "hyperbolic"}}
    )
    hyperbolic = compared["fits"][2]
    for key in ("qi", "di", "b", "r_squared"):
        assert hyperbolic[key] == pytest.approx(single.structured_content[key])


async def test_holdback_decline_test(mcp_client):
    """On exact exponential data the exponential model predicts the held-back points."""
    time = list(range(12))
    rates = [1000.0 * 2.718281828459045 ** (-0.1 * t) for t in time]
    result = await mcp_client.call_tool(
        "holdback_decline_test", {"request": {"time": time, "rates": rates}}
    )
    data = result.structured_content
    assert data["fit_points"] == 9
    assert data["holdback"]["time"] == [9, 10, 11]
    assert data["lowest_error"] == "exponential"
    exponential = data["models"][0]
    assert exponential["predicted"] == pytest.approx(rates[9:])
    assert exponential["mean_abs_pct_error"] == pytest.approx(0.0, abs=1e-6)


async def test_auto_decline_forecast(mcp_client):
    """One call gives the same future forecast as the three separate steps."""
    time = list(range(24))
    rates = [1200.0 / (1.0 + 0.5 * 0.12 * t) ** 2 for t in time]
    auto = await mcp_client.call_tool(
        "auto_decline_forecast",
        {"request": {"time": time, "rates": rates, "forecast_time": 12}},
    )
    data = auto.structured_content
    assert data["fit"]["method"] == data["holdback_test"]["lowest_error"] == "hyperbolic"
    assert data["forecast"]["time"] == list(range(24, 36))

    fit = data["fit"]
    separate = await mcp_client.call_tool(
        "decline_forecast",
        {"request": {"method": "hyperbolic", "qi": fit["qi"], "di": fit["di"], "b": fit["b"], "t_end": 35}},
    )
    steps = separate.structured_content
    assert data["forecast"]["rate"] == pytest.approx(steps["rate"][23:])
    assert data["forecast"]["volume"] == pytest.approx(steps["volume"][23:])
    assert data["forecast"]["total_volume"] == pytest.approx(sum(steps["volume"][23:]))
    assert data["forecast"]["rate"] == pytest.approx(
        [1200.0 / (1.0 + 0.5 * 0.12 * t) ** 2 for t in range(24, 36)], rel=1e-3
    )


async def test_decline_forecast_volume_per_step(mcp_client):
    """Per-step volumes add up to the cumulative."""
    result = await mcp_client.call_tool(
        "decline_forecast",
        {"request": {"qi": 1000.0, "di": 0.05, "method": "exponential", "t_end": 12.0}},
    )
    data = result.structured_content
    assert len(data["volume"]) == len(data["time"])
    assert sum(data["volume"]) == pytest.approx(data["cumulative"][-1])
